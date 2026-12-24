"""Run once from repository root with the original Wind caches, scikit-learn 1.6.1."""

import argparse
import json
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from models.iter7_full.dataset import load_curriculum_full_taxonomy_data
from service.inference import (
    ASSETS,
    CHANNELS,
    LABELS,
    ROOT,
    STAGES,
    VERSION,
    WINDOW_MINUTES,
    Predictor,
    aggregates,
    decisions,
    time_features,
)
from service.schemas import usable_for_analysis

HORIZONS = (30, 60, 120, 180)


def metrics(y, pred, labels=LABELS):
    indices = list(range(len(labels)))
    result = {
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "recall": dict(zip(labels, recall_score(y, pred, average=None).tolist())),
        "confusion": confusion_matrix(y, pred, labels=indices).tolist(),
    }
    if labels == STAGES["objectness"]:
        result["event_precision"] = precision_score(y, pred, zero_division=0)
        result["event_f1"] = f1_score(y, pred, zero_division=0)
    return result


def compare_stages(targets, heads, predicted, forest_scores):
    """Evaluate every stage on its own ground-truth subset, before routing."""
    forest = {
        "objectness": (forest_scores.argmax(1) != 0).astype(int),
        "structure": forest_scores[:, 1:].argmax(1),
    }
    rows = {}
    for task, labels in STAGES.items():
        valid = targets[task] >= 0
        y = targets[task][valid]
        counts = np.bincount(y, minlength=len(labels))
        row = {
            "labels": labels,
            "test_size": len(y),
            "support": dict(zip(labels, counts.tolist())),
            "transformer": None,
            "forest": None,
        }
        # A single represented class cannot test discrimination between FF/FR.
        if counts.min() > 0:
            p = (
                (predicted != 0).astype(int)
                if task == "objectness"
                else heads[task].argmax(1)
            )
            row["transformer"] = metrics(y, p[valid], labels)
            if task in forest:
                row["forest"] = metrics(y, forest[task][valid], labels)
        if task == "structure":
            # As in sklearn's predict(), ties go to the first label.
            row["forest_ties"] = int(
                (forest_scores[valid, 1] == forest_scores[valid, 2]).sum()
            )
        rows[task] = row
    return rows


def write(name, data):
    (ASSETS / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def trailing_window(x, minutes, end):
    """Select the closed interval [end - 300, end] before any feature extraction."""
    start = end - WINDOW_MINUTES
    keep = (minutes >= start) & (minutes <= end)
    if not np.array_equal(minutes[keep], np.arange(start, end + 1)):
        raise ValueError(f"Missing timestamps in [{start}, {end}]")
    return x[:, keep]


def evaluate(y, targets, heads, forest_scores):
    pred, _ = decisions(heads)
    return {
        "test_size": len(y),
        "transformer": metrics(y, pred),
        "forest": metrics(y, forest_scores.argmax(1)),
        "stages": compare_stages(targets, heads, pred, forest_scores),
    }


def rebuild_wind(x, cache, train, y):
    """Optional rebuild of the project's original Wind assets, independent of Li et al."""
    # Match the frozen transformer's original robust scaling. Do not fit on live windows.
    times = np.stack([time_features(w) for w in x])
    q1, med, q3 = np.percentile(times, [25, 50, 75], axis=(0, 1))
    scale = np.where(q3 - q1 < 1e-4, 1, q3 - q1).astype(np.float32)
    center = med.astype(np.float32)
    write("scaler.json", {"center": center.tolist(), "scale": scale.tolist()})
    np.testing.assert_allclose(
        (times - center) / scale, cache["X_time"], atol=2e-4, rtol=2e-4
    )
    print("Scaling verified")
    rf = RandomForestClassifier(
        n_estimators=100, class_weight="balanced", random_state=42
    )
    rf.fit(aggregates(x[train]), y[train])
    joblib.dump(rf, ASSETS / "forest.joblib", compress=3)


def examples_for_wind(x, meta, y, test, pred, other):
    examples = []
    for label in range(3):
        candidates = np.where(
            (y[test] == label) & (np.isfinite(x[test]).mean(axis=1).min(axis=1) > 0.3)
        )[0]
        for j in sorted(candidates, key=lambda i: pred[i] == other[i])[:2]:
            k = test[j]
            event = meta.iloc[k]
            samples = np.where(np.isfinite(x[k]), x[k].astype(object), None).tolist()
            examples.append(
                {
                    "id": event.event_id,
                    "source": event.source,
                    "label": event.coarse_label,
                    "start": (
                        pd.Timestamp(event.event_time, tz="UTC") - pd.Timedelta(hours=2)
                    ).isoformat(),
                    "samples": samples,
                }
            )
    (ASSETS / "examples.json").write_text(json.dumps(examples, allow_nan=False))


def main(rebuild=False):
    meta = pd.read_csv(ROOT / "data/processed/events_metadata.csv")
    raw = np.load(BytesIO((ROOT / "eda/cache/windows_v1.npz").read_bytes()))
    assert raw["channels"].tolist() == CHANNELS
    x, minutes = raw["X"], raw["minutes"]
    assert len(x) == len(meta) and meta.event_time.is_monotonic_increasing
    y = meta.coarse_label.map(LABELS.index).to_numpy()
    _, _, _, cache = load_curriculum_full_taxonomy_data(seed=42)
    train, test = cache["train_idx"], cache["test_idx"]
    np.testing.assert_array_equal(y, cache["y_struct"] + 1)
    assert np.bincount(y[test]).tolist() == [348, 57, 103], (
        "Check version of scikit-learn"
    )
    targets = {
        task: cache[key][test]
        for task, key in {
            "objectness": "y_obj",
            "structure": "y_struct",
            "sheath": "y_sheath",
            "mc": "y_mc",
            "sir_shock": "y_sir",
        }.items()
    }
    if rebuild:
        rebuild_wind(trailing_window(x, minutes, 180), cache, train, y)
    model = Predictor()
    scores = {"version": VERSION, "truth": y[test].tolist(), "horizons": {}}
    report = {
        "version": VERSION,
        "train_size": len(train),
        "test_size": len(test),
        "labels": LABELS,
        "window_minutes": WINDOW_MINUTES,
        "results": [],
    }
    # Keep one consistent set of cases for all horizons in the service view.
    windows = {m: trailing_window(x[test], minutes, m) for m in HORIZONS}
    eligible = {
        m: np.array([usable_for_analysis(w) for w in data])
        for m, data in windows.items()
    }
    common = np.logical_and.reduce(list(eligible.values()))
    times = pd.to_datetime(meta.event_time).to_numpy()
    non_test = np.r_[train, cache["val_idx"]]
    diff = (times[test, None] - times[None, non_test]) / np.timedelta64(1, "m")
    for m, data in windows.items():
        # Original training/validation windows span [-120, 180].
        assert not ((diff + m >= -120) & (diff + m - WINDOW_MINUTES <= 180)).any()
        batches = [
            model.evaluate_windows(data[i : i + 32]) for i in range(0, len(data), 32)
        ]
        heads = {k: np.concatenate([h[k] for h, _ in batches]) for k in STAGES}
        scores["horizons"][m] = {
            "event": heads["objectness"][:, 1].tolist(),
            "structure": (heads["structure"].argmax(1) + 1).tolist(),
        }
        forest_scores = np.concatenate([p for _, p in batches])
        row = {
            "minutes": m,
            "start_minutes": m - WINDOW_MINUTES,
            "eligible_count": int(eligible[m].sum()),
            **evaluate(y[test], targets, heads, forest_scores),
            "filtered": evaluate(
                y[test][common],
                {k: v[common] for k, v in targets.items()},
                {k: v[common] for k, v in heads.items()},
                forest_scores[common],
            ),
        }
        report["results"].append(row)
        print(
            m,
            row["transformer"]["balanced_accuracy"],
            row["filtered"]["test_size"],
            flush=True,
        )
        if rebuild and m == 180:
            examples_for_wind(
                trailing_window(x, minutes, m),
                meta,
                y,
                test,
                decisions(heads)[0],
                forest_scores.argmax(1),
            )
    write("comparison.json", report)
    write("threshold_scores.json", scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild-wind",
        action="store_true",
        help="Also rebuild the Wind scaler, project forest and examples",
    )
    main(parser.parse_args().rebuild_wind)
