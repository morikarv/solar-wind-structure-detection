"""Frozen Wind models. Run from repo root with python -m models.compare_iter7_windows.

The original v2 test partition is unavailable. Evaluate both checkpoints on
additional time-disjoint catalog windows. Keep the 508-example service split
separate and never use v2 on it as its training membership is unknown.
"""

import re
from io import BytesIO

import numpy as np
import pandas as pd
import torch

from models.iter5.physical_invariants import augment_with_invariants
from models.iter7_full.dataset import load_curriculum_full_taxonomy_data
from models.iter7_v2.build_cache_6h import clean_channel
from models.iter7_v2.model import Curriculum6hSolarTransformer
from service.inference import (
    LABELS,
    ROOT,
    THRESHOLD,
    Predictor,
    aggregates,
    spectrum,
)
from service.metrics import summarize
from service.schemas import usable_for_analysis

V2_THRESHOLD = 0.40
OFFSETS = (-60, -30, -1, 0, 30, 60, 120, 180)
# Fixed service window, and the expanding prefix from t0-120 used in training.
WINDOWS = [("rolling", m - 300, m) for m in OFFSETS] + [
    ("prefix", -120, m) for m in (-1, 0, 30, 60, 120, 180)
]


def extra_windows(raw, base):
    """Use only the original minute archive for all classes. No pre-interpolated inputs."""
    expanded = pd.read_csv(ROOT / "data/processed/expanded_events_metadata.csv")
    extra = expanded[~expanded.event_id.isin(base.event_id)]
    times = pd.to_datetime(base.event_time).to_numpy()
    samples, labels, anchors = [], [], []
    for row in extra.itertuples():
        match = re.fullmatch(r"windows_v1\[(\d+)\]", row.file)
        if not match:
            continue
        i = int(match[1])
        reference = pd.Timestamp(row.event_time).to_datetime64()
        # Round toward the past to avoid including any measurement after the cutoff.
        offset = int((reference - times[i]) // np.timedelta64(1, "m"))
        anchor = times[i] + np.timedelta64(offset, "m")
        diff = (anchor - times) / np.timedelta64(1, "m")
        # New windows span [-360,180]. Old model inputs are contained in [-120,360].
        if ((diff >= -300) & (diff <= 720)).any():
            continue
        center = 1440 + offset
        if center < 360 or center + 180 >= raw.shape[1]:
            continue
        samples.append(raw[i, center - 360 : center + 181])
        labels.append(LABELS.index(row.coarse_label))
        anchors.append(anchor)
    assert (np.diff(np.sort(anchors)) > np.timedelta64(540, "m")).all()
    return np.stack(samples), np.array(labels)


def run_full(predictor, x):
    heads = predictor.evaluate_transformer(x)
    return (
        heads["objectness"][:, 1],
        heads["structure"].argmax(1) + 1,
        predictor.rf.predict_proba(aggregates(x)),
    )


class V2:
    def __init__(self):
        self.model = Curriculum6hSolarTransformer()
        path = ROOT / "models/iter7_v2/reports/best_curriculum_6h_model.pt"
        self.model.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True), strict=True
        )
        self.model.eval()
        with np.load(ROOT / "legacy/iter5_early/reports/channel_scaling.npz") as scaler:
            self.center, self.scale = scaler["medians"], scaler["iqrs"]

    def features(self, x):
        clean = [np.column_stack([clean_channel(c) for c in w.T]) for w in x]
        xt = np.stack([augment_with_invariants(w)[::2] for w in clean])
        xt = ((xt - self.center) / self.scale).astype(np.float32)
        xs = np.stack([spectrum(w) for w in clean])
        return xt, xs

    @torch.inference_mode()
    def predict(self, x):
        xt, xs = self.features(x)
        # Pad only after feature extraction, then apply the original v2 masks.
        # All rolling windows have 301 samples, so m=180 at every shift.
        xt = np.pad(xt, ((0, 0), (0, 241 - xt.shape[1]), (0, 0)), mode="edge")
        xs = np.pad(xs, ((0, 0), (0, 0), (0, 0), (0, 62 - xs.shape[3])), mode="edge")
        m = max(x.shape[1] - 121, 0)
        obj, struct, _ = self.model(
            torch.from_numpy(xt), torch.from_numpy(xs), float(m)
        )
        return obj.softmax(1).numpy()[:, 1], struct.argmax(1).numpy() + 1


def evaluate(name, x, y, predictor, v2=None):
    rows = []
    common = np.array(
        [
            all(
                usable_for_analysis(w[360 + start : 361 + end])
                for _, start, end in WINDOWS
            )
            for w in x
        ]
    )
    print(
        name,
        len(y),
        np.bincount(y),
        "common coverage",
        np.bincount(y[common]),
        flush=True,
    )
    for mode, start, end in WINDOWS:
        sample = x[:, 360 + start : 361 + end]
        batches = [sample[i : i + 32] for i in range(0, len(sample), 32)]
        probs, struct, rf = [
            np.concatenate(a) for a in zip(*(run_full(predictor, b) for b in batches))
        ]
        outputs = {
            "iter7_full": (probs >= THRESHOLD, struct),
            "RF_Wind": (rf.argmax(1) > 0, rf[:, 1:].argmax(1) + 1),
        }
        if v2:
            p, st = [np.concatenate(a) for a in zip(*(v2.predict(b) for b in batches))]
            outputs["iter7_v2"] = (p >= V2_THRESHOLD, st)
        for key, (detected, structure) in outputs.items():
            for subset, idx in [("all", np.ones(len(y), bool)), ("common", common)]:
                rows.append(
                    dict(
                        dataset=name,
                        subset=subset,
                        mode=mode,
                        start=start,
                        end=end,
                        model=key,
                        **summarize(y[idx], detected[idx], structure[idx]),
                    )
                )
        print(name, mode, start, end, flush=True)
    return rows


def main():
    predictor = Predictor()
    v2 = V2()
    base = pd.read_csv(ROOT / "data/processed/events_metadata.csv")
    with np.load(BytesIO((ROOT / "eda/cache/windows_v1.npz").read_bytes())) as data:
        raw = data["X"]
        np.testing.assert_array_equal(data["minutes"], np.arange(-1440, 721))
    # Verify the original v2 preprocessing on a sample of its unmasked 8-hour cache.
    ix = np.arange(0, len(base), 100)
    xt, xs = v2.features(raw[ix, 1320:1801])
    with np.load(
        BytesIO((ROOT / "data/features/multimodal_cache_6h.npz").read_bytes())
    ) as cache:
        np.testing.assert_allclose(xt, cache["X_time"][ix], atol=2e-4, rtol=2e-4)
        assert np.mean(np.abs(xs - cache["X_spec"][ix])) < 1e-4
    x, y = extra_windows(raw, base)
    rows = evaluate("additional", x, y, predictor, v2)
    _, _, _, info = load_curriculum_full_taxonomy_data()
    ts = info["test_idx"]
    dates = pd.to_datetime(base.event_time).to_numpy()
    diff = (
        dates[ts, None] - dates[None, np.r_[info["train_idx"], info["val_idx"]]]
    ) / np.timedelta64(1, "m")
    assert not ((diff >= -300) & (diff <= 540)).any()
    rows += evaluate(
        "wind_test", raw[ts, 1080:1621], info["y_struct"][ts] + 1, predictor
    )
    pd.DataFrame(rows).to_csv(
        ROOT / "service/static/iter7_window_metrics.csv",
        index=False,
        float_format="%.8f",
    )


if __name__ == "__main__":
    main()
