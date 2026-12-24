"""Fresh Wind run. Fit the scaler on training rows only. Never replace serving weights."""

import json
import time

import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from torch.nn.functional import cross_entropy

from models.iter7_full.dataset import load_curriculum_full_taxonomy_data
from service.inference import (
    ASSETS,
    CHANNELS,
    ROOT,
    THRESHOLD,
    EventClassifier,
    aggregates,
    spectrum,
    time_features,
)
from service.metrics import summarize

HORIZONS = [0, 30, 60, 120, 180]
OUT = ROOT / "models/checkpoints/research_wind"
SEED = 42
EPOCHS = 12


def main():
    start = time.monotonic()

    def log(*args):
        print(f"{time.monotonic() - start:.1f}s", *args, flush=True)

    OUT.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    rng = np.random.default_rng(SEED)
    _, _, _, data = load_curriculum_full_taxonomy_data(seed=SEED)
    tr, va, te = [data[k + "_idx"] for k in ("train", "val", "test")]
    clusters = data["cluster_ids"]
    assert all(
        not np.intersect1d(clusters[a], clusters[b]).size
        for a, b in [(tr, va), (tr, te), (va, te)]
    )
    with np.load(ROOT / "eda/cache/windows_v1.npz") as archive:
        assert archive["channels"].tolist() == CHANNELS
        minutes = archive["minutes"]
        raw = archive["X"][:, (minutes >= -120) & (minutes <= 180)].copy()
    y = data["y_struct"] + 1
    assert raw.shape == (len(y), 301, 10) and np.bincount(y[te]).tolist() == [
        348,
        57,
        103,
    ]
    log("train/validation/test", len(tr), len(va), len(te))
    forest = RandomForestClassifier(
        n_estimators=100, class_weight="balanced", random_state=SEED
    )
    forest.fit(aggregates(raw[tr]), y[tr])
    joblib.dump(forest, OUT / "forest.joblib", compress=3)
    log("RF fit complete")
    inputs = {}
    for m in reversed(HORIZONS):
        # Crop each series before wavelets, interpolation, STFT or normalization.
        cut = raw[:, : 121 + m]
        x = np.stack([time_features(w) for w in cut])
        if m == 180:
            q1, center, q3 = np.percentile(x[tr], [25, 50, 75], axis=(0, 1))
            center = center.astype("float32")
            scale = np.where(q3 - q1 < 1e-4, 1, q3 - q1).astype("float32")
            np.savez(OUT / "scaler.npz", center=center, scale=scale)
        inputs[m] = (
            torch.from_numpy((x - center) / scale),
            torch.from_numpy(np.stack([spectrum(w) for w in cut])),
        )
        log("features", m)
    model = EventClassifier(load_weights=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    tasks = {
        "objectness": ("y_obj", 1.0),
        "structure": ("y_struct", 1.2),
        "sir_shock": ("y_sir", 0.4),
        "sheath": ("y_sheath", 0.8),
        "mc": ("y_mc", 0.8),
    }
    targets = {
        k: torch.as_tensor(data[key], dtype=torch.long) for k, (key, _) in tasks.items()
    }

    @torch.inference_mode()
    def predict(idx, m):
        model.eval()
        x, s = inputs[m]
        outputs = [
            model(x[b], s[b], m) for b in np.array_split(idx, (len(idx) + 63) // 64)
        ]
        prob = torch.cat([o["objectness"] for o in outputs]).softmax(1)[:, 1].numpy()
        typ = torch.cat([o["structure"] for o in outputs]).argmax(1).numpy() + 1
        return prob >= THRESHOLD, typ

    curves = []
    best = -1
    for epoch in range(1, EPOCHS + 1):
        schedule = [[180], [60, 120, 180], [30, 60, 120], HORIZONS][(epoch - 1) // 3]
        model.train()
        order = rng.permutation(tr)
        total = 0.0
        for i in range(0, len(order), 64):
            idx = order[i : i + 64]
            m = int(rng.choice(schedule))
            x, s = inputs[m]
            opt.zero_grad()
            outputs = model(x[idx], s[idx], m)
            losses = []
            for key, (_, weight) in tasks.items():
                target = targets[key][idx]
                ok = target >= 0
                if ok.any():
                    losses.append(weight * cross_entropy(outputs[key][ok], target[ok]))
            loss = sum(losses)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        val = float(
            np.mean(
                [
                    f1_score(y[va] > 0, predict(va, m)[0], zero_division=0)
                    for m in (30, 60, 120, 180)
                ]
            )
        )
        curves.append(
            {"epoch": epoch, "loss": total / len(tr), "validation_event_f1": val}
        )
        log(curves[-1])
        if val > best:
            best = val
            best_epoch = epoch
            torch.save(model.state_dict(), OUT / "transformer.pt")
    model.load_state_dict(
        torch.load(OUT / "transformer.pt", map_location="cpu", weights_only=True)
    )
    rows = []
    for m in HORIZONS:
        rf = forest.predict_proba(aggregates(raw[te, : 121 + m]))
        for name, (det, typ) in [
            ("iter7_full", predict(te, m)),
            ("RF_Wind", (rf.argmax(1) != 0, rf[:, 1:].argmax(1) + 1)),
        ]:
            row = dict(
                model=name,
                mode="prefix",
                dataset="wind_test",
                subset="all",
                start=-120,
                end=m,
                **summarize(y[te], det, typ),
            )
            rows.append(row)
            log(m, name, row["event_f1"], row["overall_ba"])
    report = {
        "epochs": curves,
        "windows": rows,
        "best_epoch": best_epoch,
        "train_size": len(tr),
        "validation_size": len(va),
        "test_size": len(te),
    }
    (ASSETS / "wind_retrained.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    log("done", best_epoch)


if __name__ == "__main__":
    main()
