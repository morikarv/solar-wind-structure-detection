"""CPU inference on the 301 minute samples used by the project."""

import json
from pathlib import Path

import joblib
import numpy as np
import torch

from models.iter4.audio_mel_decompositions import (
    extract_multichannel_log_mel_spectrogram,
    wavelet_denoise_series,
)
from models.iter5.physical_invariants import augment_with_invariants
from models.iter7_full.model import CurriculumTopDownSolarTransformerFull

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "service/assets"
WEIGHTS = ROOT / "models/iter7_full/reports/iter7_full_best_weights.pt"
CHANNELS = ["B", "Bx", "By", "Bz", "Np", "V", "Vx", "Vy", "Vz", "Tp"]
WINDOW_MINUTES = 300
LABELS = ["background", "SIR_CIR", "CME_ICME"]
VERSION = "iter7_full+rf40-v2"
THRESHOLD = 0.42
STAGES = {
    "objectness": ["background", "event"],
    "structure": LABELS[1:],
    "sheath": ["sheathless", "sheath"],
    "mc": ["non_mc", "mc"],
    "sir_shock": ["FF", "FR"],
}


def time_features(window):
    clean = np.column_stack([wavelet_denoise_series(x) for x in window.T])
    return augment_with_invariants(clean)[::2]


def spectrum(window):
    return extract_multichannel_log_mel_spectrogram(
        window[:, 0], window[:, 5], window[:, 4]
    )


def aggregates(windows):
    # Use all available readings, without treating missing plasma as physical zero.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nan_to_num(
            np.hstack(
                [
                    f(windows, axis=1)
                    for f in (np.nanmean, np.nanstd, np.nanmin, np.nanmax)
                ]
            )
        )


class EventClassifier(torch.nn.Module):
    """Five binary heads present in the frozen checkpoint."""

    def __init__(self, *, load_weights=True):
        super().__init__()
        base = CurriculumTopDownSolarTransformerFull()
        # This checkpoint predates the three-way MC head. Class 1 is the
        # magnetic-field proxy defined in iter7_full/dataset.py.
        base.mc_head[3] = torch.nn.Linear(32, 2)
        for name in (
            "time_proj",
            "spec_patch_embed",
            "time_transformer",
            "spec_transformer",
            "pos_encoder_time",
            "pos_encoder_spec",
            "time_mask_token",
            "spec_mask_token",
            "cross_time_to_spec",
            "obj_encoder",
            "objectness_head",
            "query_struct",
            "structure_head",
            "query_sir",
            "cross_sir",
            "sir_head",
            "query_sheath",
            "cross_sheath",
            "sheath_head",
            "query_mc",
            "cross_mc",
            "mc_head",
        ):
            setattr(self, name, getattr(base, name))
        # Historical state_dict uses this name for cross_struct.
        self.cross_stage1_to_stage2 = base.cross_struct
        if load_weights:
            state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
            self.load_state_dict(state, strict=True)

    def forward(self, times, specs, minutes_after=180):
        t = self.time_proj(times.transpose(1, 2)).transpose(1, 2)
        s = self.spec_patch_embed(specs)
        if minutes_after < 180:
            # Match iter7_full's learned masks, after convolution. The raw
            # samples were already truncated before denoising and STFT.
            def masked(x, token, length, cutoff):
                n = min(x.size(1), cutoff)
                return torch.cat((x[:, :n], token.expand(len(x), length - n, -1)), 1)

            t = masked(t, self.time_mask_token, 76, 31 + int(minutes_after / 4))
            s = masked(s, self.spec_mask_token, 39, 15 + int(minutes_after / 7.5))
        t = self.time_transformer(self.pos_encoder_time(t))
        s = self.spec_transformer(self.pos_encoder_spec(s))
        fused = self.cross_time_to_spec(t, s)
        event = self.obj_encoder(fused.mean(1))
        structure = self.cross_stage1_to_stage2(
            self.query_struct.expand(len(t), -1, -1), fused + event.unsqueeze(1)
        )
        context = fused + structure

        def subtype(query, cross, head):
            return head(cross(query.expand(len(t), -1, -1), context).squeeze(1))

        return {
            "objectness": self.objectness_head(event),
            "structure": self.structure_head(structure.squeeze(1)),
            "sheath": subtype(self.query_sheath, self.cross_sheath, self.sheath_head),
            "mc": subtype(self.query_mc, self.cross_mc, self.mc_head),
            "sir_shock": subtype(self.query_sir, self.cross_sir, self.sir_head),
        }


def decisions(heads):
    event = heads["objectness"][:, 1]
    structure = heads["structure"]
    scores = np.column_stack((1 - event, event[:, None] * structure))
    labels = np.where(event >= THRESHOLD, structure.argmax(1) + 1, 0)
    return labels, scores


def prediction(label, scores, heads=None):
    """Only expose downstream results on the predicted event's branch."""
    stages = {"event_score": float(scores[1] + scores[2]), "is_event": bool(label)}
    if label:
        conditional = scores[1:] / stages["event_score"]
        stages["structure"] = dict(zip(STAGES["structure"], map(float, conditional)))
        if heads is not None:
            tasks = ["sir_shock"] if label == 1 else ["sheath", "mc"]
            stages["subtypes"] = {
                task: {
                    "status": "insufficient_test_data"
                    if task == "sir_shock"
                    else "proxy",
                    "scores": dict(zip(STAGES[task], map(float, heads[task]))),
                }
                for task in tasks
            }
    return {
        "label": LABELS[label],
        "scores": dict(zip(LABELS, map(float, scores))),
        "stages": stages,
    }


class Predictor:
    def __init__(self):
        torch.set_num_threads(2)
        self.model = EventClassifier().eval()
        stats = json.loads((ASSETS / "scaler.json").read_text())
        self.center = np.array(stats["center"], dtype=np.float32)
        self.scale = np.array(stats["scale"], dtype=np.float32)
        self.rf = joblib.load(ASSETS / "forest.joblib")

    @torch.inference_mode()
    def evaluate_transformer(self, windows):
        """Only the supplied interval is visible, including in the feature extractors."""
        if (
            windows.ndim != 3
            or windows.shape[2] != len(CHANNELS)
            or not 120 <= windows.shape[1] <= WINDOW_MINUTES + 1
        ):
            raise ValueError("Expected 120 to 301 minute samples per slice")
        # 120 samples for the benchmark ending one minute before the reference.
        minutes_after = max(0, windows.shape[1] - 121)
        times = np.stack([time_features(w) for w in windows])
        specs = np.stack([spectrum(w) for w in windows])
        output = self.model(
            torch.from_numpy((times - self.center) / self.scale),
            torch.from_numpy(specs),
            minutes_after,
        )
        return {key: value.softmax(1).numpy() for key, value in output.items()}

    def evaluate_windows(self, windows):
        """The logged decision and the rolling benchmark always use five hours."""
        if windows.ndim != 3 or windows.shape[1:] != (
            WINDOW_MINUTES + 1,
            len(CHANNELS),
        ):
            raise ValueError(
                "Expected five hours of minute samples, including both endpoints"
            )
        heads = self.evaluate_transformer(windows)
        forest = self.rf.predict_proba(aggregates(windows))
        return heads, forest

    @staticmethod
    def classify(heads):
        labels, scores = decisions(heads)
        return [
            prediction(label, p, {k: v[i] for k, v in heads.items()})
            for i, (label, p) in enumerate(zip(labels, scores))
        ]

    def predict(self, windows):
        heads, forest = self.evaluate_windows(windows)
        return [
            {"transformer": result, "forest": prediction(q.argmax(), q)}
            for result, q in zip(self.classify(heads), forest)
        ]
