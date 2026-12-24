"""Common metrics for frozen models and threshold experiments."""

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)


def summarize(y, detected, structure):
    found = np.where(detected, structure, 0)
    event = y != 0
    return {
        "n": len(y),
        "events": int(event.sum()),
        "sir": int((y == 1).sum()),
        "detected": int(detected[event].sum()),
        "false_alarms": int(detected[~event].sum()),
        "event_recall": recall_score(event, detected),
        "event_precision": precision_score(event, detected, zero_division=0),
        "event_f1": f1_score(event, detected),
        "event_ba": balanced_accuracy_score(event, detected),
        "type_ba": balanced_accuracy_score(y[event], structure[event]),
        "type_accuracy": float((y[event] == structure[event]).mean()),
        "overall_ba": balanced_accuracy_score(y, found),
        "macro_f1": f1_score(y, found, average="macro"),
        **dict(
            zip(
                ("bg_recall", "sir_recall", "icme_recall"),
                recall_score(y, found, average=None, zero_division=0),
            )
        ),
    }
