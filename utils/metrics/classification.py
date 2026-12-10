"""Классификационные метрики по стандартам Space Weather (AGU / Frontiers)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def compute_space_weather_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict[str, float]:
    """Вычисляет операционные метрики космической погоды: Balanced Accuracy, Macro F1, Recall, Precision."""
    metrics = {
        'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'accuracy': float((y_true == y_pred).mean()),
    }

    if y_prob is not None and len(np.unique(y_true)) == 2:
        try:
            metrics['roc_auc'] = float(roc_auc_score(y_true, y_prob))
        except Exception:
            metrics['roc_auc'] = float('nan')

    return metrics


def compute_recall_at_fixed_far(y_true: np.ndarray, y_prob: np.ndarray, max_far: float = 0.05) -> tuple[float, float]:
    """
    Вычисляет Recall при фиксированном пороге False Alarm Rate (FAR <= max_far).
    Критически важная метрика для операторов спутниковых группировок.
    """
    thresholds = np.linspace(0.01, 0.99, 100)
    best_recall = 0.0
    best_th = 0.5

    for th in thresholds:
        preds = (y_prob >= th).astype(int)
        # FAR = False Positives / All Negatives
        fp = ((preds == 1) & (y_true == 0)).sum()
        neg = (y_true == 0).sum()
        far = fp / max(1, neg)

        if far <= max_far:
            rec = ((preds == 1) & (y_true == 1)).sum() / max(1, (y_true == 1).sum())
            if rec > best_recall:
                best_recall = float(rec)
                best_th = float(th)

    return best_recall, best_th

