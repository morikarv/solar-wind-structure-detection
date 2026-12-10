"""Метрики временной локализации начала событий плазмы (Lead Time, Onset Error Lag)."""
from __future__ import annotations

import numpy as np


def compute_onset_error_lag(t_pred: np.ndarray, t_catalog: np.ndarray) -> dict[str, float]:
    """
    Вычисляет ошибку временной локализации момента прихода фронта/структуры:
      Delta t = |t_pred - t_catalog| [минуты / секунды].
    Возвращает:
      - mean_lag_min (средняя ошибка в минутах)
      - median_lag_min (медианная ошибка в минутах)
      - mean_lag_sec (средняя ошибка в секундах)
      - median_lag_sec (медианная ошибка в секундах)
      - std_lag_min
    """
    delta_t_min = np.abs(t_pred - t_catalog)
    delta_t_sec = delta_t_min * 60.0

    return {
        'mean_lag_min': float(np.mean(delta_t_min)),
        'median_lag_min': float(np.median(delta_t_min)),
        'mean_lag_sec': float(np.mean(delta_t_sec)),
        'median_lag_sec': float(np.median(delta_t_sec)),
        'std_lag_min': float(np.std(delta_t_min)),
        'early_lead_rate': float((t_pred <= t_catalog).mean()),  # Доля ранних оповещений
    }

