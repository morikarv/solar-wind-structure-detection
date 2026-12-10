"""Очистка и маскирование NASA Fill Values в данных КА Wind."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Стандартные константы заглушек NASA CDAWeb
DEFAULT_FILL_THRESHOLDS = {
    'B': 999.0,
    'Bx': 999.0,
    'By': 999.0,
    'Bz': 999.0,
    'V': 9999.0,
    'Vx': 9999.0,
    'Vy': 9999.0,
    'Vz': 9999.0,
    'Np': 999.0,
    'Tp': 9.9e7,
}


def mask_nasa_fill_values(df: pd.DataFrame, thresholds: dict[str, float] | None = None) -> pd.DataFrame:
    """Заменяет служебные константы-заглушки NASA CDF (-9999.9, 99999.0, 1e31) на NaN."""
    out = df.copy()
    th = thresholds or DEFAULT_FILL_THRESHOLDS

    for col, max_val in th.items():
        if col in out.columns:
            # Маскируем положительные и отрицательные филлеры
            mask = (out[col].abs() >= max_val) | (out[col] <= -1e5) | (out[col] >= 1e20)
            out.loc[mask, col] = np.nan

    return out


def mask_fill_values_array(x: np.ndarray, channel_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Маскирует филлеры в массиве [N, T, C], возвращает очищенный массив и булеву маску валидности."""
    out = x.copy()
    valid_mask = np.ones(out.shape, dtype=bool)

    for c, ch_name in enumerate(channel_names):
        max_val = DEFAULT_FILL_THRESHOLDS.get(ch_name, 9999.0)
        ch_invalid = (np.abs(out[:, :, c]) >= max_val) | (out[:, :, c] <= -1e5) | (out[:, :, c] >= 1e20) | np.isnan(out[:, :, c])
        out[:, :, c][ch_invalid] = np.nan
        valid_mask[:, :, c] = ~ch_invalid

    return out, valid_mask

