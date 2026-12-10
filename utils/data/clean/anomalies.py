"""Детекция физических и приборных аномалий в данных плазмы."""
from __future__ import annotations

import numpy as np
import pandas as pd


def detect_negative_physical_values(df: pd.DataFrame) -> dict[str, int]:
    """Находит нефизичные отрицательные значения плотности Np и температуры Tp."""
    anomalies = {}
    if 'Np' in df.columns:
        anomalies['negative_Np'] = int((df['Np'] < 0).sum())
    if 'Tp' in df.columns:
        anomalies['negative_Tp'] = int((df['Tp'] <= 0).sum())
    if 'B' in df.columns:
        anomalies['negative_B'] = int((df['B'] < 0).sum())
    return anomalies


def filter_physical_limits(df: pd.DataFrame) -> pd.DataFrame:
    """Фильтрует значения за пределами известных гелиосферных границ на 1 а.е."""
    out = df.copy()

    # Плотность должна быть строго положительной
    if 'Np' in out.columns:
        out.loc[out['Np'] < 0, 'Np'] = np.nan
        # На 1 а.е. плотность выше 250 см^-3 - вероятный сбой датчика
        out.loc[out['Np'] > 250, 'Np'] = np.nan

    # Температура
    if 'Tp' in out.columns:
        out.loc[out['Tp'] <= 1e3, 'Tp'] = np.nan
        out.loc[out['Tp'] > 1e7, 'Tp'] = np.nan

    # Скорость солнечного ветра на 1 а.е.: 180 .. 2500 км/с
    if 'V' in out.columns:
        out.loc[out['V'] < 180, 'V'] = np.nan
        out.loc[out['V'] > 2500, 'V'] = np.nan

    return out


def detect_flatlines(series: np.ndarray, min_length: int = 30) -> np.ndarray:
    """Находит залипания датчика (константные значения одинаковой величины >= min_length точек)."""
    diff = np.diff(series)
    is_zero_diff = np.isclose(diff, 0.0, atol=1e-6) & (~np.isnan(diff))

    flatline_mask = np.zeros(len(series), dtype=bool)
    run_len = 0
    for i, z in enumerate(is_zero_diff):
        if z:
            run_len += 1
        else:
            if run_len >= min_length:
                flatline_mask[i - run_len : i + 1] = True
            run_len = 0
    if run_len >= min_length:
        flatline_mask[len(series) - run_len - 1 : len(series)] = True

    return flatline_mask

