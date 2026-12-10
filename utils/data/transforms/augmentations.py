"""Физически обоснованные аугментации для многоканальных временных рядов плазмы."""
from __future__ import annotations

import numpy as np


def apply_channel_dropout(x: np.ndarray, drop_prob: float = 0.25, max_channels: int = 2) -> np.ndarray:
    """Случайно обнуляет 1-2 канала датчиков (независимо для каждого окна в батче), моделируя выпадение телеметрии."""
    out = x.copy()
    if out.ndim == 2:
        if np.random.rand() < drop_prob:
            C = out.shape[-1]
            n_drop = np.random.randint(1, max_channels + 1)
            ch_idx = np.random.choice(C, size=n_drop, replace=False)
            out[:, ch_idx] = 0.0
    elif out.ndim == 3:
        B, _, C = out.shape
        for i in range(B):
            if np.random.rand() < drop_prob:
                n_drop = np.random.randint(1, max_channels + 1)
                ch_idx = np.random.choice(C, size=n_drop, replace=False)
                out[i, :, ch_idx] = 0.0
    return out


def apply_temporal_masking(x: np.ndarray, mask_prob: float = 0.3, max_mask_len: int = 15) -> np.ndarray:
    """Маскирует непрерывный отрезок времени (независимо для каждого окна в батче), моделируя потерю связи с КА."""
    out = x.copy()
    if out.ndim == 2:
        if np.random.rand() < mask_prob:
            T = out.shape[0]
            mask_len = np.random.randint(4, max_mask_len + 1)
            start = np.random.randint(0, max(1, T - mask_len))
            out[start : start + mask_len, :] = 0.0
    elif out.ndim == 3:
        B, T, _ = out.shape
        for i in range(B):
            if np.random.rand() < mask_prob:
                mask_len = np.random.randint(4, max_mask_len + 1)
                start = np.random.randint(0, max(1, T - mask_len))
                out[i, start : start + mask_len, :] = 0.0
    return out


def apply_sensor_jitter(x: np.ndarray, noise_std: float = 0.02, apply_prob: float = 1.0) -> np.ndarray:
    """Добавляет аддитивный гауссов шум датчиков."""
    if apply_prob >= 1.0 or x.ndim == 2:
        if np.random.rand() <= apply_prob:
            noise = np.random.normal(0, noise_std, size=x.shape).astype(np.float32)
            return x + noise
        return x.copy()
    out = x.copy()
    mask = np.random.rand(out.shape[0]) < apply_prob
    if mask.any():
        out[mask] = out[mask] + np.random.normal(0, noise_std, size=out[mask].shape).astype(np.float32)
    return out


def apply_progressive_context_masking(
    x: np.ndarray,
    mask_prob: float = 0.55,
    front_idx: int = 60,
    min_post_steps: int = 0,
    max_post_steps: int | None = None,
) -> np.ndarray:
    """
    Последовательное / вариативное маскирование постфронтового контекста (как в iter7 / iter7_full).

    Предыстория [-120, 0] мин (индексы 0..front_idx) всегда остается видимой, а хвост окна
    после случайной точки ожидания m (индексы front_idx + k_vis .. T) обнуляется.
    Обучает модель работать с нарастающим контекстом от m=0..30 мин до полного окна m=180 мин.
    """
    out = x.copy()
    if out.ndim == 2:
        T = out.shape[0]
        hi = (T - front_idx) if max_post_steps is None else min(max_post_steps, T - front_idx)
        if np.random.rand() < mask_prob and hi > min_post_steps:
            k_vis = np.random.randint(min_post_steps, hi)
            out[front_idx + k_vis :, :] = 0.0
    elif out.ndim == 3:
        B, T, _ = out.shape
        hi = (T - front_idx) if max_post_steps is None else min(max_post_steps, T - front_idx)
        if hi > min_post_steps:
            for i in range(B):
                if np.random.rand() < mask_prob:
                    k_vis = np.random.randint(min_post_steps, hi)
                    out[i, front_idx + k_vis :, :] = 0.0
    return out

