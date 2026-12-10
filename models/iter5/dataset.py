"""Подготовка и кеширование мультимодального датасета для иерархической модели (iter5).

Данные:
- X_time: [N=2535, 151, 12] (вейвлет-расшумленные ряды + 2 физических инварианта)
- X_spec: [N=2535, 3, 16, 39] (2D Log-Mel спектрограммы B, V, Np)
- y_objectness: [N] (0: Background, 1: Event)
- y_structure: [N] (-1: Background, 0: CIR/SIR, 1: ICME/CME)
- y_subtype: [N] (-1: Other, 0: FF, 1: FR)
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd

from iter4.audio_mel_decompositions import wavelet_denoise_series, extract_multichannel_log_mel_spectrogram
from iter5.physical_invariants import augment_with_invariants

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / 'eda/cache'


def get_iter5_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cache_path = CACHE_DIR / 'iter5_multimodal_cache.npz'
    meta_file = CACHE_DIR / 'windows_v1_meta.csv'
    shocks_meta_file = CACHE_DIR / 'shocks_v1_meta.csv'

    meta = pd.read_csv(meta_file)
    shocks_meta = pd.read_csv(shocks_meta_file)
    N = len(meta)

    # 1. Формирование меток для трех стадий иерархии
    # Стадия 1: Objectness (Фон=0 vs Возмущение=1)
    y_objectness = (meta['coarse_label'] != 'background').astype(int).values

    # Стадия 2: Structure (CIR/SIR=0 vs ICME/CME=1, фон=-1)
    y_structure = np.full(N, -1, dtype=int)
    y_structure[meta['coarse_label'] == 'SIR_CIR'] = 0
    y_structure[meta['coarse_label'] == 'CME_ICME'] = 1

    # Стадия 3: Subtype (FF=0 vs FR=1)
    y_subtype = np.full(N, -1, dtype=int)
    sir_shocks = shocks_meta[shocks_meta['coarse_label'] == 'SIR_CIR']
    for _, row in sir_shocks.iterrows():
        matches = meta[meta['event_id'] == row['source_event_id']]
        if not matches.empty:
            idx = matches.index[0]
            if row['shock_type'] == 'FF':
                y_subtype[idx] = 0
            elif row['shock_type'] == 'FR':
                y_subtype[idx] = 1

    if cache_path.exists():
        print(f"Loading iter5 cache from {cache_path}...")
        npz = np.load(cache_path)
        return npz['X_time'], npz['X_spec'], y_objectness, y_structure, y_subtype

    print("Building iter5 cache (Invariants + Wavelet Denoising + 2D Audio Mel Spectrograms)...")
    windows_file = CACHE_DIR / 'windows_v1.npz'
    data = np.load(windows_file)
    X_raw = data['X']  # [N, 2161, 10]
    minutes = data['minutes']

    # Окно наблюдения: -120 .. +180 минут (300 минут, детекция в пределах 3 часов)
    keep_mask = (minutes >= -120) & (minutes <= 180)
    stride_min = 2
    step_idx = np.arange(0, keep_mask.sum(), stride_min)

    X_time = np.zeros((N, len(step_idx), 12), dtype=np.float32)
    X_spec = np.zeros((N, 3, 16, 39), dtype=np.float32)

    for i in range(N):
        win = X_raw[i, keep_mask, :]
        # Спектрограммы B (0), V (5), Np (4)
        spec = extract_multichannel_log_mel_spectrogram(
            win[:, 0], win[:, 5], win[:, 4],
            n_mels=16, nperseg=32, noverlap=24
        )
        X_spec[i] = spec

        # Вейвлет-расшумление 10 каналов
        denoised_10 = np.zeros((win.shape[0], 10), dtype=np.float32)
        for c in range(10):
            denoised_10[:, c] = wavelet_denoise_series(win[:, c], wavelet='sym4', level=3)

        # Добавление физических инвариантов log10(Tp/Texp) и log10(beta_p)
        series_12 = augment_with_invariants(denoised_10)
        X_time[i] = series_12[step_idx]

        if (i + 1) % 500 == 0 or (i + 1) == N:
            print(f"Prepared {i + 1}/{N} events...")

    # Robust нормализация 12 временных каналов
    for c in range(12):
        med = np.median(X_time[:, :, c])
        iqr = np.percentile(X_time[:, :, c], 75) - np.percentile(X_time[:, :, c], 25)
        if iqr < 1e-4:
            iqr = 1.0
        X_time[:, :, c] = (X_time[:, :, c] - med) / iqr

    print(f"Saving iter5 cache to {cache_path}...")
    np.savez_compressed(cache_path, X_time=X_time, X_spec=X_spec)
    return X_time, X_spec, y_objectness, y_structure, y_subtype

