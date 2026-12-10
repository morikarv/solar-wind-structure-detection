"""Генерация 6-часового мультимодального кэша для iter7_v2.

Окно наблюдения: от -120 мин (-2ч) до +360 мин (+6ч) -> 481 минута (481 точка)
- 12 временных каналов со страйдом 2 мин -> 241 точка (шаг 60 = t0=0 мин)
- 2D Log-Mel спектрограммы B, V, Np на 481 точке -> [3, 16, 62] (бин 14 = t0=0 мин)
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.iter4.audio_mel_decompositions import extract_multichannel_log_mel_spectrogram
from models.iter5.physical_invariants import augment_with_invariants
from eda.decompositions import fill_linear


def clean_channel(series: np.ndarray, max_gap: int = 30) -> np.ndarray:
    clean = fill_linear(series, max_gap=max_gap)
    if np.all(np.isnan(clean)):
        return np.zeros_like(series, dtype=np.float32)
    nans = np.isnan(clean)
    if np.any(nans):
        x = np.arange(len(clean))
        clean[nans] = np.interp(x[nans], x[~nans], clean[~nans])
    return clean.astype(np.float32)


def build_cache_6h():
    print("--- Генерация 6-часового кэша мультимодальных признаков [-120 .. +360] мин ---")
    raw_path = ROOT / 'eda/cache/windows_v1.npz'
    out_path = ROOT / 'data/features/multimodal_cache_6h.npz'

    data = np.load(raw_path)
    X_raw = data['X']        # [2535, 2161, 10]
    minutes = data['minutes'] # от -1440 до +720 мин
    N = len(X_raw)

    # Маска [-120 .. +360] мин -> ровно 481 точка
    mask = (minutes >= -120) & (minutes <= 360)
    assert mask.sum() == 481, f"Expected 481 points, got {mask.sum()}"

    scal_path = ROOT / 'legacy/iter5_early/reports/channel_scaling.npz'
    scal = np.load(scal_path)
    medians, iqrs = scal['medians'], scal['iqrs']

    X_time = np.zeros((N, 241, 12), dtype=np.float32)
    X_spec = np.zeros((N, 3, 16, 62), dtype=np.float32)

    for i in range(N):
        win_10 = X_raw[i, mask, :]
        clean_10 = np.zeros_like(win_10, dtype=np.float32)
        for c in range(10):
            clean_10[:, c] = clean_channel(win_10[:, c])

        # 2D Mel-спектрограмма на 481 точке
        spec = extract_multichannel_log_mel_spectrogram(
            clean_10[:, 0], clean_10[:, 5], clean_10[:, 4],
            n_mels=16, nperseg=32, noverlap=24
        )
        X_spec[i] = spec

        # 12 каналов: 10 плазма + 2 инварианта
        series_12 = augment_with_invariants(clean_10)

        # Робастная нормализация iter5
        for c in range(12):
            series_12[:, c] = (series_12[:, c] - medians[c]) / iqrs[c]

        # Страйд 2 мин -> 241 точка
        X_time[i] = series_12[::2]

        if (i + 1) % 500 == 0 or (i + 1) == N:
            print(f"  Обработано: {i + 1}/{N} окон...")

    print(f"Сохранение кэша в {out_path}...")
    np.savez_compressed(out_path, X_time=X_time, X_spec=X_spec)
    print(f"Готово! X_time: {X_time.shape}, X_spec: {X_spec.shape}")


if __name__ == '__main__':
    build_cache_6h()
