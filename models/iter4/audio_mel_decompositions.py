"""Модуль расшумления и спектрального аудиоподобного представления (Mel-Spectrogram 2D).

1. Wavelet Denoising (Вейвлет-расшумление VisuShrink / BayesShrink на базе симлетов/двойных вейвлетов):
   - Очищает физические временные ряды от высокочастотного белого инструментального шума,
     сохраняя резкие скачки ударных волн и разрывов (edge-preserving denoising).
2. 2D Mel-Spectrogram (Log Mel Spectrogram):
   - Аналогично аудио (Log-mel filterbank energies): [Time, n_mels]
   - Для каналов B, Np, V
   - 2D свёртки / Patch embedding для подачи в Cross-Attention трансформера.
"""
from __future__ import annotations

import numpy as np
import pywt
from eda.decompositions import compute_mel_spectrogram, fill_linear


def wavelet_denoise_series(series: np.ndarray, wavelet: str = 'sym4', level: int = 3) -> np.ndarray:
    """
    Вейвлет-расшумление временного ряда с мягким порогом Донохо-Джонстона (Universal Soft Thresholding).
    Сохраняет фронт ударной волны (резкий скачок), но подавляет случайный пуассоновский/инструментальный шум.
    """
    clean = fill_linear(series, max_gap=20)
    if np.all(np.isnan(clean)):
        return np.zeros_like(series, dtype=np.float32)
    mean_val = np.nanmean(clean)
    if not np.isfinite(mean_val):
        mean_val = 0.0
    clean = np.nan_to_num(clean, nan=mean_val)
    
    n = len(clean)
    if np.all(clean == clean[0]):
        return clean.astype(np.float32)

    pad_len = ((n + (1 << level) - 1) // (1 << level)) * (1 << level)
    padded = np.pad(clean, (0, pad_len - n), mode='edge')
    
    coeffs = pywt.wavedec(padded, wavelet, level=level)
    # Оценка стандартного отклонения шума по медиане абсолютных отклонений детальных коэффициентов 1 уровня
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    if not np.isfinite(sigma) or sigma < 1e-7:
        return clean.astype(np.float32)
        
    uthresh = sigma * np.sqrt(2 * np.log(len(padded)))
    
    denoised_coeffs = [coeffs[0]]
    for c in coeffs[1:]:
        denoised_coeffs.append(pywt.threshold(c, value=uthresh, mode='soft'))
        
    rec = pywt.waverec(denoised_coeffs, wavelet)
    return rec[:n].astype(np.float32)


def extract_multichannel_log_mel_spectrogram(
    b_series: np.ndarray,
    v_series: np.ndarray,
    np_series: np.ndarray,
    n_mels: int = 16,
    nperseg: int = 32,
    noverlap: int = 24
) -> np.ndarray:
    """
    Вычисляет 2D Log-Mel спектрограмму аналогично аудиообработке (Log-Mel Filterbank).
    Возвращает тензор [3, n_mels, t_steps]:
      канал 0: Mel-спектр флуктуаций B (магнитная турбулентность)
      канал 1: Mel-спектр вариаций V (кинетическая турбулентность)
      канал 2: Mel-спектр сжатий Np (плотностные пульсации)
    """
    specs = []
    for s, def_val in [(b_series, 5.0), (v_series, 400.0), (np_series, 5.0)]:
        s_denoised = wavelet_denoise_series(s)
        _, _, mel_spec = compute_mel_spectrogram(s_denoised, n_mels=n_mels, nperseg=nperseg, noverlap=noverlap)
        std = np.std(mel_spec)
        if not np.isfinite(std) or std < 1e-5:
            std = 1.0
        mel_norm = (mel_spec - np.mean(mel_spec)) / std
        specs.append(mel_norm)
        
    return np.stack(specs, axis=0).astype(np.float32)  # [3, n_mels, t_steps]
