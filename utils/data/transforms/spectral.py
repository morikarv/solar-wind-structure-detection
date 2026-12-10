"""Спектральные и вейвлет-разложения параметров плазмы (STFT, Mel Filterbanks, CWT)."""
from __future__ import annotations

import numpy as np
from scipy import signal


def compute_stft(series: np.ndarray, fs: float = 1.0 / 60.0, nperseg: int = 32, noverlap: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Short-Time Fourier Transform для временного ряда с шагом 1 минута."""
    s = series.copy()
    if np.isnan(s).any():
        idx_good = np.where(~np.isnan(s))[0]
        if len(idx_good) > 5:
            s = np.interp(np.arange(len(s)), idx_good, s[idx_good])
        else:
            s = np.nan_to_num(s)

    f, t, Zxx = signal.stft(s, fs=fs, nperseg=nperseg, noverlap=noverlap)
    return f, t, np.abs(Zxx)


def create_mel_filterbank(num_mels: int, n_fft: int, sample_rate: float, f_min: float, f_max: float) -> np.ndarray:
    """Генерирует матрицу треугольных Mel-фильтров для частот микрогерц/миллигерц."""
    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_min = hz_to_mel(f_min)
    mel_max = hz_to_mel(f_max)
    mel_points = np.linspace(mel_min, mel_max, num_mels + 2)
    hz_points = mel_to_hz(mel_points)

    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    bins = np.clip(bins, 0, n_fft // 2)

    fb = np.zeros((num_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, num_mels + 1):
        f_m_minus = bins[m - 1]
        f_m = bins[m]
        f_m_plus = bins[m + 1]

        if f_m > f_m_minus:
            fb[m - 1, f_m_minus:f_m] = (np.arange(f_m_minus, f_m) - f_m_minus) / (f_m - f_m_minus)
        if f_m_plus > f_m:
            fb[m - 1, f_m:f_m_plus] = (f_m_plus - np.arange(f_m, f_m_plus)) / (f_m_plus - f_m)

    return fb


def compute_log_mel_spectrogram(series: np.ndarray, n_mels: int = 16, nperseg: int = 32, noverlap: int = 24) -> np.ndarray:
    """Вычисляет 2D Log-Mel спектрограмму флуктуаций (захватывает турбулентный каскад f^-5/3)."""
    fs = 1.0 / 60.0  # 1 минута
    f, t, spec = compute_stft(series, fs=fs, nperseg=nperseg, noverlap=noverlap)
    n_fft = nperseg
    fb = create_mel_filterbank(n_mels, n_fft, fs, f_min=f[1], f_max=f[-1])

    mel_spec = np.dot(fb, spec ** 2)
    log_mel = np.log10(mel_spec + 1e-6)
    return log_mel.astype(np.float32)


def compute_cwt_morlet(series: np.ndarray, num_scales: int = 32) -> np.ndarray:
    """Continuous Wavelet Transform с вейвлетом Морле для локализации фронтов ударных волн."""
    s = series.copy()
    if np.isnan(s).any():
        idx_good = np.where(~np.isnan(s))[0]
        if len(idx_good) > 5:
            s = np.interp(np.arange(len(s)), idx_good, s[idx_good])
        else:
            s = np.nan_to_num(s)

    scales = np.geomspace(2, len(s) // 4, num_scales)
    # Ricker / Mexican hat wavelets for discontinuity detection
    cwt_matrix = np.zeros((num_scales, len(s)), dtype=np.float32)
    for i, w in enumerate(scales):
        wavelet = signal.ricker(min(len(s), int(w * 5)), w)
        cwt_matrix[i] = np.convolve(s, wavelet, mode='same')

    return cwt_matrix

