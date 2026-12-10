"""Разложения временных рядов солнечного ветра для EDA и feature engineering.

Включает:
- STFT (Short-Time Fourier Transform) со спектрограммой
- Mel-фильтры (Mel-scale spectrogram / filterbanks)
- CWT (Continuous Wavelet Transform) с Morlet / Ricker
- DWT (Discrete Wavelet Transform / Haar, Daubechies)
- SSA / STL тренд-сезонность-остаток
- Физические приращения (Haar-jump) и Alfvénicity
"""
from __future__ import annotations

import numpy as np
from scipy import signal
import pywt


def fill_linear(series: np.ndarray, max_gap: int = 15) -> np.ndarray:
    """Интерполяция коротких пропусков (до max_gap отсчетов), длинные остаются NaN."""
    out = series.copy()
    nans = np.isnan(out)
    if not np.any(nans):
        return out
    if np.all(nans):
        return out
    x = np.arange(len(series))
    out[nans] = np.interp(x[nans], x[~nans], out[~nans])
    # Восстанавливаем длинные пропуски как NaN
    gap_len = 0
    for i in range(len(series)):
        if nans[i]:
            gap_len += 1
        else:
            if gap_len > max_gap:
                out[i - gap_len:i] = np.nan
            gap_len = 0
    if gap_len > max_gap:
        out[len(series) - gap_len:] = np.nan
    return out


# ==========================================
# 1. STFT и Welch
# ==========================================
def compute_stft(series: np.ndarray, fs: float = 1.0 / 60.0, nperseg: int = 64, noverlap: int = 48):
    """
    STFT для ряда с минутной дискретизацией (fs = 1/60 Гц ~ 0.01667 Гц).
    Возвращает (f, t, Zxx).
    """
    clean = fill_linear(series, max_gap=15)
    mean_val = np.nanmean(clean)
    clean = np.nan_to_num(clean, nan=mean_val if np.isfinite(mean_val) else 0.0)
    f, t, Zxx = signal.stft(clean - np.mean(clean), fs=fs, nperseg=nperseg, noverlap=noverlap)
    return f, t, np.abs(Zxx)


# ==========================================
# 2. Mel Filterbank для рядов солнечного ветра
# ==========================================
def hz_to_mel(hz: float | np.ndarray) -> float | np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: float | np.ndarray) -> float | np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def create_mel_filterbank(n_filters: int, n_fft: int, fs: float, f_min: float = 0.0, f_max: float | None = None) -> np.ndarray:
    """
    Создает матрицу треугольных Mel-фильтров [n_filters, n_fft // 2 + 1].
    Позволяет сжать спектр флуктуаций (например, турбулентный каскад, альфвеновские волны)
    в логарифмически/Mel-разрешенные полосы частот.
    """
    if f_max is None:
        f_max = fs / 2.0
    mel_min = hz_to_mel(f_min)
    mel_max = hz_to_mel(f_max)
    mel_points = np.linspace(mel_min, mel_max, n_filters + 2)
    hz_points = mel_to_hz(mel_points)
    
    bin_points = np.floor((n_fft + 1) * hz_points / fs).astype(int)
    bin_points = np.clip(bin_points, 0, n_fft // 2)
    
    weights = np.zeros((n_filters, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_filters + 1):
        f_m_minus = bin_points[m - 1]
        f_m = bin_points[m]
        f_m_plus = bin_points[m + 1]
        
        for k in range(f_m_minus, f_m):
            if f_m != f_m_minus:
                weights[m - 1, k] = (k - f_m_minus) / (f_m - f_m_minus)
        for k in range(f_m, f_m_plus):
            if f_m_plus != f_m:
                weights[m - 1, k] = (f_m_plus - k) / (f_m_plus - f_m)
                
    return weights


def compute_mel_spectrogram(series: np.ndarray, fs: float = 1.0 / 60.0, nperseg: int = 64, 
                            noverlap: int = 48, n_mels: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Вычисляет Mel-спектрограмму для солнечного ветра.
    Возвращает (mel_freqs, t, mel_spec [n_mels, t_steps]).
    """
    f, t, spec = compute_stft(series, fs=fs, nperseg=nperseg, noverlap=noverlap)
    fbank = create_mel_filterbank(n_filters=n_mels, n_fft=nperseg, fs=fs, f_min=f[1], f_max=f[-1])
    power_spec = spec ** 2
    mel_spec = np.dot(fbank, power_spec)
    # log mel spectrogram (dB-like)
    log_mel = np.log10(np.maximum(mel_spec, 1e-8))
    mel_centers = mel_to_hz(np.linspace(hz_to_mel(f[1]), hz_to_mel(f[-1]), n_mels))
    return mel_centers, t, log_mel


# ==========================================
# 3. Wavelet разложения (CWT & DWT)
# ==========================================
def compute_cwt(series: np.ndarray, scales: np.ndarray | None = None, wavelet: str = 'morl') -> tuple[np.ndarray, np.ndarray]:
    """
    Непрерывное вейвлет-преобразование (CWT).
    Возвращает (cwt_matrix, scales).
    """
    clean = fill_linear(series, max_gap=15)
    mean_val = np.nanmean(clean)
    clean = np.nan_to_num(clean, nan=mean_val if np.isfinite(mean_val) else 0.0)
    clean = clean - np.mean(clean)
    if scales is None:
        scales = np.geomspace(2, 64, num=24)
    coefs, freqs = pywt.cwt(clean, scales, wavelet)
    return np.abs(coefs), scales


def compute_dwt_bands(series: np.ndarray, wavelet: str = 'db4', level: int = 4) -> dict[str, np.ndarray]:
    """
    Дискретное вейвлет-преобразование (DWT / Stationary Wavelet Transform или multiresolution).
    Возвращает аппроксимацию и детализации разных уровней.
    """
    clean = fill_linear(series, max_gap=15)
    mean_val = np.nanmean(clean)
    clean = np.nan_to_num(clean, nan=mean_val if np.isfinite(mean_val) else 0.0)
    
    # Чтобы длина делилась на 2^level
    n = len(clean)
    pad_len = ((n + (1 << level) - 1) // (1 << level)) * (1 << level)
    padded = np.pad(clean, (0, pad_len - n), mode='edge')
    
    coeffs = pywt.wavedec(padded, wavelet, level=level)
    bands = {'approx': coeffs[0]}
    for idx, d in enumerate(coeffs[1:], 1):
        bands[f'detail_{idx}'] = d
    return bands


# ==========================================
# 4. Тренды, скачки и Haar-jump
# ==========================================
def signed_haar_jump(series: np.ndarray, window_min: int = 30) -> np.ndarray:
    """
    Причинный скачок (post - pre): разница между средним за следующие window_min
    и предыдущие window_min минут.
    """
    clean = fill_linear(series, max_gap=15)
    kernel_pre = np.ones(window_min) / window_min
    # pre-mean
    pre = np.convolve(clean, kernel_pre, mode='full')[:len(clean)]
    # post-mean (сдвиг вперед)
    post = np.convolve(clean[::-1], kernel_pre, mode='full')[:len(clean)][::-1]
    return post - pre

