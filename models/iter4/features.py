"""Двухмасштабный извлекатель признаков для солнечного ветра (Dual-Scale Feature Extractor).

Комбинирует:
1. Micro-scale (5–15 мин):
   - Скачки Рэнкина-Гюгонио (B, Np, V, Tp)
   - Mel-спектральные банки высокочастотной турбулентности (флуктуации B)
   - Отношение динамического давления Pdyn_post / Pdyn_pre
2. Macro-scale (60–180 мин):
   - Длинный тренд скорости (dV / dt)
   - Интеграл и профиль сжатия плотности Np (профиль взаимодействия потоков)
   - Медленное нарастание магнитного поля B
   - Протонная beta: beta_p = (2 mu0 nkT) / B^2
3. Дифференциальные признаки для FF / FR:
   - Знаки и магнитуды d(B) и d(Np) в точке максимального градиента давления.
"""
from __future__ import annotations

import numpy as np
import scipy.signal as signal
from eda.decompositions import compute_mel_spectrogram, fill_linear


def extract_dual_scale_features(
    b: np.ndarray, 
    v: np.ndarray, 
    np_arr: np.ndarray, 
    tp: np.ndarray,
    minutes: np.ndarray,
    obs_window: tuple[int, int] = (-120, 180)
) -> dict[str, float]:
    """
    Извлекает двухмасштабные признаки из среза окна от -120 до +180 мин (всего 300 минут).
    """
    mask = (minutes >= obs_window[0]) & (minutes <= obs_window[1])
    sub_b = fill_linear(b[mask], max_gap=20)
    sub_v = fill_linear(v[mask], max_gap=20)
    sub_np = fill_linear(np_arr[mask], max_gap=20)
    sub_tp = fill_linear(tp[mask], max_gap=20)
    
    # Заполнение оставшихся длинных пропусков средними значениями
    def clean(arr, default):
        m = np.nanmean(arr)
        return np.nan_to_num(arr, nan=m if np.isfinite(m) else default)

    b_c = clean(sub_b, 5.0)
    v_c = clean(sub_v, 400.0)
    np_c = clean(sub_np, 5.0)
    tp_c = clean(sub_tp, 50000.0)

    # Динамическое давление плазмы: Pdyn ~ Np * V^2 (nPa ~ 1.67e-6 * Np[cm^-3] * V[km/s]^2)
    pdyn = 1.6726e-6 * np_c * (v_c ** 2)
    
    feats = {}
    n = len(b_c)
    mid = n // 2  # условная граница t0 (момент прихода структуры)

    # ==========================================
    # 1. MICRO-SCALE FEATURES (окна 10-20 минут вокруг скачка)
    # ==========================================
    # Быстрый скачок параметров за 15 мин после t0 относительно 15 мин до t0
    w_micro = min(15, mid // 2)
    pre_idx = slice(max(0, mid - w_micro), mid)
    post_idx = slice(mid, min(n, mid + w_micro))
    
    feats['micro_B_jump'] = float(np.mean(b_c[post_idx]) - np.mean(b_c[pre_idx]))
    feats['micro_V_jump'] = float(np.mean(v_c[post_idx]) - np.mean(v_c[pre_idx]))
    feats['micro_Np_jump'] = float(np.mean(np_c[post_idx]) - np.mean(np_c[pre_idx]))
    feats['micro_Tp_jump'] = float(np.mean(tp_c[post_idx]) - np.mean(tp_c[pre_idx]))
    
    # Отношение сжатия динамического давления
    p_pre = np.mean(pdyn[pre_idx])
    p_post = np.mean(pdyn[post_idx])
    feats['micro_Pdyn_ratio'] = float(p_post / (p_pre + 1e-4))
    
    # Максимальный секундный/минутный градиент (детектор резкого скачка ударной волны)
    diff_b = np.abs(np.diff(b_c))
    feats['micro_B_max_grad'] = float(np.max(diff_b) if len(diff_b) > 0 else 0.0)
    
    # Mel-спектральная турбулентность магнитного поля (банки 8..15)
    _, _, mel_spec = compute_mel_spectrogram(b_c, n_mels=16, nperseg=64, noverlap=32)
    feats['mel_high_freq_turb'] = float(np.mean(mel_spec[8:]))
    feats['mel_spectral_slope'] = float(np.mean(mel_spec[-4:]) - np.mean(mel_spec[:4]))

    # ==========================================
    # 2. MACRO-SCALE FEATURES (тренд 60-180 минут)
    # ==========================================
    # Долгий градиент скорости (разгон потока в SIR / CIR): V(t = +180) - V(t = 0)
    feats['macro_V_slope_3h'] = float(np.mean(v_c[-30:]) - np.mean(v_c[mid-15:mid+15]))
    
    # Долгое сжатие плотности (в SIR плотность сначала растет, потом спадает при росте V)
    feats['macro_Np_max_to_baseline'] = float(np.max(np_c) / (np.median(np_c[:mid]) + 1e-3))
    feats['macro_Np_mean_post'] = float(np.mean(np_c[mid:]))
    
    # Уровень среднего магнитного поля после детекции (в ICME поле часто долго держится высоким >10-15 нТл)
    feats['macro_B_mean_post'] = float(np.mean(b_c[mid:]))
    feats['macro_B_max_post'] = float(np.max(b_c[mid:]))
    
    # Вариация поля (внутри магнитного облака ICME вариации малы, поле спокойное гладкое; в sheath и SIR - вариации большие)
    feats['macro_B_std_post'] = float(np.std(b_c[mid:]))
    feats['macro_B_smoothness'] = float(feats['macro_B_std_post'] / (feats['macro_B_mean_post'] + 1e-4))

    # Температурная депрессия плазмы (типичный маркер ICME: низкая температура Tp при высокой скорости)
    # Ожидаемая температура по формуле Лопеса: Tp_exp ~ (0.074 * V - 14.2)^2 * 1e3
    v_mean = np.mean(v_c[mid:])
    tp_exp = (max(0.0, 0.074 * v_mean - 14.2) ** 2) * 1e3
    tp_obs = np.mean(tp_c[mid:])
    feats['macro_Tp_depression_ratio'] = float(tp_obs / (tp_exp + 1e-2))

    # ==========================================
    # 3. SIR SUBTYPE SIGNATURES (FF vs FR)
    # ==========================================
    # Ищем точку максимального градиента динамического давления
    grad_pdyn = np.gradient(pdyn)
    max_grad_idx = np.argmax(np.abs(grad_pdyn[mid:])) + mid
    
    # Скачки локально в точке фронта
    span = 10
    idx_a = max(0, min(n - 1, max_grad_idx - span))
    idx_b = max(0, min(n - 1, max_grad_idx + span))
    feats['subtype_local_B_jump'] = float(b_c[idx_b] - b_c[idx_a])
    feats['subtype_local_Np_jump'] = float(np_c[idx_b] - np_c[idx_a])
    feats['subtype_local_V_val'] = float(v_c[min(n - 1, max_grad_idx)])

    return feats
