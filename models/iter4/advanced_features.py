"""Расширенный двухмасштабный извлекатель признаков (Advanced Dual-Scale Feature Extractor).

Добавлены ключевые опережающие физические маркеры SIR и ICME:
1. Vy deflection (азимутальное отклонение потока при натекании по спирали Паркера)
2. Плазменная протонная бета (beta_p = P_thermal / P_mag)
3. Отношение тепловой скорости / температуры к ожидаемой (Tp / Tp_exp)
4. Градиент энтропийного параметра (Tp / Np^(gamma - 1), gamma = 5/3)
5. Micro jumps и Mel-спектральные банки турбулентности.
"""
from __future__ import annotations

import numpy as np
from eda.decompositions import compute_mel_spectrogram, fill_linear


def extract_advanced_dual_scale_features(
    b: np.ndarray, 
    bx: np.ndarray,
    by: np.ndarray,
    bz: np.ndarray,
    v: np.ndarray, 
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    np_arr: np.ndarray, 
    tp: np.ndarray,
    minutes: np.ndarray,
    obs_window: tuple[int, int] = (-120, 180)
) -> dict[str, float]:
    mask = (minutes >= obs_window[0]) & (minutes <= obs_window[1])
    
    def clean(arr, default):
        sub = fill_linear(arr[mask], max_gap=20)
        m = np.nanmean(sub)
        return np.nan_to_num(sub, nan=m if np.isfinite(m) else default)

    b_c = clean(b, 5.0)
    bx_c = clean(bx, 0.0)
    by_c = clean(by, 0.0)
    bz_c = clean(bz, 0.0)
    v_c = clean(v, 400.0)
    vx_c = clean(vx, -400.0)
    vy_c = clean(vy, 0.0)
    vz_c = clean(vz, 0.0)
    np_c = clean(np_arr, 5.0)
    tp_c = clean(tp, 50000.0)

    n = len(b_c)
    mid = n // 2

    # 1. Физические давления
    # Динамическое: Pdyn = m_p * Np * V^2 (nPa ~ 1.6726e-6 * Np * V^2)
    pdyn = 1.6726e-6 * np_c * (v_c ** 2)
    # Магнитное давление: Pmag = B^2 / (2 * mu_0) ~ B[nT]^2 / 2513.27 [nPa]
    pmag = (b_c ** 2) / 2513.27
    # Тепловое давление протонов: Pth = Np * k_B * Tp [nPa ~ 1.3806e-5 * Np * Tp]
    pth = 1.3806e-5 * np_c * tp_c
    # Протонная бета: beta_p = Pth / Pmag
    beta_p = pth / (pmag + 1e-4)

    feats = {}

    # ==========================================
    # Опережающие признаки SIR / взаимодействия
    # ==========================================
    # 1. Отклонение скорости Vy (восточно-западный сдвиг при сжатии спирали Паркера)
    feats['sir_vy_deflection'] = float(np.mean(vy_c[mid:mid+60]) - np.mean(vy_c[mid-60:mid]))
    feats['sir_vy_std'] = float(np.std(vy_c[mid:]))
    
    # 2. Поведение плазменной беты (в сжатии SIR и в облаке ICME бета резко падает)
    feats['plasma_beta_min'] = float(np.min(beta_p[mid:]))
    feats['plasma_beta_mean'] = float(np.mean(beta_p[mid:]))
    feats['plasma_beta_drop'] = float(np.median(beta_p[:mid]) - np.median(beta_p[mid:]))

    # 3. Долгий разгон скорости (dV/dt за 3 часа)
    feats['macro_V_slope_3h'] = float(np.mean(v_c[-30:]) - np.mean(v_c[mid-15:mid+15]))
    feats['macro_V_max_post'] = float(np.max(v_c[mid:]))
    feats['macro_V_mean_post'] = float(np.mean(v_c[mid:]))

    # 4. Профиль плотности (пик сжатия)
    feats['macro_Np_max_to_baseline'] = float(np.max(np_c) / (np.median(np_c[:mid]) + 1e-3))
    feats['macro_Np_mean_post'] = float(np.mean(np_c[mid:]))
    feats['macro_Np_std_post'] = float(np.std(np_c[mid:]))

    # 5. Температурная депрессия плазмы Лопеса (характерно для ICME)
    v_mean = np.mean(v_c[mid:])
    tp_exp = (max(0.0, 0.074 * v_mean - 14.2) ** 2) * 1e3
    feats['macro_Tp_depression_ratio'] = float(np.mean(tp_c[mid:]) / (tp_exp + 1e-2))

    # 6. Магнитное поле
    feats['macro_B_mean_post'] = float(np.mean(b_c[mid:]))
    feats['macro_B_max_post'] = float(np.max(b_c[mid:]))
    feats['macro_B_std_post'] = float(np.std(b_c[mid:]))
    feats['macro_B_smoothness'] = float(feats['macro_B_std_post'] / (feats['macro_B_mean_post'] + 1e-4))
    
    # Резкие вращения магнитного поля (скачок Bz)
    feats['micro_Bz_jump'] = float(np.mean(bz_c[mid:mid+15]) - np.mean(bz_c[mid-15:mid]))

    # ==========================================
    # Micro-Scale & Shock Features
    # ==========================================
    w_micro = min(15, mid // 2)
    pre = slice(max(0, mid - w_micro), mid)
    post = slice(mid, min(n, mid + w_micro))
    feats['micro_B_jump'] = float(np.mean(b_c[post]) - np.mean(b_c[pre]))
    feats['micro_V_jump'] = float(np.mean(v_c[post]) - np.mean(v_c[pre]))
    feats['micro_Np_jump'] = float(np.mean(np_c[post]) - np.mean(np_c[pre]))
    feats['micro_Tp_jump'] = float(np.mean(tp_c[post]) - np.mean(tp_c[pre]))
    feats['micro_Pdyn_ratio'] = float(np.mean(pdyn[post]) / (np.mean(pdyn[pre]) + 1e-4))

    # Mel-спектральная турбулентность
    _, _, mel_spec = compute_mel_spectrogram(b_c, n_mels=16, nperseg=64, noverlap=32)
    feats['mel_high_freq_turb'] = float(np.mean(mel_spec[8:]))
    feats['mel_spectral_slope'] = float(np.mean(mel_spec[-4:]) - np.mean(mel_spec[:4]))

    # ==========================================
    # Subtype (FF vs FR) Jump Features
    # ==========================================
    grad_pdyn = np.gradient(pdyn)
    max_grad_idx = np.argmax(np.abs(grad_pdyn[mid:])) + mid
    span = 10
    idx_a = max(0, min(n - 1, max_grad_idx - span))
    idx_b = max(0, min(n - 1, max_grad_idx + span))
    feats['subtype_local_B_jump'] = float(b_c[idx_b] - b_c[idx_a])
    feats['subtype_local_Np_jump'] = float(np_c[idx_b] - np_c[idx_a])
    feats['subtype_local_V_val'] = float(v_c[min(n - 1, max_grad_idx)])

    return feats

