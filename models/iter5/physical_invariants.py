"""Расчет инвариантов физики плазмы солнечного ветра (iter5).

1. T_exp(V) и логарифм отношения температур log10(T_p / T_exp):
   - Критерий Ричардсона-Кейна (Richardson & Cane, 1995 / Lopez, 1987).
   - В нормальном солнечном ветре и SIR: Tp / Texp >= 1.0 (нагрев при сжатии).
   - В ICME (магнитное облако / холодный поток): Tp / Texp < 0.5 (адиабатическое расширение петель).
2. Протонная плазменная бета beta_p:
   - Отношение теплового давления протонов к магнитному давлению:
     beta_p = 3.47e-5 * (Np * Tp) / (B^2)
   - В ICME: бета << 0.1-0.3 (магнитное давление доминирует).
   - В SIR: бета ~ 0.5-2.0 (тепловое давление сопоставимо с магнитным).
"""
from __future__ import annotations

import numpy as np


def compute_t_exp(v_kms: np.ndarray) -> np.ndarray:
    """
    Ожидаемая температура протонов T_exp по эмпирической формуле Ричардсона-Кейна (1995).
    v_kms: скорость солнечного ветра в км/с.
    """
    v = np.maximum(v_kms, 180.0)
    t_exp = np.where(
        v < 500.0,
        ((0.031 * v - 5.1) ** 2) * 1e3,
        ((0.0106 * v - 0.278) ** 3) * 1e3
    )
    return np.maximum(t_exp, 5e3)


def compute_log_t_ratio(tp_k: np.ndarray, v_kms: np.ndarray) -> np.ndarray:
    """
    Логарифм отношения измеренной температуры протонов к ожидаемой:
    log10(Tp / Texp).
    Значения < -0.3 соответствуют ICME.
    """
    t_exp = compute_t_exp(v_kms)
    tp_clean = np.maximum(tp_k, 1e3)
    ratio = tp_clean / t_exp
    log_ratio = np.log10(np.clip(ratio, 1e-3, 50.0))
    return np.nan_to_num(log_ratio, nan=0.0).astype(np.float32)


def compute_log_beta_p(np_cm3: np.ndarray, tp_k: np.ndarray, b_nt: np.ndarray) -> np.ndarray:
    """
    Логарифм протонной плазменной беты: log10(beta_p).
    beta_p = 3.47e-5 * (Np [cm^-3] * Tp [K]) / (B [nT]^2 + 1e-4)
    """
    np_clean = np.maximum(np_cm3, 0.05)
    tp_clean = np.maximum(tp_k, 1e3)
    b_clean = np.maximum(b_nt, 0.2)
    
    beta_p = 3.47e-5 * (np_clean * tp_clean) / (b_clean ** 2)
    log_beta = np.log10(np.clip(beta_p, 1e-4, 100.0))
    return np.nan_to_num(log_beta, nan=0.0).astype(np.float32)


def augment_with_invariants(series_10ch: np.ndarray) -> np.ndarray:
    """
    Принимает временной ряд [T, 10] с каналами:
    0:B, 1:Bx, 2:By, 3:Bz, 4:Np, 5:V, 6:Vx, 7:Vy, 8:Vz, 9:Tp.
    Возвращает [T, 12], добавляя:
    10: log10(Tp / Texp)
    11: log10(beta_p)
    """
    b = series_10ch[:, 0]
    np_s = series_10ch[:, 4]
    v = series_10ch[:, 5]
    tp = series_10ch[:, 9]

    log_t_rat = compute_log_t_ratio(tp, v)[:, None]
    log_beta = compute_log_beta_p(np_s, tp, b)[:, None]

    return np.concatenate([series_10ch, log_t_rat, log_beta], axis=-1)

