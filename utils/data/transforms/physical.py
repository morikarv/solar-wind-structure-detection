"""Физические инварианты плазмы и условия скачков (Richardson & Cane, IPShocks)."""
from __future__ import annotations

import numpy as np


def compute_expected_temperature(v: np.ndarray | float) -> np.ndarray | float:
    """
    Ожидаемая температура протонов для квазистационарного солнечного ветра
    по формуле Ричардсона-Кейна (Richardson & Cane, 1995):
      T_exp(V) = (0.0106*V - 0.278)^3 * 1e3  [K],  V >= 500 км/с
      T_exp(V) = (0.031*V - 5.1)^2 * 1e3     [K],  V < 500 км/с
    """
    v_arr = np.asarray(v, dtype=np.float32)
    t_exp = np.zeros_like(v_arr)

    fast_mask = v_arr >= 500.0
    slow_mask = ~fast_mask

    t_exp[fast_mask] = np.maximum(0.0, 0.0106 * v_arr[fast_mask] - 0.278) ** 3 * 1e3
    t_exp[slow_mask] = np.maximum(0.0, 0.031 * v_arr[slow_mask] - 5.1) ** 2 * 1e3
    t_exp = np.maximum(t_exp, 1e3)  # Физический минимум

    if np.isscalar(v):
        return float(t_exp.item())
    return t_exp


def compute_richardson_cane_ratio(tp: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Отношение фактической температуры к ожидаемой: log10(Tp / T_exp).
    В ICME плазма адиабатически переохлаждена: log10(Tp / T_exp) < -0.3.
    В SIR плазма ударно нагрета: log10(Tp / T_exp) >= 0.
    """
    t_exp = compute_expected_temperature(v)
    ratio = tp / (t_exp + 1e-6)
    ratio = np.clip(ratio, 1e-4, 1e3)
    return np.log10(ratio)


def compute_plasma_beta(np_density: np.ndarray, tp: np.ndarray, b_mag: np.ndarray) -> np.ndarray:
    """
    Протонная плазменная бета: beta_p = P_thermal / P_magnetic = 3.47e-5 * (Np * Tp) / B^2.
    Возвращает log10(beta_p).
    В магнитных жгутах ICME: beta_p << 0.1 (доминирует поле).
    В сжатиях SIR: beta_p ~ 0.5 .. 2.0.
    """
    b_safe = np.maximum(b_mag, 0.1)
    beta = 3.47e-5 * (np_density * tp) / (b_safe ** 2)
    beta = np.clip(beta, 1e-4, 1e3)
    return np.log10(beta)


def compute_signed_haar_jumps(series: np.ndarray, window_sizes: list[int] = [5, 15, 30]) -> dict[int, np.ndarray]:
    """
    Вычисляет причинные скачки параметров Хаара в окнах w:
    Delta X(t) = Mean(X[t - w : t]) - Mean(X[t - 2w : t - w]).
    Для разделения SIR ударных волн:
      Fast Forward (FF): Delta B > 0, Delta Np > 0, Delta V > 0.
      Fast Reverse (FR): Delta B < 0, Delta Np < 0, Delta V > 0.
    """
    T = len(series)
    jumps = {}

    for w in window_sizes:
        res = np.zeros(T, dtype=np.float32)
        for t in range(2 * w, T):
            post = np.nanmean(series[t - w : t])
            pre = np.nanmean(series[t - 2 * w : t - w])
            res[t] = post - pre
        jumps[w] = res

    return jumps

