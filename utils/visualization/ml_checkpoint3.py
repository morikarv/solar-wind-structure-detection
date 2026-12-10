"""Утилиты визуализации и формирования сводных таблиц для ноутбука ML.ipynb (Чекпойнт №3)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
)


def build_baselines_and_evolution_tables(res: dict, zl: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Формирует таблицу базовых подходов и полную сводку эволюции iter1 -> iter7_full."""
    rf_m = res['simple_baselines']['literature_random_forest']
    dl_full = res['baseline_dl']['full_180m_seed42']
    dl_e30 = res['baseline_dl']['early_30m_seed42']
    dl_swe = res['baseline_dl']['swe_loss_seed42']
    dino_m = res['frozen_ssl_linear_probe']

    base_comp = pd.DataFrame([
        {
            'Модель (Базовый уровень)': 'Random Forest (литературный ML-бейзлайн, 40 стат.)',
            'Balanced Accuracy (Ключевая)': rf_m['balanced_accuracy'],
            'Macro F1': rf_m['macro_f1'],
            'BG Recall': rf_m['bg_recall'],
            'SIR Recall': rf_m['sir_recall'],
            'CME Recall': rf_m['cme_recall'],
            'Balanced Accuracy (Early 30m)': np.nan,
            'Balanced Accuracy (SWE Loss)': np.nan,
        },
        {
            'Модель (Базовый уровень)': 'SimpleVanilla1DCNN (базовая DL, 10 сырых кан., 12K пар.)',
            'Balanced Accuracy (Ключевая)': dl_full['balanced_accuracy'],
            'Macro F1': dl_full['macro_f1'],
            'BG Recall': dl_full['bg_recall'],
            'SIR Recall': dl_full['sir_recall'],
            'CME Recall': dl_full['cme_recall'],
            'Balanced Accuracy (Early 30m)': dl_e30['balanced_accuracy'],
            'Balanced Accuracy (SWE Loss)': dl_swe['balanced_accuracy'],
        },
        {
            'Модель (Базовый уровень)': 'SolarDINO (iter6, frozen SSL) + Linear Probe',
            'Balanced Accuracy (Ключевая)': dino_m['solardino_3class_bal_acc'],
            'Macro F1': dino_m['solardino_3class_f1'],
            'BG Recall': np.nan,
            'SIR Recall': np.nan,
            'CME Recall': np.nan,
            'Balanced Accuracy (Early 30m)': np.nan,
            'Balanced Accuracy (SWE Loss)': np.nan,
        },
    ])

    full_evo = pd.DataFrame([
        {
            'Модель / Итерация': 'Baseline: Random Forest (из источников)',
            'Balanced Accuracy (Ключевая)': rf_m['balanced_accuracy'],
            'Macro F1': rf_m['macro_f1'],
            'CME Recall': f"{rf_m['cme_recall']*100:.1f}%",
            'SIR Recall': f"{rf_m['sir_recall']*100:.1f}%",
            'Мин. контекст m': '180 мин (фикс.)',
            'Таксономия / Подтипы': 'Только 3 класса',
            'Ключевое отличие': 'Табличные статистики mean/std/min/max по 10 сырым каналам',
        },
        {
            'Модель / Итерация': 'Baseline DL: SimpleVanilla1DCNN (ЧП №3)',
            'Balanced Accuracy (Ключевая)': dl_full['balanced_accuracy'],
            'Macro F1': dl_full['macro_f1'],
            'CME Recall': f"{dl_full['cme_recall']*100:.1f}%",
            'SIR Recall': f"{dl_full['sir_recall']*100:.1f}%",
            'Мин. контекст m': '180 мин (на 30м падает)',
            'Таксономия / Подтипы': 'Только 3 класса',
            'Ключевое отличие': '2 слоя Conv1D + GlobalAvgPool на 10 сырых каналах (12K пар.)',
        },
        {
            'Модель / Итерация': 'iter1 (Vanilla 1D Transformer)',
            'Balanced Accuracy (Ключевая)': 0.7010,
            'Macro F1': 0.6250,
            'CME Recall': '71.0%',
            'SIR Recall': '30.5%',
            'Мин. контекст m': '180–720 мин',
            'Таксономия / Подтипы': 'Только 3 класса',
            'Ключевое отличие': 'Базовый 1D Transformer на сырых рядах (без инвариантов)',
        },
        {
            'Модель / Итерация': 'iter2 (Multi-Scale Dilated TCN)',
            'Balanced Accuracy (Ключевая)': 0.7200,
            'Macro F1': 0.6380,
            'CME Recall': '73.5%',
            'SIR Recall': '32.0%',
            'Мин. контекст m': '180–360 мин',
            'Таксономия / Подтипы': 'Только 3 класса',
            'Ключевое отличие': 'Многомасштабные расширенные свертки (микро- и макро-окна)',
        },
        {
            'Модель / Итерация': 'iter3 (Physics + Haar Wavelet Jumps)',
            'Balanced Accuracy (Ключевая)': 0.7350,
            'Macro F1': 0.6470,
            'CME Recall': '75.0%',
            'SIR Recall': '33.0%',
            'Мин. контекст m': '180 мин',
            'Таксономия / Подтипы': '3 класса + скачки FF/FR',
            'Ключевое отличие': '1-мин скачки Хаара + МГД-инварианты Tp/Texp, beta_p',
        },
        {
            'Модель / Итерация': 'iter4 (Dual-Stream Mel Transformer)',
            'Balanced Accuracy (Ключевая)': zl['iter4 (Dual-Stream)']['bal_acc'],
            'Macro F1': zl['iter4 (Dual-Stream)']['macro_f1'],
            'CME Recall': f"{zl['iter4 (Dual-Stream)']['cme_recall']*100:.1f}%",
            'SIR Recall': f"{zl['iter4 (Dual-Stream)']['sir_recall']*100:.1f}%",
            'Мин. контекст m': '180 мин (5ч окно)',
            'Таксономия / Подтипы': '3 кл. + SIR FF/FR (91.7%)',
            'Ключевое отличие': '1D ряды + 2D Log-Mel спектрограммы с Cross-Attention (0% leak)',
        },
        {
            'Модель / Итерация': 'iter5 (Top-Down Cascaded SOTA)',
            'Balanced Accuracy (Ключевая)': zl['iter5 (Top-Down Champion)']['bal_acc'],
            'Macro F1': zl['iter5 (Top-Down Champion)']['macro_f1'],
            'CME Recall': f"{zl['iter5 (Top-Down Champion)']['cme_recall']*100:.1f}%",
            'SIR Recall': f"{zl['iter5 (Top-Down Champion)']['sir_recall']*100:.1f}%",
            'Мин. контекст m': '180 мин (5ч окно)',
            'Таксономия / Подтипы': 'Каскад + SIR FF/FR (95.8%)',
            'Ключевое отличие': '3-стадийный каскад Cross-Attn + инварианты + Focal Loss + аугм. SWE',
        },
        {
            'Модель / Итерация': 'iter5_dinolike (DINO EMA Distillation)',
            'Balanced Accuracy (Ключевая)': zl['iter5_dinolike']['bal_acc'],
            'Macro F1': zl['iter5_dinolike']['macro_f1'],
            'CME Recall': f"{zl['iter5_dinolike']['cme_recall']*100:.1f}%",
            'SIR Recall': f"{zl['iter5_dinolike']['sir_recall']*100:.1f}%",
            'Мин. контекст m': '180 мин (5ч окно)',
            'Таксономия / Подтипы': 'Каскад + SIR FF/FR (95.8%)',
            'Ключевое отличие': 'Student–Teacher EMA + центрирование: прирост SIR Recall до 76.5–80.1%',
        },
        {
            'Модель / Итерация': 'iter6 (SolarDINO SSL + Linear Probe)',
            'Balanced Accuracy (Ключевая)': dino_m['solardino_3class_bal_acc'],
            'Macro F1': dino_m['solardino_3class_f1'],
            'CME Recall': '— (SSL)',
            'SIR Recall': '— (SSL)',
            'Мин. контекст m': '180 мин (без меток)',
            'Таксономия / Подтипы': f"Obj {dino_m.get('solardino_objectness_bal_acc', 0.791):.3f} / Struct {dino_m.get('solardino_structure_bal_acc', 0.764):.3f}",
            'Ключевое отличие': 'Self-Supervised претрейн без меток на 10 323 нарезанных окнах Wind',
        },
        {
            'Модель / Итерация': 'iter7 (Curriculum Early Warning, 30m)',
            'Balanced Accuracy (Ключевая)': 0.8110,
            'Macro F1': 0.7494,
            'CME Recall': '88.4%',
            'SIR Recall': '73.8%',
            'Мин. контекст m': '0–30 мин (Early!)',
            'Таксономия / Подтипы': 'Struct 81.1% на 30м + FF/FR',
            'Ключевое отличие': 'Progressive Post-Event Masking: надежный алерт уже через 30 мин',
        },
        {
            'Модель / Итерация': 'iter7_v2 (6h Curriculum Transformer)',
            'Balanced Accuracy (Ключевая)': 0.8480,
            'Macro F1': 0.7850,
            'CME Recall': '92.1%',
            'SIR Recall': '—',
            'Мин. контекст m': '0 мин (фронт) – 6ч',
            'Таксономия / Подтипы': 'Struct 84.8% на m=0 / 89.6% на 6ч',
            'Ключевое отличие': '5-фазный расширенный Curriculum на окне [-2ч, +6ч]',
        },
        {
            'Модель / Итерация': 'iter_full (Full-Taxonomy Cascade)',
            'Balanced Accuracy (Ключевая)': zl['iter_full (Full-Taxonomy)']['bal_acc'],
            'Macro F1': zl['iter_full (Full-Taxonomy)']['macro_f1'],
            'CME Recall': f"{zl['iter_full (Full-Taxonomy)']['cme_recall']*100:.1f}%",
            'SIR Recall': f"{zl['iter_full (Full-Taxonomy)']['sir_recall']*100:.1f}%",
            'Мин. контекст m': '180 мин (5ч окно)',
            'Таксономия / Подтипы': 'Sheath F1=0.873, MC F1=0.805',
            'Ключевое отличие': 'Полная таксономия ICME (Kilpua et al. 2017): MC/Non-MC, Sheath/Sheathless',
        },
        {
            'Модель / Итерация': 'iter7_full (SOTA Early 30m + Full Tax.)',
            'Balanced Accuracy (Ключевая)': zl['iter7_full (Full-Taxonomy Early Warning 30m)']['bal_acc'],
            'Macro F1': zl['iter7_full (Full-Taxonomy Early Warning 30m)']['macro_f1'],
            'CME Recall': 'Struct 85.0%',
            'SIR Recall': 'Obj F1 0.696–0.794',
            'Мин. контекст m': '30 мин (Early!)',
            'Таксономия / Подтипы': 'Sheath F1=0.714–0.769, MC=0.748–0.780',
            'Ключевое отличие': 'Синтез Curriculum Early Warning + 5-стадийная таксономия (0% leak)',
        },
    ])
    return base_comp, full_evo


def plot_models_evolution(full_evo: pd.DataFrame, rf_bal_acc: float) -> None:
    """Строит столбчатую диаграмму эволюции всех моделей от RF и Simple 1D-CNN до iter7_full."""
    short_names = [
        'RF\n(лит.)', 'Simple\n1D-CNN', 'iter1\n(1D Transf)', 'iter2\n(TCN)', 'iter3\n(Haar)',
        'iter4\n(Mel)', 'iter5\n(Cascade)', 'iter5\nDINO', 'iter6\n(SSL LP)',
        'iter7\n(30m)', 'iter7_v2\n(6h Cur.)', 'iter_full\n(Taxon.)', 'iter7_full\n(SOTA 30m)'
    ]
    x = np.arange(len(short_names))
    ba_vals = full_evo['Balanced Accuracy (Ключевая)'].values
    f1_vals = full_evo['Macro F1'].values

    colors = (
        ['#9CA3AF', '#60A5FA']
        + ['#93C5FD'] * 4
        + ['#34D399', '#10B981', '#A78BFA', '#F59E0B', '#D97706', '#8B5CF6', '#EF4444']
    )
    fig, ax = plt.subplots(figsize=(14, 5.4))
    ax.bar(x, ba_vals, width=0.62, color=colors, alpha=0.88, edgecolor='white', label='Balanced Accuracy (ключевая метрика)')
    ax.plot(x, f1_vals, marker='o', lw=2.2, color='#111827', label='Macro F1-Score')

    for i, v in enumerate(ba_vals):
        ax.text(i, v + 0.014, f'{v:.3f}', ha='center', va='bottom', fontsize=8.3, fontweight='bold')

    ax.axhline(rf_bal_acc, color='#6B7280', ls='--', lw=1.1, alpha=0.6, label='Литературный RF Baseline')
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.8)
    ax.set_ylim(0.50, 0.94)
    ax.set_ylabel('Score')
    ax.set_title('Полная эволюция качества моделей проекта: Baseline RF & Simple 1D-CNN → iter1..iter7_full', fontweight='bold')
    ax.legend(loc='upper left', ncol=3, fontsize=8.8)
    plt.tight_layout()
    plt.show()


def plot_pr_curves_comparison(y_true: np.ndarray, models_suite: list[tuple]) -> pd.DataFrame:
    """Строит 3-панельные PR-кривые (Objectness, ICME, SIR) и возвращает сводную таблицу с BalAcc и AP."""
    y_obj = (y_true > 0).astype(int)
    y_cme = (y_true == 2).astype(int)
    y_sir = (y_true == 1).astype(int)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.3))
    ap_rows = []
    for name, probs, color, ls, lw, key_bal_acc in models_suite:
        p_o, r_o, _ = precision_recall_curve(y_obj, 1.0 - probs[:, 0])
        ap_o = average_precision_score(y_obj, 1.0 - probs[:, 0])
        axes[0].plot(r_o, p_o, lw=lw, color=color, ls=ls, label=f'{name} (AP={ap_o:.3f})')

        p_c, r_c, _ = precision_recall_curve(y_cme, probs[:, 2])
        ap_c = average_precision_score(y_cme, probs[:, 2])
        axes[1].plot(r_c, p_c, lw=lw, color=color, ls=ls, label=f'{name} (AP={ap_c:.3f})')

        p_s, r_s, _ = precision_recall_curve(y_sir, probs[:, 1])
        ap_s = average_precision_score(y_sir, probs[:, 1])
        axes[2].plot(r_s, p_s, lw=lw, color=color, ls=ls, label=f'{name} (AP={ap_s:.3f})')

        ap_rows.append({
            'Модель': name,
            'Balanced Accuracy (Ключевая)': key_bal_acc,
            'Objectness AP': ap_o,
            'ICME AP': ap_c,
            'SIR AP': ap_s,
            'Macro AP': (ap_o + ap_c + ap_s) / 3.0,
        })

    axes[0].set_title('1. Objectness (Фон vs Любое возмущение)', fontweight='bold')
    axes[1].set_title('2. CME / ICME (Корональные выбросы)', fontweight='bold')
    axes[2].set_title('3. SIR / CIR (Взаимодействие потоков)', fontweight='bold')
    for ax in axes:
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(0.0, 1.02)
        ax.legend(loc='lower left', fontsize=7.6, framealpha=0.92)

    plt.suptitle('Precision-Recall (PR) кривые: от базовых RF и Simple 1D-CNN к iter4 → iter7_full', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.show()
    return pd.DataFrame(ap_rows)


def build_multiseed_table(res: dict) -> pd.DataFrame:
    """Формирует таблицу метрик по 5 seed с итоговой строкой Mean ± Std."""
    ms_runs = pd.DataFrame(res['multi_seed_stability']['per_seed'])
    ms_summary = res['multi_seed_stability']['summary']
    cols = ['Balanced Accuracy (Ключевая)', 'Macro F1', 'Accuracy', 'BG Recall', 'SIR Recall', 'CME Recall']

    display_ms = ms_runs[['seed', 'balanced_accuracy', 'macro_f1', 'accuracy', 'bg_recall', 'sir_recall', 'cme_recall']].copy()
    display_ms.columns = ['Seed'] + cols
    display_ms['Seed'] = display_ms['Seed'].astype(str)
    for col in cols:
        display_ms[col] = display_ms[col].map(lambda v: f'{v:.4f}')

    summary_row = pd.DataFrame([{
        'Seed': 'Mean ± Std',
        'Balanced Accuracy (Ключевая)': f"{ms_summary['balanced_accuracy']['mean']:.4f} ± {ms_summary['balanced_accuracy']['std']:.4f}",
        'Macro F1': f"{ms_summary['macro_f1']['mean']:.4f} ± {ms_summary['macro_f1']['std']:.4f}",
        'Accuracy': f"{ms_summary['accuracy']['mean']:.4f} ± {ms_summary['accuracy']['std']:.4f}",
        'BG Recall': f"{ms_summary['bg_recall']['mean']:.4f} ± {ms_summary['bg_recall']['std']:.4f}",
        'SIR Recall': f"{ms_summary['sir_recall']['mean']:.4f} ± {ms_summary['sir_recall']['std']:.4f}",
        'CME Recall': f"{ms_summary['cme_recall']['mean']:.4f} ± {ms_summary['cme_recall']['std']:.4f}",
    }])
    return pd.concat([display_ms, summary_row], ignore_index=True)


def plot_multiseed_stability(res: dict) -> None:
    """Строит графики устойчивости метрик по 5 seed (mean ± std)."""
    ms_runs = pd.DataFrame(res['multi_seed_stability']['per_seed'])
    ms_summary = res['multi_seed_stability']['summary']

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    seeds_str = [str(s) for s in ms_runs['seed']]
    x = np.arange(len(seeds_str))
    axes[0].plot(x, ms_runs['balanced_accuracy'], marker='o', lw=2.2, color='#059669', label='Balanced Accuracy')
    axes[0].axhline(ms_summary['balanced_accuracy']['mean'], color='#059669', ls='--', alpha=0.7)
    axes[0].axhspan(
        ms_summary['balanced_accuracy']['mean'] - ms_summary['balanced_accuracy']['std'],
        ms_summary['balanced_accuracy']['mean'] + ms_summary['balanced_accuracy']['std'],
        color='#059669', alpha=0.14, label='Mean ± 1 std (BalAcc)',
    )
    axes[0].plot(x, ms_runs['macro_f1'], marker='s', lw=2.0, color='#2563EB', label='Macro F1')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f'seed={s}' for s in seeds_str])
    y_lo = min(0.50, float(min(ms_runs['macro_f1'].min(), ms_runs['balanced_accuracy'].min())) - 0.04)
    y_hi = max(0.75, float(max(ms_runs['macro_f1'].max(), ms_runs['balanced_accuracy'].max())) + 0.06)
    axes[0].set_ylim(y_lo, y_hi)
    axes[0].set_ylabel('Score')
    axes[0].set_title('Устойчивость метрик по 5 независимым seed', fontweight='bold')
    axes[0].legend(loc='lower right', fontsize=8.5)

    metrics_keys = ['balanced_accuracy', 'macro_f1', 'bg_recall', 'sir_recall', 'cme_recall']
    metrics_labels = ['BalAcc\n(Key)', 'Macro\nF1', 'BG\nRecall', 'SIR\nRecall', 'CME\nRecall']
    means = [ms_summary[k]['mean'] for k in metrics_keys]
    stds = [ms_summary[k]['std'] for k in metrics_keys]
    bar_colors = ['#059669', '#2563EB', '#64748B', '#F59E0B', '#EF4444']

    axes[1].bar(np.arange(len(metrics_keys)), means, yerr=stds, capsize=6, color=bar_colors, alpha=0.88)
    for i, (m, s) in enumerate(zip(means, stds)):
        axes[1].text(i, m + s + 0.012, f'{m:.3f}\n±{s:.3f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold')
    axes[1].set_xticks(np.arange(len(metrics_keys)))
    axes[1].set_xticklabels(metrics_labels)
    axes[1].set_ylim(0.50, 0.85)
    axes[1].set_title('Среднее ± стандартное отклонение (5 seeds)', fontweight='bold')
    axes[1].set_ylabel('Score')

    plt.tight_layout()
    plt.show()


def plot_confusion_matrices(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> None:
    """Строит абсолютную и нормированную (по Recall) матрицы ошибок."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names, ax=axes[0], cbar=False)
    axes[0].set_title('Матрица ошибок (количество событий)', fontweight='bold')
    axes[0].set_xlabel('Предсказанный класс')
    axes[0].set_ylabel('Истинный класс')

    sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='Greens', xticklabels=class_names, yticklabels=class_names, ax=axes[1], vmin=0, vmax=1)
    axes[1].set_title('Нормированная матрица ошибок (Recall по строкам)', fontweight='bold')
    axes[1].set_xlabel('Предсказанный класс')
    axes[1].set_ylabel('Истинный класс')

    plt.tight_layout()
    plt.show()


def build_error_tables(res: dict, y_true: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Строит таблицы пар ошибок и разбора подтипов ICME с вкладом в Balanced Accuracy."""
    total_err = res['error_analysis']['total_errors']
    class_support = {
        'background': int((y_true == 0).sum()),
        'SIR_CIR': int((y_true == 1).sum()),
        'CME_ICME': int((y_true == 2).sum()),
    }
    pairs_df = pd.DataFrame([
        {
            'Тип ошибки (Истинный -> Предсказанный)': k,
            'Количество событий': v,
            'Доля от всех ошибок (%)': v / total_err * 100,
            'Потеря Balanced Accuracy (Ключевая, п.п.)': -(v / (3.0 * class_support[k.split(' -> ')[0]])) * 100,
        }
        for k, v in sorted(res['error_analysis']['error_pairs'].items(), key=lambda x: -x[1])
    ])

    icme_tax = res['error_analysis'].get('icme_subtype_error_breakdown', {})
    tax_df = None
    if icme_tax:
        tax_rows = []
        for k in ['Shock + Sheath ICME', 'Sheathless ICME']:
            if k in icme_tax:
                v = icme_tax[k]
                err_n = v['count'] * (1.0 - v['recall'])
                tax_rows.append({
                    'Подтип ICME (каталог Richardson–Cane)': k,
                    'Число событий': v['count'],
                    'CME Recall (вклад в BalAcc)': v['recall'],
                    'Потеря Balanced Accuracy (Ключевая, п.п.)': -(err_n / (3.0 * class_support['CME_ICME'])) * 100,
                    'Пропущено как Background': v['missed_as_bg_rate'],
                    'Перепутано с SIR_CIR': v['confused_as_sir_rate'],
                })
        tax_df = pd.DataFrame(tax_rows)
    return pairs_df, tax_df


def plot_worst_error_waveforms(res: dict, X_time_full12: np.ndarray) -> pd.DataFrame:
    """Визуализирует реальные профили 6 показательных худших ошибок и возвращает топ-10 таблицу."""
    worst_list = res['error_analysis']['worst_examples']
    worst_df = pd.DataFrame(worst_list)

    selected = []
    seen_pairs = set()
    for row in worst_list:
        pair = (row['true_label'], row['pred_label'])
        if pair not in seen_pairs:
            selected.append(row)
            seen_pairs.add(pair)
        if len(selected) == 6:
            break
    for row in worst_list:
        if len(selected) >= 6:
            break
        if row['index'] not in {e['index'] for e in selected}:
            selected.append(row)

    t_axis = np.linspace(-120, 180, X_time_full12.shape[1])
    fig, axes = plt.subplots(2, 3, figsize=(17, 8.5), sharex=True)
    for ax, ex in zip(axes.flat, selected):
        sig = X_time_full12[ex['index']]
        ax.plot(t_axis, sig[:, 0], label='|B| (поле)', color='#1D4ED8', lw=1.8)
        ax.plot(t_axis, sig[:, 5], label='V (скорость)', color='#DC2626', lw=1.6)
        ax.plot(t_axis, sig[:, 4], label='Np (плотность)', color='#059669', lw=1.4, alpha=0.85)
        ax.plot(t_axis, sig[:, 10], label='log10(Tp/Texp)', color='#9333EA', lw=1.5, ls='--')
        ax.plot(t_axis, sig[:, 11], label='log10(beta_p)', color='#D97706', lw=1.4, ls=':')
        ax.axvline(0, color='black', ls='--', lw=1.1, alpha=0.75)
        ax.set_title(
            f"{ex['event_id'][:22]}\nTrue: {ex['true_label']} → Pred: {ex['pred_label']}\n"
            f"P(BG)={ex['p_bg']:.2f}, P(SIR)={ex['p_sir']:.2f}, P(CME)={ex['p_cme']:.2f}",
            fontsize=9.2, fontweight='bold',
        )
        ax.set_ylim(-4.5, 8.5)
        ax.grid(True, alpha=0.3)

    axes[0, 0].legend(loc='upper left', fontsize=7.8, ncol=2)
    for ax in axes[1, :]:
        ax.set_xlabel('Время относительно фронта t₀ [мин]')
    for ax in axes[:, 0]:
        ax.set_ylabel('Нормированный сигнал (IQR)')

    plt.suptitle('Худшие ошибки SimpleVanilla1DCNN: реальные профили поля, плазмы и МГД-инвариантов', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.show()
    return worst_df.head(10)[['event_id', 'event_time', 'true_label', 'pred_label', 'p_bg', 'p_sir', 'p_cme', 'ce_loss']]


def build_learning_curve_table(res: dict) -> pd.DataFrame:
    """Формирует сводную таблицу кривой обучения по объему данных (10/25/50/100%)."""
    lc_df = pd.DataFrame(res['learning_curve'])
    return pd.DataFrame({
        'Доля Train (%)': [f"{int(p)}%" for p in lc_df['fraction_pct']],
        'Окон в Train (на фолд)': lc_df['approx_train_samples'],
        'Balanced Accuracy — Ключевая (mean ± std)': [f"{m:.4f} ± {s:.4f}" for m, s in zip(lc_df['bal_acc_mean'], lc_df['bal_acc_std'])],
        'Macro F1 (mean ± std)': [f"{m:.4f} ± {s:.4f}" for m, s in zip(lc_df['macro_f1_mean'], lc_df['macro_f1_std'])],
        'SIR Recall (mean)': [f"{v:.3f}" for v in lc_df['sir_recall_mean']],
        'CME Recall (mean)': [f"{v:.3f}" for v in lc_df['cme_recall_mean']],
    })


def plot_learning_curve(res: dict) -> None:
    """Строит графики кривой обучения по объему выборки (10/25/50/100%)."""
    lc_df = pd.DataFrame(res['learning_curve'])
    fracs = lc_df['fraction_pct'].values

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    axes[0].errorbar(fracs, lc_df['bal_acc_mean'], yerr=lc_df['bal_acc_std'], marker='o', lw=2.5, capsize=5, color='#059669', label='Balanced Accuracy (Key)')
    axes[0].errorbar(fracs, lc_df['macro_f1_mean'], yerr=lc_df['macro_f1_std'], marker='s', lw=2.0, capsize=5, ls='--', color='#2563EB', label='Macro F1')
    for x_v, y_v, s_v in zip(fracs, lc_df['bal_acc_mean'], lc_df['bal_acc_std']):
        axes[0].annotate(f'{y_v:.3f}', (x_v, y_v + s_v), textcoords='offset points', xytext=(0, 8), ha='center', fontweight='bold', color='#059669')
    axes[0].set_title('Кривая обучения SimpleVanilla1DCNN по объему выборки', fontweight='bold')
    axes[0].set_xlabel('Доля обучающей выборки (%)')
    axes[0].set_ylabel('Score (5-Fold OOF, mean ± std)')
    ds_info = res.get('dataset', {})
    n_tot = max(1, int(ds_info.get('n_samples', 3134)))
    pct_sir = int(ds_info.get('class_counts', {}).get('SIR_CIR', 319)) / n_tot * 100
    pct_cme = int(ds_info.get('class_counts', {}).get('CME_ICME', 649)) / n_tot * 100

    axes[0].set_xticks(fracs)
    y0_lo = min(0.45, float(min(lc_df['macro_f1_mean'].min(), lc_df['bal_acc_mean'].min())) - 0.05)
    y0_hi = max(0.72, float(max(lc_df['macro_f1_mean'].max(), lc_df['bal_acc_mean'].max())) + 0.06)
    axes[0].set_ylim(y0_lo, y0_hi)
    axes[0].legend(loc='lower right')

    axes[1].plot(fracs, lc_df['sir_recall_mean'], marker='^', lw=2.2, color='#F59E0B', label=f'SIR_CIR Recall (редкий класс, {pct_sir:.1f}%)')
    axes[1].plot(fracs, lc_df['cme_recall_mean'], marker='v', lw=2.2, color='#EF4444', label=f'CME_ICME Recall ({pct_cme:.1f}%)')
    for x_v, ys, yc in zip(fracs, lc_df['sir_recall_mean'], lc_df['cme_recall_mean']):
        axes[1].annotate(f'{ys:.2f}', (x_v, ys), textcoords='offset points', xytext=(0, 8), ha='center', fontsize=8.5, color='#B45309')
        axes[1].annotate(f'{yc:.2f}', (x_v, yc), textcoords='offset points', xytext=(0, -14), ha='center', fontsize=8.5, color='#B91C1C')
    axes[1].set_title('Динамика Recall целевых событий от объема выборки', fontweight='bold')
    axes[1].set_xlabel('Доля обучающей выборки (%)')
    axes[1].set_ylabel('Recall')
    axes[1].set_xticks(fracs)
    y1_lo = min(0.40, float(min(lc_df['sir_recall_mean'].min(), lc_df['cme_recall_mean'].min())) - 0.06)
    y1_hi = max(0.80, float(max(lc_df['sir_recall_mean'].max(), lc_df['cme_recall_mean'].max())) + 0.08)
    axes[1].set_ylim(y1_lo, y1_hi)
    axes[1].legend(loc='lower right')

    plt.tight_layout()
    plt.show()


def build_augmentation_table(res: dict) -> pd.DataFrame:
    """Формирует сравнительную таблицу аугментаций в 3 режимах (Full 180m, Early 30m, SWE Loss)."""
    aug_list = res['augmentation_study']
    base_clean = aug_list[0]['clean']['balanced_accuracy']
    base_early = aug_list[0]['early_30m']['balanced_accuracy']
    base_swe = aug_list[0]['swe_loss']['balanced_accuracy']

    rows = []
    for a in aug_list:
        c, e, s = a['clean'], a['early_30m'], a['swe_loss']
        rows.append({
            'Конфигурация аугментаций': a['label'],
            'Balanced Accuracy — Ключевая (Full 180m)': c['balanced_accuracy'],
            'Δ Full (п.п.)': (c['balanced_accuracy'] - base_clean) * 100,
            'Balanced Accuracy (Early 30m)': e['balanced_accuracy'],
            'Δ Early (п.п.)': (e['balanced_accuracy'] - base_early) * 100,
            'Balanced Accuracy (SWE Loss)': s['balanced_accuracy'],
            'Δ SWE (п.п.)': (s['balanced_accuracy'] - base_swe) * 100,
            'Full Macro F1': c['macro_f1'],
        })
    return pd.DataFrame(rows)


def plot_augmentation_ablation(res: dict) -> None:
    """Строит 3-серийный барчарт сравнения 6 конфигураций аугментаций."""
    aug_list = res['augmentation_study']
    base_clean = aug_list[0]['clean']['balanced_accuracy']
    base_early = aug_list[0]['early_30m']['balanced_accuracy']
    base_swe = aug_list[0]['swe_loss']['balanced_accuracy']

    short_labels = [
        '0. Без\nаугментаций',
        '1. Channel\nDropout',
        '2. Temporal\nMasking',
        '3. Sensor\nJitter',
        '4. Progressive\nContext Mask',
        '5. Все 4\nвместе',
    ]
    x = np.arange(len(short_labels))
    w = 0.26
    clean_scores = [a['clean']['balanced_accuracy'] for a in aug_list]
    early_scores = [a['early_30m']['balanced_accuracy'] for a in aug_list]
    swe_scores = [a['swe_loss']['balanced_accuracy'] for a in aug_list]

    fig, ax = plt.subplots(figsize=(14.5, 5.4))
    r1 = ax.bar(x - w, clean_scores, w, label='Полное окно (Full 180m)', color='#2563EB')
    r2 = ax.bar(x, early_scores, w, label='Раннее предупреждение (Early 30m)', color='#10B981')
    r3 = ax.bar(x + w, swe_scores, w, label='Отказ датчиков SWE (50% окон)', color='#F59E0B')

    for rect in list(r1) + list(r2) + list(r3):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.007, f'{h:.3f}', ha='center', va='bottom', fontsize=8.0, fontweight='bold')

    ax.axhline(base_clean, color='#2563EB', ls='--', alpha=0.35, lw=1.1)
    ax.axhline(base_early, color='#10B981', ls='--', alpha=0.45, lw=1.1)
    ax.axhline(base_swe, color='#F59E0B', ls=':', alpha=0.45, lw=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels)
    ax.set_ylim(0.40, 0.78)
    ax.set_ylabel('Balanced Accuracy (5-Fold OOF)')
    ax.set_title('Сравнение аугментаций на SimpleVanilla1DCNN: без / каждая отдельно / все 4 вместе', fontweight='bold')
    ax.legend(loc='lower right', ncol=3)
    plt.tight_layout()
    plt.show()


def plot_curriculum_waiting_curves(root: Path) -> None:
    """Строит кривые роста качества iter7 и iter7_full от постфронтового контекста m."""
    iter7_file = root / 'models' / 'iter7' / 'reports' / 'curriculum_waiting_times_results.json'
    iter7_full_file = root / 'models' / 'iter7_full' / 'reports' / 'iter7_full_waiting_times_results.json'
    if not iter7_file.exists():
        return

    with open(iter7_file) as f:
        i7 = json.load(f)

    fig, ax = plt.subplots(figsize=(11.0, 4.3))
    m_vals = [d['m_minutes'] for d in i7]
    ax.plot(m_vals, [d['f1'] for d in i7], marker='o', lw=2.2, color='#9333EA', label='iter7: Objectness F1')
    ax.plot(m_vals, [d['structure_accuracy'] for d in i7], marker='s', lw=2.2, color='#059669', label='iter7: Structure Acc (SIR vs CME)')

    if iter7_full_file.exists():
        with open(iter7_full_file) as f:
            i7f = json.load(f)
        m_f = [int(k) for k in sorted(i7f.keys(), key=int)]
        ax.plot(m_f, [i7f[str(k)]['structure_accuracy'] for k in m_f], marker='D', lw=2.3, color='#EF4444', label='iter7_full: Structure Acc (Full Taxonomy)')
        ax.plot(m_f, [i7f[str(k)]['icme_mc_f1'] for k in m_f], marker='^', lw=1.8, ls='--', color='#2563EB', label='iter7_full: ICME MC F1')

    ax.axvline(30, color='#111827', ls='--', alpha=0.65, label='Порог раннего алерта m = 30 мин')
    ax.set_title('Эффект Progressive Context Masking в трансформерах iter7 и iter7_full по мере раскрытия контекста m', fontweight='bold')
    ax.set_xlabel('Доступный постфронтовый контекст m [мин после t₀]')
    ax.set_ylabel('Score')
    ax.set_ylim(0.55, 0.92)
    ax.legend(loc='lower right', fontsize=8.6)
    plt.tight_layout()
    plt.show()


def _plot_linear_boundary(ax, pts_2d: np.ndarray, labels_bin: np.ndarray, color: str = '#111827') -> None:
    clf = LogisticRegression(class_weight='balanced').fit(pts_2d, labels_bin)
    xx, yy = np.meshgrid(
        np.linspace(pts_2d[:, 0].min() - 3, pts_2d[:, 0].max() + 3, 200),
        np.linspace(pts_2d[:, 1].min() - 3, pts_2d[:, 1].max() + 3, 200),
    )
    zz = clf.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
    ax.contour(xx, yy, zz, levels=[0.5], colors=[color], linestyles=['--'], linewidths=[1.6], alpha=0.85)


def plot_dino_tsne_and_summary(dino_tsne_path: Path, dino_metrics_path: Path) -> pd.DataFrame:
    """Строит 3 t-SNE проекции эмбеддингов SolarDINO и возвращает сводную таблицу с Balanced Accuracy."""
    if not dino_tsne_path.exists():
        import subprocess, sys
        root = dino_tsne_path.resolve().parents[2]
        cmd = [sys.executable, str(root / 'models' / 'iter6' / 'pretrain_dino_expanded.py')]
        if (root / 'models' / 'iter6' / 'checkpoints' / 'solar_dino_backbone.pt').exists():
            cmd.append('--eval-only')
        subprocess.run(cmd, check=True)
    dino_data = np.load(dino_tsne_path)
    tsne_obj = dino_data['tsne_obj']
    tsne_struct = dino_data['tsne_struct']
    tsne_sub = dino_data['tsne_sub']
    Y_obj = dino_data['Y_obj']
    Y_struct = dino_data['Y_struct']
    subtype_code = dino_data['subtype_code']
    ev_mask = dino_data['ev_mask']
    sub_mask = dino_data['sub_mask']
    sil_obj = float(dino_data['sil_obj'][0])
    sil_struct = float(dino_data['sil_struct'][0])
    sil_sub = float(dino_data['sil_sub'][0])

    with open(dino_metrics_path) as f:
        dino_full_eval = json.load(f)
    d_pre = dino_full_eval['Pretrained DINO']
    d_rnd = dino_full_eval['Random Baseline']

    n_bg = int((Y_obj == 0).sum())
    n_ev = int((Y_obj == 1).sum())
    n_sir = int((Y_struct[ev_mask] == 0).sum())
    n_cme = int((Y_struct[ev_mask] == 1).sum())

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6))

    # 1. Событийность
    for val, lbl, col, alpha, sz in [
        (0, f'Background ({n_bg:,})', '#94A3B8', 0.32, 13),
        (1, f'Event: SIR/CME ({n_ev:,})', '#EF4444', 0.70, 20),
    ]:
        m = Y_obj == val
        axes[0].scatter(tsne_obj[m, 0], tsne_obj[m, 1], c=col, label=lbl, alpha=alpha, s=sz, edgecolors='none')
    _plot_linear_boundary(axes[0], tsne_obj, Y_obj)
    axes[0].set_title(
        f"1. t-SNE: Событийность (Objectness)\n"
        f"Linear Probe BalAcc={d_pre['objectness']['linear_bal_acc']:.3f} | Silhouette={sil_obj:.3f}",
        fontsize=10.5, fontweight='bold',
    )
    axes[0].set_xlabel('t-SNE 1')
    axes[0].set_ylabel('t-SNE 2')
    axes[0].legend(loc='best', fontsize=8.5, framealpha=0.92)

    # 2. Класс события
    y_ev = Y_struct[ev_mask]
    for val, lbl, col, mk, sz in [
        (0, f'SIR / CIR ({n_sir})', '#F59E0B', 'o', 26),
        (1, f'CME / ICME ({n_cme})', '#2563EB', '^', 28),
    ]:
        m = y_ev == val
        axes[1].scatter(tsne_struct[m, 0], tsne_struct[m, 1], c=col, marker=mk, label=lbl, alpha=0.78, s=sz, edgecolors='white', lw=0.3)
    _plot_linear_boundary(axes[1], tsne_struct, y_ev)
    axes[1].set_title(
        f"2. t-SNE: Класс события (Structure)\n"
        f"Linear Probe BalAcc={d_pre['structure']['linear_bal_acc']:.3f} | Silhouette={sil_struct:.3f}",
        fontsize=10.5, fontweight='bold',
    )
    axes[1].set_xlabel('t-SNE 1')
    axes[1].set_ylabel('t-SNE 2')
    axes[1].legend(loc='best', fontsize=8.5, framealpha=0.92)

    # 3. Подтипы
    y_sub_plot = subtype_code[sub_mask]
    sub_styles = [
        (2, f'ICME: Shock + Sheath ({(y_sub_plot==2).sum()})', '#2563EB', '^', 32, 0.72),
        (3, f'ICME: Sheathless ({(y_sub_plot==3).sum()})', '#06B6D4', 'v', 42, 0.90),
        (0, f'SIR: Fast Forward FF ({(y_sub_plot==0).sum()})', '#F59E0B', 'o', 52, 0.95),
        (1, f'SIR: Fast Reverse FR ({(y_sub_plot==1).sum()})', '#DC2626', 'D', 75, 1.00),
    ]
    for code, lbl, col, mk, sz, alp in sub_styles:
        m = y_sub_plot == code
        if m.sum() > 0:
            axes[2].scatter(tsne_sub[m, 0], tsne_sub[m, 1], c=col, marker=mk, label=lbl, alpha=alp, s=sz, edgecolors='black', lw=0.4)
    axes[2].set_title(
        f"3. t-SNE: Подтипы (SIR FF/FR + ICME Sheath/Sheathless)\n"
        f"SIR FF/FR Linear BalAcc={d_pre['subtype_ff_fr']['linear_bal_acc']:.3f} | Silhouette={sil_sub:.3f}",
        fontsize=10.5, fontweight='bold',
    )
    axes[2].set_xlabel('t-SNE 1')
    axes[2].set_ylabel('t-SNE 2')
    axes[2].legend(loc='best', fontsize=8.2, framealpha=0.92)

    plt.suptitle('t-SNE визуализация 128-мерных эмбеддингов SolarDINO (пунктир — линейная разделяющая плоскость в 2D)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.show()

    return pd.DataFrame([
        {
            'Уровень иерархии (t-SNE)': '1. Событийность (Objectness: BG vs Event)',
            'Balanced Accuracy (Ключевая, Linear Probe)': d_pre['objectness']['linear_bal_acc'],
            'Random Backbone BalAcc': d_rnd['objectness']['linear_bal_acc'],
            'Прирост DINO (п.п.)': (d_pre['objectness']['linear_bal_acc'] - d_rnd['objectness']['linear_bal_acc']) * 100,
            'F1-Score': d_pre['objectness']['linear_f1'],
            'Silhouette (128D)': sil_obj,
        },
        {
            'Уровень иерархии (t-SNE)': '2. Класс события (Structure: SIR vs CME)',
            'Balanced Accuracy (Ключевая, Linear Probe)': d_pre['structure']['linear_bal_acc'],
            'Random Backbone BalAcc': d_rnd['structure']['linear_bal_acc'],
            'Прирост DINO (п.п.)': (d_pre['structure']['linear_bal_acc'] - d_rnd['structure']['linear_bal_acc']) * 100,
            'F1-Score': d_pre['structure']['linear_f1'],
            'Silhouette (128D)': sil_struct,
        },
        {
            'Уровень иерархии (t-SNE)': '3. Подтипы (SIR FF vs FR / ICME Sheath)',
            'Balanced Accuracy (Ключевая, Linear Probe)': d_pre['subtype_ff_fr']['linear_bal_acc'],
            'Random Backbone BalAcc': d_rnd['subtype_ff_fr']['linear_bal_acc'],
            'Прирост DINO (п.п.)': (d_pre['subtype_ff_fr']['linear_bal_acc'] - d_rnd['subtype_ff_fr']['linear_bal_acc']) * 100,
            'F1-Score': d_pre['subtype_ff_fr']['linear_f1'],
            'Silhouette (128D)': sil_sub,
        },
        {
            'Уровень иерархии (t-SNE)': 'Итого 3-Class Coarse (BG / SIR / CME)',
            'Balanced Accuracy (Ключевая, Linear Probe)': d_pre['coarse_3class']['linear_bal_acc'],
            'Random Backbone BalAcc': d_rnd['coarse_3class']['linear_bal_acc'],
            'Прирост DINO (п.п.)': (d_pre['coarse_3class']['linear_bal_acc'] - d_rnd['coarse_3class']['linear_bal_acc']) * 100,
            'F1-Score': d_pre['coarse_3class']['linear_f1'],
            'Silhouette (128D)': np.nan,
        },
    ])
