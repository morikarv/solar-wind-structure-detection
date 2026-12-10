"""Эксперимент по максимизации Recall (Recall Optimization Experiment).

1. Извлечение расширенных физических признаков (Vy deflection, beta_p, Pth, Lopez Tp).
2. Обучение модели с усиленным штрафом за пропуск (class_weighting).
3. 5-Fold Stratified Cross-Validation с подбором порогов (Threshold Search) для максимизации Recall при удержании Precision.
4. Сравнение метрик до и после оптимизации.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.environ['MPLCONFIGDIR'] = '/tmp/mpl'
import matplotlib
matplotlib.use('Agg')

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, f1_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from iter4.advanced_features import extract_advanced_dual_scale_features
from iter4.recall_model import RecallOptimizedSolarWindBaseline

CACHE_DIR = ROOT / 'eda/cache'
REPORTS_DIR = ROOT / 'iter4/reports'
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def run_recall_boost():
    print("--- Running Recall Boost Optimization for iter4 ---")
    windows_file = CACHE_DIR / 'windows_v1.npz'
    meta_file = CACHE_DIR / 'windows_v1_meta.csv'
    shocks_meta_file = CACHE_DIR / 'shocks_v1_meta.csv'

    data = np.load(windows_file)
    X = data['X']
    minutes = data['minutes']
    channels = list(data['channels'])
    meta = pd.read_csv(meta_file)

    def get_c(name):
        return channels.index(name)

    b_idx = get_c('B')
    bx_idx = get_c('Bx')
    by_idx = get_c('By')
    bz_idx = get_c('Bz')
    v_idx = get_c('V')
    vx_idx = get_c('Vx')
    vy_idx = get_c('Vy')
    vz_idx = get_c('Vz')
    np_idx = get_c('Np')
    tp_idx = get_c('Tp')

    cache_feat_file = REPORTS_DIR / 'advanced_features_iter4.parquet'
    if cache_feat_file.exists():
        print("Loading advanced features from parquet...")
        df_features = pd.read_parquet(cache_feat_file)
    else:
        print("Extracting advanced features (including Vy deflection and plasma beta)...")
        rows = []
        for i in range(len(meta)):
            f = extract_advanced_dual_scale_features(
                X[i, :, b_idx], X[i, :, bx_idx], X[i, :, by_idx], X[i, :, bz_idx],
                X[i, :, v_idx], X[i, :, vx_idx], X[i, :, vy_idx], X[i, :, vz_idx],
                X[i, :, np_idx], X[i, :, tp_idx],
                minutes, obs_window=(-120, 180)
            )
            rows.append(f)
        df_features = pd.DataFrame(rows)
        df_features.to_parquet(cache_feat_file)
        print(f"Extracted {len(df_features.columns)} advanced features.")

    label_map = {'background': 0, 'SIR_CIR': 1, 'CME_ICME': 2}
    valid_mask = meta['coarse_label'].isin(label_map.keys())
    
    df_eval = df_features[valid_mask].copy().reset_index(drop=True)
    meta_eval = meta[valid_mask].copy().reset_index(drop=True)
    y_coarse = meta_eval['coarse_label'].map(label_map).values

    # Подтипы SIR
    shocks_meta = pd.read_csv(shocks_meta_file)
    y_subtype = np.full(len(meta_eval), -1, dtype=int)
    sir_shocks = shocks_meta[shocks_meta['coarse_label'] == 'SIR_CIR']
    for _, row in sir_shocks.iterrows():
        matches = meta_eval[meta_eval['event_id'] == row['source_event_id']]
        if not matches.empty:
            idx = matches.index[0]
            if row['shock_type'] == 'FF':
                y_subtype[idx] = 0
            elif row['shock_type'] == 'FR':
                y_subtype[idx] = 1

    # 5-Fold Stratified CV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros((len(df_eval), 3), dtype=float)

    for fold, (train_idx, val_idx) in enumerate(cv.split(df_eval, y_coarse), 1):
        model = RecallOptimizedSolarWindBaseline(random_state=42 + fold)
        model.fit(df_eval.iloc[train_idx], y_coarse[train_idx], y_subtype[train_idx])
        oof_probs[val_idx] = model.predict_coarse_proba(df_eval.iloc[val_idx])

    # Сетка поиска оптимального порога для максимизации Recall при удержании Precision >= 0.70
    best_th_event = 0.5
    best_th_sir = 0.5
    best_target_score = 0.0

    print("\n--- Grid Search on Out-of-Fold Probas for Optimal Event/SIR Thresholds ---")
    p_bg = oof_probs[:, 0]
    p_sir = oof_probs[:, 1]
    p_cme = oof_probs[:, 2]
    p_event = p_sir + p_cme

    threshold_results = []
    for th_ev in np.linspace(0.20, 0.45, 6):
        for th_s in np.linspace(0.25, 0.45, 5):
            preds = np.zeros(len(df_eval), dtype=int)
            is_ev = p_event >= th_ev
            ratio_s = p_sir / (p_event + 1e-8)
            is_sir = is_ev & (ratio_s >= th_s)
            is_cme = is_ev & (~is_sir)
            preds[is_sir] = 1
            preds[is_cme] = 2

            rep = classification_report(y_coarse, preds, target_names=['background', 'SIR_CIR', 'CME_ICME'], output_dict=True)
            sir_rec = rep['SIR_CIR']['recall']
            cme_rec = rep['CME_ICME']['recall']
            bg_prec = rep['background']['precision']
            macro_f1 = f1_score(y_coarse, preds, average='macro')
            bal_acc = balanced_accuracy_score(y_coarse, preds)

            # Целевая функция: средний Recall событий (SIR + CME) с контролем точности фона
            score = (sir_rec * 1.5 + cme_rec) / 2.5
            threshold_results.append({
                'theta_event': th_ev, 'theta_sir': th_s,
                'SIR_Recall': sir_rec, 'CME_Recall': cme_rec,
                'Background_Precision': bg_prec, 'Macro_F1': macro_f1,
                'Balanced_Acc': bal_acc
            })

            if score > best_target_score and bg_prec >= 0.85:
                best_target_score = score
                best_th_event = th_ev
                best_th_sir = th_s

    res_th_df = pd.DataFrame(threshold_results)
    print(f"Optimal Thresholds Selected: theta_event = {best_th_event:.2f}, theta_sir = {best_th_sir:.2f}")

    # Финальные предсказания с подобранными порогами
    final_preds = np.zeros(len(df_eval), dtype=int)
    is_ev = p_event >= best_th_event
    ratio_s = p_sir / (p_event + 1e-8)
    is_sir = is_ev & (ratio_s >= best_th_sir)
    is_cme = is_ev & (~is_sir)
    final_preds[is_sir] = 1
    final_preds[is_cme] = 2

    class_names = ['background', 'SIR_CIR', 'CME_ICME']
    final_report = classification_report(y_coarse, final_preds, target_names=class_names)
    final_dict = classification_report(y_coarse, final_preds, target_names=class_names, output_dict=True)
    final_cm = confusion_matrix(y_coarse, final_preds)
    final_bal_acc = balanced_accuracy_score(y_coarse, final_preds)
    final_macro_f1 = f1_score(y_coarse, final_preds, average='macro')

    print("\n" + "="*55)
    print("      ИТОГОВЫЙ ОТЧЕТ ПОСЛЕ ОПТИМИЗАЦИИ RECALL")
    print("="*55)
    print(f"Balanced Accuracy: {final_bal_acc:.4f} (было 0.6499)")
    print(f"Macro F1-Score:    {final_macro_f1:.4f} (было 0.6641)")
    print("\nClassification Report:")
    print(final_report)

    print("Confusion Matrix:")
    final_cm_df = pd.DataFrame(final_cm, index=[f'GT_{c}' for c in class_names], columns=[f'Pred_{c}' for c in class_names])
    print(final_cm_df)

    # Сохранение новой матрицы ошибок
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(final_cm, cmap='Greens', interpolation='nearest')
    plt.colorbar(im)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f'{final_cm[i, j]}', ha='center', va='center',
                    color='white' if final_cm[i, j] > final_cm.max()/2 else 'black', fontweight='bold')
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('Ground Truth Label')
    ax.set_title(f'Optimized Confusion Matrix (th_ev={best_th_event:.2f}, th_sir={best_th_sir:.2f})')
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / 'optimized_confusion_matrix.png', dpi=150)
    plt.close()

    # Сохранение сравнения в JSON
    comparison_summary = {
        'optimal_theta_event': best_th_event,
        'optimal_theta_sir': best_th_sir,
        'balanced_accuracy_before': 0.6499,
        'balanced_accuracy_after': final_bal_acc,
        'sir_recall_before': 0.34,
        'sir_recall_after': final_dict['SIR_CIR']['recall'],
        'cme_recall_before': 0.71,
        'cme_recall_after': final_dict['CME_ICME']['recall'],
        'background_recall_after': final_dict['background']['recall'],
        'macro_f1_after': final_macro_f1
    }
    pd.Series(comparison_summary).to_json(REPORTS_DIR / 'recall_boost_summary.json', indent=2)
    print(f"\nSaved optimized results to {REPORTS_DIR / 'recall_boost_summary.json'}")


if __name__ == '__main__':
    run_recall_boost()

