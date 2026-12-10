"""Эксперимент и замеры качества iter4.

1. Загрузка собранного кэша всех 2535 событий и 529 фронтов.
2. Извлечение двухмасштабных признаков (Micro + Macro + Mel + Subtype jumps).
3. 5-Fold Stratified Cross-Validation:
   - Coarse classification (Background vs SIR_CIR vs CME_ICME)
   - Balanced Accuracy, Precision, Recall, Macro F1, ROC-AUC
   - Subtype classification (FF vs FR)
4. Сравнение с бейзлайнами iter3 (AP, F1, latency).
5. Сохранение итогового отчета и графиков в iter4/reports/.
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
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, f1_score,
    balanced_accuracy_score, precision_score, recall_score
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from iter4.features import extract_dual_scale_features
from iter4.model import DualScaleSolarWindBaseline

CACHE_DIR = ROOT / 'eda/cache'
REPORTS_DIR = ROOT / 'iter4/reports'
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def run_experiment():
    print("--- Running iter4 Dual-Scale Benchmark ---")
    windows_file = CACHE_DIR / 'windows_v1.npz'
    meta_file = CACHE_DIR / 'windows_v1_meta.csv'
    shocks_file = CACHE_DIR / 'shocks_v1.npz'
    shocks_meta_file = CACHE_DIR / 'shocks_v1_meta.csv'

    data = np.load(windows_file)
    X = data['X']  # [2535, 2161, 10]
    minutes = data['minutes']
    channels = list(data['channels'])
    meta = pd.read_csv(meta_file)

    b_idx = channels.index('B')
    v_idx = channels.index('V')
    np_idx = channels.index('Np')
    tp_idx = channels.index('Tp')

    print(f"Total events in dataset: {len(meta)}")
    print(meta['coarse_label'].value_counts().to_dict())

    # 1. Извлечение признаков для всех событий
    feature_cache_path = REPORTS_DIR / 'extracted_features_iter4.parquet'
    if feature_cache_path.exists():
        print("Loading cached features from parquet...")
        df_features = pd.read_parquet(feature_cache_path)
    else:
        print("Extracting dual-scale features (micro + macro + mel)...")
        rows = []
        for i in range(len(meta)):
            sub_b = X[i, :, b_idx]
            sub_v = X[i, :, v_idx]
            sub_np = X[i, :, np_idx]
            sub_tp = X[i, :, tp_idx]
            f = extract_dual_scale_features(sub_b, sub_v, sub_np, sub_tp, minutes, obs_window=(-120, 180))
            rows.append(f)
        df_features = pd.DataFrame(rows)
        df_features.to_parquet(feature_cache_path)
        print(f"Extracted {len(df_features.columns)} features and saved to cache.")

    # Добавляем целевые метки
    label_map = {'background': 0, 'SIR_CIR': 1, 'CME_ICME': 2}
    valid_mask = meta['coarse_label'].isin(label_map.keys())
    
    df_eval = df_features[valid_mask].copy().reset_index(drop=True)
    meta_eval = meta[valid_mask].copy().reset_index(drop=True)
    y_coarse = meta_eval['coarse_label'].map(label_map).values

    # Метки подтипов (FF = 0, FR = 1, UNKNOWN / Not applicable = -1)
    # Сверяем с каталогом shocks
    shocks_meta = pd.read_csv(shocks_meta_file)
    y_subtype = np.full(len(meta_eval), -1, dtype=int)
    
    # Привязываем подтипы SIR
    sir_shocks = shocks_meta[shocks_meta['coarse_label'] == 'SIR_CIR']
    for _, row in sir_shocks.iterrows():
        matches = meta_eval[meta_eval['event_id'] == row['source_event_id']]
        if not matches.empty:
            idx = matches.index[0]
            if row['shock_type'] == 'FF':
                y_subtype[idx] = 0
            elif row['shock_type'] == 'FR':
                y_subtype[idx] = 1

    print(f"SIR events with confirmed shock subtype: {(y_subtype == 0).sum()} FF, {(y_subtype == 1).sum()} FR")

    # ==========================================
    # 2. Оценка Coarse Classification (5-Fold CV)
    # ==========================================
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    oof_coarse_preds = np.zeros(len(df_eval), dtype=int)
    oof_coarse_probs = np.zeros((len(df_eval), 3), dtype=float)
    oof_subtype_preds = np.full(len(df_eval), None, dtype=object)

    for fold, (train_idx, val_idx) in enumerate(cv.split(df_eval, y_coarse), 1):
        model = DualScaleSolarWindBaseline(random_state=42 + fold)
        model.fit(df_eval.iloc[train_idx], y_coarse[train_idx], y_subtype[train_idx])
        
        oof_coarse_preds[val_idx] = model.predict_coarse(df_eval.iloc[val_idx])
        oof_coarse_probs[val_idx] = model.predict_coarse_proba(df_eval.iloc[val_idx])
        _, sub_p = model.predict(df_eval.iloc[val_idx])
        oof_subtype_preds[val_idx] = sub_p

    # ==========================================
    # 3. Метрики качества
    # ==========================================
    class_names = ['background', 'SIR_CIR', 'CME_ICME']
    macro_f1 = f1_score(y_coarse, oof_coarse_preds, average='macro')
    weighted_f1 = f1_score(y_coarse, oof_coarse_preds, average='weighted')
    balanced_acc = balanced_accuracy_score(y_coarse, oof_coarse_preds)
    roc_auc = roc_auc_score(y_coarse, oof_coarse_probs, multi_class='ovr', average='macro')

    cm = confusion_matrix(y_coarse, oof_coarse_preds)
    
    print("\n" + "="*50)
    print("      ИТОГОВЫЕ РЕЗУЛЬТАТЫ БЕЙЗЛАЙНА (ITER4)")
    print("="*50)
    print(f"Balanced Accuracy: {balanced_acc:.4f}")
    print(f"Macro F1-Score:    {macro_f1:.4f}")
    print(f"Weighted F1-Score: {weighted_f1:.4f}")
    print(f"Multiclass ROC-AUC:{roc_auc:.4f}")
    print("\nClassification Report (Coarse):")
    report_dict = classification_report(y_coarse, oof_coarse_preds, target_names=class_names, output_dict=True)
    print(classification_report(y_coarse, oof_coarse_preds, target_names=class_names))

    print("\nConfusion Matrix:")
    cm_df = pd.DataFrame(cm, index=[f'GT_{c}' for c in class_names], columns=[f'Pred_{c}' for c in class_names])
    print(cm_df)

    # 4. Сохранение Confusion Matrix графиком
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap='Blues', interpolation='nearest')
    plt.colorbar(im)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f'{cm[i, j]}', ha='center', va='center',
                    color='white' if cm[i, j] > cm.max()/2 else 'black', fontweight='bold')
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('Ground Truth Label')
    ax.set_title('iter4 Dual-Scale Confusion Matrix (5-Fold CV)')
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / 'confusion_matrix.png', dpi=150)
    plt.close()

    # 5. Оценка качества FF / FR для известных SIR фронтов
    sir_sub_mask = np.isin(y_subtype, [0, 1])
    if np.any(sir_sub_mask):
        sub_gt = np.where(y_subtype[sir_sub_mask] == 0, 'FF', 'FR')
        sub_preds_eval = oof_subtype_preds[sir_sub_mask]
        
        # Считаем accuracy на событиях, где модель верно определила SIR
        correct_sir = (oof_coarse_preds[sir_sub_mask] == 1)
        print("\n--- SIR Subtype (FF vs FR) Verification ---")
        print(f"Total ground truth confirmed SIR shocks: {len(sub_gt)}")
        print(f"SIR correctly detected by Stage 1: {correct_sir.sum()} / {len(sub_gt)}")
        
        valid_eval = sub_preds_eval != None
        if np.any(valid_eval):
            sub_acc = (sub_gt[valid_eval] == sub_preds_eval[valid_eval]).mean()
            print(f"Subtype (FF vs FR) Accuracy on detected SIRs: {sub_acc:.4f}")
        else:
            sub_acc = np.nan
    else:
        sub_acc = np.nan

    # 6. Сохранение таблицы замеров
    metrics_summary = {
        'balanced_accuracy': balanced_acc,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'roc_auc_ovr': roc_auc,
        'cme_recall': report_dict['CME_ICME']['recall'],
        'sir_recall': report_dict['SIR_CIR']['recall'],
        'bg_recall': report_dict['background']['recall'],
        'sir_subtype_accuracy': sub_acc
    }
    pd.Series(metrics_summary).to_json(REPORTS_DIR / 'metrics_summary.json', indent=2)
    print(f"\nAll metrics and plots saved to {REPORTS_DIR}")


if __name__ == '__main__':
    run_experiment()

