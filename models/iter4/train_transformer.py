"""Пайплайн обучения и оценки Router-Guided Transformer (iter4).

1. Подготовка датасета [2535 событий, 150 точек шагом 2 мин = 300 минут окна]:
   - Каналы: B, Bx, By, Bz, V, Vx, Vy, Vz, Np, Tp
   - Нормализация RobustScaler (медиана и квантили по фону)
2. Стратифицированная 5-Fold Cross-Validation.
3. Обучение с Weighted CrossEntropyLoss (усиление SIR в 3.5x для максимизации Recall).
4. Оценка Coarse Recall, Precision, Macro F1, Balanced Accuracy.
5. Проверка Subtype Head (FF vs FR) на обнаруженных SIR.
6. Сохранение метрик и сравнение с предыдущими бейзлайнами.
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

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, f1_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eda.decompositions import fill_linear
from iter4.transformer_model import RouterGuidedSolarTransformer

CACHE_DIR = ROOT / 'eda/cache'
REPORTS_DIR = ROOT / 'iter4/reports'
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def prepare_tensor_data(stride_min: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Подготавливает тензоры формы [N=2535, T=150, C=10]."""
    windows_file = CACHE_DIR / 'windows_v1.npz'
    meta_file = CACHE_DIR / 'windows_v1_meta.csv'
    shocks_meta_file = CACHE_DIR / 'shocks_v1_meta.csv'

    data = np.load(windows_file)
    X_raw = data['X']  # [N, 2161, 10]
    minutes = data['minutes']
    meta = pd.read_csv(meta_file)
    shocks_meta = pd.read_csv(shocks_meta_file)

    # Окно: -120 .. +180 минут (300 минут наблюдения, детекция в пределах 3ч)
    keep_mask = (minutes >= -120) & (minutes <= 180)
    sub_min = minutes[keep_mask]
    
    # Ресэмплинг с шагом stride_min (2 минуты -> 151 точка)
    step_idx = np.arange(0, len(sub_min), stride_min)
    
    X_processed = np.zeros((len(meta), len(step_idx), X_raw.shape[2]), dtype=np.float32)
    
    for i in range(len(meta)):
        win = X_raw[i, keep_mask, :]
        for c in range(X_raw.shape[2]):
            s = fill_linear(win[:, c], max_gap=20)
            m = np.nanmedian(s)
            s_clean = np.nan_to_num(s, nan=m if np.isfinite(m) else 0.0)
            X_processed[i, :, c] = s_clean[step_idx]

    # Нормализация признаков по компонентам
    for c in range(X_processed.shape[2]):
        med = np.median(X_processed[:, :, c])
        iqr = np.percentile(X_processed[:, :, c], 75) - np.percentile(X_processed[:, :, c], 25)
        if iqr < 1e-4:
            iqr = 1.0
        X_processed[:, :, c] = (X_processed[:, :, c] - med) / iqr

    label_map = {'background': 0, 'SIR_CIR': 1, 'CME_ICME': 2}
    y_coarse = meta['coarse_label'].map(label_map).values

    y_subtype = np.full(len(meta), -1, dtype=int)
    sir_shocks = shocks_meta[shocks_meta['coarse_label'] == 'SIR_CIR']
    for _, row in sir_shocks.iterrows():
        matches = meta[meta['event_id'] == row['source_event_id']]
        if not matches.empty:
            idx = matches.index[0]
            if row['shock_type'] == 'FF':
                y_subtype[idx] = 0
            elif row['shock_type'] == 'FR':
                y_subtype[idx] = 1

    return X_processed, y_coarse, y_subtype


def train_eval_transformer():
    print(f"--- Training Router-Guided Transformer on {DEVICE} ---")
    X, y_coarse, y_subtype = prepare_tensor_data(stride_min=2)
    print(f"Dataset tensor shape: {X.shape}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    oof_probs = np.zeros((len(X), 3), dtype=np.float32)
    oof_subtype_preds = np.full(len(X), None, dtype=object)

    # Веса для максимизации Recall: SIR весит в 3.5x больше, CME в 2.0x
    class_weights = torch.tensor([1.0, 3.5, 2.0], dtype=torch.float32).to(DEVICE)
    criterion_coarse = nn.CrossEntropyLoss(weight=class_weights)
    criterion_subtype = nn.CrossEntropyLoss()

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y_coarse), 1):
        print(f"\nFold {fold} / 5...")
        
        train_X, val_X = torch.tensor(X[train_idx], dtype=torch.float32), torch.tensor(X[val_idx], dtype=torch.float32)
        train_y, val_y = torch.tensor(y_coarse[train_idx], dtype=torch.long), torch.tensor(y_coarse[val_idx], dtype=torch.long)
        train_sub, val_sub = torch.tensor(y_subtype[train_idx], dtype=torch.long), torch.tensor(y_subtype[val_idx], dtype=torch.long)

        train_loader = DataLoader(TensorDataset(train_X, train_y, train_sub), batch_size=64, shuffle=True)
        val_loader = DataLoader(TensorDataset(val_X, val_y, val_sub), batch_size=128, shuffle=False)

        model = RouterGuidedSolarTransformer(
            in_channels=10,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            d_router=32,
            dropout=0.15,
            num_classes=3
        ).to(DEVICE)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)

        # Обучение (15 эпох на фолд для высокой скорости и защиты от переобучения)
        for epoch in range(15):
            model.train()
            for bx, by, bsub in train_loader:
                bx, by, bsub = bx.to(DEVICE), by.to(DEVICE), bsub.to(DEVICE)
                optimizer.zero_grad()
                logits_c, logits_s, _ = model(bx)
                
                loss_c = criterion_coarse(logits_c, by)
                
                # Subtype loss только на известных SIR FF/FR
                sub_mask = bsub >= 0
                if sub_mask.sum() > 0:
                    loss_s = criterion_subtype(logits_s[sub_mask], bsub[sub_mask])
                    loss = loss_c + 0.5 * loss_s
                else:
                    loss = loss_c

                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

        # Валидация
        model.eval()
        fold_probs = []
        fold_subtypes = []
        with torch.no_grad():
            for bx, by, bsub in val_loader:
                bx = bx.to(DEVICE)
                logits_c, logits_s, _ = model(bx)
                probs = F.softmax(logits_c, dim=-1).cpu().numpy()
                fold_probs.append(probs)
                
                sub_p = torch.argmax(logits_s, dim=-1).cpu().numpy()
                fold_subtypes.append(sub_p)

        oof_probs[val_idx] = np.concatenate(fold_probs, axis=0)
        sub_preds_flat = np.concatenate(fold_subtypes, axis=0)
        oof_subtype_preds[val_idx] = np.where(sub_preds_flat == 0, 'FF', 'FR')

    # Применение адаптивных порогов для максимизации Recall
    p_bg = oof_probs[:, 0]
    p_sir = oof_probs[:, 1]
    p_cme = oof_probs[:, 2]
    p_event = p_sir + p_cme

    th_event = 0.22
    th_sir = 0.30

    preds = np.zeros(len(X), dtype=int)
    is_ev = p_event >= th_event
    ratio_s = p_sir / (p_event + 1e-8)
    is_sir = is_ev & (ratio_s >= th_sir)
    is_cme = is_ev & (~is_sir)
    preds[is_sir] = 1
    preds[is_cme] = 2

    class_names = ['background', 'SIR_CIR', 'CME_ICME']
    report = classification_report(y_coarse, preds, target_names=class_names)
    rep_dict = classification_report(y_coarse, preds, target_names=class_names, output_dict=True)
    cm = confusion_matrix(y_coarse, preds)
    macro_f1 = f1_score(y_coarse, preds, average='macro')
    bal_acc = balanced_accuracy_score(y_coarse, preds)

    print("\n" + "="*55)
    print("      РЕЗУЛЬТАТЫ ROUTER-GUIDED TRANSFORMER (ITER4)")
    print("="*55)
    print(f"Balanced Accuracy: {bal_acc:.4f}")
    print(f"Macro F1-Score:    {macro_f1:.4f}")
    print("\nClassification Report:")
    print(report)

    print("Confusion Matrix:")
    cm_df = pd.DataFrame(cm, index=[f'GT_{c}' for c in class_names], columns=[f'Pred_{c}' for c in class_names])
    print(cm_df)

    # Проверка FF / FR
    sub_mask = y_subtype >= 0
    if sub_mask.sum() > 0:
        gt_sub = np.where(y_subtype[sub_mask] == 0, 'FF', 'FR')
        pred_sub = oof_subtype_preds[sub_mask]
        sub_acc = (gt_sub == pred_sub).mean()
        print(f"\nSIR Subtype (FF vs FR) Accuracy: {sub_acc:.4f} ({len(gt_sub)} events)")
    else:
        sub_acc = np.nan

    # Сохранение матрицы ошибок
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap='Purples', interpolation='nearest')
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
    ax.set_title('Transformer with Router Embedding Confusion Matrix')
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / 'transformer_confusion_matrix.png', dpi=150)
    plt.close()

    # Сохранение в JSON
    summary = {
        'model_architecture': 'RouterGuidedSolarTransformer',
        'balanced_accuracy': bal_acc,
        'macro_f1': macro_f1,
        'sir_recall': rep_dict['SIR_CIR']['recall'],
        'cme_recall': rep_dict['CME_ICME']['recall'],
        'background_recall': rep_dict['background']['recall'],
        'sir_precision': rep_dict['SIR_CIR']['precision'],
        'cme_precision': rep_dict['CME_ICME']['precision'],
        'background_precision': rep_dict['background']['precision'],
        'subtype_accuracy': sub_acc
    }
    pd.Series(summary).to_json(REPORTS_DIR / 'transformer_metrics.json', indent=2)
    print(f"\nSaved metrics to {REPORTS_DIR / 'transformer_metrics.json'}")


if __name__ == '__main__':
    train_eval_transformer()
