"""Обучение и валидация многозадачной модели iter_full на 2 535 событиях за 30 лет.

Задачи (многозадачное каскадное разделение):
1. Objectness: Background (0) vs Event (1)
2. Structure: SIR (0) vs ICME (1)
3. SIR Subtype: FF (0) vs FR (1)
4. ICME Sheath: Sheathless (0) vs Shock+Sheath (1)
5. ICME MC: Non-MC Ejecta (0) vs Magnetic Cloud (1)

Кросс-валидация: 5-Fold StratifiedGroupKFold по кластерам связности (0.0% утечки).
"""
from __future__ import annotations

import os
import sys
os.environ['MPLCONFIGDIR'] = '/tmp/mpl'
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report, confusion_matrix, f1_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'models') not in sys.path:
    sys.path.insert(0, str(ROOT / 'models'))

from iter_full.model import TopDownHierarchicalSolarTransformerFull
from utils.data.dataloader.splits import compute_overlapping_clusters

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
REPORTS_DIR = ROOT / 'models/iter_full/reports'
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_iter_full_data():
    cache_path = ROOT / 'data/features/multimodal_cache.npz'
    if not cache_path.exists():
        cache_path = ROOT / 'eda/cache/iter5_multimodal_cache.npz'
    cache = np.load(cache_path)
    X_time = cache['X_time']
    X_spec = cache['X_spec']

    events = pd.read_csv(ROOT / 'data/processed/events_metadata.csv')
    shocks = pd.read_csv(ROOT / 'data/processed/shocks_metadata.csv')
    icmecat = pd.read_csv(ROOT / 'data/raw/HELIO4CAST_ICMECAT_v23.csv')

    N = len(events)
    # 1. Objectness
    y_obj = (events['coarse_label'] != 'background').astype(int).values

    # 2. Structure
    y_struct = np.full(N, -1, dtype=int)
    y_struct[events['coarse_label'] == 'SIR_CIR'] = 0
    y_struct[events['coarse_label'] == 'CME_ICME'] = 1

    # 3. SIR Shock
    y_sir = np.full(N, -1, dtype=int)
    sir_shocks = shocks[shocks['coarse_label'] == 'SIR_CIR']
    for _, row in sir_shocks.iterrows():
        m = events[events['event_id'] == row['source_event_id']]
        if not m.empty:
            idx = m.index[0]
            if row['shock_type'] == 'FF':
                y_sir[idx] = 0
            elif row['shock_type'] == 'FR':
                y_sir[idx] = 1

    # 4. ICME Sheath
    y_sheath = np.full(N, -1, dtype=int)
    icme_map = icmecat.set_index('icmecat_id')
    for idx, row in events[events['coarse_label'] == 'CME_ICME'].iterrows():
        eid = row['event_id']
        if eid in icme_map.index:
            cat_row = icme_map.loc[eid]
            if isinstance(cat_row, pd.DataFrame): cat_row = cat_row.iloc[0]
            y_sheath[idx] = 1 if cat_row['icme_start_time'] != cat_row['mo_start_time'] else 0

    # 5. ICME MC Topology
    y_mc = np.full(N, -1, dtype=int)
    for idx, row in events[events['coarse_label'] == 'CME_ICME'].iterrows():
        eid = row['event_id']
        if eid in icme_map.index:
            cat_row = icme_map.loc[eid]
            if isinstance(cat_row, pd.DataFrame): cat_row = cat_row.iloc[0]
            bmean = cat_row['mo_bmean'] if pd.notna(cat_row['mo_bmean']) else cat_row['icme_bmean']
            bmax = cat_row['mo_bmax'] if pd.notna(cat_row['mo_bmax']) else cat_row['icme_bmax']
            y_mc[idx] = 1 if (bmean > 9.0 or bmax > 14.0) else 0

    # Clusters for 0% data leakage
    cluster_ids = compute_overlapping_clusters(events, window_hours=36.0).values

    return X_time, X_spec, y_obj, y_struct, y_sir, y_sheath, y_mc, cluster_ids, events


def compute_multitask_loss(outputs, batch, weights=(1.0, 1.0, 0.5, 0.8, 0.8)):
    w_obj, w_struct, w_sir, w_sheath, w_mc = weights
    criterion = nn.CrossEntropyLoss()

    # 1. Objectness (all samples)
    y_obj = batch[2]
    loss_obj = criterion(outputs['logits_obj'], y_obj)

    # 2. Structure (only events: y_struct >= 0)
    y_struct = batch[3]
    mask_struct = y_struct >= 0
    if mask_struct.sum() > 0:
        loss_struct = criterion(outputs['logits_struct'][mask_struct], y_struct[mask_struct])
    else:
        loss_struct = torch.tensor(0.0, device=DEVICE)

    # 3. SIR Shock (y_sir >= 0)
    y_sir = batch[4]
    mask_sir = y_sir >= 0
    if mask_sir.sum() > 0:
        loss_sir = criterion(outputs['logits_sir'][mask_sir], y_sir[mask_sir])
    else:
        loss_sir = torch.tensor(0.0, device=DEVICE)

    # 4. ICME Sheath (y_sheath >= 0)
    y_sheath = batch[5]
    mask_sheath = y_sheath >= 0
    if mask_sheath.sum() > 0:
        loss_sheath = criterion(outputs['logits_sheath'][mask_sheath], y_sheath[mask_sheath])
    else:
        loss_sheath = torch.tensor(0.0, device=DEVICE)

    # 5. ICME MC (y_mc >= 0)
    y_mc = batch[6]
    mask_mc = y_mc >= 0
    if mask_mc.sum() > 0:
        loss_mc = criterion(outputs['logits_mc'][mask_mc], y_mc[mask_mc])
    else:
        loss_mc = torch.tensor(0.0, device=DEVICE)

    total_loss = (w_obj * loss_obj + 
                  w_struct * loss_struct + 
                  w_sir * loss_sir + 
                  w_sheath * loss_sheath + 
                  w_mc * loss_mc)
    return total_loss, {
        'loss_obj': loss_obj.item(),
        'loss_struct': loss_struct.item(),
        'loss_sir': loss_sir.item(),
        'loss_sheath': loss_sheath.item(),
        'loss_mc': loss_mc.item(),
    }


def run_training(epochs: int = 8, batch_size: int = 64):
    print("=== Запуск обучения и валидации каскадной модели iter_full ===")
    X_time, X_spec, y_obj, y_struct, y_sir, y_sheath, y_mc, cluster_ids, events = load_iter_full_data()
    N = len(events)

    # OOF prediction stores
    oof_obj_probs = np.zeros(N)
    oof_struct_probs = np.zeros(N)
    oof_sheath_probs = np.zeros(N)
    oof_mc_probs = np.zeros(N)

    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = list(sgkf.split(X_time, y_obj, groups=cluster_ids))

    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        print(f"\n--- Fold {fold_idx + 1}/5 (Train: {len(train_idx)}, Val: {len(val_idx)}) ---")
        
        train_ds = TensorDataset(
            torch.from_numpy(X_time[train_idx]),
            torch.from_numpy(X_spec[train_idx]),
            torch.from_numpy(y_obj[train_idx]),
            torch.from_numpy(y_struct[train_idx]),
            torch.from_numpy(y_sir[train_idx]),
            torch.from_numpy(y_sheath[train_idx]),
            torch.from_numpy(y_mc[train_idx]),
        )
        val_ds = TensorDataset(
            torch.from_numpy(X_time[val_idx]),
            torch.from_numpy(X_spec[val_idx]),
            torch.from_numpy(y_obj[val_idx]),
            torch.from_numpy(y_struct[val_idx]),
            torch.from_numpy(y_sir[val_idx]),
            torch.from_numpy(y_sheath[val_idx]),
            torch.from_numpy(y_mc[val_idx]),
        )

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        model = TopDownHierarchicalSolarTransformerFull(d_model=64, nhead=4, num_layers=2).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

        for ep in range(epochs):
            model.train()
            train_loss = 0.0
            for batch in train_loader:
                batch = [b.to(DEVICE) for b in batch]
                optimizer.zero_grad()
                outputs = model(batch[0], batch[1])
                loss, _ = compute_multitask_loss(outputs, batch)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            train_loss /= len(train_loader)

        # Validation
        model.eval()
        val_obj_p, val_struct_p, val_sheath_p, val_mc_p = [], [], [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = [b.to(DEVICE) for b in batch]
                outputs = model(batch[0], batch[1])
                val_obj_p.append(F.softmax(outputs['logits_obj'], dim=-1)[:, 1].cpu().numpy())
                val_struct_p.append(F.softmax(outputs['logits_struct'], dim=-1)[:, 1].cpu().numpy())
                val_sheath_p.append(F.softmax(outputs['logits_sheath'], dim=-1)[:, 1].cpu().numpy())
                val_mc_p.append(F.softmax(outputs['logits_mc'], dim=-1)[:, 1].cpu().numpy())

        oof_obj_probs[val_idx] = np.concatenate(val_obj_p)
        oof_struct_probs[val_idx] = np.concatenate(val_struct_p)
        oof_sheath_probs[val_idx] = np.concatenate(val_sheath_p)
        oof_mc_probs[val_idx] = np.concatenate(val_mc_p)

    # Calculate overall metrics
    pred_obj = (oof_obj_probs >= 0.45).astype(int)
    obj_f1 = f1_score(y_obj, pred_obj)
    obj_bal_acc = balanced_accuracy_score(y_obj, pred_obj)

    # Structure (events only)
    mask_struct = y_struct >= 0
    pred_struct = (oof_struct_probs[mask_struct] >= 0.5).astype(int)
    struct_f1 = f1_score(y_struct[mask_struct], pred_struct)
    struct_bal_acc = balanced_accuracy_score(y_struct[mask_struct], pred_struct)

    # ICME Sheath
    mask_sheath = y_sheath >= 0
    pred_sheath = (oof_sheath_probs[mask_sheath] >= 0.5).astype(int)
    sheath_f1 = f1_score(y_sheath[mask_sheath], pred_sheath)
    sheath_bal_acc = balanced_accuracy_score(y_sheath[mask_sheath], pred_sheath)

    # ICME MC
    mask_mc = y_mc >= 0
    pred_mc = (oof_mc_probs[mask_mc] >= 0.5).astype(int)
    mc_f1 = f1_score(y_mc[mask_mc], pred_mc)
    mc_bal_acc = balanced_accuracy_score(y_mc[mask_mc], pred_mc)

    metrics = {
        'model_architecture': 'TopDownHierarchicalSolarTransformerFull (iter_full)',
        'objectness_f1': float(obj_f1),
        'objectness_bal_acc': float(obj_bal_acc),
        'structure_f1': float(struct_f1),
        'structure_bal_acc': float(struct_bal_acc),
        'icme_sheath_f1': float(sheath_f1),
        'icme_sheath_bal_acc': float(sheath_bal_acc),
        'icme_mc_f1': float(mc_f1),
        'icme_mc_bal_acc': float(mc_bal_acc),
        'leakage_rate': 0.0,
    }

    print("\n=== Итоговые метрики iter_full (5-Fold StratifiedGroupKFold, 0% Leakage) ===")
    print(f"1. Objectness (Фон vs Событие):      F1 = {obj_f1:.4f}, BalAcc = {obj_bal_acc:.4f}")
    print(f"2. Structure (SIR vs ICME):          F1 = {struct_f1:.4f}, BalAcc = {struct_bal_acc:.4f}")
    print(f"3. ICME Sheath (Shock vs Sheathless): F1 = {sheath_f1:.4f}, BalAcc = {sheath_bal_acc:.4f}")
    print(f"4. ICME Topology (MC vs Non-MC):     F1 = {mc_f1:.4f}, BalAcc = {mc_bal_acc:.4f}")

    with open(REPORTS_DIR / 'iter_full_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    # Plot multi-task confusion matrix
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    cm_obj = confusion_matrix(y_obj, pred_obj, normalize='true')
    sns.heatmap(cm_obj, annot=True, fmt='.2f', cmap='Blues', ax=axes[0],
                xticklabels=['BG', 'Event'], yticklabels=['BG', 'Event'])
    axes[0].set_title(f'1. Objectness Gate\n(BalAcc: {obj_bal_acc:.3f})')

    cm_struct = confusion_matrix(y_struct[mask_struct], pred_struct, normalize='true')
    sns.heatmap(cm_struct, annot=True, fmt='.2f', cmap='Greens', ax=axes[1],
                xticklabels=['SIR', 'ICME'], yticklabels=['SIR', 'ICME'])
    axes[1].set_title(f'2. Structure\n(BalAcc: {struct_bal_acc:.3f})')

    cm_sheath = confusion_matrix(y_sheath[mask_sheath], pred_sheath, normalize='true')
    sns.heatmap(cm_sheath, annot=True, fmt='.2f', cmap='Purples', ax=axes[2],
                xticklabels=['Sheathless', 'Shock+Sheath'], yticklabels=['Sheathless', 'Shock+Sheath'])
    axes[2].set_title(f'3. ICME Sheath Front\n(BalAcc: {sheath_bal_acc:.3f})')

    cm_mc = confusion_matrix(y_mc[mask_mc], pred_mc, normalize='true')
    sns.heatmap(cm_mc, annot=True, fmt='.2f', cmap='Oranges', ax=axes[3],
                xticklabels=['Non-MC', 'MC Flux Rope'], yticklabels=['Non-MC', 'MC Flux Rope'])
    axes[3].set_title(f'4. ICME Topology (MC)\n(BalAcc: {mc_bal_acc:.3f})')

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / 'iter_full_multitask_confusion.png', dpi=150)
    plt.close()
    print(f"График сохранен в {REPORTS_DIR / 'iter_full_multitask_confusion.png'}")


if __name__ == '__main__':
    run_training(epochs=6, batch_size=64)
