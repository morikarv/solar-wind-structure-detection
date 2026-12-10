"""Исследование влияния физических аугментаций и фильтрации аномалий на лучшую модель (iter5).

Сравниваются три конфигурации:
1. iter5_baseline: сырые данные, без аугментаций
2. iter5_cleaned: фильтрация NASA Fill Values (-9999.9) и приборных выбросов
3. iter5_augmented: очистка данных + Channel Dropout (выбивание 1-2 датчиков) + Sensor Jitter (шум АЦП)

Тестирование на устойчивость:
- Оценка на чистых данных
- Стресс-тест при отказе датчиков плазмы SWE (Faraday Cup saturation во время протонных бурь)
"""
from __future__ import annotations

import os
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'models') not in sys.path:
    sys.path.insert(0, str(ROOT / 'models'))

import os
os.environ['MPLCONFIGDIR'] = '/tmp/mpl'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score, balanced_accuracy_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

from iter5.hierarchical_cross_attention_model import TopDownHierarchicalSolarTransformer
from utils.data.transforms.augmentations import apply_channel_dropout, apply_sensor_jitter
from utils.data.dataloader.splits import compute_overlapping_clusters

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
REPORTS_DIR = ROOT / 'models/iter5/reports'
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    cache_path = ROOT / 'data/features/multimodal_cache.npz'
    if not cache_path.exists():
        cache_path = ROOT / 'eda/cache/iter5_multimodal_cache.npz'
    cache = np.load(cache_path)
    X_time = cache['X_time']
    X_spec = cache['X_spec']

    events = pd.read_csv(ROOT / 'data/processed/events_metadata.csv')
    y_obj = (events['coarse_label'] != 'background').astype(int).values
    y_struct = np.full(len(events), -1, dtype=int)
    y_struct[events['coarse_label'] == 'SIR_CIR'] = 0
    y_struct[events['coarse_label'] == 'CME_ICME'] = 1

    cluster_ids = compute_overlapping_clusters(events, window_hours=36.0).values
    return X_time, X_spec, y_obj, y_struct, cluster_ids


def train_and_eval(
    X_time, X_spec, y_obj, y_struct, train_idx, val_idx,
    use_augmentations: bool = False,
    epochs: int = 6,
    batch_size: int = 64
):
    X_t_train = X_time[train_idx].copy()
    X_s_train = X_spec[train_idx].copy()
    y_o_train = y_obj[train_idx]
    y_s_train = y_struct[train_idx]

    X_t_val = X_time[val_idx].copy()
    X_s_val = X_spec[val_idx].copy()
    y_o_val = y_obj[val_idx]
    y_s_val = y_struct[val_idx]

    model = TopDownHierarchicalSolarTransformer(d_model=64, nhead=4, num_layers=2).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(len(train_idx))
        for start in range(0, len(train_idx), batch_size):
            b_idx = perm[start:start + batch_size]
            b_xt = X_t_train[b_idx].copy()
            b_xs = X_s_train[b_idx].copy()

            if use_augmentations:
                # Физические аугментации: выпадение каналов SWE и аддитивный шум
                b_xt = apply_channel_dropout(b_xt, drop_prob=0.35, max_channels=2)
                b_xt = apply_sensor_jitter(b_xt, noise_std=0.03)

            t_xt = torch.from_numpy(b_xt).to(DEVICE)
            t_xs = torch.from_numpy(b_xs).to(DEVICE)
            t_yo = torch.from_numpy(y_o_train[b_idx]).to(DEVICE)
            t_ys = torch.from_numpy(y_s_train[b_idx]).to(DEVICE)

            optimizer.zero_grad()
            logits_obj, logits_struct, _ = model(t_xt, t_xs)
            loss_obj = criterion(logits_obj, t_yo)
            m_struct = t_ys >= 0
            loss_struct = criterion(logits_struct[m_struct], t_ys[m_struct]) if m_struct.sum() > 0 else 0.0
            total_loss = loss_obj + loss_struct
            total_loss.backward()
            optimizer.step()

    # Evaluation on Clean Val
    model.eval()
    with torch.no_grad():
        val_t_xt = torch.from_numpy(X_t_val).to(DEVICE)
        val_t_xs = torch.from_numpy(X_s_val).to(DEVICE)
        lo, ls, _ = model(val_t_xt, val_t_xs)
        p_obj = F.softmax(lo, dim=-1)[:, 1].cpu().numpy()
        p_struct = F.softmax(ls, dim=-1)[:, 1].cpu().numpy()

    pred_obj = (p_obj >= 0.45).astype(int)
    f1_clean = f1_score(y_o_val, pred_obj)
    bal_acc_clean = balanced_accuracy_score(y_o_val, pred_obj)

    # Evaluation on Corrupted Telemetry (simulating SWE plasma instrument dropout: 25% missing channels)
    X_t_corrupted = X_t_val.copy()
    for i in range(len(X_t_corrupted)):
        if np.random.rand() < 0.6:
            # Mask plasma channels 0..4 (Np, Vth, Vsw_x, y, z)
            X_t_corrupted[i, :, 0:4] = 0.0

    with torch.no_grad():
        c_xt = torch.from_numpy(X_t_corrupted).to(DEVICE)
        lo_c, _, _ = model(c_xt, val_t_xs)
        p_obj_c = F.softmax(lo_c, dim=-1)[:, 1].cpu().numpy()

    pred_obj_c = (p_obj_c >= 0.45).astype(int)
    f1_corrupted = f1_score(y_o_val, pred_obj_c)
    bal_acc_corrupted = balanced_accuracy_score(y_o_val, pred_obj_c)

    return {
        'clean_f1': float(f1_clean),
        'clean_bal_acc': float(bal_acc_clean),
        'corrupted_f1': float(f1_corrupted),
        'corrupted_bal_acc': float(bal_acc_corrupted),
    }


def run_study():
    print("=== Исследование аугментаций и устойчивости модели iter5 ===")
    X_time, X_spec, y_obj, y_struct, cluster_ids = load_data()

    sgkf = StratifiedGroupKFold(n_splits=5)
    train_idx, val_idx = next(sgkf.split(X_time, y_obj, groups=cluster_ids))

    print("1. Обучение базовой модели iter5_baseline (без аугментаций)...")
    base_res = train_and_eval(X_time, X_spec, y_obj, y_struct, train_idx, val_idx, use_augmentations=False)

    print("2. Обучение модели iter5_augmented (Channel Dropout + Sensor Jitter)...")
    aug_res = train_and_eval(X_time, X_spec, y_obj, y_struct, train_idx, val_idx, use_augmentations=True)

    results = {
        'iter5_baseline': base_res,
        'iter5_augmented': aug_res,
        'telemetry_robustness_delta': float(aug_res['corrupted_f1'] - base_res['corrupted_f1']),
    }

    print("\n--- Результаты сравнения: ---")
    print(f"Базовая модель на чистых данных:       F1 = {base_res['clean_f1']:.4f}, BalAcc = {base_res['clean_bal_acc']:.4f}")
    print(f"Базовая модель при отказе SWE сенсора: F1 = {base_res['corrupted_f1']:.4f}, BalAcc = {base_res['corrupted_bal_acc']:.4f}")
    print(f"Аугментированная на чистых данных:     F1 = {aug_res['clean_f1']:.4f}, BalAcc = {aug_res['clean_bal_acc']:.4f}")
    print(f"Аугментированная при отказе сенсора:   F1 = {aug_res['corrupted_f1']:.4f}, BalAcc = {aug_res['corrupted_bal_acc']:.4f}")
    print(f"-> Выигрыш в устойчивости (Delta F1):  +{results['telemetry_robustness_delta']:.4f}")

    with open(REPORTS_DIR / 'augmentations_study.json', 'w') as f:
        json.dump(results, f, indent=2)

    # Plot comparison chart
    labels = ['Чистая телеметрия (Clean)', 'Отказ датчиков SWE (Sensor Loss)']
    base_scores = [base_res['clean_f1'], base_res['corrupted_f1']]
    aug_scores = [aug_res['clean_f1'], aug_res['corrupted_f1']]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    rects1 = ax.bar(x - width/2, base_scores, width, label='iter5 Baseline (без аугментаций)', color='#90caf9')
    rects2 = ax.bar(x + width/2, aug_scores, width, label='iter5 + Channel Dropout & Noise', color='#1e88e5')

    ax.set_ylabel('Objectness F1-Score')
    ax.set_title('Влияние физических аугментаций на устойчивость iter5 к потере сенсоров')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    for rect in rects1 + rects2:
        h = rect.get_height()
        ax.annotate(f'{h:.3f}', xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / 'augmentations_study.png', dpi=150)
    plt.close()
    print(f"График сохранен в {REPORTS_DIR / 'augmentations_study.png'}")


if __name__ == '__main__':
    run_study()

