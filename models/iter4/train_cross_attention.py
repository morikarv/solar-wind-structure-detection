"""Пайплайн обучения и оценки Dual-Branch Cross-Attention Audio-Mel Transformer (iter4).

1. Извлечение и кеширование:
   - Поток 1: Вейвлет-расшумленные временные ряды (10 каналов, L=151 точка = 300 мин).
   - Поток 2: 2D Log-Mel спектрограммы (3 канала: B, V, Np, n_mels=16, t_steps=39).
2. 5-Fold Stratified Cross-Validation на 2,535 событиях:
   - Взаимное внимание (Cross-Attention) между спектром и временными скачками.
   - Soft Regime Router для учета макроскопического режима плазмы.
3. Оценка:
   - SIR Recall, CME Recall, Background Precision, Macro F1, Balanced Accuracy.
   - FF vs FR классификация для обнаруженных SIR.
4. Сравнение с iter3 и бейзлайнами.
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

from iter4.audio_mel_decompositions import wavelet_denoise_series, extract_multichannel_log_mel_spectrogram
from iter4.cross_attention_transformer import DualBranchCrossAttentionTransformer

CACHE_DIR = ROOT / 'eda/cache'
REPORTS_DIR = ROOT / 'iter4/reports'
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def get_or_create_multimodal_cache() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Создает или загружает кешированные модальности:
      X_time: [N=2535, 151, 10] (вейвлет-расшумленные временные ряды)
      X_spec: [N=2535, 3, 16, 39] (2D Log-Mel спектрограммы B, V, Np)
      y_coarse: [N] (0: bg, 1: SIR, 2: CME)
      y_subtype: [N] (-1: unknown, 0: FF, 1: FR)
    """
    cache_path = CACHE_DIR / 'denoised_audio_mel_v1.npz'
    meta_file = CACHE_DIR / 'windows_v1_meta.csv'
    shocks_meta_file = CACHE_DIR / 'shocks_v1_meta.csv'

    meta = pd.read_csv(meta_file)
    shocks_meta = pd.read_csv(shocks_meta_file)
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

    if cache_path.exists():
        print(f"Loading multimodal cache from {cache_path}...")
        npz = np.load(cache_path)
        return npz['X_time'], npz['X_spec'], y_coarse, y_subtype

    print("Building multimodal cache (Wavelet Denoising + 2D Audio Mel Spectrograms)...")
    windows_file = CACHE_DIR / 'windows_v1.npz'
    data = np.load(windows_file)
    X_raw = data['X']  # [N, 2161, 10]
    minutes = data['minutes']

    # Окно: -120 .. +180 минут (300 минут наблюдения, детекция в пределах 3ч)
    keep_mask = (minutes >= -120) & (minutes <= 180)
    stride_min = 2
    step_idx = np.arange(0, keep_mask.sum(), stride_min)

    N = len(meta)
    X_time = np.zeros((N, len(step_idx), 10), dtype=np.float32)
    X_spec = np.zeros((N, 3, 16, 39), dtype=np.float32)

    for i in range(N):
        win = X_raw[i, keep_mask, :]
        # 1. Спектрограммы Mel для B (кан 0), V (кан 4), Np (кан 8)
        spec = extract_multichannel_log_mel_spectrogram(
            win[:, 0], win[:, 4], win[:, 8],
            n_mels=16, nperseg=32, noverlap=24
        )
        X_spec[i] = spec

        # 2. Вейвлет-расшумление всех 10 каналов
        for c in range(10):
            denoised_s = wavelet_denoise_series(win[:, c], wavelet='sym4', level=3)
            X_time[i, :, c] = denoised_s[step_idx]

        if (i + 1) % 500 == 0 or (i + 1) == N:
            print(f"Processed {i + 1}/{N} events...")

    # Нормализация временных каналов (RobustScaler)
    for c in range(10):
        med = np.median(X_time[:, :, c])
        iqr = np.percentile(X_time[:, :, c], 75) - np.percentile(X_time[:, :, c], 25)
        if iqr < 1e-4:
            iqr = 1.0
        X_time[:, :, c] = (X_time[:, :, c] - med) / iqr

    print(f"Saving cache to {cache_path}...")
    np.savez_compressed(cache_path, X_time=X_time, X_spec=X_spec)
    return X_time, X_spec, y_coarse, y_subtype


def train_eval_cross_attention():
    print(f"--- Training Dual-Branch Cross-Attention Audio-Mel Transformer on {DEVICE} ---")
    X_time, X_spec, y_coarse, y_subtype = get_or_create_multimodal_cache()
    print(f"X_time shape: {X_time.shape}, X_spec shape: {X_spec.shape}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_probs = np.zeros((len(y_coarse), 3), dtype=np.float32)
    oof_subtype_preds = np.full(len(y_coarse), None, dtype=object)

    class_weights = torch.tensor([1.0, 3.5, 2.0], dtype=torch.float32).to(DEVICE)
    criterion_coarse = nn.CrossEntropyLoss(weight=class_weights)
    criterion_subtype = nn.CrossEntropyLoss()

    for fold, (train_idx, val_idx) in enumerate(cv.split(X_time, y_coarse), 1):
        print(f"\n--- Fold {fold} / 5 ---")
        train_Xt, val_Xt = torch.tensor(X_time[train_idx]), torch.tensor(X_time[val_idx])
        train_Xs, val_Xs = torch.tensor(X_spec[train_idx]), torch.tensor(X_spec[val_idx])
        train_y, val_y = torch.tensor(y_coarse[train_idx], dtype=torch.long), torch.tensor(y_coarse[val_idx], dtype=torch.long)
        train_sub, val_sub = torch.tensor(y_subtype[train_idx], dtype=torch.long), torch.tensor(y_subtype[val_idx], dtype=torch.long)

        train_loader = DataLoader(TensorDataset(train_Xt, train_Xs, train_y, train_sub), batch_size=64, shuffle=True)
        val_loader = DataLoader(TensorDataset(val_Xt, val_Xs, val_y, val_sub), batch_size=128, shuffle=False)

        model = DualBranchCrossAttentionTransformer(
            in_time_channels=10,
            in_spec_channels=3,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            d_router=32,
            dropout=0.15,
            num_classes=3
        ).to(DEVICE)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

        for epoch in range(10):
            model.train()
            total_loss = 0.0
            for b_xt, b_xs, b_y, b_sub in train_loader:
                b_xt, b_xs, b_y, b_sub = b_xt.to(DEVICE), b_xs.to(DEVICE), b_y.to(DEVICE), b_sub.to(DEVICE)
                optimizer.zero_grad()
                logits_c, logits_s, _ = model(b_xt, b_xs)

                loss_c = criterion_coarse(logits_c, b_y)
                sub_mask = b_sub >= 0
                if sub_mask.sum() > 0:
                    loss_s = criterion_subtype(logits_s[sub_mask], b_sub[sub_mask])
                    loss = loss_c + 0.5 * loss_s
                else:
                    loss = loss_c

                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()
            scheduler.step()
            if (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch + 1}/10: loss={total_loss / len(train_loader):.4f}")

        # Validation
        model.eval()
        fold_probs = []
        fold_subtypes = []
        with torch.no_grad():
            for b_xt, b_xs, b_y, b_sub in val_loader:
                b_xt, b_xs = b_xt.to(DEVICE), b_xs.to(DEVICE)
                logits_c, logits_s, _ = model(b_xt, b_xs)
                probs = F.softmax(logits_c, dim=-1).cpu().numpy()
                fold_probs.append(probs)

                sub_p = torch.argmax(logits_s, dim=-1).cpu().numpy()
                fold_subtypes.append(sub_p)

        oof_probs[val_idx] = np.concatenate(fold_probs, axis=0)
        sub_preds_flat = np.concatenate(fold_subtypes, axis=0)
        oof_subtype_preds[val_idx] = np.where(sub_preds_flat == 0, 'FF', 'FR')

    # Адаптивная пороговая детекция
    p_bg = oof_probs[:, 0]
    p_sir = oof_probs[:, 1]
    p_cme = oof_probs[:, 2]
    p_event = p_sir + p_cme

    th_event = 0.22
    th_sir = 0.30

    preds = np.zeros(len(y_coarse), dtype=int)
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

    print("\n" + "="*60)
    print("  РЕЗУЛЬТАТЫ DUAL-BRANCH CROSS-ATTENTION TRANSFORMER (ITER4)")
    print("="*60)
    print(f"Balanced Accuracy: {bal_acc:.4f}")
    print(f"Macro F1-Score:    {macro_f1:.4f}")
    print("\nClassification Report:")
    print(report)

    print("Confusion Matrix:")
    cm_df = pd.DataFrame(cm, index=[f'GT_{c}' for c in class_names], columns=[f'Pred_{c}' for c in class_names])
    print(cm_df)

    # Subtype FF / FR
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
    ax.set_title('Cross-Attention Audio-Mel Transformer Confusion Matrix')
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / 'cross_attention_confusion_matrix.png', dpi=150)
    plt.close()

    # Сохранение в JSON
    summary = {
        'model_architecture': 'DualBranchCrossAttentionTransformer',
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
    pd.Series(summary).to_json(REPORTS_DIR / 'cross_attention_metrics.json', indent=2)
    print(f"\nSaved metrics to {REPORTS_DIR / 'cross_attention_metrics.json'}")


if __name__ == '__main__':
    train_eval_cross_attention()
