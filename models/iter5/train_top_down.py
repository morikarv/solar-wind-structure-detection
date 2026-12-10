"""Пайплайн обучения и оценки Top-Down Hierarchical Cross-Attention трансформера (iter5).

Особенности:
- Стадия 2 запрашивает (Cross-Attention) латентный токен возмущения Стадии 1 (h_obj).
- Стадия 3 запрашивает (Cross-Attention) объединенные токены h_obj и h_struct.
- 5-Fold Stratified Cross-Validation на всех 2 535 событиях за 30 лет.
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

from iter5.dataset import get_iter5_dataset
from iter5.hierarchical_cross_attention_model import TopDownHierarchicalSolarTransformer

REPORTS_DIR = ROOT / 'iter5/reports'
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.65, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        p = F.softmax(logits, dim=-1)
        pt = p.gather(1, targets.unsqueeze(1)).squeeze(1)
        log_pt = torch.log(pt + 1e-8)
        alpha_t = torch.where(targets == 1, self.alpha, 1.0 - self.alpha)
        focal_weight = alpha_t * ((1.0 - pt) ** self.gamma)
        return (-focal_weight * log_pt).mean()


def train_eval_top_down():
    print(f"--- Training Top-Down Hierarchical Cross-Attention Transformer on {DEVICE} ---")
    X_time, X_spec, y_obj, y_struct, y_sub = get_iter5_dataset()
    print(f"Dataset shapes: X_time={X_time.shape}, X_spec={X_spec.shape}")

    y_strat = np.zeros(len(y_obj), dtype=int)
    y_strat[y_struct == 0] = 1  # CIR
    y_strat[y_struct == 1] = 2  # CME

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_p_event = np.zeros(len(y_obj), dtype=np.float32)
    oof_p_icme = np.zeros(len(y_obj), dtype=np.float32)
    oof_p_fr = np.zeros(len(y_obj), dtype=np.float32)

    criterion_obj = BinaryFocalLoss(alpha=0.65, gamma=2.0)
    struct_weights = torch.tensor([2.0, 1.0], dtype=torch.float32).to(DEVICE)
    criterion_struct = nn.CrossEntropyLoss(weight=struct_weights)
    criterion_sub = nn.CrossEntropyLoss()

    for fold, (train_idx, val_idx) in enumerate(cv.split(X_time, y_strat), 1):
        print(f"\n--- Fold {fold} / 5 ---")
        train_Xt, val_Xt = torch.tensor(X_time[train_idx]), torch.tensor(X_time[val_idx])
        train_Xs, val_Xs = torch.tensor(X_spec[train_idx]), torch.tensor(X_spec[val_idx])
        train_yo, val_yo = torch.tensor(y_obj[train_idx], dtype=torch.long), torch.tensor(y_obj[val_idx], dtype=torch.long)
        train_yst, val_yst = torch.tensor(y_struct[train_idx], dtype=torch.long), torch.tensor(y_struct[val_idx], dtype=torch.long)
        train_ysb, val_ysb = torch.tensor(y_sub[train_idx], dtype=torch.long), torch.tensor(y_sub[val_idx], dtype=torch.long)

        train_loader = DataLoader(TensorDataset(train_Xt, train_Xs, train_yo, train_yst, train_ysb), batch_size=64, shuffle=True)
        val_loader = DataLoader(TensorDataset(val_Xt, val_Xs, val_yo, val_yst, val_ysb), batch_size=128, shuffle=False)

        model = TopDownHierarchicalSolarTransformer(
            in_time_channels=12,
            in_spec_channels=3,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.15
        ).to(DEVICE)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

        for epoch in range(10):
            model.train()
            total_loss = 0.0
            for b_xt, b_xs, b_yo, b_yst, b_ysb in train_loader:
                b_xt, b_xs = b_xt.to(DEVICE), b_xs.to(DEVICE)
                b_yo, b_yst, b_ysb = b_yo.to(DEVICE), b_yst.to(DEVICE), b_ysb.to(DEVICE)

                optimizer.zero_grad()
                lo_obj, lo_str, lo_sub = model(b_xt, b_xs)

                loss_obj = criterion_obj(lo_obj, b_yo)
                event_mask = b_yst >= 0
                if event_mask.sum() > 0:
                    loss_str = criterion_struct(lo_str[event_mask], b_yst[event_mask])
                else:
                    loss_str = torch.tensor(0.0).to(DEVICE)

                sub_mask = b_ysb >= 0
                if sub_mask.sum() > 0:
                    loss_sub = criterion_sub(lo_sub[sub_mask], b_ysb[sub_mask])
                else:
                    loss_sub = torch.tensor(0.0).to(DEVICE)

                loss = loss_obj + 1.2 * loss_str + 0.5 * loss_sub
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()

            scheduler.step()
            if (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch + 1}/10: loss={total_loss / len(train_loader):.4f}")

        # Валидация
        model.eval()
        f_p_event, f_p_icme, f_p_fr = [], [], []
        with torch.no_grad():
            for b_xt, b_xs, _, _, _ in val_loader:
                b_xt, b_xs = b_xt.to(DEVICE), b_xs.to(DEVICE)
                lo_obj, lo_str, lo_sub = model(b_xt, b_xs)

                p_ev = F.softmax(lo_obj, dim=-1)[:, 1].cpu().numpy()
                p_ic = F.softmax(lo_str, dim=-1)[:, 1].cpu().numpy()
                p_r = F.softmax(lo_sub, dim=-1)[:, 1].cpu().numpy()

                f_p_event.append(p_ev)
                f_p_icme.append(p_ic)
                f_p_fr.append(p_r)

        oof_p_event[val_idx] = np.concatenate(f_p_event)
        oof_p_icme[val_idx] = np.concatenate(f_p_icme)
        oof_p_fr[val_idx] = np.concatenate(f_p_fr)

    # Сохранение вероятностей для анализа
    np.savez(
        REPORTS_DIR / 'top_down_oof_probabilities.npz',
        p_event=oof_p_event,
        p_icme=oof_p_icme,
        p_fr=oof_p_fr,
        y_strat=y_strat,
        y_obj=y_obj,
        y_sub=y_sub
    )

    # Поиск оптимальных порогов по сетке
    best_bal_acc = 0.0
    best_th_obj = 0.45
    best_th_icme = 0.60

    for to in np.linspace(0.25, 0.65, 11):
        for ti in np.linspace(0.35, 0.75, 9):
            ev = oof_p_event >= to
            ic = ev & (oof_p_icme >= ti)
            sr = ev & (~ic)
            pr = np.zeros(len(y_obj), dtype=int)
            pr[sr] = 1
            pr[ic] = 2
            b_acc = balanced_accuracy_score(y_strat, pr)
            if b_acc > best_bal_acc:
                best_bal_acc = b_acc
                best_th_obj = to
                best_th_icme = ti

    print(f"\nOptimal thresholds: th_obj={best_th_obj:.2f}, th_icme={best_th_icme:.2f} (Max Balanced Acc={best_bal_acc:.4f})")

    th_obj = best_th_obj
    th_icme = best_th_icme

    is_event = oof_p_event >= th_obj
    is_icme = is_event & (oof_p_icme >= th_icme)
    is_cir = is_event & (~is_icme)

    preds_end_to_end = np.zeros(len(y_obj), dtype=int)
    preds_end_to_end[is_cir] = 1
    preds_end_to_end[is_icme] = 2

    # Оценка Objectness Gate
    obj_preds = is_event.astype(int)
    obj_recall = (obj_preds[y_obj == 1] == 1).mean()
    obj_prec = (y_obj[obj_preds == 1] == 1).mean()
    obj_f1 = f1_score(y_obj, obj_preds)

    class_names = ['background', 'SIR_CIR', 'CME_ICME']
    report = classification_report(y_strat, preds_end_to_end, target_names=class_names)
    rep_dict = classification_report(y_strat, preds_end_to_end, target_names=class_names, output_dict=True)
    cm = confusion_matrix(y_strat, preds_end_to_end)
    macro_f1 = f1_score(y_strat, preds_end_to_end, average='macro')
    bal_acc = balanced_accuracy_score(y_strat, preds_end_to_end)

    print("\n" + "="*65)
    print("  РЕЗУЛЬТАТЫ TOP-DOWN HIERARCHICAL CROSS-ATTENTION (ITER5)")
    print("="*65)
    print(f"Stage 1 Objectness Recall:   {obj_recall:.4f} (найдено {int(obj_recall * (y_obj == 1).sum())} из {(y_obj == 1).sum()} возмущений)")
    print(f"Stage 1 Objectness Precision:{obj_prec:.4f}")
    print(f"Stage 1 Objectness F1:       {obj_f1:.4f}")
    print("-" * 65)
    print(f"End-to-End Balanced Accuracy:{bal_acc:.4f}")
    print(f"End-to-End Macro F1-Score:   {macro_f1:.4f}")
    print("\nClassification Report (End-to-End):")
    print(report)

    print("Confusion Matrix:")
    cm_df = pd.DataFrame(cm, index=[f'GT_{c}' for c in class_names], columns=[f'Pred_{c}' for c in class_names])
    print(cm_df)

    # Оценка подтипов CIR (FF vs FR)
    sub_mask = y_sub >= 0
    if sub_mask.sum() > 0:
        gt_sub = np.where(y_sub[sub_mask] == 0, 'FF', 'FR')
        pred_sub = np.where(oof_p_fr[sub_mask] >= 0.5, 'FR', 'FF')
        sub_acc = (gt_sub == pred_sub).mean()
        print(f"\nStage 3 CIR Subtype (FF vs FR) Accuracy: {sub_acc:.4f} ({len(gt_sub)} events)")
    else:
        sub_acc = np.nan

    # Сохранение матрицы ошибок
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap='YlGnBu', interpolation='nearest')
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
    ax.set_title('Top-Down Hierarchical Cross-Attention Confusion Matrix')
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / 'top_down_confusion_matrix.png', dpi=150)
    plt.close()

    # Сохранение метрик в JSON
    summary = {
        'model_architecture': 'TopDownHierarchicalSolarTransformer',
        'optimal_th_obj': best_th_obj,
        'optimal_th_icme': best_th_icme,
        'objectness_recall': obj_recall,
        'objectness_precision': obj_prec,
        'objectness_f1': obj_f1,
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
    pd.Series(summary).to_json(REPORTS_DIR / 'top_down_metrics.json', indent=2)
    print(f"\nSaved metrics to {REPORTS_DIR / 'top_down_metrics.json'}")


if __name__ == '__main__':
    train_eval_top_down()

