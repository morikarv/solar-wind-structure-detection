"""Пайплайн обучения модели iter5_dinolike:
Иерархический Cross-Attention трансформер с DINO-дистилляцией (Student-Teacher EMA + Focal Loss).

Сохраняет все ключевые свойства iter5:
- 12 физических каналов с инвариантами Tp/Texp и beta_p
- 3 канала 2D Log-Mel спектрограмм (B, V, Np)
- Двухпоточный Fusion через Cross-Attention
- 3 стадии: Objectness Gate -> Structure (CIR vs ICME) -> Subtype (FF vs FR)
- 5-Fold Stratified Cross-Validation на всех 2 535 событиях
- Binary Focal Loss (alpha=0.65, gamma=2.0)
- Подбор оптимальных порогов theta_obj, theta_icme

DINO-инновации:
- EMA Teacher (скользящее среднее весов)
- DINO Self-Distillation Cross-Entropy Loss с динамическим центрированием
- Повышенная устойчивость к шуму и неполноте разметки редких классов (SIR, FR)
"""
from __future__ import annotations

import os
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
os.environ['MPLCONFIGDIR'] = '/tmp/mpl'
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, f1_score, balanced_accuracy_score

from iter5.dataset import get_iter5_dataset
from iter5_dinolike.model import DinoTopDownSolarTransformer, DinoTeacherStudentWrapper

REPORTS_DIR = ROOT / 'iter5_dinolike/reports'
CHECKPOINTS_DIR = ROOT / 'iter5_dinolike/checkpoints'
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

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


def apply_student_augmentations(x_t: torch.Tensor, x_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Легкие физические аугментации для Student (маскирование датчиков, шум)."""
    out_t = x_t.clone()
    out_s = x_s.clone()
    B, T, C = out_t.shape

    # 1. Channel masking (случайное обнуление 1 датчика с вероятностью 25%)
    if torch.rand(1).item() < 0.25:
        ch = torch.randint(0, C, (1,)).item()
        out_t[:, :, ch] = 0.0

    # 2. Легкий шум приборных флуктуаций
    if torch.rand(1).item() < 0.3:
        noise = torch.randn_like(out_t) * 0.02
        out_t = out_t + noise

    return out_t, out_s


def train_eval_dinolike(epochs: int = 10, batch_size: int = 64, dino_weight: float = 0.25):
    print(f"=== Starting iter5_dinolike Training on {DEVICE} ===")
    print(f"Features: Exact iter5 Architecture + DINO Self-Distillation (lambda_dino={dino_weight})")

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

        train_loader = DataLoader(
            TensorDataset(train_Xt, train_Xs, train_yo, train_yst, train_ysb),
            batch_size=batch_size,
            shuffle=True,
            drop_last=True
        )
        val_loader = DataLoader(
            TensorDataset(val_Xt, val_Xs, val_yo, val_yst, val_ysb),
            batch_size=128,
            shuffle=False
        )

        student_model = DinoTopDownSolarTransformer(
            in_time_channels=12,
            in_spec_channels=3,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.15,
            n_prototypes=64,
        ).to(DEVICE)

        wrapper = DinoTeacherStudentWrapper(
            student=student_model,
            momentum_teacher=0.992,
            temp_student=0.1,
            temp_teacher=0.04,
            n_prototypes=64,
        ).to(DEVICE)

        optimizer = torch.optim.AdamW(wrapper.student.parameters(), lr=1.5e-3, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        for epoch in range(1, epochs + 1):
            wrapper.train()
            total_loss = 0.0
            total_dino = 0.0

            for b_xt, b_xs, b_yo, b_yst, b_ysb in train_loader:
                b_xt, b_xs = b_xt.to(DEVICE), b_xs.to(DEVICE)
                b_yo, b_yst, b_ysb = b_yo.to(DEVICE), b_yst.to(DEVICE), b_ysb.to(DEVICE)

                # Генерируем возмущенный вид для Student и чистый вид для Teacher
                b_xt_s, b_xs_s = apply_student_augmentations(b_xt, b_xs)

                optimizer.zero_grad()
                lo_obj_s, lo_str_s, lo_sub_s, dino_loss = wrapper.forward_train(
                    x_time_s=b_xt_s, x_spec_s=b_xs_s,
                    x_time_t=b_xt, x_spec_t=b_xs
                )

                # Супервизорные иерархические функции потерь (как в iter5)
                loss_obj = criterion_obj(lo_obj_s, b_yo)
                event_mask = b_yst >= 0
                if event_mask.sum() > 0:
                    loss_str = criterion_struct(lo_str_s[event_mask], b_yst[event_mask])
                else:
                    loss_str = torch.tensor(0.0).to(DEVICE)

                sub_mask = b_ysb >= 0
                if sub_mask.sum() > 0:
                    loss_sub = criterion_sub(lo_sub_s[sub_mask], b_ysb[sub_mask])
                else:
                    loss_sub = torch.tensor(0.0).to(DEVICE)

                loss = loss_obj + 1.2 * loss_str + 0.5 * loss_sub + dino_weight * dino_loss
                loss.backward()
                nn.utils.clip_grad_norm_(wrapper.student.parameters(), 1.0)
                optimizer.step()

                # EMA обновление Teacher
                wrapper.update_teacher()

                total_loss += loss.item()
                total_dino += dino_loss.item()

            scheduler.step()
            if epoch % 5 == 0 or epoch == epochs:
                print(f"  Epoch {epoch:02d}/{epochs:02d}: loss={total_loss / len(train_loader):.4f} (dino_loss={total_dino / len(train_loader):.4f})")

        # Валидация с использованием Teacher (EMA ансамбль дает более плавные и устойчивые предсказания)
        eval_model = wrapper.teacher
        eval_model.eval()
        f_p_event, f_p_icme, f_p_fr = [], [], []

        with torch.no_grad():
            for b_xt, b_xs, _, _, _ in val_loader:
                b_xt, b_xs = b_xt.to(DEVICE), b_xs.to(DEVICE)
                lo_obj, lo_str, lo_sub = eval_model(b_xt, b_xs)

                p_ev = F.softmax(lo_obj, dim=-1)[:, 1].cpu().numpy()
                p_ic = F.softmax(lo_str, dim=-1)[:, 1].cpu().numpy()
                p_r = F.softmax(lo_sub, dim=-1)[:, 1].cpu().numpy()

                f_p_event.append(p_ev)
                f_p_icme.append(p_ic)
                f_p_fr.append(p_r)

        oof_p_event[val_idx] = np.concatenate(f_p_event)
        oof_p_icme[val_idx] = np.concatenate(f_p_icme)
        oof_p_fr[val_idx] = np.concatenate(f_p_fr)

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
    obj_recall = float((obj_preds[y_obj == 1] == 1).mean())
    obj_prec = float((y_obj[obj_preds == 1] == 1).mean())
    obj_f1 = float(f1_score(y_obj, obj_preds))

    class_names = ['background', 'SIR_CIR', 'CME_ICME']
    report = classification_report(y_strat, preds_end_to_end, target_names=class_names)
    rep_dict = classification_report(y_strat, preds_end_to_end, target_names=class_names, output_dict=True)
    cm = confusion_matrix(y_strat, preds_end_to_end)
    macro_f1 = float(f1_score(y_strat, preds_end_to_end, average='macro'))
    bal_acc = float(balanced_accuracy_score(y_strat, preds_end_to_end))

    print("\n" + "="*65)
    print("  РЕЗУЛЬТАТЫ ITER5_DINOLIKE (TOP-DOWN + DINO SELF-DISTILLATION)")
    print("="*65)
    print(f"Stage 1 Objectness Recall:   {obj_recall:.4f} (найдено {int(obj_recall * (y_obj == 1).sum())} из {(y_obj == 1).sum()} возмущений)")
    print(f"Stage 1 Objectness Precision:{obj_prec:.4f}")
    print(f"Stage 1 Objectness F1:       {obj_f1:.4f}")
    print("-" * 65)
    print(f"End-to-End Balanced Accuracy:{bal_acc:.4f}")
    print(f"End-to-End Macro F1-Score:   {macro_f1:.4f}")
    print("\nClassification Report (End-to-End):")
    print(report)

    # Оценка подтипов CIR (FF vs FR)
    sub_mask = y_sub >= 0
    if sub_mask.sum() > 0:
        gt_sub = np.where(y_sub[sub_mask] == 0, 'FF', 'FR')
        pred_sub = np.where(oof_p_fr[sub_mask] >= 0.5, 'FR', 'FF')
        sub_acc = float((gt_sub == pred_sub).mean())
        print(f"\nStage 3 CIR Subtype (FF vs FR) Accuracy: {sub_acc:.4f} ({len(gt_sub)} events)")
    else:
        sub_acc = float('nan')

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
    ax.set_title('iter5_dinolike Confusion Matrix')
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / 'dinolike_confusion_matrix.png', dpi=150)
    plt.close()

    summary = {
        'model_architecture': 'DinoTopDownSolarTransformer (iter5_dinolike)',
        'optimal_th_obj': float(best_th_obj),
        'optimal_th_icme': float(best_th_icme),
        'objectness_recall': obj_recall,
        'objectness_precision': obj_prec,
        'objectness_f1': obj_f1,
        'balanced_accuracy': bal_acc,
        'macro_f1': macro_f1,
        'sir_recall': float(rep_dict['SIR_CIR']['recall']),
        'cme_recall': float(rep_dict['CME_ICME']['recall']),
        'background_recall': float(rep_dict['background']['recall']),
        'sir_precision': float(rep_dict['SIR_CIR']['precision']),
        'cme_precision': float(rep_dict['CME_ICME']['precision']),
        'background_precision': float(rep_dict['background']['precision']),
        'subtype_accuracy': sub_acc,
    }

    with open(REPORTS_DIR / 'dinolike_metrics.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved dinolike metrics to {REPORTS_DIR / 'dinolike_metrics.json'}")

    # Сравнение iter5 vs iter5_dinolike
    iter5_metrics_file = ROOT / 'iter5/reports/top_down_metrics.json'
    if iter5_metrics_file.exists():
        with open(iter5_metrics_file) as f:
            iter5_metrics = json.load(f)

        plot_comparison(iter5_metrics, summary)

    return summary


def plot_comparison(iter5_m: dict, dinolike_m: dict):
    metrics_to_compare = [
        ('Balanced\nAccuracy', 'balanced_accuracy'),
        ('Macro\nF1', 'macro_f1'),
        ('Objectness\nRecall', 'objectness_recall'),
        ('CME\nRecall', 'cme_recall'),
        ('SIR\nRecall', 'sir_recall'),
        ('SIR Subtype\n(FF/FR)', 'subtype_accuracy'),
    ]

    labels = [m[0] for m in metrics_to_compare]
    val_iter5 = [iter5_m.get(m[1], 0.0) for m in metrics_to_compare]
    val_dino = [dinolike_m.get(m[1], 0.0) for m in metrics_to_compare]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(10, 5))
    bars1 = plt.bar(x - width/2, val_iter5, width, label='iter5 (Top-Down)', color='tab:blue', alpha=0.85)
    bars2 = plt.bar(x + width/2, val_dino, width, label='iter5_dinolike (DINO Distillation)', color='tab:green', alpha=0.9)

    plt.ylabel('Score')
    plt.title('Comparison: iter5 vs iter5_dinolike (5-Fold Stratified CV)')
    plt.xticks(x, labels)
    plt.ylim(0, 1.1)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')

    for bar, val in zip(bars1, val_iter5):
        plt.text(bar.get_x() + bar.get_width()/2, val + 0.02, f"{val*100:.1f}%", ha='center', fontsize=8)
    for bar, val in zip(bars2, val_dino):
        plt.text(bar.get_x() + bar.get_width()/2, val + 0.02, f"{val*100:.1f}%", ha='center', fontsize=8, fontweight='bold')

    plt.tight_layout()
    comp_plot = REPORTS_DIR / 'dinolike_vs_iter5_comparison.png'
    plt.savefig(comp_plot, dpi=150)
    plt.close()
    print(f"Saved comparison plot to {comp_plot}")


if __name__ == '__main__':
    train_eval_dinolike(epochs=10, batch_size=64, dino_weight=0.25)
