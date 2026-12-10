"""Пайплайн обучения модели iter7: Curriculum Post-Event Masking.

Расписание Curriculum Masking:
- Эпохи 1-3: Фаза 1 (m = 180 мин, 100% открытое окно)
- Эпохи 4-6: Фаза 2 (m in [60, 180] мин)
- Эпохи 7-9: Фаза 3 (m in [20, 90] мин)
- Эпохи 10-12: Фаза 4 (Мультимасштабное сэмплирование с акцентом на m <= 30 мин)
"""
from __future__ import annotations

import sys
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.iter7.model import CurriculumTopDownHierarchicalTransformer
from models.iter7.dataset import load_curriculum_datasets, CurriculumSolarDataset

REPORTS_DIR = ROOT / 'models/iter7/reports'
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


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


def evaluate_at_waiting_time(
    model: nn.Module,
    dataset: CurriculumSolarDataset,
    m_val: float,
    batch_size: int = 128,
    device: str = "cpu",
    threshold: float = 0.40,
) -> dict:
    """Оценка качества детекции при фиксированном времени ожидания m_val после фронта."""
    model.eval()
    dataset.fixed_m = m_val
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_probs_obj, all_true_obj = [], []
    all_pred_struct, all_true_struct = [], []
    all_pred_sub, all_true_sub = [], []

    with torch.no_grad():
        for xt, xs, yo, yst, ysb, m in loader:
            xt, xs = xt.to(device), xs.to(device)
            m_tensor = torch.full((len(xt),), float(m_val), device=device)
            lo, ls, lsub = model(xt, xs, m_minutes=m_tensor)

            p_obj = F.softmax(lo, dim=-1)[:, 1].cpu().numpy()
            pred_s = torch.argmax(ls, dim=-1).cpu().numpy()
            pred_sub = torch.argmax(lsub, dim=-1).cpu().numpy()

            all_probs_obj.extend(p_obj)
            all_true_obj.extend(yo.numpy())

            ev_mask = (yo.numpy() == 1)
            all_pred_struct.extend(pred_s[ev_mask])
            all_true_struct.extend(yst.numpy()[ev_mask])

            sub_mask = (ysb.numpy() >= 0)
            all_pred_sub.extend(pred_sub[sub_mask])
            all_true_sub.extend(ysb.numpy()[sub_mask])

    probs = np.array(all_probs_obj)
    trues = np.array(all_true_obj)

    # Objectness метрики
    tp = np.sum((probs >= threshold) & (trues == 1))
    fn = np.sum((probs < threshold) & (trues == 1))
    fp = np.sum((probs >= threshold) & (trues == 0))
    tn = np.sum((probs < threshold) & (trues == 0))

    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    far_year = float((fp / (tn + fp)) * 8760.0) if (tn + fp) > 0 else 0.0
    mean_p_event = float(np.mean(probs[trues == 1])) if (trues == 1).any() else 0.0

    # Structure (CIR vs ICME)
    pred_st = np.array(all_pred_struct)
    true_st = np.array(all_true_struct)
    struct_acc = float((pred_st == true_st).mean()) if len(true_st) > 0 else 0.0

    # Subtype (FF vs FR)
    pred_sb = np.array(all_pred_sub)
    true_sb = np.array(all_true_sub)
    sub_acc = float((pred_sb == true_sb).mean()) if len(true_sb) > 0 else 0.0

    return {
        "m_minutes": float(m_val),
        "mean_confidence": round(mean_p_event, 4),
        "recall": round(rec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "far_per_year": round(far_year, 1),
        "structure_accuracy": round(struct_acc, 4),
        "subtype_accuracy": round(sub_acc, 4),
    }


def train_curriculum_model(epochs: int = 12, batch_size: int = 64, lr: float = 1.5e-3, device: str = "cpu"):
    print("=" * 80)
    print("Обучение iter7: Curriculum Post-Event Masking Solar Transformer")
    print("Постановка: Окно [-120, +180] мин с прогрессивным маскированием хвоста [0, +m] мин")
    print(f"Device: {device}, Эпох: {epochs}, Batch size: {batch_size}")
    print("=" * 80)

    train_ds, val_ds, test_ds, splits = load_curriculum_datasets(seed=42)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = CurriculumTopDownHierarchicalTransformer(
        in_time_channels=12,
        in_spec_channels=3,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.15,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    criterion_obj = BinaryFocalLoss(alpha=0.65, gamma=2.0)
    struct_weights = torch.tensor([2.0, 1.0], dtype=torch.float32).to(device)
    criterion_struct = nn.CrossEntropyLoss(weight=struct_weights)
    criterion_sub = nn.CrossEntropyLoss()

    best_weights_path = REPORTS_DIR / "best_curriculum_model.pt"
    best_score = 0.0

    for epoch in range(1, epochs + 1):
        # Определение фазы Curriculum
        if epoch <= 3:
            phase = 1
            phase_desc = "Фаза 1 (m = 180 мин, 100% открыто)"
        elif epoch <= 6:
            phase = 2
            phase_desc = "Фаза 2 (m in [60, 180] мин)"
        elif epoch <= 9:
            phase = 3
            phase_desc = "Фаза 3 (m in [20, 90] мин)"
        else:
            phase = 4
            phase_desc = "Фаза 4 (Мультимасштаб m in [0, 180] мин)"

        train_ds.set_phase(phase)
        train_ds.fixed_m = None

        model.train()
        train_loss = 0.0

        for xt_b, xs_b, yo_b, yst_b, ysb_b, m_b in train_loader:
            xt_b, xs_b = xt_b.to(device), xs_b.to(device)
            yo_b, yst_b, ysb_b = yo_b.to(device), yst_b.to(device), ysb_b.to(device)
            m_b = m_b.to(device).float()

            optimizer.zero_grad()
            lo, ls, lsub = model(xt_b, xs_b, m_minutes=m_b)

            loss_o = criterion_obj(lo, yo_b)
            ev_mask = (yo_b == 1)
            loss_s = criterion_struct(ls[ev_mask], yst_b[ev_mask]) if ev_mask.any() else torch.tensor(0.0, device=device)
            sub_mask = (ysb_b >= 0)
            loss_sub = criterion_sub(lsub[sub_mask], ysb_b[sub_mask]) if sub_mask.any() else torch.tensor(0.0, device=device)

            total_loss = loss_o + 0.6 * loss_s + 0.3 * loss_sub
            total_loss.backward()
            optimizer.step()

            train_loss += total_loss.item() * len(xt_b)

        scheduler.step()
        train_loss /= len(train_ds)

        # Валидация по контрольным точкам времени ожидания m
        val_m180 = evaluate_at_waiting_time(model, val_ds, m_val=180.0, device=device)
        val_m60 = evaluate_at_waiting_time(model, val_ds, m_val=60.0, device=device)
        val_m20 = evaluate_at_waiting_time(model, val_ds, m_val=20.0, device=device)
        val_m0 = evaluate_at_waiting_time(model, val_ds, m_val=0.0, device=device)

        # Комбинированный балл (среднее F1 на ранних горизонтах 0, 20, 60 мин)
        score = (val_m0['f1'] + 1.5 * val_m20['f1'] + 1.5 * val_m60['f1'] + val_m180['f1']) / 5.0

        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), best_weights_path)

        print(f"Epoch {epoch:2d}/{epochs:2d} [{phase_desc}] | Loss: {train_loss:.4f}")
        print(f"   Val F1: @180m={val_m180['f1']:.3f} | @60m={val_m60['f1']:.3f} | @20m={val_m20['f1']:.3f} | @0m={val_m0['f1']:.3f} (Score: {score:.3f})")

    # -------------------------------------------------------------
    # ИТОГОВОЕ ТЕСТИРОВАНИЕ ПО СЕТКЕ ВРЕМЕНИ ОЖИДАНИЯ m (Test Set)
    # -------------------------------------------------------------
    print("\n" + "=" * 95)
    print("Итоговое сканирование обученной модели iter7 по времени ожидания после фронта (Test Set)")
    print("=" * 95)

    if best_weights_path.exists():
        model.load_state_dict(torch.load(best_weights_path, map_location=device))
    model.eval()

    sweep_minutes = [0, 10, 20, 30, 45, 60, 90, 120, 150, 180]
    test_results = []

    print(f"{'Время ожидания m':^18} | {'P(mean)':^7} | {'Recall':^8} | {'Precision':^9} | {'F1-Score':^8} | {'FAR/год':^8} | {'Struct Acc (CIR/CME)':^21} | {'Sub Acc (FF/FR)':^16}")
    print("-" * 115)

    for m in sweep_minutes:
        res = evaluate_at_waiting_time(model, test_ds, m_val=float(m), device=device, threshold=0.40)
        test_results.append(res)
        h_val = m / 60.0
        label = f"{m:3d} мин (+{h_val:.1f}ч)" if m > 0 else "0 мин (Фронт)"
        print(f"{label:18s} | {res['mean_confidence']:7.3f} | {res['recall']*100:7.1f}% | {res['precision']*100:8.1f}% | {res['f1']:8.3f} | {res['far_per_year']:8.0f} | {res['structure_accuracy']*100:20.1f}% | {res['subtype_accuracy']*100:15.1f}%")

    out_file = REPORTS_DIR / "curriculum_waiting_times_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(test_results, f, indent=2, ensure_ascii=False)
    print(f"\nРезультаты сохранены в {out_file}")


if __name__ == "__main__":
    train_curriculum_model(epochs=12, batch_size=64, lr=1.5e-3, device="cpu")

