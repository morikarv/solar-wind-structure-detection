"""Скрипт Self-Supervised пред-обучения SolarDINO (iter6).

Обучает Student и Teacher без использования каких-либо целевых меток классов.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import math
import matplotlib
os.environ['MPLCONFIGDIR'] = '/tmp/mpl'
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import numpy as np
import torch
from torch.utils.data import DataLoader

from iter6.dino_model import SolarDINO
from iter6.dataset import load_dino_data, SolarDINOUnsupervisedDataset, collate_dino_crops

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS_DIR = ROOT / 'iter6/checkpoints'
REPORTS_DIR = ROOT / 'iter6/reports'
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def cosine_scheduler(base_value: float, final_value: float, epochs: int, niter_per_ep: int, warmup_epochs: int = 2) -> np.ndarray:
    warmup_schedule = np.array([])
    warmup_iters = warmup_epochs * niter_per_ep
    if warmup_epochs > 0:
        warmup_schedule = np.linspace(1e-6, base_value, warmup_iters)

    iters = np.arange(epochs * niter_per_ep - warmup_iters)
    schedule = final_value + 0.5 * (base_value - final_value) * (1 + np.cos(np.pi * iters / len(iters)))
    schedule = np.concatenate((warmup_schedule, schedule))
    assert len(schedule) == epochs * niter_per_ep
    return schedule


def train_solar_dino(
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 5e-4,
    d_model: int = 128,
    out_dim: int = 64,
    device: str = 'cpu',
):
    print(f"=== Starting SolarDINO Self-Supervised Pretraining (Device: {device}) ===")
    X_time, _, _, _ = load_dino_data()
    print(f"Loaded {len(X_time)} unlabeled solar wind time series windows (shape: {X_time.shape}).")

    dataset = SolarDINOUnsupervisedDataset(X_time)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_dino_crops,
        drop_last=True,
    )

    model = SolarDINO(
        in_channels=12,
        d_model=d_model,
        out_dim=out_dim,
        momentum_teacher=0.992,
        temp_student=0.1,
        temp_teacher=0.04,
    ).to(device)

    # Оптимизатор AdamW для параметров Student
    student_params = list(model.student_backbone.parameters()) + list(model.student_head.parameters())
    optimizer = torch.optim.AdamW(student_params, lr=lr, weight_decay=1e-4)

    n_iter_per_epoch = len(loader)
    lr_schedule = cosine_scheduler(lr, 1e-5, epochs, n_iter_per_epoch, warmup_epochs=2)

    history = {'loss': [], 'teacher_entropy': []}
    step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses = []
        epoch_entropies = []

        for global_crops, local_crops in loader:
            # Обновление LR
            curr_lr = lr_schedule[step]
            for param_group in optimizer.param_groups:
                param_group['lr'] = curr_lr

            global_crops = [g.to(device) for g in global_crops]
            local_crops = [l.to(device) for l in local_crops]

            optimizer.zero_grad()
            loss, metrics = model.forward_loss(global_crops, local_crops)
            loss.backward()

            # Clip gradients
            torch.nn.utils.clip_grad_norm_(student_params, max_norm=2.0)
            optimizer.step()

            # EMA обновление весов Teacher
            model.update_teacher()

            epoch_losses.append(metrics['dino_loss'])
            epoch_entropies.append(metrics['teacher_entropy'])
            step += 1

        avg_loss = float(np.mean(epoch_losses))
        avg_ent = float(np.mean(epoch_entropies))
        history['loss'].append(avg_loss)
        history['teacher_entropy'].append(avg_ent)

        if epoch % 2 == 0 or epoch == 1 or epoch == epochs:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] | DINO Loss: {avg_loss:.4f} | Teacher Entropy: {avg_ent:.4f} | LR: {curr_lr:.6f}")

    # Сохранение весов
    backbone_path = CHECKPOINTS_DIR / 'solar_dino_backbone.pt'
    full_path = CHECKPOINTS_DIR / 'solar_dino_full.pt'
    torch.save(model.student_backbone.state_dict(), backbone_path)
    torch.save({
        'model_state': model.state_dict(),
        'history': history,
        'd_model': d_model,
        'out_dim': out_dim,
    }, full_path)
    print(f"Saved pretrained backbone to {backbone_path}")

    # График кривой обучения
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs + 1), history['loss'], 'b-o', lw=2)
    plt.title('DINO Pretraining Cross-Entropy Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs + 1), history['teacher_entropy'], 'r-s', lw=2)
    plt.title('Teacher Output Entropy (Anti-Collapse)')
    plt.xlabel('Epoch')
    plt.ylabel('Entropy')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    curve_plot = REPORTS_DIR / 'dino_pretraining_curve.png'
    plt.savefig(curve_plot, dpi=150)
    plt.close()
    print(f"Saved learning curve to {curve_plot}")

    # Сохранение истории
    with open(REPORTS_DIR / 'dino_pretraining_history.json', 'w') as f:
        json.dump(history, f, indent=2)

    return model


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_solar_dino(epochs=15, batch_size=32, lr=5e-4, device=device)
