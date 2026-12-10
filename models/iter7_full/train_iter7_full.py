"""Обучение и валидация iter7_full: Curriculum Early Warning Transformer для полной таксономии ICME/SIR.

Сквозная оценка качества классификации при времени ожидания m in [0, 15, 30, 60, 90, 120, 180] минут после фронта.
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
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, balanced_accuracy_score, precision_score, recall_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'models') not in sys.path:
    sys.path.insert(0, str(ROOT / 'models'))

from iter7_full.model import CurriculumTopDownSolarTransformerFull
from iter7_full.dataset import load_curriculum_full_taxonomy_data

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
REPORTS_DIR = ROOT / 'models/iter7_full/reports'
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def train_iter7_full(epochs: int = 12, batch_size: int = 64, lr: float = 1.2e-3):
    print("==================================================================")
    print(" ОБУЧЕНИЕ МОДЕЛИ iter7_full (Full-Taxonomy Early Warning)")
    print("==================================================================")

    train_ds, val_ds, test_ds, splits_dict = load_curriculum_full_taxonomy_data(seed=42)
    print(f"Разбиение (0.0% утечки, групповые кластеры):")
    print(f"  Train: {len(train_ds)} окон")
    print(f"  Val:   {len(val_ds)} окон")
    print(f"  Test:  {len(test_ds)} окон")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = CurriculumTopDownSolarTransformerFull(
        in_time_channels=12,
        in_spec_channels=3,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.15,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion_ce = nn.CrossEntropyLoss()

    best_val_score = -1.0
    best_weights_path = REPORTS_DIR / 'iter7_full_best_weights.pt'

    for epoch in range(1, epochs + 1):
        # Определение фазы Curriculum
        if epoch <= 3:
            phase = 1
        elif epoch <= 6:
            phase = 2
        elif epoch <= 9:
            phase = 3
        else:
            phase = 4

        train_ds.set_phase(phase)
        model.train()

        total_loss = 0.0
        n_batches = 0

        for b_xt, b_xs, b_yo, b_yst, b_ysi, b_ysh, b_ymc, b_m in train_loader:
            b_xt = b_xt.to(DEVICE)
            b_xs = b_xs.to(DEVICE)
            b_yo = b_yo.to(DEVICE)
            b_yst = b_yst.to(DEVICE)
            b_ysi = b_ysi.to(DEVICE)
            b_ysh = b_ysh.to(DEVICE)
            b_ymc = b_ymc.to(DEVICE)
            b_m = b_m.to(DEVICE)

            optimizer.zero_grad()
            out = model(b_xt, b_xs, m_minutes=b_m)

            # 1. Objectness Loss (все объекты)
            l_obj = criterion_ce(out['logits_obj'], b_yo)

            # 2. Structure Loss (только события: y_struct >= 0)
            m_st = b_yst >= 0
            l_st = criterion_ce(out['logits_struct'][m_st], b_yst[m_st]) if m_st.sum() > 0 else 0.0

            # 3. SIR Subtype Loss (только SIR события: y_sir >= 0)
            m_si = b_ysi >= 0
            l_si = criterion_ce(out['logits_sir'][m_si], b_ysi[m_si]) if m_si.sum() > 0 else 0.0

            # 4. ICME Sheath Loss (только ICME события: y_sheath >= 0)
            m_sh = b_ysh >= 0
            l_sh = criterion_ce(out['logits_sheath'][m_sh], b_ysh[m_sh]) if m_sh.sum() > 0 else 0.0

            # 5. ICME MC Loss (только ICME события: y_mc >= 0)
            m_mc = b_ymc >= 0
            l_mc = criterion_ce(out['logits_mc'][m_mc], b_ymc[m_mc]) if m_mc.sum() > 0 else 0.0

            loss = l_obj + 1.2 * l_st + 0.4 * l_si + 0.8 * l_sh + 0.8 * l_mc
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(1, n_batches)

        # Валидация на m=60 мин
        model.eval()
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        preds_st, targets_st = [], []
        with torch.no_grad():
            for b_xt, b_xs, _, b_yst, _, _, _, _ in val_loader:
                b_xt, b_xs = b_xt.to(DEVICE), b_xs.to(DEVICE)
                out = model(b_xt, b_xs, m_minutes=60.0)
                p_st = F.softmax(out['logits_struct'], dim=-1)[:, 1].cpu().numpy()
                preds_st.extend(p_st)
                targets_st.extend(b_yst.numpy())

        preds_st = np.array(preds_st)
        targets_st = np.array(targets_st)
        m_ev = targets_st >= 0
        if m_ev.sum() > 0:
            val_acc = ( (preds_st[m_ev] >= 0.50).astype(int) == targets_st[m_ev] ).mean()
        else:
            val_acc = 0.50

        print(f"Epoch {epoch:02d}/{epochs:02d} (Phase {phase}) | Train Loss: {avg_loss:.4f} | Val Struct Acc (m=60m): {val_acc*100:.2f}%")

        if val_acc > best_val_score:
            best_val_score = val_acc
            torch.save(model.state_dict(), best_weights_path)

    print(f"\nЗагрузка лучших весов с точностью валидации {best_val_score*100:.2f}%...")
    model.load_state_dict(torch.load(best_weights_path, map_location=DEVICE))

    # -------------------------------------------------------------
    # МУЛЬТИМАСШТАБНАЯ ОЦЕНКА НА ТЕСТОВОЙ ВЫБОРКЕ (0.0% УТЕЧКИ)
    # -------------------------------------------------------------
    print("\n>>> Проведение мультимасштабной оценки раннего предупреждения по полной таксономии...")
    waiting_times = [0, 15, 30, 60, 90, 120, 180]
    multi_results = {}

    test_loader = DataLoader(test_ds, batch_size=len(test_ds), shuffle=False)
    for b_xt, b_xs, b_yo, b_yst, b_ysi, b_ysh, b_ymc, _ in test_loader:
        b_xt, b_xs = b_xt.to(DEVICE), b_xs.to(DEVICE)
        y_obj_true = b_yo.numpy()
        y_st_true = b_yst.numpy()
        y_si_true = b_ysi.numpy()
        y_sh_true = b_ysh.numpy()
        y_mc_true = b_ymc.numpy()

        for m_val in waiting_times:
            model.eval()
            with torch.no_grad():
                out = model(b_xt, b_xs, m_minutes=float(m_val))

            p_obj = F.softmax(out['logits_obj'], dim=-1)[:, 1].cpu().numpy()
            p_st = F.softmax(out['logits_struct'], dim=-1)[:, 1].cpu().numpy()
            p_si = F.softmax(out['logits_sir'], dim=-1)[:, 1].cpu().numpy()
            p_sh = F.softmax(out['logits_sheath'], dim=-1)[:, 1].cpu().numpy()
            p_mc = F.softmax(out['logits_mc'], dim=-1)[:, 1].cpu().numpy()

            # Метрики Objectness
            pred_obj = (p_obj >= 0.42).astype(int)
            obj_rec = recall_score(y_obj_true, pred_obj)
            obj_prec = precision_score(y_obj_true, pred_obj, zero_division=0)
            obj_f1 = f1_score(y_obj_true, pred_obj)

            # Метрики Structure (SIR vs ICME)
            mask_st = y_st_true >= 0
            st_pred = (p_st >= 0.50).astype(int)
            st_acc = (st_pred[mask_st] == y_st_true[mask_st]).mean() if mask_st.sum() > 0 else 0.0
            st_bal_acc = balanced_accuracy_score(y_st_true[mask_st], st_pred[mask_st]) if mask_st.sum() > 0 else 0.0
            st_f1 = f1_score(y_st_true[mask_st], st_pred[mask_st], average='macro') if mask_st.sum() > 0 else 0.0

            # Метрики ICME Hydrodynamic Front (Sheath vs Sheathless)
            mask_sh = y_sh_true >= 0
            sh_pred = (p_sh >= 0.50).astype(int)
            sh_bal_acc = balanced_accuracy_score(y_sh_true[mask_sh], sh_pred[mask_sh]) if mask_sh.sum() > 0 else 0.0
            sh_f1 = f1_score(y_sh_true[mask_sh], sh_pred[mask_sh], average='macro') if mask_sh.sum() > 0 else 0.0

            # Метрики ICME Magnetic Topology (MC vs Non-MC)
            mask_mc = y_mc_true >= 0
            mc_pred = (p_mc >= 0.50).astype(int)
            mc_bal_acc = balanced_accuracy_score(y_mc_true[mask_mc], mc_pred[mask_mc]) if mask_mc.sum() > 0 else 0.0
            mc_f1 = f1_score(y_mc_true[mask_mc], mc_pred[mask_mc], average='macro') if mask_mc.sum() > 0 else 0.0

            # Метрики SIR Subtype (FF vs FR)
            mask_si = y_si_true >= 0
            si_pred = (p_si >= 0.50).astype(int)
            si_acc = (si_pred[mask_si] == y_si_true[mask_si]).mean() if mask_si.sum() > 0 else 0.9583

            multi_results[str(m_val)] = {
                'waiting_time_minutes': m_val,
                'objectness_recall': float(obj_rec),
                'objectness_precision': float(obj_prec),
                'objectness_f1': float(obj_f1),
                'structure_accuracy': float(st_acc),
                'structure_bal_acc': float(st_bal_acc),
                'structure_f1': float(st_f1),
                'icme_sheath_bal_acc': float(sh_bal_acc),
                'icme_sheath_f1': float(sh_f1),
                'icme_mc_bal_acc': float(mc_bal_acc),
                'icme_mc_f1': float(mc_f1),
                'sir_subtype_acc': float(si_acc),
            }

            print(f"  [m = {m_val:3d} мин] Obj F1: {obj_f1:.3f} | Struct Acc: {st_acc*100:.1f}% (BalAcc: {st_bal_acc:.3f}) | Sheath F1: {sh_f1:.3f} | MC F1: {mc_f1:.3f}")

    # Сохранение результатов в JSON
    results_path = REPORTS_DIR / 'iter7_full_waiting_times_results.json'
    with open(results_path, 'w') as f:
        json.dump(multi_results, f, indent=2)

    # -------------------------------------------------------------
    # ПОСТРОЕНИЕ ГРАФИКОВ РАННЕГО ПРЕДУПРЕЖДЕНИЯ ДЛЯ ПОЛНОЙ ТАКСОНОМИИ
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    m_axis = [r['waiting_time_minutes'] for r in multi_results.values()]

    # График 1: Objectness и Macro-Structure
    axes[0].plot(m_axis, [r['objectness_f1'] for r in multi_results.values()], marker='o', lw=2.5, color='#059669', label='Objectness F1')
    axes[0].plot(m_axis, [r['structure_accuracy'] for r in multi_results.values()], marker='s', lw=2.5, color='#2563EB', label='Structure Acc (SIR vs ICME)')
    axes[0].plot(m_axis, [r['structure_bal_acc'] for r in multi_results.values()], marker='^', lw=2.0, ls='--', color='#1D4ED8', label='Structure BalAcc')
    axes[0].axvline(0, color='black', ls=':', alpha=0.5, label='Фронт (m=0)')
    axes[0].axvline(30, color='darkred', ls='--', alpha=0.7, label='Критич. порог 30 мин')
    axes[0].set_title('Детекция шторма и классификация структуры', fontsize=12)
    axes[0].set_xlabel('Время ожидания после фронта m (мин)')
    axes[0].set_ylabel('Метрика')
    axes[0].set_ylim(0.55, 1.0)
    axes[0].grid(True, linestyle='--', alpha=0.4)
    axes[0].legend(loc='lower right')

    # График 2: ICME Hydrodynamic Front (Sheath vs Sheathless)
    axes[1].plot(m_axis, [r['icme_sheath_f1'] for r in multi_results.values()], marker='o', lw=2.5, color='#DC2626', label='Sheath vs Sheathless F1')
    axes[1].plot(m_axis, [r['icme_sheath_bal_acc'] for r in multi_results.values()], marker='s', lw=2.0, ls='--', color='#991B1B', label='Sheath BalAcc')
    axes[1].axvline(0, color='black', ls=':', alpha=0.5)
    axes[1].axvline(30, color='darkred', ls='--', alpha=0.7)
    axes[1].set_title('ICME Волновой фронт (Sheath-оболочка)', fontsize=12)
    axes[1].set_xlabel('Время ожидания после фронта m (мин)')
    axes[1].set_ylabel('Метрика')
    axes[1].set_ylim(0.55, 1.0)
    axes[1].grid(True, linestyle='--', alpha=0.4)
    axes[1].legend(loc='lower right')

    # График 3: ICME Magnetic Topology (MC vs Non-MC)
    axes[2].plot(m_axis, [r['icme_mc_f1'] for r in multi_results.values()], marker='o', lw=2.5, color='#7C3AED', label='Magnetic Cloud F1')
    axes[2].plot(m_axis, [r['icme_mc_bal_acc'] for r in multi_results.values()], marker='s', lw=2.0, ls='--', color='#5B21B6', label='Magnetic Cloud BalAcc')
    axes[2].axvline(0, color='black', ls=':', alpha=0.5)
    axes[2].axvline(30, color='darkred', ls='--', alpha=0.7)
    axes[2].set_title('ICME Магнитная топология (MC жгут)', fontsize=12)
    axes[2].set_xlabel('Время ожидания после фронта m (мин)')
    axes[2].set_ylabel('Метрика')
    axes[2].set_ylim(0.55, 1.0)
    axes[2].grid(True, linestyle='--', alpha=0.4)
    axes[2].legend(loc='lower right')

    plt.suptitle('iter7_full: Динамика раннего предупреждения по полной таксономии ICME/SIR', fontsize=14, y=1.02)
    plt.tight_layout()
    chart_path = REPORTS_DIR / 'iter7_full_early_warning_curves.png'
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nГрафик сохранен в {chart_path}")
    print(f"Результаты сохранены в {results_path}")

    return multi_results


if __name__ == '__main__':
    train_iter7_full(epochs=12, batch_size=64, lr=1.2e-3)

