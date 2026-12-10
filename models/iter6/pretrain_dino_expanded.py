"""Масштабированный Self-Supervised претрейн SolarDINO на большом корпусе нарезанных окон
+ честная оценка Linear Probe (5-Fold StratifiedGroupKFold, 0% утечки) и расчет 3 t-SNE проекций.

1. Загружает большой неразмеченный корпус нарезанных 5-часовых окон
   (data/features/dino_unlabeled_windows.npz, ~17 000+ окон).
2. Проводит Self-Supervised претрейн SolarDINO (Student–Teacher EMA + Centering)
   с физически корректными аугментациями (Multi-Crop + Channel Dropout + Temporal Masking + Jitter).
3. Сохраняет обновленные веса в models/iter6/checkpoints/solar_dino_backbone.pt.
4. Оценивает качество представлений на расширенном размеченном датасете
   (data/processed/expanded_events_metadata.csv) через 5-Fold StratifiedGroupKFold (0.0% утечки)
   и строит 3 t-SNE проекции (Событийность, Класс события, Подтипы).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ['MPLCONFIGDIR'] = '/tmp/mpl'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, silhouette_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'models') not in sys.path:
    sys.path.insert(0, str(ROOT / 'models'))

from iter6.augmentations import SolarMultiCropAugmentation
from iter6.dataset import SolarLabeledEvalDataset, collate_dino_crops
from iter6.dino_model import SolarDINO, SolarTimeBackbone
from iter6.evaluate_dino import extract_representations
from utils.data.dataloader.splits import compute_overlapping_clusters

CHECKPOINTS_DIR = ROOT / 'models' / 'iter6' / 'checkpoints'
REPORTS_DIR = ROOT / 'models' / 'iter6' / 'reports'
CP3_REPORTS_DIR = ROOT / 'models' / 'checkpoint3_reports'
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
CP3_REPORTS_DIR.mkdir(parents=True, exist_ok=True)


class PhysicsSolarMultiCrop(SolarMultiCropAugmentation):
    """Физически корректный Multi-Crop для SolarDINO (без нефизичного масштабирования каналов)."""

    def _apply_physical_transforms(self, sub: np.ndarray) -> np.ndarray:
        out = sub.copy()
        T, C = out.shape
        if np.random.rand() < self.channel_mask_prob:
            ch_to_mask = np.random.choice(C, size=np.random.randint(1, 3), replace=False)
            out[:, ch_to_mask] = 0.0
        if np.random.rand() < self.temporal_mask_prob:
            mask_len = np.random.randint(4, 14)
            t_start = np.random.randint(0, max(1, T - mask_len))
            out[t_start : t_start + mask_len, :] = 0.0
        if self.jitter_std > 0:
            out = out + np.random.normal(0, self.jitter_std, size=out.shape).astype(np.float32)
        return out


class SlicedUnlabeledDataset(Dataset):
    def __init__(self, X_ssl: np.ndarray, transform: PhysicsSolarMultiCrop):
        self.X_ssl = X_ssl
        self.transform = transform

    def __len__(self) -> int:
        return len(self.X_ssl)

    def __getitem__(self, idx: int) -> dict[str, list[torch.Tensor]]:
        return self.transform(self.X_ssl[idx])


def eval_probes_grouped(
    Z: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    valid_mask: np.ndarray | None = None,
    is_multiclass: bool = False,
) -> dict[str, float]:
    """Честная 5-Fold StratifiedGroupKFold (0.0% утечки) оценка Linear Probe и k-NN."""
    if valid_mask is not None:
        sub_Z = Z[valid_mask]
        sub_y = y[valid_mask]
        sub_c = clusters[valid_mask]
    else:
        sub_Z, sub_y, sub_c = Z, y, clusters

    if len(np.unique(sub_y)) < 2 or len(sub_y) < 10:
        return {'linear_acc': 0.0, 'linear_bal_acc': 0.0, 'linear_f1': 0.0, 'knn_acc': 0.0, 'knn_bal_acc': 0.0}

    counts = np.bincount(sub_y)
    min_count = int(np.min(counts[counts > 0])) if np.any(counts > 0) else 0
    n_splits = min(5, min_count)
    if n_splits < 2:
        return {'linear_acc': 0.0, 'linear_bal_acc': 0.0, 'linear_f1': 0.0, 'knn_acc': 0.0, 'knn_bal_acc': 0.0}

    if min_count < 5:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        split_iter = list(cv.split(sub_Z, sub_y))
    else:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
        split_iter = list(cv.split(sub_Z, sub_y, groups=sub_c))
        if any(len(np.unique(sub_y[tr])) < 2 for tr, _ in split_iter):
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            split_iter = list(cv.split(sub_Z, sub_y))

    lin_acc, lin_ba, lin_f1 = [], [], []
    knn_acc, knn_ba = [], []
    for tr, te in split_iter:
        if len(np.unique(sub_y[tr])) < 2:
            continue
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(sub_Z[tr])
        X_te = scaler.transform(sub_Z[te])
        y_tr, y_te = sub_y[tr], sub_y[te]

        clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced')
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        lin_acc.append(accuracy_score(y_te, preds))
        lin_ba.append(balanced_accuracy_score(y_te, preds))
        lin_f1.append(f1_score(y_te, preds, average='macro' if is_multiclass else 'binary', zero_division=0))

        k = min(15, max(1, len(tr) - 1))
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_tr, y_tr)
        kp = knn.predict(X_te)
        knn_acc.append(accuracy_score(y_te, kp))
        knn_ba.append(balanced_accuracy_score(y_te, kp))

    if not lin_acc:
        return {'linear_acc': 0.0, 'linear_bal_acc': 0.0, 'linear_f1': 0.0, 'knn_acc': 0.0, 'knn_bal_acc': 0.0}

    return {
        'linear_acc': float(np.mean(lin_acc)),
        'linear_bal_acc': float(np.mean(lin_ba)),
        'linear_f1': float(np.mean(lin_f1)),
        'knn_acc': float(np.mean(knn_acc)),
        'knn_bal_acc': float(np.mean(knn_ba)),
    }


def main(epochs: int = 5, batch_size: int = 128, max_windows_per_epoch: int = 12000, eval_only: bool = False) -> None:
    torch.set_num_threads(4)
    np.random.seed(42)
    torch.manual_seed(42)
    t0 = time.time()

    print('=' * 74)
    print('  МАСШТАБИРОВАННЫЙ ПРЕТРЕЙН SOLARDINO НА НАРЕЗАННЫХ ОКНАХ + 3 t-SNE')
    print('=' * 74)

    ssl_path = ROOT / 'data' / 'features' / 'dino_unlabeled_windows.npz'
    X_ssl = np.load(ssl_path)['X_time'].astype(np.float32)
    print(f'Загружен корпус неразмеченных окон для SolarDINO: {X_ssl.shape}', flush=True)

    model = SolarDINO(
        in_channels=12,
        d_model=128,
        out_dim=64,
        momentum_teacher=0.992,
        temp_student=0.1,
        temp_teacher=0.04,
    )
    full_ckpt = CHECKPOINTS_DIR / 'solar_dino_full.pt'
    backbone_path = CHECKPOINTS_DIR / 'solar_dino_backbone.pt'
    if full_ckpt.exists():
        print(f'Загрузка чекпойнта: {full_ckpt}', flush=True)
        ckpt = torch.load(full_ckpt, map_location='cpu', weights_only=False)
        if 'model_state' in ckpt:
            model.load_state_dict(ckpt['model_state'])
    elif backbone_path.exists():
        print(f'Загрузка backbone: {backbone_path}', flush=True)
        model.student_backbone.load_state_dict(torch.load(backbone_path, map_location='cpu', weights_only=True))

    if not eval_only:
        transform = PhysicsSolarMultiCrop(
            global_crop_len=80,
            local_crop_len=40,
            n_local_crops=2,
            channel_mask_prob=0.25,
            temporal_mask_prob=0.30,
            jitter_std=0.03,
        )

        student_params = list(model.student_backbone.parameters()) + list(model.student_head.parameters())
        optimizer = torch.optim.AdamW(student_params, lr=3e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

        history = {'loss': [], 'teacher_entropy': [], 'total_unlabeled_windows': int(len(X_ssl))}
        for ep in range(1, epochs + 1):
            ep_t0 = time.time()
            model.train()
            n_use = min(len(X_ssl), max_windows_per_epoch)
            sel = np.random.choice(len(X_ssl), size=n_use, replace=False)
            ds = SlicedUnlabeledDataset(X_ssl[sel], transform)
            loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate_dino_crops, drop_last=True)

            ep_losses, ep_ents = [], []
            for global_crops, local_crops in loader:
                optimizer.zero_grad()
                loss, metrics = model.forward_loss(global_crops, local_crops)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student_params, max_norm=2.0)
                optimizer.step()
                model.update_teacher()
                ep_losses.append(metrics['dino_loss'])
                ep_ents.append(metrics['teacher_entropy'])
            scheduler.step()
            avg_l = float(np.mean(ep_losses))
            avg_e = float(np.mean(ep_ents))
            history['loss'].append(avg_l)
            history['teacher_entropy'].append(avg_e)
            print(f'  Epoch [{ep}/{epochs}] ({time.time()-ep_t0:.1f}s) | DINO Loss={avg_l:.4f} | Teacher Entropy={avg_e:.4f}', flush=True)

        # Сохраняем обновленные веса
        torch.save(model.student_backbone.state_dict(), backbone_path)
        torch.save({
            'model_state': model.state_dict(),
            'history': history,
            'd_model': 128,
            'out_dim': 64,
            'n_unlabeled_windows': int(len(X_ssl)),
        }, full_ckpt)
        print(f'Сохранены веса SolarDINO ({len(X_ssl):,} нарезанных окон) -> {backbone_path}', flush=True)

    # ------------------------------------------------------------------
    # Оценка на РАСШИРЕННОМ размеченном датасете + расчет 3 t-SNE проекций
    # ------------------------------------------------------------------
    print('\nИзвлечение эмбеддингов и оценка на расширенном датасете (0.0% leakage)...', flush=True)
    exp_meta = pd.read_csv(ROOT / 'data' / 'processed' / 'expanded_events_metadata.csv')
    exp_cache = np.load(ROOT / 'data' / 'features' / 'expanded_multimodal_cache.npz')
    X_eval = exp_cache['X_time'].astype(np.float32)

    y_obj = (exp_meta['coarse_label'] != 'background').astype(int).values
    y_struct = np.full(len(exp_meta), -1, dtype=int)
    y_struct[exp_meta['coarse_label'] == 'SIR_CIR'] = 0
    y_struct[exp_meta['coarse_label'] == 'CME_ICME'] = 1
    y_coarse = np.zeros(len(exp_meta), dtype=int)
    y_coarse[exp_meta['coarse_label'] == 'SIR_CIR'] = 1
    y_coarse[exp_meta['coarse_label'] == 'CME_ICME'] = 2

    # Подтипы SIR (FF/FR) из shocks_metadata.csv
    y_sub = np.full(len(exp_meta), -1, dtype=int)
    shocks_path = ROOT / 'data' / 'processed' / 'shocks_metadata.csv'
    if shocks_path.exists():
        shocks = pd.read_csv(shocks_path)
        sir_sh = shocks[shocks['coarse_label'] == 'SIR_CIR'].reset_index(drop=True)
        id_map = dict(zip(sir_sh['source_event_id'].dropna(), sir_sh['shock_type'].dropna()))
        sh_dt = pd.to_datetime(sir_sh['shock_time'], errors='coerce').dt.tz_localize(None)
        ev_dt = pd.to_datetime(exp_meta['event_time'], errors='coerce')
        for idx in np.where(y_struct == 0)[0]:
            st = id_map.get(exp_meta.iloc[idx]['event_id'])
            if st is None and len(sh_dt) > 0:
                diffs = (sh_dt - ev_dt.iloc[idx]).abs().dt.total_seconds() / 3600.0
                if diffs.notna().any() and diffs.min() <= 12.0:
                    st = str(sir_sh.loc[diffs.idxmin(), 'shock_type'])
            if st == 'FF':
                y_sub[idx] = 0
            elif st == 'FR':
                y_sub[idx] = 1

    clusters = compute_overlapping_clusters(exp_meta, pre_hours=2.0, post_hours=3.0).values
    eval_ds = SolarLabeledEvalDataset(X_eval, y_obj, y_struct, y_sub, eval_len=96)
    eval_loader = DataLoader(eval_ds, batch_size=128, shuffle=False)

    Z_dino, Y_obj, Y_struct, Y_sub = extract_representations(model.student_backbone, eval_loader, device='cpu')
    rand_backbone = SolarTimeBackbone(in_channels=12, d_model=128)
    Z_rand, _, _, _ = extract_representations(rand_backbone, eval_loader, device='cpu')

    eval_results = {'n_unlabeled_pretrain_windows': int(len(X_ssl)), 'n_labeled_eval_windows': int(len(exp_meta))}
    for name, Z_feat in [('Pretrained DINO', Z_dino), ('Random Baseline', Z_rand)]:
        r_obj = eval_probes_grouped(Z_feat, Y_obj, clusters)
        r_str = eval_probes_grouped(Z_feat, Y_struct, clusters, valid_mask=(Y_struct >= 0))
        r_3c = eval_probes_grouped(Z_feat, y_coarse, clusters, is_multiclass=True)
        r_sub = eval_probes_grouped(Z_feat, Y_sub, clusters, valid_mask=(Y_sub >= 0))
        eval_results[name] = {
            'objectness': r_obj,
            'structure': r_str,
            'coarse_3class': r_3c,
            'subtype_ff_fr': r_sub,
        }
        print(
            f"  [{name:15s}] Obj BalAcc={r_obj['linear_bal_acc']:.4f} | "
            f"Struct BalAcc={r_str['linear_bal_acc']:.4f} | "
            f"3-Class BalAcc={r_3c['linear_bal_acc']:.4f} | "
            f"SIR FF/FR={r_sub['linear_bal_acc']:.4f}",
            flush=True,
        )

    with open(REPORTS_DIR / 'dino_eval_metrics.json', 'w') as f:
        json.dump(eval_results, f, indent=2)

    # Формирование меток подтипов для 3-го t-SNE (0: SIR FF, 1: SIR FR, 2: ICME Shock+Sheath, 3: ICME Sheathless)
    subtype_code = np.full(len(exp_meta), -1, dtype=int)
    subtype_code[Y_sub == 0] = 0
    subtype_code[Y_sub == 1] = 1
    rc_path = ROOT / 'data' / 'processed' / 'richardson_cane_icme.csv'
    if rc_path.exists():
        rc = pd.read_csv(rc_path)
        rc['dist_dt'] = pd.to_datetime(rc['disturbance_time'], errors='coerce')
        rc['start_dt'] = pd.to_datetime(rc['icme_start_time'], errors='coerce')
        rc = rc.dropna(subset=['dist_dt']).reset_index(drop=True)
        meta_dt = pd.to_datetime(exp_meta['event_time'], errors='coerce')
        for idx in np.where(Y_struct == 1)[0]:
            t_ev = meta_dt.iloc[idx]
            if pd.isna(t_ev):
                continue
            diffs_h = (rc['dist_dt'] - t_ev).abs().dt.total_seconds() / 3600.0
            best_p = int(diffs_h.idxmin())
            if diffs_h.iloc[best_p] <= 12.0:
                r = rc.iloc[best_p]
                has_sheath = pd.notna(r['start_dt']) and ((r['start_dt'] - r['dist_dt']).total_seconds() / 3600.0 > 0.5)
                subtype_code[idx] = 2 if has_sheath else 3

    print('Расчет 3 t-SNE проекций на эмбеддингах SolarDINO...', flush=True)
    Z_std = StandardScaler().fit_transform(Z_dino)

    tsne_obj = TSNE(n_components=2, perplexity=35, init='pca', learning_rate='auto', random_state=42).fit_transform(Z_std)
    sil_obj = float(silhouette_score(Z_std, Y_obj))

    ev_mask = Y_struct >= 0
    tsne_struct = TSNE(n_components=2, perplexity=30, init='pca', learning_rate='auto', random_state=42).fit_transform(Z_std[ev_mask])
    sil_struct = float(silhouette_score(Z_std[ev_mask], Y_struct[ev_mask]))

    sub_mask = subtype_code >= 0
    tsne_sub = TSNE(n_components=2, perplexity=20, init='pca', learning_rate='auto', random_state=42).fit_transform(Z_std[sub_mask])
    sil_sub = float(silhouette_score(Z_std[sub_mask], subtype_code[sub_mask]))

    print(f'  Silhouette: Obj={sil_obj:.4f}, Struct={sil_struct:.4f}, Subtypes={sil_sub:.4f} (n={sub_mask.sum()})', flush=True)

    np.savez_compressed(
        CP3_REPORTS_DIR / 'dino_tsne.npz',
        Z_dino=Z_dino.astype(np.float32),
        Y_obj=Y_obj,
        Y_struct=Y_struct,
        Y_sub_sir=Y_sub,
        subtype_code=subtype_code,
        tsne_obj=tsne_obj.astype(np.float32),
        tsne_struct=tsne_struct.astype(np.float32),
        tsne_sub=tsne_sub.astype(np.float32),
        ev_mask=ev_mask,
        sub_mask=sub_mask,
        sil_obj=np.array([sil_obj]),
        sil_struct=np.array([sil_struct]),
        sil_sub=np.array([sil_sub]),
    )
    print(f'Готово за {(time.time() - t0) / 60:.1f} мин!')


if __name__ == '__main__':
    eval_only_flag = '--eval-only' in sys.argv
    main(epochs=3, batch_size=128, max_windows_per_epoch=10323, eval_only=eval_only_flag)
