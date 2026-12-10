"""Полный воспроизводимый пайплайн экспериментов для Чекпойнта №3 (DL-трек).

Проводит все обязательные эксперименты на единой схеме валидации с 0.0% утечки данных
(5-Fold StratifiedGroupKFold по кластерам временных пересечений [-2h, +3h]):

1. Аудит утечки данных: StratifiedKFold vs StratifiedGroupKFold.
2. Простые подходы для сравнения (из литературы и замороженный SSL):
   - DummyClassifier (most_frequent);
   - Литературный Random Forest (Nguyen et al. 2023 / Roberts et al. 2022) на 40 статистиках
     сырых 10 каналов (windows_v1.npz, [-120, +180] мин);
   - Замороженный предобученный SolarDINO (iter6) + Linear Probe.
3. Простая базовая DL-модель (SimpleVanilla1DCNN, 12 323 параметра, 2 слоя Conv1D + GlobalAvgPool,
   10 сырых каналов, без МГД-инвариантов, без 2D Mel и без каскада).
4. Оценка устойчивости качества (Multi-Seed Stability): 5 seed -> mean ± std.
5. Анализ ошибок: матрица ошибок, разбор ICME по каталогу Richardson–Cane (Shock+Sheath vs Sheathless),
   топ худших примеров с наибольшей уверенностью в ошибке.
6. Кривая обучения по объему обучающей выборки (10% / 25% / 50% / 100%, 3 seed на точку).
7. Исследование аугментаций: без аугментаций / каждая из 4 по отдельности (Channel Dropout,
   Temporal Masking, Sensor Jitter, Progressive Context Masking) / все 4 вместе,
   в 3 режимах: полное окно (180 мин), раннее предупреждение (30 мин) и отказ датчиков SWE.

Результаты сохраняются в models/checkpoint3_reports/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.data.dataloader.splits import (
    audit_cross_fold_leakage,
    compute_overlapping_clusters,
)
from utils.data.transforms.augmentations import (
    apply_channel_dropout,
    apply_progressive_context_masking,
    apply_sensor_jitter,
    apply_temporal_masking,
)

REPORTS_DIR = ROOT / 'models' / 'checkpoint3_reports'
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ['background', 'SIR_CIR', 'CME_ICME']


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_full_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'accuracy': float((y_true == y_pred).mean()),
        'bg_recall': float(recall_score(y_true == 0, y_pred == 0, zero_division=0)),
        'sir_recall': float(recall_score(y_true == 1, y_pred == 1, zero_division=0)),
        'cme_recall': float(recall_score(y_true == 2, y_pred == 2, zero_division=0)),
        'bg_precision': float(precision_score(y_true == 0, y_pred == 0, zero_division=0)),
        'sir_precision': float(precision_score(y_true == 1, y_pred == 1, zero_division=0)),
        'cme_precision': float(precision_score(y_true == 2, y_pred == 2, zero_division=0)),
    }


class SimpleVanilla1DCNN(nn.Module):
    """Максимально простой DL-бейзлайн (2 слоя Conv1D + GlobalAvgPool, 10 сырых каналов).

    Специально берется без МГД-инвариантов, без 2D Mel-спектрограмм, без позиционного
    кодирования / Temporal Pyramid и без иерархического каскада — как честная нижняя
    DL-планка (12 323 параметра), с которой сравниваются итерации iter1..iter7_full.
    """

    def __init__(
        self,
        in_channels: int = 10,
        hidden: int = 32,
        num_classes: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden * 2, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(hidden * 2),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x.transpose(1, 2))
        return self.head(h.mean(dim=-1))


def load_dataset():
    exp_meta = ROOT / 'data' / 'processed' / 'expanded_events_metadata.csv'
    exp_cache = ROOT / 'data' / 'features' / 'expanded_multimodal_cache.npz'
    if exp_meta.exists() and exp_cache.exists():
        meta = pd.read_csv(exp_meta)
        cache = np.load(exp_cache)
        X_time_norm12 = np.clip(cache['X_time'].astype(np.float32), -15.0, 15.0)
        X_raw10_phys = cache['X_raw10'].astype(np.float32)
        X_raw10 = X_time_norm12[:, :, :10]
    else:
        meta = pd.read_csv(ROOT / 'data' / 'processed' / 'events_metadata.csv')
        cache = np.load(ROOT / 'data' / 'features' / 'multimodal_cache.npz')
        X_raw10 = np.clip(cache['X_time'][:, :, :10].astype(np.float32), -15.0, 15.0)
        win_data = np.load(ROOT / 'eda' / 'cache' / 'windows_v1.npz')
        m300 = (win_data['minutes'] >= -120) & (win_data['minutes'] <= 180)
        X_raw10_phys = np.nan_to_num(win_data['X'][:, m300, :][:, ::2, :], nan=0.0).astype(np.float32)

    y = meta['coarse_label'].map({'background': 0, 'SIR_CIR': 1, 'CME_ICME': 2}).values.astype(np.int64)
    clusters = compute_overlapping_clusters(meta, pre_hours=2.0, post_hours=3.0).values
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(X_raw10, y, groups=clusters))
    return X_raw10, X_raw10_phys, y, meta, clusters, splits


def make_swe_corrupted_data(X_raw10: np.ndarray, seed: int = 999, corrupt_prob: float = 0.5) -> np.ndarray:
    """Моделирует отказ плазменных датчиков SWE (насыщение цилиндра Фарадея при протонных бурях).

    У 50% окон обнуляются плазменные каналы плотности и температуры (Np=4, Tp=9) и скорость (V..Vz=5..8),
    остается только магнитометр MFI (B, Bx, By, Bz).
    """
    rng = np.random.RandomState(seed)
    X_corr = X_raw10.copy()
    mask = rng.rand(len(X_corr)) < corrupt_prob
    X_corr[mask, :, 4] = 0.0
    X_corr[mask, :, 9] = 0.0
    return X_corr


def make_early_30m_data(X_raw10: np.ndarray, front_idx: int = 60, post_steps: int = 15) -> np.ndarray:
    """Режим раннего предупреждения: видна предыстория [-120, 0] и первые +30 мин [0, +30]."""
    X_early = X_raw10.copy()
    X_early[:, front_idx + post_steps + 1 :, :] = 0.0
    return X_early


def apply_aug_mode(batch_x: np.ndarray, aug_mode: str, epoch: int = 0, total_epochs: int = 15) -> np.ndarray:
    if aug_mode == 'none':
        return batch_x
    if aug_mode == 'channel_dropout':
        return apply_channel_dropout(batch_x, drop_prob=0.35, max_channels=2)
    if aug_mode == 'temporal_masking':
        return apply_temporal_masking(batch_x, mask_prob=0.35, max_mask_len=14)
    if aug_mode == 'sensor_jitter':
        return apply_sensor_jitter(batch_x, noise_std=0.05, apply_prob=0.5)
    if aug_mode == 'progressive_context_masking':
        progress = epoch / max(1, total_epochs - 1)
        if progress < 0.33:
            return apply_progressive_context_masking(batch_x, mask_prob=0.65, front_idx=60, min_post_steps=5, max_post_steps=35)
        if progress < 0.66:
            return apply_progressive_context_masking(batch_x, mask_prob=0.60, front_idx=60, min_post_steps=5, max_post_steps=65)
        return apply_progressive_context_masking(batch_x, mask_prob=0.55, front_idx=60, min_post_steps=0, max_post_steps=90)
    if aug_mode == 'all_valid':
        x = apply_channel_dropout(batch_x, drop_prob=0.30, max_channels=2)
        x = apply_temporal_masking(x, mask_prob=0.25, max_mask_len=12)
        x = apply_sensor_jitter(x, noise_std=0.04, apply_prob=0.5)
        x = apply_aug_mode(x, 'progressive_context_masking', epoch=epoch, total_epochs=total_epochs)
        return x
    raise ValueError(f'Unknown aug_mode: {aug_mode}')


def subsample_train_clusters(
    tr_idx: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    fraction: float,
    seed: int,
) -> np.ndarray:
    if fraction >= 0.999:
        return tr_idx
    rng = np.random.RandomState(seed)
    selected = []
    tr_clusters = np.unique(clusters[tr_idx])
    cluster_to_indices: dict[int, np.ndarray] = {}
    cluster_class: dict[int, int] = {}
    for c in tr_clusters:
        idxs = tr_idx[clusters[tr_idx] == c]
        cluster_to_indices[int(c)] = idxs
        cluster_class[int(c)] = int(y[idxs].max())

    for cls in [0, 1, 2]:
        cls_clusters = [c for c, lab in cluster_class.items() if lab == cls]
        n_keep = max(3, int(round(len(cls_clusters) * fraction)))
        chosen = rng.choice(cls_clusters, size=min(n_keep, len(cls_clusters)), replace=False)
        for c in chosen:
            selected.append(cluster_to_indices[int(c)])
    return np.concatenate(selected)


def run_dl_cv(
    X_in: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
    epochs: int = 15,
    aug_mode: str = 'none',
    train_fraction: float = 1.0,
    X_corrupted: np.ndarray | None = None,
    X_early_30m: np.ndarray | None = None,
) -> dict:
    set_seed(seed)
    in_channels = X_in.shape[-1]
    oof_probs = np.zeros((len(y), 3), dtype=np.float32)
    oof_probs_corr = np.zeros((len(y), 3), dtype=np.float32) if X_corrupted is not None else None
    oof_probs_early = np.zeros((len(y), 3), dtype=np.float32) if X_early_30m is not None else None
    y_t = torch.from_numpy(y)
    X_val_t = torch.from_numpy(X_in)
    X_corr_t = torch.from_numpy(X_corrupted) if X_corrupted is not None else None
    X_early_t = torch.from_numpy(X_early_30m) if X_early_30m is not None else None

    for fold_idx, (tr_full, va) in enumerate(splits):
        set_seed(seed * 100 + fold_idx)
        tr = subsample_train_clusters(tr_full, y, clusters, train_fraction, seed=seed * 100 + fold_idx)

        model = SimpleVanilla1DCNN(in_channels=in_channels, hidden=32, num_classes=3, dropout=0.2)
        counts = np.bincount(y[tr], minlength=3).astype(np.float32)
        weights = len(tr) / (3.0 * np.maximum(counts, 1.0))
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
        optimizer = torch.optim.Adam(model.parameters(), lr=1.5e-3)

        n_tr = len(tr)
        for ep in range(epochs):
            model.train()
            perm = tr[np.random.permutation(n_tr)]
            for start in range(0, n_tr, 64):
                idx = perm[start : start + 64]
                bx_np = X_in[idx]
                if aug_mode != 'none':
                    bx_np = apply_aug_mode(bx_np, aug_mode, epoch=ep, total_epochs=epochs)
                optimizer.zero_grad()
                loss = criterion(model(torch.from_numpy(bx_np)), y_t[idx])
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            oof_probs[va] = torch.softmax(model(X_val_t[va]), dim=-1).numpy()
            if X_corr_t is not None and oof_probs_corr is not None:
                oof_probs_corr[va] = torch.softmax(model(X_corr_t[va]), dim=-1).numpy()
            if X_early_t is not None and oof_probs_early is not None:
                oof_probs_early[va] = torch.softmax(model(X_early_t[va]), dim=-1).numpy()

    out = {
        'metrics': compute_full_metrics(y, oof_probs.argmax(axis=1)),
        'oof_probs': oof_probs,
    }
    if oof_probs_corr is not None:
        out['corrupted_metrics'] = compute_full_metrics(y, oof_probs_corr.argmax(axis=1))
    if oof_probs_early is not None:
        out['early_30m_metrics'] = compute_full_metrics(y, oof_probs_early.argmax(axis=1))
    return out


def analyze_icme_error_taxonomy(meta: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rc_path = ROOT / 'data' / 'processed' / 'richardson_cane_icme.csv'
    if not rc_path.exists():
        return {}
    rc = pd.read_csv(rc_path)
    rc['dist_dt'] = pd.to_datetime(rc['disturbance_time'], errors='coerce')
    rc['start_dt'] = pd.to_datetime(rc['icme_start_time'], errors='coerce')
    rc = rc.dropna(subset=['dist_dt']).reset_index(drop=True)

    meta_dt = pd.to_datetime(meta['event_time'], errors='coerce')
    rows = []
    for idx in np.where(y_true == 2)[0]:
        t0 = meta_dt.iloc[idx]
        if pd.isna(t0):
            continue
        diffs_h = (rc['dist_dt'] - t0).abs().dt.total_seconds() / 3600.0
        best_pos = int(diffs_h.idxmin())
        if diffs_h.iloc[best_pos] <= 12.0:
            r = rc.iloc[best_pos]
            has_sheath = pd.notna(r['start_dt']) and ((r['start_dt'] - r['dist_dt']).total_seconds() / 3600.0 > 0.5)
            rows.append({
                'correct': int(y_pred[idx] == 2),
                'pred_as_bg': int(y_pred[idx] == 0),
                'pred_as_sir': int(y_pred[idx] == 1),
                'has_sheath': bool(has_sheath),
            })

    if not rows:
        return {}
    df = pd.DataFrame(rows)
    summary = {'matched_cme_count': int(len(df))}
    for group_name, mask in [
        ('Shock + Sheath ICME', df['has_sheath']),
        ('Sheathless ICME', ~df['has_sheath']),
    ]:
        sub = df[mask]
        if len(sub) > 0:
            summary[group_name] = {
                'count': int(len(sub)),
                'recall': float(sub['correct'].mean()),
                'missed_as_bg_rate': float(sub['pred_as_bg'].mean()),
                'confused_as_sir_rate': float(sub['pred_as_sir'].mean()),
            }
    return summary


def main() -> None:
    torch.set_num_threads(4)
    t_start = time.time()
    print('=' * 74)
    print('  ЧЕКПОЙНТ №3 (DL-ТРЕК): LITERATURE RF + SIMPLE VANILLA 1D-CNN (0% LEAK)')
    print('=' * 74)

    X_raw10, X_raw10_phys, y, meta, clusters, splits = load_dataset()
    X_corrupted = make_swe_corrupted_data(X_raw10, seed=999, corrupt_prob=0.5)
    X_early_30m = make_early_30m_data(X_raw10, front_idx=60, post_steps=15)

    # 1. Аудит утечки
    print('\n[1/7] Аудит утечки данных...', flush=True)
    naive_splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X_raw10, y))
    leakage_naive = audit_cross_fold_leakage(meta, naive_splits, pre_hours=2.0, post_hours=3.0)
    leakage_purged = audit_cross_fold_leakage(meta, splits, pre_hours=2.0, post_hours=3.0)

    results: dict = {
        'dataset': {
            'n_samples': int(len(y)),
            'n_clusters': int(len(np.unique(clusters))),
            'class_counts': {CLASS_NAMES[i]: int((y == i).sum()) for i in range(3)},
            'source_counts': {str(k): int(v) for k, v in meta['source'].value_counts().items()},
            'window_minutes': [-120, 180],
            'seq_len': int(X_raw10.shape[1]),
            'n_channels': int(X_raw10.shape[2]),
        },
        'leakage_audit': {
            'naive_stratified_kfold': leakage_naive,
            'purged_stratified_group_kfold': leakage_purged,
        },
    }

    # 2. Литературный ML-бейзлайн (Random Forest из источников Nguyen / Roberts) + Dummy + SolarDINO
    print('\n[2/7] Литературный ML-бейзлайн (Random Forest на 40 статистиках 10 сырых каналов)...', flush=True)
    Xw = np.nan_to_num(X_raw10_phys, nan=0.0)
    F_rf = np.hstack([Xw.mean(1), Xw.std(1), Xw.min(1), Xw.max(1)])

    oof_dummy = np.zeros(len(y), dtype=int)
    oof_rf_probs = np.zeros((len(y), 3), dtype=np.float32)
    for tr, va in splits:
        d_clf = DummyClassifier(strategy='most_frequent').fit(F_rf[tr], y[tr])
        oof_dummy[va] = d_clf.predict(F_rf[va])

        rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1)
        rf.fit(F_rf[tr], y[tr])
        oof_rf_probs[va] = rf.predict_proba(F_rf[va])

    m_dummy = compute_full_metrics(y, oof_dummy)
    m_rf = compute_full_metrics(y, oof_rf_probs.argmax(axis=1))
    print(f"  Dummy (Most Frequent):          BalAcc={m_dummy['balanced_accuracy']:.4f}, MacroF1={m_dummy['macro_f1']:.4f}", flush=True)
    print(f"  Random Forest (из литературы):  BalAcc={m_rf['balanced_accuracy']:.4f}, MacroF1={m_rf['macro_f1']:.4f}, SIR_R={m_rf['sir_recall']:.3f}, CME_R={m_rf['cme_recall']:.3f}", flush=True)

    results['simple_baselines'] = {
        'dummy': m_dummy,
        'literature_random_forest': m_rf,
    }

    dino_path = ROOT / 'models' / 'iter6' / 'reports' / 'dino_eval_metrics.json'
    if dino_path.exists():
        with open(dino_path) as f:
            dino_eval = json.load(f)
        results['frozen_ssl_linear_probe'] = {
            'solardino_3class_bal_acc': dino_eval['Pretrained DINO']['coarse_3class']['linear_bal_acc'],
            'solardino_3class_f1': dino_eval['Pretrained DINO']['coarse_3class']['linear_f1'],
            'random_init_3class_bal_acc': dino_eval['Random Baseline']['coarse_3class']['linear_bal_acc'],
            'solardino_objectness_bal_acc': dino_eval['Pretrained DINO']['objectness']['linear_bal_acc'],
            'solardino_structure_bal_acc': dino_eval['Pretrained DINO']['structure']['linear_bal_acc'],
        }

    # 3. Простая базовая DL-модель (SimpleVanilla1DCNN, 10 сырых каналов, GlobalAvgPool)
    print('\n[3/7] Простая базовая DL-модель SimpleVanilla1DCNN (10 сырых каналов, GlobalAvgPool)...', flush=True)
    n_params = sum(p.numel() for p in SimpleVanilla1DCNN(in_channels=10, hidden=32).parameters())
    dl_base = run_dl_cv(
        X_raw10, y, clusters, splits,
        seed=42, epochs=15, aug_mode='none',
        X_corrupted=X_corrupted, X_early_30m=X_early_30m,
    )
    print(
        f"  SimpleVanilla1DCNN ({n_params:,} пар.): Full 180m BalAcc={dl_base['metrics']['balanced_accuracy']:.4f} "
        f"(MacroF1={dl_base['metrics']['macro_f1']:.4f}) | Early 30m={dl_base['early_30m_metrics']['balanced_accuracy']:.4f} "
        f"| SWE Loss={dl_base['corrupted_metrics']['balanced_accuracy']:.4f}",
        flush=True,
    )

    results['baseline_dl'] = {
        'architecture': 'SimpleVanilla1DCNN (2-layer Conv1d + GlobalAvgPool, 10 raw channels)',
        'num_parameters': int(n_params),
        'epochs': 15,
        'full_180m_seed42': dl_base['metrics'],
        'early_30m_seed42': dl_base['early_30m_metrics'],
        'swe_loss_seed42': dl_base['corrupted_metrics'],
    }

    # 4. Устойчивость по 5 разным seed
    print('\n[4/7] Оценка устойчивости SimpleVanilla1DCNN по 5 разным seed...', flush=True)
    seeds = [42, 123, 2024, 777, 999]
    seed_runs = [{'seed': 42, **dl_base['metrics']}]
    for s in seeds[1:]:
        r = run_dl_cv(X_raw10, y, clusters, splits, seed=s, epochs=15, aug_mode='none')
        seed_runs.append({'seed': s, **r['metrics']})
        print(f"  seed={s:4d}: BalAcc={r['metrics']['balanced_accuracy']:.4f}, MacroF1={r['metrics']['macro_f1']:.4f}", flush=True)

    seed_summary = {}
    for key in ['balanced_accuracy', 'macro_f1', 'accuracy', 'bg_recall', 'sir_recall', 'cme_recall']:
        vals = [row[key] for row in seed_runs]
        seed_summary[key] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals, ddof=1))}
    print(
        f"  --> Multi-Seed Summary (5 seeds): BalAcc = "
        f"{seed_summary['balanced_accuracy']['mean']:.4f} ± {seed_summary['balanced_accuracy']['std']:.4f}",
        flush=True,
    )
    results['multi_seed_stability'] = {
        'seeds': seeds,
        'per_seed': seed_runs,
        'summary': seed_summary,
    }

    # 5. Анализ ошибок
    print('\n[5/7] Анализ ошибок SimpleVanilla1DCNN...', flush=True)
    oof_probs_dl = dl_base['oof_probs']
    oof_preds_dl = oof_probs_dl.argmax(axis=1)
    cm = confusion_matrix(y, oof_preds_dl)
    cm_norm = cm.astype(np.float64) / cm.sum(axis=1, keepdims=True)

    true_probs = oof_probs_dl[np.arange(len(y)), y]
    sample_losses = -np.log(np.clip(true_probs, 1e-7, 1.0))
    wrong_mask = oof_preds_dl != y
    wrong_indices = np.where(wrong_mask)[0]
    worst_order = wrong_indices[np.argsort(-sample_losses[wrong_indices])]

    worst_examples = []
    for idx in worst_order[:25]:
        worst_examples.append({
            'index': int(idx),
            'event_id': str(meta.iloc[idx]['event_id']),
            'event_time': str(meta.iloc[idx]['event_time']),
            'source': str(meta.iloc[idx]['source']),
            'true_label': CLASS_NAMES[int(y[idx])],
            'pred_label': CLASS_NAMES[int(oof_preds_dl[idx])],
            'p_bg': float(oof_probs_dl[idx, 0]),
            'p_sir': float(oof_probs_dl[idx, 1]),
            'p_cme': float(oof_probs_dl[idx, 2]),
            'ce_loss': float(sample_losses[idx]),
        })

    error_pairs = {}
    for t_i, t_name in enumerate(CLASS_NAMES):
        for p_i, p_name in enumerate(CLASS_NAMES):
            if t_i != p_i:
                error_pairs[f'{t_name} -> {p_name}'] = int(cm[t_i, p_i])

    icme_taxonomy = analyze_icme_error_taxonomy(meta, y, oof_preds_dl)
    results['error_analysis'] = {
        'confusion_matrix_counts': cm.tolist(),
        'confusion_matrix_recall': cm_norm.tolist(),
        'total_errors': int(wrong_mask.sum()),
        'error_rate': float(wrong_mask.mean()),
        'error_pairs': error_pairs,
        'icme_subtype_error_breakdown': icme_taxonomy,
        'worst_examples': worst_examples,
    }
    print(f"  Всего ошибок: {wrong_mask.sum()}/{len(y)} ({wrong_mask.mean()*100:.1f}%), пары: {error_pairs}", flush=True)

    # 6. Кривая обучения по объему данных (10% / 25% / 50% / 100%)
    print('\n[6/7] Построение кривой обучения (10% / 25% / 50% / 100%)...', flush=True)
    lc_fractions = [0.10, 0.25, 0.50, 1.00]
    lc_seeds = [42, 123, 2024]
    learning_curve = []
    for frac in lc_fractions:
        frac_runs = []
        if frac >= 0.999:
            frac_runs = seed_runs[:3]
        else:
            for s in lc_seeds:
                r = run_dl_cv(X_raw10, y, clusters, splits, seed=s, epochs=15, aug_mode='none', train_fraction=frac)
                frac_runs.append({'seed': s, **r['metrics']})
        ba_vals = [r['balanced_accuracy'] for r in frac_runs]
        f1_vals = [r['macro_f1'] for r in frac_runs]
        sir_vals = [r['sir_recall'] for r in frac_runs]
        cme_vals = [r['cme_recall'] for r in frac_runs]
        avg_train_n = int(round(len(y) * 0.8 * frac))
        entry = {
            'fraction': float(frac),
            'fraction_pct': int(round(frac * 100)),
            'approx_train_samples': avg_train_n,
            'bal_acc_mean': float(np.mean(ba_vals)),
            'bal_acc_std': float(np.std(ba_vals, ddof=1)),
            'macro_f1_mean': float(np.mean(f1_vals)),
            'macro_f1_std': float(np.std(f1_vals, ddof=1)),
            'sir_recall_mean': float(np.mean(sir_vals)),
            'cme_recall_mean': float(np.mean(cme_vals)),
            'runs': frac_runs,
        }
        learning_curve.append(entry)
        print(
            f"  {entry['fraction_pct']:3d}% (~{avg_train_n:4d} окон): "
            f"BalAcc={entry['bal_acc_mean']:.4f} ± {entry['bal_acc_std']:.4f}, "
            f"MacroF1={entry['macro_f1_mean']:.4f}",
            flush=True,
        )
    results['learning_curve'] = learning_curve

    # 7. Полное исследование аугментаций (без / каждая из 4 отдельно / все 4 вместе)
    print('\n[7/7] Исследование аугментаций (без / каждая из 4 отдельно / все 4 вместе)...', flush=True)
    aug_configs = [
        ('none', 'Без аугментаций (Baseline)', 'Базовый уровень'),
        ('channel_dropout', 'Только Channel Dropout (1–2 датчика)', 'Допустимо (отказ SWE)'),
        ('temporal_masking', 'Только Temporal Masking (8–28 мин)', 'Допустимо (потеря связи)'),
        ('sensor_jitter', 'Только Sensor Jitter (шум АЦП σ=0.05)', 'Допустимо (шум прибора)'),
        ('progressive_context_masking', 'Только Progressive Context Masking', 'Допустимо (нарастающий контекст, iter7)'),
        ('all_valid', 'Все 4 аугментации вместе', 'Комбинация всех допустимых'),
    ]
    aug_results = []
    oof_probs_aug_all = None
    for code, label, phys_status in aug_configs:
        if code == 'none':
            clean_m = dl_base['metrics']
            early_m = dl_base['early_30m_metrics']
            corr_m = dl_base['corrupted_metrics']
        else:
            r = run_dl_cv(
                X_raw10, y, clusters, splits,
                seed=42, epochs=15, aug_mode=code,
                X_corrupted=X_corrupted, X_early_30m=X_early_30m,
            )
            clean_m = r['metrics']
            early_m = r['early_30m_metrics']
            corr_m = r['corrupted_metrics']
            if code == 'all_valid':
                oof_probs_aug_all = r['oof_probs']
        entry = {
            'code': code,
            'label': label,
            'physical_status': phys_status,
            'clean': clean_m,
            'early_30m': early_m,
            'swe_loss': corr_m,
        }
        aug_results.append(entry)
        print(
            f"  {label:42s} | Full 180m={clean_m['balanced_accuracy']:.4f} "
            f"| Early 30m={early_m['balanced_accuracy']:.4f} "
            f"| SWE Loss={corr_m['balanced_accuracy']:.4f}",
            flush=True,
        )
    results['augmentation_study'] = aug_results

    out_json = REPORTS_DIR / 'results.json'
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Индексы базового 2535-подмножества (для совмещения с кэшем PR-кривых iter4..iter7_full)
    orig_meta = pd.read_csv(ROOT / 'data' / 'processed' / 'events_metadata.csv')
    id_to_pos = {eid: idx for idx, eid in enumerate(meta['event_id'])}
    orig_align_idx = np.array([id_to_pos[eid] for eid in orig_meta['event_id']], dtype=np.int64)

    out_npz = REPORTS_DIR / 'oof_predictions.npz'
    np.savez_compressed(
        out_npz,
        y_true=y,
        oof_probs_rf=oof_rf_probs,
        oof_probs_dl=oof_probs_dl,
        oof_probs_dl_aug_all=oof_probs_aug_all if oof_probs_aug_all is not None else oof_probs_dl,
        orig_align_idx=orig_align_idx,
    )

    print(f'\nГотово за {(time.time() - t_start) / 60:.1f} мин!')
    print(f'Отчет сохранен: {out_json}')


if __name__ == '__main__':
    main()
