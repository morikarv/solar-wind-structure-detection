"""Датасет и расписание Curriculum Masking для iter7_full (Full Taxonomy Early Warning)."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.data.dataloader.splits import compute_overlapping_clusters


class CurriculumFullTaxonomySolarDataset(Dataset):
    """Датасет со сквозной таксономией и динамическим временем ожидания m после фронта."""
    def __init__(
        self,
        X_time: np.ndarray,          # [N, 151, 12]
        X_spec: np.ndarray,          # [N, 3, 16, 39]
        y_obj: np.ndarray,           # [N]: 0, 1
        y_struct: np.ndarray,        # [N]: -1, 0 (SIR), 1 (CME)
        y_sir: np.ndarray,           # [N]: -1, 0 (FF), 1 (FR)
        y_sheath: np.ndarray,        # [N]: -1, 0 (Sheathless), 1 (Shock+Sheath)
        y_mc: np.ndarray,            # [N]: -1, 0 (Non-MC), 1 (Magnetic Cloud)
        curriculum_phase: int = 1,   # 1, 2, 3 или 4
        fixed_m: float | None = None,# Для детерминированной валидации
        seed: int = 42,
    ):
        self.X_time = X_time
        self.X_spec = X_spec
        self.y_obj = y_obj
        self.y_struct = y_struct
        self.y_sir = y_sir
        self.y_sheath = y_sheath
        self.y_mc = y_mc
        self.curriculum_phase = curriculum_phase
        self.fixed_m = fixed_m
        self.rng = np.random.default_rng(seed)

    def set_phase(self, phase: int):
        self.curriculum_phase = phase

    def __len__(self) -> int:
        return len(self.X_time)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int, int, int, int, int, float]:
        xt = torch.from_numpy(self.X_time[idx]).float()
        xs = torch.from_numpy(self.X_spec[idx]).float()
        yo = int(self.y_obj[idx])
        yst = int(self.y_struct[idx])
        ysi = int(self.y_sir[idx])
        ysh = int(self.y_sheath[idx])
        ymc = int(self.y_mc[idx])

        if self.fixed_m is not None:
            m_val = float(self.fixed_m)
        else:
            if self.curriculum_phase == 1:
                # Фаза 1: 100% открытое окно (m = 180 мин)
                m_val = 180.0
            elif self.curriculum_phase == 2:
                # Фаза 2: m in [60, 180] мин
                m_val = float(self.rng.uniform(60.0, 180.0))
            elif self.curriculum_phase == 3:
                # Фаза 3: m in [20, 90] мин
                m_val = float(self.rng.uniform(20.0, 90.0))
            else:
                # Фаза 4: мультимасштабная смесь с акцентом на сверхранние отсчеты m in [0, 30]
                p = self.rng.random()
                if p < 0.40:
                    m_val = float(self.rng.uniform(0.0, 30.0))
                elif p < 0.70:
                    m_val = float(self.rng.uniform(30.0, 90.0))
                else:
                    m_val = float(self.rng.uniform(90.0, 180.0))

        return xt, xs, yo, yst, ysi, ysh, ymc, m_val


def load_curriculum_full_taxonomy_data(seed: int = 42):
    """Загрузка тензоров, многозадачной разметки и разделение без утечек (0.0%)."""
    cache_path = ROOT / 'data/features/multimodal_cache.npz'
    if not cache_path.exists():
        cache_path = ROOT / 'eda/cache/iter5_multimodal_cache.npz'
    cache = np.load(cache_path)
    X_time = cache['X_time']
    X_spec = cache['X_spec']

    events = pd.read_csv(ROOT / 'data/processed/events_metadata.csv')
    shocks = pd.read_csv(ROOT / 'data/processed/shocks_metadata.csv')
    icmecat_path = ROOT / 'data/raw/HELIO4CAST_ICMECAT_v23.csv'
    if not icmecat_path.exists():
        icmecat_path = ROOT / 'eda/cache/HELIO4CAST_ICMECAT_v23.csv'
    icmecat = pd.read_csv(icmecat_path)

    N = len(events)
    # 1. Objectness
    y_obj = (events['coarse_label'] != 'background').astype(int).values

    # 2. Structure
    y_struct = np.full(N, -1, dtype=int)
    y_struct[events['coarse_label'] == 'SIR_CIR'] = 0
    y_struct[events['coarse_label'] == 'CME_ICME'] = 1

    # 3. SIR Shock Subtype (FF vs FR)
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

    # 4. ICME Sheath vs Sheathless
    y_sheath = np.full(N, -1, dtype=int)
    icme_map = icmecat.set_index('icmecat_id')
    for idx, row in events[events['coarse_label'] == 'CME_ICME'].iterrows():
        eid = row['event_id']
        if eid in icme_map.index:
            cat_row = icme_map.loc[eid]
            if isinstance(cat_row, pd.DataFrame): cat_row = cat_row.iloc[0]
            y_sheath[idx] = 1 if cat_row['icme_start_time'] != cat_row['mo_start_time'] else 0

    # 5. ICME Magnetic Cloud vs Non-MC
    y_mc = np.full(N, -1, dtype=int)
    for idx, row in events[events['coarse_label'] == 'CME_ICME'].iterrows():
        eid = row['event_id']
        if eid in icme_map.index:
            cat_row = icme_map.loc[eid]
            if isinstance(cat_row, pd.DataFrame): cat_row = cat_row.iloc[0]
            bmean = cat_row['mo_bmean'] if pd.notna(cat_row['mo_bmean']) else cat_row['icme_bmean']
            bmax = cat_row['mo_bmax'] if pd.notna(cat_row['mo_bmax']) else cat_row['icme_bmax']
            y_mc[idx] = 1 if (bmean > 9.0 or bmax > 14.0) else 0

    # Кластеры связности для 5-часового оперативного окна [-2h, +3h] (0.0% утечки)
    cluster_ids = compute_overlapping_clusters(events, pre_hours=2.0, post_hours=3.0).values

    # Стратификация
    y_strat = np.zeros(N, dtype=int)
    y_strat[y_struct == 0] = 1
    y_strat[y_struct == 1] = 2

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_val_idx, test_idx = next(sgkf.split(X_time, y_strat, groups=cluster_ids))

    sub_clusters = cluster_ids[train_val_idx]
    sub_strat = y_strat[train_val_idx]

    sgkf_val = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr_local, val_local = next(sgkf_val.split(X_time[train_val_idx], sub_strat, groups=sub_clusters))

    train_idx = train_val_idx[tr_local]
    val_idx = train_val_idx[val_local]

    train_ds = CurriculumFullTaxonomySolarDataset(
        X_time[train_idx], X_spec[train_idx],
        y_obj[train_idx], y_struct[train_idx], y_sir[train_idx], y_sheath[train_idx], y_mc[train_idx],
        curriculum_phase=1, seed=seed
    )
    val_ds = CurriculumFullTaxonomySolarDataset(
        X_time[val_idx], X_spec[val_idx],
        y_obj[val_idx], y_struct[val_idx], y_sir[val_idx], y_sheath[val_idx], y_mc[val_idx],
        fixed_m=180.0, seed=seed
    )
    test_ds = CurriculumFullTaxonomySolarDataset(
        X_time[test_idx], X_spec[test_idx],
        y_obj[test_idx], y_struct[test_idx], y_sir[test_idx], y_sheath[test_idx], y_mc[test_idx],
        fixed_m=180.0, seed=seed
    )

    splits_dict = {
        'train_idx': train_idx,
        'val_idx': val_idx,
        'test_idx': test_idx,
        'cluster_ids': cluster_ids,
        'X_time': X_time,
        'X_spec': X_spec,
        'y_obj': y_obj,
        'y_struct': y_struct,
        'y_sir': y_sir,
        'y_sheath': y_sheath,
        'y_mc': y_mc,
    }
    return train_ds, val_ds, test_ds, splits_dict

