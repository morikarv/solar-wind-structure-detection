"""Модуль датасета и расписания маскирования для iter7."""
from __future__ import annotations

import sys
sys.modules['pyarrow'] = None
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.data.dataloader.splits import compute_overlapping_clusters


class CurriculumSolarDataset(Dataset):
    """Датасет солнечного ветра с динамическим сэмплированием видимого времени ожидания m_minutes."""
    def __init__(
        self,
        X_time: np.ndarray,          # [N, 151, 12]
        X_spec: np.ndarray,          # [N, 3, 16, 39]
        y_obj: np.ndarray,           # [N]: 0 или 1
        y_struct: np.ndarray,        # [N]: -1, 0, 1
        y_subtype: np.ndarray,       # [N]: -1, 0, 1
        curriculum_phase: int = 1,   # 1, 2, 3 или 4
        fixed_m: float | None = None,# Для детерминированной валидации/тестирования
        seed: int = 42,
    ):
        self.X_time = X_time
        self.X_spec = X_spec
        self.y_obj = y_obj
        self.y_struct = y_struct
        self.y_subtype = y_subtype
        self.curriculum_phase = curriculum_phase
        self.fixed_m = fixed_m
        self.rng = np.random.default_rng(seed)

    def set_phase(self, phase: int):
        self.curriculum_phase = phase

    def __len__(self) -> int:
        return len(self.X_time)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int, int, int, float]:
        xt = torch.from_numpy(self.X_time[idx]).float()
        xs = torch.from_numpy(self.X_spec[idx]).float()
        yo = int(self.y_obj[idx])
        yst = int(self.y_struct[idx])
        ysb = int(self.y_subtype[idx])

        if self.fixed_m is not None:
            m_val = float(self.fixed_m)
        else:
            # Curriculum расписание для тренировки
            if self.curriculum_phase == 1:
                # Фаза 1 (Эпохи 1-3): 100% открытое окно (m = 180 мин)
                m_val = 180.0
            elif self.curriculum_phase == 2:
                # Фаза 2 (Эпохи 4-6): m in [60, 180] мин
                m_val = float(self.rng.uniform(60.0, 180.0))
            elif self.curriculum_phase == 3:
                # Фаза 3 (Эпохи 7-9): m in [20, 90] мин (ранняя детекция)
                m_val = float(self.rng.uniform(20.0, 90.0))
            else:
                # Фаза 4 (Эпохи 10+): Мультимасштабная смесь с акцентом на ранние интервалы
                p = self.rng.random()
                if p < 0.40:
                    m_val = float(self.rng.uniform(0.0, 30.0))
                elif p < 0.70:
                    m_val = float(self.rng.uniform(30.0, 90.0))
                else:
                    m_val = float(self.rng.uniform(90.0, 180.0))

        return xt, xs, yo, yst, ysb, m_val


def load_curriculum_datasets(
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[CurriculumSolarDataset, CurriculumSolarDataset, CurriculumSolarDataset, dict]:
    """Загрузка тензоров, разметки и разделение без временных утечек через кластеры штормов."""
    cache_path = ROOT / 'data/features/multimodal_cache.npz'
    if not cache_path.exists():
        cache_path = ROOT / 'eda/cache/iter5_multimodal_cache.npz'
    cache = np.load(cache_path)
    X_time = cache['X_time']
    X_spec = cache['X_spec']

    events_file = ROOT / 'data/processed/events_metadata.csv'
    events = pd.read_csv(events_file)
    N = len(events)

    y_obj = (events['coarse_label'] != 'background').astype(int).values
    y_struct = np.full(N, -1, dtype=int)
    y_struct[events['coarse_label'] == 'SIR_CIR'] = 0
    y_struct[events['coarse_label'] == 'CME_ICME'] = 1

    # Подтипы ударных волн
    y_subtype = np.full(N, -1, dtype=int)
    shocks_file = ROOT / 'data/processed/shocks_metadata.csv'
    if shocks_file.exists():
        shocks = pd.read_csv(shocks_file)
        shocks_dict = dict(zip(shocks['source_event_id'].dropna(), shocks['shock_type'].dropna()))
        for i, row in events.iterrows():
            eid = row.get('event_id', '')
            if eid in shocks_dict:
                st = shocks_dict[eid]
                if st == 'FF':
                    y_subtype[i] = 0
                elif st == 'FR':
                    y_subtype[i] = 1

    # Кластеризация по пересечениям окон (0% утечки)
    clusters = compute_overlapping_clusters(events, window_hours=36.0)

    # Стратификация по трем классам: background, SIR, CME
    y_strat = np.zeros(N, dtype=int)
    y_strat[y_struct == 0] = 1
    y_strat[y_struct == 1] = 2

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_val_idx, test_idx = next(sgkf.split(X_time, y_strat, groups=clusters))

    # Разделение Train / Val внутри train_val_idx (также с учетом кластеров)
    sub_clusters = clusters.iloc[train_val_idx]
    sub_strat = y_strat[train_val_idx]

    sgkf_val = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr_local, val_local = next(sgkf_val.split(X_time[train_val_idx], sub_strat, groups=sub_clusters))

    train_idx = train_val_idx[tr_local]
    val_idx = train_val_idx[val_local]

    print(f"Разделение выборок (Grouped 0% Leakage):")
    print(f"  Train: {len(train_idx)} (События: {(y_obj[train_idx]==1).sum()}, Фон: {(y_obj[train_idx]==0).sum()})")
    print(f"  Val:   {len(val_idx)} (События: {(y_obj[val_idx]==1).sum()}, Фон: {(y_obj[val_idx]==0).sum()})")
    print(f"  Test:  {len(test_idx)} (События: {(y_obj[test_idx]==1).sum()}, Фон: {(y_obj[test_idx]==0).sum()})")

    train_ds = CurriculumSolarDataset(X_time[train_idx], X_spec[train_idx], y_obj[train_idx], y_struct[train_idx], y_subtype[train_idx], curriculum_phase=1, seed=seed)
    val_ds = CurriculumSolarDataset(X_time[val_idx], X_spec[val_idx], y_obj[val_idx], y_struct[val_idx], y_subtype[val_idx], fixed_m=180.0, seed=seed)
    test_ds = CurriculumSolarDataset(X_time[test_idx], X_spec[test_idx], y_obj[test_idx], y_struct[test_idx], y_subtype[test_idx], fixed_m=180.0, seed=seed)

    split_indices = {'train_idx': train_idx, 'val_idx': val_idx, 'test_idx': test_idx}
    return train_ds, val_ds, test_ds, split_indices
