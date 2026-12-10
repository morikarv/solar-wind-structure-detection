"""Датасет для Self-Supervised обучения SolarDINO и даунстрим-оценки (iter6)."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from iter6.augmentations import SolarMultiCropAugmentation

CACHE_DIR = REPO_ROOT / 'eda/cache' if (REPO_ROOT / 'eda/cache').exists() else ROOT / 'eda/cache'



class SolarDINOUnsupervisedDataset(Dataset):
    """Датасет без использования меток (unsupervised) для пред-обучения DINO."""
    def __init__(self, X_time: np.ndarray, transform: SolarMultiCropAugmentation | None = None):
        self.X_time = X_time  # [N, 151, 12]
        self.transform = transform or SolarMultiCropAugmentation()

    def __len__(self) -> int:
        return len(self.X_time)

    def __getitem__(self, idx: int) -> dict[str, list[torch.Tensor]]:
        series = self.X_time[idx]  # [151, 12]
        crops = self.transform(series)
        return crops


class SolarLabeledEvalDataset(Dataset):
    """Датасет с метками для оценки представлений (Linear Probing, k-NN, T-SNE)."""
    def __init__(
        self,
        X_time: np.ndarray,
        y_obj: np.ndarray,
        y_struct: np.ndarray,
        y_subtype: np.ndarray,
        eval_len: int = 96,
    ):
        self.X_time = X_time
        self.y_obj = y_obj
        self.y_struct = y_struct
        self.y_subtype = y_subtype
        self.eval_len = eval_len

    def __len__(self) -> int:
        return len(self.X_time)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int, int]:
        series = self.X_time[idx]  # [151, 12]
        T, C = series.shape
        # Берем центральное окно длины eval_len
        if T > self.eval_len:
            start = (T - self.eval_len) // 2
            sub = series[start : start + self.eval_len]
        else:
            sub = series
        tensor_x = torch.from_numpy(sub.T).float()  # [C, L]
        return tensor_x, self.y_obj[idx], self.y_struct[idx], self.y_subtype[idx]


def load_dino_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Загружает предобработанные временные ряды плазмы и каталожные метки."""
    cache_path = CACHE_DIR / 'iter5_multimodal_cache.npz'
    meta_path = CACHE_DIR / 'windows_v1_meta.csv'
    shocks_meta_path = CACHE_DIR / 'shocks_v1_meta.csv'

    if not cache_path.exists():
        raise FileNotFoundError(f"Missing cache at {cache_path}. Run iter5 dataset build first.")

    npz = np.load(cache_path)
    X_time = npz['X_time']  # [N=2535, 151, 12]

    meta = pd.read_csv(meta_path)
    shocks_meta = pd.read_csv(shocks_meta_path)
    N = len(meta)

    # 1. Objectness: 0=Фон, 1=Возмущение
    y_obj = (meta['coarse_label'] != 'background').astype(int).values

    # 2. Structure: -1=Фон, 0=CIR/SIR, 1=ICME/CME
    y_struct = np.full(N, -1, dtype=int)
    y_struct[meta['coarse_label'] == 'SIR_CIR'] = 0
    y_struct[meta['coarse_label'] == 'CME_ICME'] = 1

    # 3. Subtype: -1=Прочее, 0=FF shock, 1=FR shock
    y_subtype = np.full(N, -1, dtype=int)
    sir_shocks = shocks_meta[shocks_meta['coarse_label'] == 'SIR_CIR']
    for _, row in sir_shocks.iterrows():
        matches = meta[meta['event_id'] == row['source_event_id']]
        if not matches.empty:
            idx = matches.index[0]
            if row['shock_type'] == 'FF':
                y_subtype[idx] = 0
            elif row['shock_type'] == 'FR':
                y_subtype[idx] = 1

    return X_time, y_obj, y_struct, y_subtype


def collate_dino_crops(batch: list[dict[str, list[torch.Tensor]]]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Собирает батч кропов:
    Возвращает:
      global_crops: список из 2 тензоров [B, C, L_g]
      local_crops: список из N тензоров [B, C, L_l]
    """
    n_global = len(batch[0]['global_crops'])
    n_local = len(batch[0]['local_crops'])

    global_crops = []
    for g_i in range(n_global):
        stacked = torch.stack([b['global_crops'][g_i] for b in batch], dim=0)
        global_crops.append(stacked)

    local_crops = []
    for l_i in range(n_local):
        stacked = torch.stack([b['local_crops'][l_i] for b in batch], dim=0)
        local_crops.append(stacked)

    return global_crops, local_crops
