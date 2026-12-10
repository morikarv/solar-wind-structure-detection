"""PyTorch Dataset для многоканальных временных рядов плазмы и иерархических меток."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[3]
FEATURES_DIR = ROOT / 'data/features'
PROCESSED_DIR = ROOT / 'data/processed'
EDA_CACHE = ROOT / 'eda/cache'


class SolarWindMultimodalDataset(Dataset):
    """
    Датасет для мультимодальных моделей (1D физические ряды + 2D Mel-спектрограммы)
    с поддержкой полной таксономии классов (Objectness, SIR FF/FR, ICME MC/Sheath).
    """
    def __init__(
        self,
        X_time: np.ndarray,
        X_spec: np.ndarray,
        y_obj: np.ndarray,
        y_struct: np.ndarray,
        y_sir_sub: np.ndarray | None = None,
        y_icme_mc: np.ndarray | None = None,
        y_icme_sheath: np.ndarray | None = None,
        transform=None,
    ):
        self.X_time = torch.from_numpy(X_time).float()
        self.X_spec = torch.from_numpy(X_spec).float()
        self.y_obj = torch.from_numpy(y_obj).long()
        self.y_struct = torch.from_numpy(y_struct).long()
        N = len(X_time)

        self.y_sir_sub = torch.from_numpy(y_sir_sub if y_sir_sub is not None else np.full(N, -1)).long()
        self.y_icme_mc = torch.from_numpy(y_icme_mc if y_icme_mc is not None else np.full(N, -1)).long()
        self.y_icme_sheath = torch.from_numpy(y_icme_sheath if y_icme_sheath is not None else np.full(N, -1)).long()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.X_time)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        xt = self.X_time[idx]
        xs = self.X_spec[idx]

        if self.transform is not None:
            xt = self.transform(xt)

        return {
            'x_time': xt,
            'x_spec': xs,
            'y_obj': self.y_obj[idx],
            'y_struct': self.y_struct[idx],
            'y_sir_sub': self.y_sir_sub[idx],
            'y_icme_mc': self.y_icme_mc[idx],
            'y_icme_sheath': self.y_icme_sheath[idx],
        }


def load_canonical_dataset() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Загружает проверенный кэш признаков и метаданные событий."""
    # Проверяем наличие в data/features или fallback в eda/cache
    cache_path = FEATURES_DIR / 'multimodal_cache.npz'
    if not cache_path.exists():
        cache_path = EDA_CACHE / 'iter5_multimodal_cache.npz'

    meta_path = PROCESSED_DIR / 'events_metadata.csv'
    if not meta_path.exists():
        meta_path = EDA_CACHE / 'windows_v1_meta.csv'

    npz = np.load(cache_path)
    X_time = npz['X_time']
    X_spec = npz['X_spec']
    meta = pd.read_csv(meta_path)
    return X_time, X_spec, meta

