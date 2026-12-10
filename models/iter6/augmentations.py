"""Аугментации и мультикроп (Multi-Crop) для Self-Supervised DINO на временных рядах солнечного ветра.

Поддерживает:
- 2 глобальных кропа (global views) для Student и Teacher (охватывают 65-90% длины окна).
- N локальных кропов (local views) только для Student (охватывают 25-45% длины окна).
- Физические аугментации:
  1. Channel Masking (случайное выбивание каналов).
  2. Temporal Segment Masking (маскирование временных отрезков).
  3. Gaussian Noise Injection (моделирование погрешности датчиков).
  4. Magnitude Scaling (масштабирование амплитуды флуктуаций).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class SolarMultiCropAugmentation:
    def __init__(
        self,
        global_crop_len: int = 96,
        local_crop_len: int = 48,
        n_local_crops: int = 4,
        channel_mask_prob: float = 0.25,
        temporal_mask_prob: float = 0.3,
        jitter_std: float = 0.03,
    ):
        self.global_crop_len = global_crop_len
        self.local_crop_len = local_crop_len
        self.n_local_crops = n_local_crops
        self.channel_mask_prob = channel_mask_prob
        self.temporal_mask_prob = temporal_mask_prob
        self.jitter_std = jitter_std

    def _random_subsequence(self, x: np.ndarray, target_len: int, min_scale: float, max_scale: float) -> np.ndarray:
        """Случайный срез временного ряда с последующей интерполяцией в target_len."""
        T, C = x.shape
        scale = np.random.uniform(min_scale, max_scale)
        crop_size = int(np.clip(round(T * scale), 20, T))
        start = np.random.randint(0, T - crop_size + 1)
        sub = x[start : start + crop_size]  # [crop_size, C]

        # Линейная интерполяция к target_len
        if crop_size != target_len:
            # Преобразуем в [1, C, crop_size]
            t_sub = torch.from_numpy(sub.T).unsqueeze(0).float()
            resampled = F.interpolate(t_sub, size=target_len, mode='linear', align_corners=False)
            sub = resampled.squeeze(0).numpy().T

        return sub

    def _apply_physical_transforms(self, sub: np.ndarray) -> np.ndarray:
        """Применяет физико-ориентированные аугментации."""
        out = sub.copy()
        T, C = out.shape

        # 1. Channel Masking (выпадение отдельных датчиков)
        if np.random.rand() < self.channel_mask_prob:
            ch_to_mask = np.random.choice(C, size=np.random.randint(1, 3), replace=False)
            out[:, ch_to_mask] = 0.0

        # 2. Temporal Masking (кратковременный пропуск данных / глитч)
        if np.random.rand() < self.temporal_mask_prob:
            mask_len = np.random.randint(4, 12)
            t_start = np.random.randint(0, max(1, T - mask_len))
            out[t_start : t_start + mask_len, :] = 0.0

        # 3. Magnitude Scaling
        scale = np.random.uniform(0.85, 1.15)
        out = out * scale

        # 4. Sensor Jitter (Гауссов шум)
        if self.jitter_std > 0:
            noise = np.random.normal(0, self.jitter_std, size=out.shape).astype(np.float32)
            out = out + noise

        return out

    def __call__(self, x: np.ndarray) -> dict[str, list[torch.Tensor]]:
        """
        x: [T=151, C=12]
        Возвращает:
          'global_crops': [crop1, crop2] каждый [C, L_g]
          'local_crops': [loc1, loc2, loc3, loc4] каждый [C, L_l]
        """
        # 2 Global Views (охват 65-95%)
        global_crops = []
        for _ in range(2):
            crop = self._random_subsequence(x, self.global_crop_len, min_scale=0.65, max_scale=0.95)
            crop = self._apply_physical_transforms(crop)
            # Формат PyTorch: [Channels, Length]
            global_crops.append(torch.from_numpy(crop.T).float())

        # Local Views (охват 25-50%)
        local_crops = []
        for _ in range(self.n_local_crops):
            crop = self._random_subsequence(x, self.local_crop_len, min_scale=0.25, max_scale=0.50)
            crop = self._apply_physical_transforms(crop)
            local_crops.append(torch.from_numpy(crop.T).float())

        return {
            'global_crops': global_crops,
            'local_crops': local_crops,
        }
