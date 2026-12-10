"""Трехстадийная иерархическая нейросетевая архитектура (iter5).
(Hierarchical Cascaded Solar Wind Detector & Classifier)

Иерархия:
Стадия 1: Objectness Gate (Детектор наличия возмущения/структуры):
  - Вход: мультимодальный эмбеддинг
  - Задача: бинарная классификация (Background=0 vs Event=1)
  - Цель: максимизация Event Recall (>= 95-98%) без пропуска слабых событий.

Стадия 2: Structure Classifier (Классификатор типа структуры):
  - Активируется только при детекции структуры
  - Задача: CIR/SIR (0) vs ICME/CME (1)
  - Опирается на физические инварианты Tp/Texp и beta_p, а также Cross-Attention турбулентности.

Стадия 3: Subtype Classifier (Классификатор подтипов CIR/SIR):
  - Активируется только при классификации CIR/SIR
  - Задача: Fast Forward (FF=0) vs Fast Reverse (FR=1)
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class SpectrogramPatchEmbedding(nn.Module):
    def __init__(self, in_channels: int = 3, d_model: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, d_model // 2, kernel_size=(3, 3), stride=(2, 1), padding=1),
            nn.BatchNorm2d(d_model // 2),
            nn.GELU(),
            nn.Conv2d(d_model // 2, d_model, kernel_size=(3, 3), stride=(2, 1), padding=1),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, None))  # [Batch, d_model, 1, T_tokens]
        )
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv(x)
        feat = feat.squeeze(2).permute(0, 2, 1)  # [Batch, T_tokens, d_model]
        return self.proj(feat)


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int = 4, dropout: float = 0.15):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.norm_out = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )

    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        q_norm = self.norm_q(query)
        kv_norm = self.norm_kv(key_value)
        attn_out, _ = self.cross_attn(q_norm, kv_norm, kv_norm)
        x = query + attn_out
        x = x + self.ffn(self.norm_out(x))
        return x


class HierarchicalSolarDetector(nn.Module):
    def __init__(
        self,
        in_time_channels: int = 12,  # 10 компонент + 2 инварианта
        in_spec_channels: int = 3,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.15
    ):
        super().__init__()
        self.d_model = d_model

        # --- 1. Временной физический поток (12 каналов) ---
        self.time_proj = nn.Sequential(
            nn.Conv1d(in_time_channels, d_model, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        )
        self.pos_encoder_time = PositionalEncoding(d_model)
        time_encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.time_transformer = nn.TransformerEncoder(time_encoder_layer, num_layers=num_layers, enable_nested_tensor=False)

        # --- 2. Спектральный Mel-поток (3 канала) ---
        self.spec_patch_embed = SpectrogramPatchEmbedding(in_channels=in_spec_channels, d_model=d_model)
        self.pos_encoder_spec = PositionalEncoding(d_model)
        spec_encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.spec_transformer = nn.TransformerEncoder(spec_encoder_layer, num_layers=num_layers, enable_nested_tensor=False)

        # --- 3. Двунаправленный Cross-Attention ---
        self.cross_time_to_spec = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)
        self.cross_spec_to_time = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)

        self.fusion_norm = nn.LayerNorm(d_model * 2)
        self.fusion_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU()
        )

        # --- 4. Стадия 1: Objectness Head (Фон=0 vs Возмущение=1) ---
        self.objectness_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)  # Logits: [P(Bg), P(Event)]
        )

        # --- 5. Стадия 2: Structure Classifier Head (CIR/SIR=0 vs ICME/CME=1) ---
        self.structure_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)  # Logits: [P(CIR), P(ICME)]
        )

        # --- 6. Стадия 3: Subtype Classifier Head (FF=0 vs FR=1) ---
        self.subtype_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Linear(32, 2)  # Logits: [P(FF), P(FR)]
        )

    def extract_backbone_features(self, x_time: torch.Tensor, x_spec: torch.Tensor) -> torch.Tensor:
        # Physical stream
        x_time_perm = x_time.permute(0, 2, 1)  # [Batch, 12, Seq_len]
        h_t = self.time_proj(x_time_perm).permute(0, 2, 1)  # [Batch, Seq_len // 2, D]
        h_t = self.pos_encoder_time(h_t)
        h_t = self.time_transformer(h_t)

        # Spec stream
        h_s = self.spec_patch_embed(x_spec)
        h_s = self.pos_encoder_spec(h_s)
        h_s = self.spec_transformer(h_s)

        # Cross-Attention
        h_t_cross = self.cross_time_to_spec(query=h_t, key_value=h_s)
        h_s_cross = self.cross_spec_to_time(query=h_s, key_value=h_t)

        # Pooling & Fusion
        pool_t = torch.mean(h_t_cross, dim=1)
        pool_s = torch.mean(h_s_cross, dim=1)
        fused = self.fusion_norm(torch.cat([pool_t, pool_s], dim=-1))
        return self.fusion_proj(fused)  # [Batch, D]

    def forward(
        self,
        x_time: torch.Tensor,
        x_spec: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Возвращает:
          logits_obj: [Batch, 2]  (0: Bg, 1: Event)
          logits_struct: [Batch, 2] (0: CIR/SIR, 1: ICME/CME)
          logits_sub: [Batch, 2]  (0: FF, 1: FR)
        """
        feat = self.extract_backbone_features(x_time, x_spec)
        logits_obj = self.objectness_head(feat)
        logits_struct = self.structure_head(feat)
        logits_sub = self.subtype_head(feat)
        return logits_obj, logits_struct, logits_sub

