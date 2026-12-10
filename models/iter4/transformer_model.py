"""Трансформерная архитектура с роутером режимов и эмбеддинг-уточнением.
(Router-Guided Refinement Transformer for Solar Wind Structures)

Архитектура:
1. Multi-Channel Input Embedding:
   - Вход: временной ряд [Batch, Seq_Len=150, Channels=10]
   - 1D Conv проекция для улавливания локальных микро-скачков
   - Learnable Positional Encoding
2. Transformer Encoder Backbone:
   - 2 слоя TransformerEncoder (Multi-Head Self-Attention + FeedForward + Pre-LN)
   - Выход: скрытая последовательность H [Batch, Seq_Len, D_model]
3. Regime Router (Soft-MoE Router):
   - Оценивает физический контекст среды (спокойный / турбулентный / сжатие / депрессия)
   - Формирует роутер-эмбеддинг r_embed [Batch, D_router]
4. Embedding Refinement (FiLM / Dense Modulation):
   - Базовый pooled-вектор признаков модулируется роутер-эмбеддингом:
     e_refined = LayerNorm(e_base + Linear(r_embed))
5. Decoupled Task Heads:
   - Event Gate (есть ли возмущение P(Event) > theta_event)
   - Coarse Classifier (CME vs SIR)
   - Subtype Classifier (FF vs FR)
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
        # x: [Batch, Seq_len, D]
        return x + self.pe[:, :x.size(1)]


class RouterGuidedSolarTransformer(nn.Module):
    def __init__(
        self,
        in_channels: int = 10,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        d_router: int = 32,
        dropout: float = 0.15,
        num_classes: int = 3
    ):
        super().__init__()
        self.d_model = d_model

        # 1. Локальная сверточная проекция для захвата микро-скачков
        self.input_proj = nn.Sequential(
            nn.Conv1d(in_channels, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        )
        self.pos_encoder = PositionalEncoding(d_model)

        # 2. Transformer Backbone
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 3. Soft Regime Router
        # Извлекает компактный вектор режима состояния потока
        self.router_pool = nn.AdaptiveAvgPool1d(1)
        self.router_net = nn.Sequential(
            nn.Linear(d_model, d_router * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_router * 2, d_router)
        )

        # 4. Refinement Mechanism (Модуляция базового эмбеддинга вектором роутера)
        self.refine_proj = nn.Sequential(
            nn.Linear(d_router, d_model),
            nn.GELU()
        )
        self.refine_norm = nn.LayerNorm(d_model)

        # 5. Классификационные головы
        # Head 1: Coarse Classification (background=0, SIR_CIR=1, CME_ICME=2)
        self.classifier_head = nn.Sequential(
            nn.Linear(d_model + d_router, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, num_classes)
        )

        # Head 2: SIR Subtype (FF=0 vs FR=1)
        self.subtype_head = nn.Sequential(
            nn.Linear(d_model + d_router, 32),
            nn.GELU(),
            nn.Linear(32, 2)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: [Batch, Seq_Len, Channels]
        Возвращает:
          logits_coarse: [Batch, 3]
          logits_subtype: [Batch, 2]
          router_embed: [Batch, d_router]
        """
        # [Batch, Channels, Seq_Len]
        x_perm = x.permute(0, 2, 1)
        feat_conv = self.input_proj(x_perm).permute(0, 2, 1)  # [Batch, Seq_Len, D_model]
        feat_pos = self.pos_encoder(feat_conv)

        # Transformer encoding
        h_seq = self.transformer(feat_pos)  # [Batch, Seq_Len, D_model]

        # Базовый глобальный пулинг
        e_base = torch.mean(h_seq, dim=1)  # [Batch, D_model]

        # Роутер-эмбеддинг физического режима
        r_embed = self.router_net(e_base)  # [Batch, D_router]

        # Уточнение (Refinement): обогащение базового вектора контекстом роутера
        e_modulated = self.refine_norm(e_base + self.refine_proj(r_embed))
        joint_embed = torch.cat([e_modulated, r_embed], dim=-1)  # [Batch, D_model + D_router]

        # Предсказания
        logits_coarse = self.classifier_head(joint_embed)
        logits_subtype = self.subtype_head(joint_embed)

        return logits_coarse, logits_subtype, r_embed

