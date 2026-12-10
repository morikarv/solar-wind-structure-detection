"""Двухпоточный трансформер со спектрограммами Mel, вейвлет-расшумлением и Cross-Attention.
(Dual-Branch Cross-Attention Audio-Mel & Denoised Solar Transformer)

Архитектура:
1. Временной физический поток (Time-Domain Physical Stream):
   - Вход: Вейвлет-расшумленные 10 компонент [B, Bx, By, Bz, V, Vx, Vy, Vz, Np, Tp]
   - Conv1D проекция локальных микро-скачков -> Positional Encoding
   - Self-Attention Transformer Encoder -> H_time [Batch, L_t, D]
2. Спектральный Mel-поток (Audio-like 2D Mel-Spectrogram Stream):
   - Вход: 2D Log-Mel спектрограммы каналов B, V, Np [Batch, 3, n_mels=16, t_steps=39]
   - 2D Conv Patch Embedding для извлечения частотно-временных аудиопаттернов
   - Self-Attention Transformer Encoder -> H_spec [Batch, L_s, D]
3. Cross-Attention Fusion (Взаимное внимание):
   - Multihead Cross-Attention:
     Временные физические токены запрашивают (Query) спектральные паттерны энергии (Key/Value)
     Cross_Time = MultiheadAttention(Q=H_time, K=H_spec, V=H_spec)
   - Объединение временных и спектральных представлений с остаточной связью (Residual)
4. Soft Regime Router & Refinement:
   - Вектор физического режима (турбулентность / сжатие / депрессия) модулирует объединенный эмбеддинг
5. Раздельные головы (Decoupled Heads):
   - Coarse Head (background, SIR/CIR, CME/ICME)
   - SIR Subtype Head (Fast Forward vs Fast Reverse)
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
    """
    2D Conv проектор аудиоподобной спектрограммы [Batch, 3, Mels=16, T=39]
    в последовательность спектральных токенов [Batch, L_s, D].
    """
    def __init__(self, in_channels: int = 3, d_model: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            # Свертка по частоте и времени
            nn.Conv2d(in_channels, d_model // 2, kernel_size=(3, 3), stride=(2, 1), padding=1),
            nn.BatchNorm2d(d_model // 2),
            nn.GELU(),
            nn.Conv2d(d_model // 2, d_model, kernel_size=(3, 3), stride=(2, 1), padding=1),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
            # Схлопываем оставшиеся частотные бины
            nn.AdaptiveAvgPool2d((1, None))  # [Batch, d_model, 1, T_tokens]
        )
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [Batch, 3, n_mels, t_steps]
        feat = self.conv(x)  # [Batch, d_model, 1, T_tokens]
        feat = feat.squeeze(2).permute(0, 2, 1)  # [Batch, T_tokens, d_model]
        return self.proj(feat)


class CrossAttentionBlock(nn.Module):
    """
    Блок взаимного внимания: Q из целевой модальности запрашивает K, V из контекстной модальности.
    """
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
        # Pre-LN
        q_norm = self.norm_q(query)
        kv_norm = self.norm_kv(key_value)
        attn_out, _ = self.cross_attn(q_norm, kv_norm, kv_norm)
        x = query + attn_out
        x = x + self.ffn(self.norm_out(x))
        return x


class DualBranchCrossAttentionTransformer(nn.Module):
    def __init__(
        self,
        in_time_channels: int = 10,
        in_spec_channels: int = 3,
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

        # --- 1. Временной физический поток ---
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

        # --- 2. Спектральный Mel-поток ---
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

        # --- 3. Cross-Attention Fusion ---
        # Временной ряд запрашивает частотные спектры (Time attends to Mel)
        self.cross_time_to_spec = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)
        # Mel спектры запрашивают временные скачки (Mel attends to Time)
        self.cross_spec_to_time = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)

        # Слияние модальностей
        self.fusion_norm = nn.LayerNorm(d_model * 2)
        self.fusion_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU()
        )

        # --- 4. Regime Router & Refinement ---
        self.router_net = nn.Sequential(
            nn.Linear(d_model, d_router * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_router * 2, d_router)
        )
        self.refine_proj = nn.Sequential(
            nn.Linear(d_router, d_model),
            nn.GELU()
        )
        self.refine_norm = nn.LayerNorm(d_model)

        # --- 5. Классификационные головы ---
        self.classifier_head = nn.Sequential(
            nn.Linear(d_model + d_router, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, num_classes)
        )

        self.subtype_head = nn.Sequential(
            nn.Linear(d_model + d_router, 32),
            nn.GELU(),
            nn.Linear(32, 2)
        )

    def forward(
        self,
        x_time: torch.Tensor,
        x_spec: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x_time: [Batch, Seq_len, 10]
        x_spec: [Batch, 3, n_mels=16, t_steps=39]
        """
        # 1. Physical stream encoding
        x_time_perm = x_time.permute(0, 2, 1)  # [Batch, 10, Seq_len]
        h_t = self.time_proj(x_time_perm).permute(0, 2, 1)  # [Batch, Seq_len, D]
        h_t = self.pos_encoder_time(h_t)
        h_t = self.time_transformer(h_t)  # [Batch, Seq_len, D]

        # 2. Audio-mel stream encoding
        h_s = self.spec_patch_embed(x_spec)  # [Batch, T_spec_tokens, D]
        h_s = self.pos_encoder_spec(h_s)
        h_s = self.spec_transformer(h_s)  # [Batch, T_spec_tokens, D]

        # 3. Bidirectional Cross-Attention
        # Time queries Mel-spectrum
        h_t_cross = self.cross_time_to_spec(query=h_t, key_value=h_s)  # [Batch, Seq_len, D]
        # Mel queries Time-series
        h_s_cross = self.cross_spec_to_time(query=h_s, key_value=h_t)  # [Batch, T_spec_tokens, D]

        # Global pooling
        pool_t = torch.mean(h_t_cross, dim=1)  # [Batch, D]
        pool_s = torch.mean(h_s_cross, dim=1)  # [Batch, D]

        fused = self.fusion_norm(torch.cat([pool_t, pool_s], dim=-1))  # [Batch, 2*D]
        e_base = self.fusion_proj(fused)  # [Batch, D]

        # 4. Router & Refinement
        r_embed = self.router_net(e_base)  # [Batch, d_router]
        e_refined = self.refine_norm(e_base + self.refine_proj(r_embed))
        joint_embed = torch.cat([e_refined, r_embed], dim=-1)  # [Batch, D + d_router]

        # 5. Predictions
        logits_coarse = self.classifier_head(joint_embed)
        logits_subtype = self.subtype_head(joint_embed)

        return logits_coarse, logits_subtype, r_embed
