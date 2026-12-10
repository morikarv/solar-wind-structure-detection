"""Нисходящий каскадный Cross-Attention трансформер iter_full для полной таксономии ICME и SIR.

Расширение архитектуры iter5:
1. Backbone:
   - Временной поток (12 каналов: плазма SWE, поле MFI, инварианты Tp/Texp, beta_p)
   - Спектральный поток (2D Log-Mel спектрограммы B, V, Np)
   - Cross-Attention Fusion -> H_fused [Batch, L_t, D]
2. Стадия 1: Objectness Gate (Background vs Event) -> h_obj
3. Стадия 2: Structure Classifier (SIR vs ICME) -> h_struct (запрашивает h_obj + H_fused)
4. Стадия 3A: SIR Subtype (Fast Forward FF vs Fast Reverse FR) -> h_sir (запрашивает h_obj + h_struct + H_fused)
5. Стадия 3B: ICME Hydrodynamic Front (Shock+Sheath vs Sheathless ICME) -> h_sheath
6. Стадия 3C: ICME Magnetic Topology (Magnetic Cloud MC vs Non-MC Ejecta) -> h_mc
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from iter5.hierarchical_cross_attention_model import (
    PositionalEncoding,
    SpectrogramPatchEmbedding,
    CrossAttentionBlock,
)


class TopDownHierarchicalSolarTransformerFull(nn.Module):
    def __init__(
        self,
        in_time_channels: int = 12,
        in_spec_channels: int = 3,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.d_model = d_model

        # 1. Временной физический поток
        self.time_proj = nn.Sequential(
            nn.Conv1d(in_time_channels, d_model, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
        )
        self.pos_encoder_time = PositionalEncoding(d_model)
        time_encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation='gelu',
        )
        self.time_transformer = nn.TransformerEncoder(time_encoder_layer, num_layers=num_layers)

        # 2. Спектральный поток (Log-Mel)
        self.spec_patch_embed = SpectrogramPatchEmbedding(in_channels=in_spec_channels, d_model=d_model)
        self.pos_encoder_spec = PositionalEncoding(d_model)
        spec_encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation='gelu',
        )
        self.spec_transformer = nn.TransformerEncoder(spec_encoder_layer, num_layers=num_layers)

        # 3. Fusion через Cross-Attention
        self.cross_time_to_spec = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)

        # 4. Стадия 1: Детектор возмущения (Objectness Gate)
        self.obj_proj = nn.Linear(d_model, d_model)
        self.obj_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2),
        )

        # 5. Стадия 2: Structure Classifier (SIR vs ICME)
        self.q_struct = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_struct = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)
        self.struct_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2),
        )

        # 6. Стадия 3A: SIR Subtype (FF vs FR)
        self.q_sir = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_sir = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)
        self.sir_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2),
        )

        # 7. Стадия 3B: ICME Sheath Classifier (Shock+Sheath vs Sheathless)
        self.q_sheath = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_sheath = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)
        self.sheath_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2),
        )

        # 8. Стадия 3C: ICME Magnetic Cloud Topology (MC vs Non-MC)
        self.q_mc = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_mc = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)
        self.mc_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2),
        )

    def forward(
        self,
        x_time: torch.Tensor,
        x_spec: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B = x_time.size(0)

        # 1. Backbone Time
        x_time_perm = x_time.permute(0, 2, 1)
        h_t = self.time_proj(x_time_perm).permute(0, 2, 1)
        h_t = self.pos_encoder_time(h_t)
        h_t = self.time_transformer(h_t)

        # 2. Backbone Spec
        h_s = self.spec_patch_embed(x_spec)
        h_s = self.pos_encoder_spec(h_s)
        h_s = self.spec_transformer(h_s)

        # 3. Backbone Fusion
        h_fused_seq = self.cross_time_to_spec(query=h_t, key_value=h_s)  # [B, L_t, D]
        e_base = torch.mean(h_fused_seq, dim=1)  # [B, D]

        # 4. Стадия 1: Objectness
        h_obj = self.obj_proj(e_base).unsqueeze(1)  # [B, 1, D]
        logits_obj = self.obj_head(h_obj.squeeze(1))  # [B, 2]

        # 5. Стадия 2: Structure
        kv_struct = torch.cat([h_obj, h_fused_seq], dim=1)
        q_struct_b = self.q_struct.expand(B, -1, -1)
        h_struct = self.cross_struct(query=q_struct_b, key_value=kv_struct)  # [B, 1, D]
        logits_struct = self.struct_head(h_struct.squeeze(1))  # [B, 2]

        # 6. Стадия 3A: SIR Subtype (FF vs FR)
        kv_sub = torch.cat([h_obj, h_struct, h_fused_seq], dim=1)
        q_sir_b = self.q_sir.expand(B, -1, -1)
        h_sir = self.cross_sir(query=q_sir_b, key_value=kv_sub)
        logits_sir = self.sir_head(h_sir.squeeze(1))

        # 7. Стадия 3B: ICME Sheath (Shock+Sheath vs Sheathless)
        q_sheath_b = self.q_sheath.expand(B, -1, -1)
        h_sheath = self.cross_sheath(query=q_sheath_b, key_value=kv_sub)
        logits_sheath = self.sheath_head(h_sheath.squeeze(1))

        # 8. Стадия 3C: ICME MC Topology (MC vs Non-MC)
        q_mc_b = self.q_mc.expand(B, -1, -1)
        h_mc = self.cross_mc(query=q_mc_b, key_value=kv_sub)
        logits_mc = self.mc_head(h_mc.squeeze(1))

        return {
            'logits_obj': logits_obj,
            'logits_struct': logits_struct,
            'logits_sir': logits_sir,
            'logits_sheath': logits_sheath,
            'logits_mc': logits_mc,
            'e_base': e_base,
        }

