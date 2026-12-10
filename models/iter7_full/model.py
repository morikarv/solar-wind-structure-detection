"""Curriculum Top-Down Full-Taxonomy Solar Transformer (iter7_full).

Полная гелиофизическая таксономия (Kilpua et al. 2017, Zurbuchen & Richardson 2006, Wind ICME):
1. Objectness: Background vs Solar Event
2. Macro-Structure: SIR vs ICME
3. SIR Shock Subtype: Fast Forward (FF) vs Fast Reverse (FR)
4. ICME Axis 1: Magnetic Topology (Core Structure) -> MC (0), Non-MC (1), Complex/Multiple MC (2)
5. ICME Axis 2: Hydrodynamic Front (Wave Shock) -> Sheathless (0), Shock+Sheath (1)
6. ICME Axis 3: Compound Interaction -> Isolated (0), CME Cannibalism (1), SIR-ICME Interaction (2)
7. ICME Axis 4: Expansion Kinematics -> Pressure-balanced (0), Over-expanding (1)
8. ICME Axis 5: Prominence Core -> Standard 2-Comp (0), Cold Dense Filament Core (1)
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
            nn.AdaptiveAvgPool2d((1, None)),  # [Batch, d_model, 1, T_tokens=39]
        )
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv(x)
        feat = feat.squeeze(2).permute(0, 2, 1)  # [Batch, T_tokens=39, d_model]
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
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        q_norm = self.norm_q(query)
        kv_norm = self.norm_kv(key_value)
        attn_out, _ = self.cross_attn(q_norm, kv_norm, kv_norm)
        x = query + attn_out
        x = x + self.ffn(self.norm_out(x))
        return x


class CurriculumTopDownSolarTransformerFull(nn.Module):
    """
    Трансформер раннего предупреждения со ВСЕМИ 5 осями таксономии ICME и подтипами SIR.
    """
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

        # 1. Временной поток (12 каналов)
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
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.time_transformer = nn.TransformerEncoder(time_encoder_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.time_mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # 2. Спектральный Mel-поток (3 канала)
        self.spec_patch_embed = SpectrogramPatchEmbedding(in_channels=in_spec_channels, d_model=d_model)
        self.pos_encoder_spec = PositionalEncoding(d_model)
        spec_encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.spec_transformer = nn.TransformerEncoder(spec_encoder_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.spec_mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # 3. Межмодальный Cross-Attention
        self.cross_time_to_spec = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)

        # 4. Head 1: Objectness Gate (Детектор возмущения)
        self.obj_encoder = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.objectness_head = nn.Linear(d_model, 2)  # [Bg, Event]

        # 5. Head 2: Structure Classifier (SIR vs ICME)
        self.query_struct = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_struct = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)
        self.structure_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),  # [SIR, ICME]
        )

        # 6. Head 3: SIR Subtype (FF vs FR)
        self.query_sir = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_sir = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)
        self.sir_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 2),  # [FF, FR]
        )

        # 7. Head 4: ICME Ось 1 - Магнитная топология (MC vs Non-MC vs Complex MC)
        self.query_mc = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_mc = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)
        self.mc_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 3),  # [MC (0), Non-MC (1), Complex MC (2)]
        )

        # 8. Head 5: ICME Ось 2 - Гидродинамический фронт (Sheathless vs Shock+Sheath)
        self.query_sheath = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_sheath = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)
        self.sheath_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 2),  # [Sheathless (0), Shock+Sheath (1)]
        )

        # 9. Head 6: ICME Ось 3 - Взаимодействие потоков (Isolated vs Cannibalism vs SIR-ICME)
        self.query_interaction = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_interaction = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)
        self.interaction_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 3),  # [Isolated (0), Cannibalism (1), SIR-Interaction (2)]
        )

        # 10. Head 7: ICME Ось 4 - Кинематика расширения (Pressure-balanced vs Over-expanding)
        self.query_expansion = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_expansion = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)
        self.expansion_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 2),  # [Pressure-balanced (0), Over-expanding (1)]
        )

        # 11. Head 8: ICME Ось 5 - Холодное ядро (Standard 2-Comp vs Prominence Core)
        self.query_prominence = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_prominence = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)
        self.prominence_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 2),  # [Standard (0), Prominence Core (1)]
        )

    def forward(
        self,
        x_time: torch.Tensor,
        x_spec: torch.Tensor,
        m_minutes: torch.Tensor | float | None = None,
    ) -> dict[str, torch.Tensor]:
        B = x_time.size(0)
        device = x_time.device

        # 1. Временной поток
        x_time_perm = x_time.permute(0, 2, 1)  # [Batch, 12, 151]
        h_t = self.time_proj(x_time_perm).permute(0, 2, 1)  # [Batch, 76, d_model]

        # 2. Спектральный поток
        h_s = self.spec_patch_embed(x_spec)  # [Batch, 39, d_model]

        # 3. Маскирование пост-событийного хвоста
        if m_minutes is not None:
            if isinstance(m_minutes, (int, float)):
                m_vec = torch.full((B,), float(m_minutes), device=device)
            else:
                m_vec = m_minutes.to(device).float()

            for b in range(B):
                m_b = float(m_vec[b].item())
                vis_tokens_time = min(45, max(0, int(m_b / 4.0)))
                cutoff_t = 31 + vis_tokens_time
                if cutoff_t < 76:
                    h_t[b, cutoff_t:] = self.time_mask_token

                vis_tokens_spec = min(24, max(0, int(m_b / 7.5)))
                cutoff_s = 15 + vis_tokens_spec
                if cutoff_s < 39:
                    h_s[b, cutoff_s:] = self.spec_mask_token

        # Добавление позиционного кодирования
        h_t = self.pos_encoder_time(h_t)
        h_s = self.pos_encoder_spec(h_s)

        # Энкодеры
        h_t = self.time_transformer(h_t)
        h_s = self.spec_transformer(h_s)

        # Слияние
        h_fused = self.cross_time_to_spec(h_t, h_s)  # [Batch, 76, d_model]

        # Стадия 1: Objectness
        h_obj_ctx = torch.mean(h_fused, dim=1)
        h_obj_feat = self.obj_encoder(h_obj_ctx)
        logits_obj = self.objectness_head(h_obj_feat)

        # Стадия 2: Structure
        q_struct_expanded = self.query_struct.expand(B, -1, -1)
        kv_stage2 = h_fused + h_obj_feat.unsqueeze(1)
        h_struct_token = self.cross_struct(q_struct_expanded, kv_stage2).squeeze(1)
        logits_struct = self.structure_head(h_struct_token)

        # Стадия 3A: SIR Subtype
        q_sir_expanded = self.query_sir.expand(B, -1, -1)
        kv_sir = h_fused + h_struct_token.unsqueeze(1)
        h_sir_token = self.cross_sir(q_sir_expanded, kv_sir).squeeze(1)
        logits_sir = self.sir_head(h_sir_token)

        # Стадия 3B: ICME Ось 1 - Магнитная топология (3 класса)
        q_mc_expanded = self.query_mc.expand(B, -1, -1)
        kv_mc = h_fused + h_struct_token.unsqueeze(1)
        h_mc_token = self.cross_mc(q_mc_expanded, kv_mc).squeeze(1)
        logits_mc = self.mc_head(h_mc_token)

        # Стадия 3C: ICME Ось 2 - Гидродинамический фронт (2 класса)
        q_sheath_expanded = self.query_sheath.expand(B, -1, -1)
        kv_sheath = h_fused + h_struct_token.unsqueeze(1)
        h_sheath_token = self.cross_sheath(q_sheath_expanded, kv_sheath).squeeze(1)
        logits_sheath = self.sheath_head(h_sheath_token)

        # Стадия 3D: ICME Ось 3 - Взаимодействие потоков (3 класса)
        q_inter_expanded = self.query_interaction.expand(B, -1, -1)
        kv_inter = h_fused + h_struct_token.unsqueeze(1)
        h_inter_token = self.cross_interaction(q_inter_expanded, kv_inter).squeeze(1)
        logits_interaction = self.interaction_head(h_inter_token)

        # Стадия 3E: ICME Ось 4 - Кинематика расширения (2 класса)
        q_exp_expanded = self.query_expansion.expand(B, -1, -1)
        kv_exp = h_fused + h_struct_token.unsqueeze(1)
        h_exp_token = self.cross_expansion(q_exp_expanded, kv_exp).squeeze(1)
        logits_expansion = self.expansion_head(h_exp_token)

        # Стадия 3F: ICME Ось 5 - Холодное вспышечное ядро (2 класса)
        q_prom_expanded = self.query_prominence.expand(B, -1, -1)
        kv_prom = h_fused + h_struct_token.unsqueeze(1)
        h_prom_token = self.cross_prominence(q_prom_expanded, kv_prom).squeeze(1)
        logits_prominence = self.prominence_head(h_prom_token)

        return {
            'logits_obj': logits_obj,
            'logits_struct': logits_struct,
            'logits_sir': logits_sir,
            'logits_mc': logits_mc,
            'logits_sheath': logits_sheath,
            'logits_interaction': logits_interaction,
            'logits_expansion': logits_expansion,
            'logits_prominence': logits_prominence,
            'h_fused': h_fused,
        }
