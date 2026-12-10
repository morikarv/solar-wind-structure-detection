"""Нисходящий иерархический Cross-Attention трансформер для солнечного ветра (iter5).
(Top-Down Cascaded Hierarchical Cross-Attention Transformer)

Иерархическая цепочка Cross-Attention:
1. Backbone:
   - Временной поток (12 каналов с инвариантами Tp/Texp и beta_p) -> H_time [Batch, L_t, D]
   - Частотный поток (2D Log-Mel спектрограммы B, V, Np) -> H_spec [Batch, L_s, D]
   - Взаимное внимание (Cross-Attention) между временем и спектром -> H_fused [Batch, L_t, D]
   - Базовый pooled-эмбеддинг -> e_base [Batch, D]

2. Стадия 1: Objectness Gate (Детектор возмущения):
   - h_obj [Batch, 1, D] = Dense(e_base) — латентный токен возмущения
   - Logits_obj: [Batch, 2] (Background=0 vs Event=1)

3. Стадия 2: Structure Classifier (ICME vs CIR) через нисходящий Cross-Attention:
   - Обучаемый query-токен q_struct [Batch, 1, D] запрашивает:
     Keys, Values = [h_obj, H_fused] (длина 1 + L_t)
   - Cross-Attention: q_struct связывает контекст h_obj с локальными инвариантами
   - Результат: h_struct [Batch, 1, D] -> Logits_struct: [Batch, 2] (CIR=0 vs ICME=1)

4. Стадия 3: Subtype Classifier (FF vs FR) через каскадный Cross-Attention:
   - Обучаемый query-токен q_sub [Batch, 1, D] запрашивает:
     Keys, Values = [h_obj, h_struct, H_fused] (длина 2 + L_t)
   - Результат: h_sub [Batch, 1, D] -> Logits_sub: [Batch, 2] (FF=0 vs FR=1)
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


class TopDownHierarchicalSolarTransformer(nn.Module):
    def __init__(
        self,
        in_time_channels: int = 12,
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

        # --- 3. Межмодальный Cross-Attention ---
        self.cross_time_to_spec = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)

        # --- 4. Стадия 1: Objectness Gate (Детектор возмущения) ---
        self.obj_encoder = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.objectness_head = nn.Linear(d_model, 2)  # Logits: [P(Bg), P(Event)]

        # --- 5. Стадия 2: Structure Head c нисходящим Cross-Attention ---
        # Обучаемый query-вектор для запроса структуры
        self.query_struct = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_stage1_to_stage2 = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)
        self.structure_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)  # Logits: [P(CIR), P(ICME)]
        )

        # --- 6. Стадия 3: Subtype Head с каскадным Cross-Attention ---
        # Обучаемый query-вектор для запроса подтипа
        self.query_subtype = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_cascade_to_stage3 = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)
        self.subtype_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Linear(32, 2)  # Logits: [P(FF), P(FR)]
        )

    def forward(
        self,
        x_time: torch.Tensor,
        x_spec: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x_time: [Batch, Seq_len=151, Channels=12]
        x_spec: [Batch, Channels=3, Mels=16, Steps=39]
        """
        B = x_time.size(0)

        # 1. Backbone: Time stream
        x_time_perm = x_time.permute(0, 2, 1)  # [Batch, 12, Seq_len]
        h_t = self.time_proj(x_time_perm).permute(0, 2, 1)  # [Batch, Seq_len // 2, D]
        h_t = self.pos_encoder_time(h_t)
        h_t = self.time_transformer(h_t)  # [Batch, L_t, D]

        # 2. Backbone: Spec stream
        h_s = self.spec_patch_embed(x_spec)  # [Batch, L_s, D]
        h_s = self.pos_encoder_spec(h_s)
        h_s = self.spec_transformer(h_s)  # [Batch, L_s, D]

        # 3. Backbone: Cross-Attention Time -> Spec
        h_fused_seq = self.cross_time_to_spec(query=h_t, key_value=h_s)  # [Batch, L_t, D]
        e_base = torch.mean(h_fused_seq, dim=1)  # [Batch, D]

        # 4. СТАДИЯ 1: Objectness Gate
        # Извлекаем латентный токен возмущения
        h_obj_flat = self.obj_encoder(e_base)  # [Batch, D]
        h_obj_token = h_obj_flat.unsqueeze(1)  # [Batch, 1, D]
        logits_obj = self.objectness_head(h_obj_flat)  # [Batch, 2]

        # 5. СТАДИЯ 2: Structure Classifier с нисходящим Cross-Attention
        # Контекст для стадии 2: токен первой стадии h_obj + последовательность признаков h_fused_seq
        kv_stage2 = torch.cat([h_obj_token, h_fused_seq], dim=1)  # [Batch, 1 + L_t, D]
        q_str = self.query_struct.expand(B, -1, -1)  # [Batch, 1, D]
        h_struct_token = self.cross_stage1_to_stage2(query=q_str, key_value=kv_stage2)  # [Batch, 1, D]
        logits_struct = self.structure_head(h_struct_token.squeeze(1))  # [Batch, 2]

        # 6. СТАДИЯ 3: Subtype Classifier с каскадным Cross-Attention
        # Контекст для стадии 3: токены h_obj (стадия 1) + h_struct (стадия 2) + h_fused_seq
        kv_stage3 = torch.cat([h_obj_token, h_struct_token, h_fused_seq], dim=1)  # [Batch, 2 + L_t, D]
        q_sub = self.query_subtype.expand(B, -1, -1)  # [Batch, 1, D]
        h_sub_token = self.cross_cascade_to_stage3(query=q_sub, key_value=kv_stage3)  # [Batch, 1, D]
        logits_sub = self.subtype_head(h_sub_token.squeeze(1))  # [Batch, 2]

        return logits_obj, logits_struct, logits_sub

