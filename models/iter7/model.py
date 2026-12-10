"""Архитектура модели iter7: Curriculum Post-Event Masking Solar Transformer.

Постановка из статей (ARCANE, Rüdisser et al. 2025/2026; Nguyen et al. 2025):
Модели доступно окно: 2 часа ДО фронта [-120, 0] мин и до m минут ПОСЛЕ фронта [0, +m] мин (m <= 180 мин).
В процессе обучения окно после фронта постепенно маскируется (Curriculum Masking):
m = 180 -> 120 -> 60 -> 30 -> 10 -> 0 мин, заставляя трансформер надежно классифицировать
структуру солнечного ветра при минимально возможном времени ожидания m после фронта.

Архитектура:
- Двухпоточный энкодер: Временной ряд (12 каналов) + 2D Log-Mel спектрограммы (3 канала)
- Обучаемые маскирующие токены пост-событийного окна (Post-Event Mask Tokens)
- Межмодальный Cross-Attention
- 3-стадийный каскад голов: Objectness -> Structure -> Subtype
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


class CurriculumTopDownHierarchicalTransformer(nn.Module):
    """Трансформер с каскадным вниманием и поддержкой динамического маскирования хвоста истории."""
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

        # --- 1. Временной поток (12 каналов плазмы + инварианты) ---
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

        # Обучаемый токен маски для невидимых пост-событийных отсчетов времени
        self.time_mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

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
            norm_first=True,
        )
        self.spec_transformer = nn.TransformerEncoder(spec_encoder_layer, num_layers=num_layers, enable_nested_tensor=False)

        # Обучаемый токен маски для спектрограммы
        self.spec_mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # --- 3. Межмодальный Cross-Attention ---
        self.cross_time_to_spec = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)

        # --- 4. Стадия 1: Objectness Gate (Детектор возмущения) ---
        self.obj_encoder = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.objectness_head = nn.Linear(d_model, 2)  # Logits: [P(Bg), P(Event)]

        # --- 5. Стадия 2: Structure Head (CIR vs ICME) ---
        self.query_struct = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_stage1_to_stage2 = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)
        self.structure_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),  # Logits: [P(CIR), P(ICME)]
        )

        # --- 6. Стадия 3: Subtype Head (FF vs FR) ---
        self.query_subtype = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_cascade_to_stage3 = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)
        self.subtype_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 2),  # Logits: [P(FF), P(FR)]
        )

    def forward(
        self,
        x_time: torch.Tensor,
        x_spec: torch.Tensor,
        m_minutes: torch.Tensor | float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x_time: [Batch, Seq_len=151, Channels=12] (шаг 2 мин: [-120, +180] мин)
        x_spec: [Batch, Channels=3, Mels=16, Steps=39]
        m_minutes: видимое время ожидания ПОСЛЕ фронта (в минутах от 0 до 180).
                   Если None или 180, маскирование не применяется.
        """
        B = x_time.size(0)
        device = x_time.device

        # 1. Временной поток
        x_time_perm = x_time.permute(0, 2, 1)  # [Batch, 12, 151]
        h_t = self.time_proj(x_time_perm).permute(0, 2, 1)  # [Batch, 76, d_model]

        # 2. Спектральный поток
        h_s = self.spec_patch_embed(x_spec)  # [Batch, 39, d_model]

        # 3. Применение маскирования пост-событийного хвоста
        # Токен 30 соответствует фронту t=0 мин (30 * 2 = 60 мин от начала в 151 точке)
        # Токены 31..75 соответствуют времени +2..+180 мин после фронта (45 токенов)
        # В спектрограмме: токен 14 соответствует t=0, токены 15..38 соответствуют времени после фронта (24 токена)
        time_padding_mask = None
        spec_padding_mask = None

        if m_minutes is not None:
            if isinstance(m_minutes, (int, float)):
                m_vec = torch.full((B,), float(m_minutes), device=device)
            else:
                m_vec = m_minutes.to(device).float()

            # Создаем булевы маски key_padding (True = замаскировано/игнорируется в attention)
            time_padding_mask = torch.zeros((B, 76), dtype=torch.bool, device=device)
            spec_padding_mask = torch.zeros((B, 39), dtype=torch.bool, device=device)

            for i in range(B):
                m_val = float(m_vec[i].item())
                if m_val < 180.0:
                    # Число видимых токенов после фронта
                    vis_post_t = max(0, min(45, int(round((m_val / 180.0) * 45))))
                    cutoff_t = 30 + vis_post_t
                    if cutoff_t < 75:
                        time_padding_mask[i, cutoff_t + 1:] = True
                        h_t[i, cutoff_t + 1:] = self.time_mask_token

                    vis_post_s = max(0, min(24, int(round((m_val / 180.0) * 24))))
                    cutoff_s = 14 + vis_post_s
                    if cutoff_s < 38:
                        spec_padding_mask[i, cutoff_s + 1:] = True
                        h_s[i, cutoff_s + 1:] = self.spec_mask_token

        # 4. Кодирование трансформерами с масками
        h_t = self.pos_encoder_time(h_t)
        h_t = self.time_transformer(h_t, src_key_padding_mask=time_padding_mask)

        h_s = self.pos_encoder_spec(h_s)
        h_s = self.spec_transformer(h_s, src_key_padding_mask=spec_padding_mask)

        # 5. Межмодальный Cross-Attention: Время запрашивает Спектр
        h_fused_seq = self.cross_time_to_spec(query=h_t, key_value=h_s)  # [Batch, 76, d_model]

        # Пул эмбеддинга только по незамаскированным токенам
        if time_padding_mask is not None:
            weights = (~time_padding_mask).float().unsqueeze(-1)  # [Batch, 76, 1]
            e_base = (h_fused_seq * weights).sum(dim=1) / torch.clamp(weights.sum(dim=1), min=1.0)
        else:
            e_base = torch.mean(h_fused_seq, dim=1)  # [Batch, d_model]

        # 6. Стадия 1: Детектор возмущения (Objectness Gate)
        h_obj_dense = self.obj_encoder(e_base)
        logits_obj = self.objectness_head(h_obj_dense)  # [Batch, 2]
        h_obj = h_obj_dense.unsqueeze(1)  # [Batch, 1, d_model]

        # 7. Стадия 2: Классификатор структуры (CIR vs ICME)
        q_struct = self.query_struct.expand(B, -1, -1)
        kv_stage2 = torch.cat([h_obj, h_fused_seq], dim=1)  # [Batch, 1 + 76, d_model]
        h_struct_token = self.cross_stage1_to_stage2(query=q_struct, key_value=kv_stage2)
        logits_struct = self.structure_head(h_struct_token.squeeze(1))  # [Batch, 2]

        # 8. Стадия 3: Подтипы ударных волн (FF vs FR)
        q_subtype = self.query_subtype.expand(B, -1, -1)
        kv_stage3 = torch.cat([h_obj, h_struct_token, h_fused_seq], dim=1)
        h_sub_token = self.cross_cascade_to_stage3(query=q_subtype, key_value=kv_stage3)
        logits_subtype = self.subtype_head(h_sub_token.squeeze(1))  # [Batch, 2]

        return logits_obj, logits_struct, logits_subtype

