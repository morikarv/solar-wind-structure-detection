"""Иерархический Cross-Attention трансформер с DINO-дистилляцией (iter5_dinolike).

Полностью сохраняет архитектуру iter5:
1. Временной поток (12 каналов с физическими инвариантами) -> Time Transformer.
2. Спектральный Mel-поток (3 канала) -> 2D CNN + Spec Transformer.
3. Межмодальный Cross-Attention (Time -> Spec) -> H_fused.
4. Стадия 1: Objectness Gate (Детектор возмущения) с токеном h_obj.
5. Стадия 2: Structure Classifier (CIR vs ICME) через нисходящий Cross-Attention к [h_obj, H_fused].
6. Стадия 3: Subtype Classifier (FF vs FR) через каскадный Cross-Attention к [h_obj, h_struct, H_fused].

DINO-инновации (Self-Distillation & Self-Supervision):
- DINO Head: проекционный MLP на объединенном мультимодальном представлении e_base с обучаемыми прототипами (K=64).
- EMA Teacher: параллельная сеть-учитель со скользящим средним весов, стабилизирующая латентное пространство.
- Динамическое центрирование и температурное заострение для предотвращения коллапса мод.
- Совместная оптимизация: Supervised Hierarchical Focal Loss + DINO Self-Distillation Loss.
"""
from __future__ import annotations

import math
import copy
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


class DinoPrototypeHead(nn.Module):
    """Проекционная голова DINO для кластеризации мультимодальных представлений."""
    def __init__(self, in_dim: int = 64, out_dim: int = 64, hidden_dim: int = 128, bottleneck_dim: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim)
        )
        self.prototypes = nn.Parameter(torch.randn(out_dim, bottleneck_dim))
        nn.init.trunc_normal_(self.prototypes, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [Batch, in_dim]
        z = self.mlp(x)
        z = F.normalize(z, dim=-1, p=2)
        p = F.normalize(self.prototypes, dim=-1, p=2)
        logits = F.linear(z, p)
        return logits


class DinoTopDownSolarTransformer(nn.Module):
    """Полная модель iter5 с добавлением головы DINO-дистилляции."""
    def __init__(
        self,
        in_time_channels: int = 12,
        in_spec_channels: int = 3,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.15,
        n_prototypes: int = 64,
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
        self.query_struct = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_stage1_to_stage2 = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)
        self.structure_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)  # Logits: [P(CIR), P(ICME)]
        )

        # --- 6. Стадия 3: Subtype Head с каскадным Cross-Attention ---
        self.query_subtype = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_cascade_to_stage3 = CrossAttentionBlock(d_model, nhead=nhead, dropout=dropout)
        self.subtype_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Linear(32, 2)  # Logits: [P(FF), P(FR)]
        )

        # --- 7. DINO-голова дистилляции на объединенном представлении e_base ---
        self.dino_head = DinoPrototypeHead(in_dim=d_model, out_dim=n_prototypes, hidden_dim=128)

    def forward(
        self,
        x_time: torch.Tensor,
        x_spec: torch.Tensor,
        return_dino: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
        h_obj_flat = self.obj_encoder(e_base)  # [Batch, D]
        h_obj_token = h_obj_flat.unsqueeze(1)  # [Batch, 1, D]
        logits_obj = self.objectness_head(h_obj_flat)  # [Batch, 2]

        # 5. СТАДИЯ 2: Structure Classifier с нисходящим Cross-Attention
        kv_stage2 = torch.cat([h_obj_token, h_fused_seq], dim=1)  # [Batch, 1 + L_t, D]
        q_str = self.query_struct.expand(B, -1, -1)  # [Batch, 1, D]
        h_struct_token = self.cross_stage1_to_stage2(query=q_str, key_value=kv_stage2)  # [Batch, 1, D]
        logits_struct = self.structure_head(h_struct_token.squeeze(1))  # [Batch, 2]

        # 6. СТАДИЯ 3: Subtype Classifier с каскадным Cross-Attention
        kv_stage3 = torch.cat([h_obj_token, h_struct_token, h_fused_seq], dim=1)  # [Batch, 2 + L_t, D]
        q_sub = self.query_subtype.expand(B, -1, -1)  # [Batch, 1, D]
        h_sub_token = self.cross_cascade_to_stage3(query=q_sub, key_value=kv_stage3)  # [Batch, 1, D]
        logits_sub = self.subtype_head(h_sub_token.squeeze(1))  # [Batch, 2]

        if return_dino:
            dino_logits = self.dino_head(e_base)  # [Batch, n_prototypes]
            return logits_obj, logits_struct, logits_sub, dino_logits

        return logits_obj, logits_struct, logits_sub


class DinoTeacherStudentWrapper(nn.Module):
    """Обертка Student и EMA Teacher для обучения DINO-дистилляции."""
    def __init__(
        self,
        student: DinoTopDownSolarTransformer,
        momentum_teacher: float = 0.992,
        temp_student: float = 0.1,
        temp_teacher: float = 0.04,
        center_momentum: float = 0.9,
        n_prototypes: int = 64,
    ):
        super().__init__()
        self.student = student
        self.momentum_teacher = momentum_teacher
        self.temp_student = temp_student
        self.temp_teacher = temp_teacher
        self.center_momentum = center_momentum

        # Создаем Teacher точной копией Student
        self.teacher = DinoTopDownSolarTransformer(
            in_time_channels=student.time_proj[0].in_channels,
            in_spec_channels=student.spec_patch_embed.conv[0].in_channels,
            d_model=student.d_model,
            n_prototypes=n_prototypes,
        )
        self.teacher.load_state_dict(self.student.state_dict())

        for p in self.teacher.parameters():
            p.requires_grad = False

        self.register_buffer('center', torch.zeros(1, n_prototypes))

    @torch.no_grad()
    def update_teacher(self):
        """EMA обновление весов Teacher."""
        m = self.momentum_teacher
        for param_s, param_t in zip(self.student.parameters(), self.teacher.parameters()):
            param_t.data.mul_(m).add_((1 - m) * param_s.data)

    @torch.no_grad()
    def update_center(self, teacher_output: torch.Tensor):
        """Обновление центра Teacher для предотвращения коллапса."""
        batch_center = torch.sum(teacher_output, dim=0, keepdim=True) / len(teacher_output)
        self.center = self.center * self.center_momentum + batch_center * (1 - self.center_momentum)

    def forward_train(
        self,
        x_time_s: torch.Tensor,
        x_spec_s: torch.Tensor,
        x_time_t: torch.Tensor,
        x_spec_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x_s: возмущенный вид для Student (с аугментациями)
        x_t: чистый глобальный вид для Teacher
        """
        # Student forward
        lo_obj_s, lo_str_s, lo_sub_s, dino_logits_s = self.student(x_time_s, x_spec_s, return_dino=True)

        # Teacher forward (no grad)
        with torch.no_grad():
            _, _, _, dino_logits_t = self.teacher(x_time_t, x_spec_t, return_dino=True)
            self.update_center(dino_logits_t)

            teacher_prob = F.softmax((dino_logits_t - self.center) / self.temp_teacher, dim=-1)

        # DINO Cross-Entropy loss
        student_log_prob = F.log_softmax(dino_logits_s / self.temp_student, dim=-1)
        dino_loss = -torch.sum(teacher_prob * student_log_prob, dim=-1).mean()

        return lo_obj_s, lo_str_s, lo_sub_s, dino_loss
