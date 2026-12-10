"""DINO (Self-distillation with no labels) для временных рядов солнечного ветра (iter6).

Архитектура:
1. SolarTimeBackbone: 1D Multi-Scale Conv + Transformer Encoder для многоканальных рядов плазмы.
2. DINOHead: 3-слойный проекционный MLP с L2-нормализацией и обучаемыми прототипами.
3. SolarDINO: обертка над Student и Teacher с EMA-обновлением, динамическим центрированием
   и функцией потерь Cross-Entropy со сглаживанием температуры.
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
        L = x.size(1)
        return x + self.pe[:, :L, :]


class SolarTimeBackbone(nn.Module):
    """1D-CNN + Transformer Backbone для извлечения физико-волновых признаков."""
    def __init__(
        self,
        in_channels: int = 12,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        # Multi-scale 1D Convolutional Front-End (охватывает высокочастотные скачки и тренды)
        self.conv1 = nn.Conv1d(in_channels, d_model // 2, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels, d_model // 2, kernel_size=7, padding=3)
        self.conv_norm = nn.GroupNorm(4, d_model)
        self.act = nn.GELU()

        # CLS-токен для сжатия глобального контекста окна
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_encoder = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, L]
        Возвращает:
          repr: [B, d_model] (эмбеддинг окна)
        """
        B, C, L = x.shape
        c1 = self.conv1(x)
        c2 = self.conv2(x)
        feat = torch.cat([c1, c2], dim=1)  # [B, d_model, L]
        feat = self.act(self.conv_norm(feat))

        feat = feat.transpose(1, 2)  # [B, L, d_model]

        cls_tokens = self.cls_token.expand(B, -1, -1)  # [B, 1, d_model]
        seq = torch.cat([cls_tokens, feat], dim=1)      # [B, 1 + L, d_model]
        seq = self.pos_encoder(seq)

        out = self.transformer(seq)
        out = self.norm(out)

        cls_rep = out[:, 0, :]
        return cls_rep


class DINOHead(nn.Module):
    """Проекционная голова DINO с L2-нормализацией прототипов."""
    def __init__(
        self,
        in_dim: int = 128,
        out_dim: int = 64,  # число прототипов K
        hidden_dim: int = 256,
        bottleneck_dim: int = 64,
    ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        # Обучаемые прототипы (вектора кластеров)
        self.prototypes = nn.Parameter(torch.randn(out_dim, bottleneck_dim))
        nn.init.trunc_normal_(self.prototypes, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, in_dim]
        z = self.mlp(x)
        z = F.normalize(z, dim=-1, p=2)
        p = F.normalize(self.prototypes, dim=-1, p=2)
        logits = F.linear(z, p)  # [B, out_dim]
        return logits


class SolarDINO(nn.Module):
    def __init__(
        self,
        in_channels: int = 12,
        d_model: int = 128,
        out_dim: int = 64,
        momentum_teacher: float = 0.992,
        temp_student: float = 0.1,
        temp_teacher: float = 0.04,
        center_momentum: float = 0.9,
    ):
        super().__init__()
        self.momentum_teacher = momentum_teacher
        self.temp_student = temp_student
        self.temp_teacher = temp_teacher
        self.center_momentum = center_momentum

        # 1. Student
        self.student_backbone = SolarTimeBackbone(in_channels=in_channels, d_model=d_model)
        self.student_head = DINOHead(in_dim=d_model, out_dim=out_dim)

        # 2. Teacher (инициализируется точной копией весов Student)
        self.teacher_backbone = SolarTimeBackbone(in_channels=in_channels, d_model=d_model)
        self.teacher_head = DINOHead(in_dim=d_model, out_dim=out_dim)
        self.teacher_backbone.load_state_dict(self.student_backbone.state_dict())
        self.teacher_head.load_state_dict(self.student_head.state_dict())

        # Отключаем градиенты для Teacher
        for p in self.teacher_backbone.parameters():
            p.requires_grad = False
        for p in self.teacher_head.parameters():
            p.requires_grad = False

        # Буфер центра Teacher для предотвращения коллапса мод
        self.register_buffer('center', torch.zeros(1, out_dim))

    @torch.no_grad()
    def update_teacher(self):
        """EMA обновление весов Teacher: theta_t = m * theta_t + (1 - m) * theta_s."""
        m = self.momentum_teacher
        for param_s, param_t in zip(self.student_backbone.parameters(), self.teacher_backbone.parameters()):
            param_t.data.mul_(m).add_((1 - m) * param_s.data)
        for param_s, param_t in zip(self.student_head.parameters(), self.teacher_head.parameters()):
            param_t.data.mul_(m).add_((1 - m) * param_s.data)

    @torch.no_grad()
    def update_center(self, teacher_output: torch.Tensor):
        """Обновление центра Teacher."""
        batch_center = torch.sum(teacher_output, dim=0, keepdim=True)
        batch_center = batch_center / len(teacher_output)
        self.center = self.center * self.center_momentum + batch_center * (1 - self.center_momentum)

    def forward_loss(
        self,
        global_crops: list[torch.Tensor],
        local_crops: list[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        global_crops: список из 2 тензоров [B, C, L_g]
        local_crops: список из 4 тензоров [B, C, L_l]
        """
        # 1. Teacher обрабатывает ТОЛЬКО 2 глобальных кропа
        with torch.no_grad():
            teacher_logits = []
            for crop in global_crops:
                rep = self.teacher_backbone(crop)
                logits = self.teacher_head(rep)
                teacher_logits.append(logits)
            all_teacher_logits = torch.cat(teacher_logits, dim=0)
            self.update_center(all_teacher_logits)

            # Вычисляем распределение вероятностей Teacher (с вычитанием центра и температурой)
            teacher_probs = [
                F.softmax((t_log - self.center) / self.temp_teacher, dim=-1)
                for t_log in teacher_logits
            ]

        # 2. Student обрабатывает ВСЕ кропы (и глобальные, и локальные)
        all_student_crops = global_crops + local_crops
        student_log_probs = []
        for crop in all_student_crops:
            rep = self.student_backbone(crop)
            logits = self.student_head(rep)
            log_prob = F.log_softmax(logits / self.temp_student, dim=-1)
            student_log_probs.append(log_prob)

        # 3. DINO Cross-Entropy Loss:
        total_loss = 0.0
        n_loss_terms = 0

        for t_idx, t_prob in enumerate(teacher_probs):
            for s_idx, s_log_prob in enumerate(student_log_probs):
                if s_idx == t_idx:
                    continue  # не учим один и тот же глобальный кроп на себя
                loss = -torch.sum(t_prob * s_log_prob, dim=-1).mean()
                total_loss += loss
                n_loss_terms += 1

        total_loss = total_loss / max(1, n_loss_terms)

        metrics = {
            'dino_loss': float(total_loss.item()),
            'teacher_entropy': float(-torch.sum(teacher_probs[0] * torch.log(teacher_probs[0] + 1e-8), dim=-1).mean().item()),
        }
        return total_loss, metrics
