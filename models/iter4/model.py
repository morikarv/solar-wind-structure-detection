"""Двухмасштабный бейзлайн (Dual-Scale Baseline Model).

Архитектура:
1. Stage 1: Coarse Classification:
   Трехклассовый классификатор: [background (0), SIR_CIR (1), CME_ICME (2)]
   на базе Gradient Boosting с калибровкой вероятностей и class-weighting.
2. Stage 2: Fine Classification (SIR Subtype):
   Двухклассовый классификатор подтипов SIR: [FF (0) vs FR (1)]
   использует знаки локальных градиентов B и Np.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.base import BaseEstimator, ClassifierMixin


class DualScaleSolarWindBaseline(BaseEstimator, ClassifierMixin):
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        # Основной классификатор структуры
        self.coarse_model = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=31,
            class_weight='balanced',
            random_state=random_state
        )
        # Классификатор подтипов SIR (FF vs FR)
        self.subtype_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            class_weight='balanced',
            random_state=random_state
        )
        self.coarse_feature_cols_: list[str] = []
        self.subtype_feature_cols_: list[str] = []

    def fit(self, X_df: pd.DataFrame, y_coarse: np.ndarray, y_subtype: np.ndarray | None = None):
        """
        y_coarse: 0 = background, 1 = SIR_CIR, 2 = CME_ICME
        y_subtype: 0 = FF, 1 = FR, -1 = неизвестно / не SIR
        """
        # Отбираем признаки для Stage 1
        self.coarse_feature_cols_ = [c for c in X_df.columns if not c.startswith('subtype_')]
        X_coarse = X_df[self.coarse_feature_cols_].values
        self.coarse_model.fit(X_coarse, y_coarse)

        # Обучаем модель подтипов только на известных SIR FF/FR событиях
        if y_subtype is not None:
            valid_sub = np.isin(y_subtype, [0, 1])
            if np.sum(valid_sub) > 5:
                self.subtype_feature_cols_ = [
                    'subtype_local_B_jump', 'subtype_local_Np_jump', 'subtype_local_V_val',
                    'micro_B_jump', 'micro_Np_jump', 'macro_V_slope_3h'
                ]
                X_sub = X_df.loc[valid_sub, self.subtype_feature_cols_].values
                self.subtype_model.fit(X_sub, y_subtype[valid_sub])
        return self

    def predict_coarse(self, X_df: pd.DataFrame) -> np.ndarray:
        return self.coarse_model.predict(X_df[self.coarse_feature_cols_].values)

    def predict_coarse_proba(self, X_df: pd.DataFrame) -> np.ndarray:
        return self.coarse_model.predict_proba(X_df[self.coarse_feature_cols_].values)

    def predict(self, X_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """
        Возвращает:
        (pred_coarse, pred_subtype)
        где pred_subtype = 'FF'/'FR' для SIR_CIR, иначе None.
        """
        preds_coarse = self.predict_coarse(X_df)
        preds_subtype = np.full(len(X_df), None, dtype=object)

        sir_mask = (preds_coarse == 1)
        if np.any(sir_mask) and hasattr(self.subtype_model, 'classes_'):
            X_sub = X_df.loc[sir_mask, self.subtype_feature_cols_].values
            sub_preds = self.subtype_model.predict(X_sub)
            preds_subtype[sir_mask] = np.where(sub_preds == 0, 'FF', 'FR')

        return preds_coarse, preds_subtype

