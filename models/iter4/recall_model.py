"""Модель с адаптивным порогом принятия решений (Cost-Sensitive & Threshold-Tuned Model).

Оптимизирует recall целевых классов:
1. Обучение с весами классов, штрафующими пропуск SIR и CME.
2. Двухступенчатая калиброванная логика:
   - Шаг 1: Оценка вероятности возмущения P(Event) = 1 - P(background).
     Если P(Event) > theta_event (по умолчанию 0.28 вместо 0.50), объявляется тревога о событии.
   - Шаг 2: Выбор типа структуры P(SIR) / (P(SIR) + P(CME)) > theta_sir.
   - Шаг 3: Классификация подтипа SIR (FF vs FR) при срабатывании SIR.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.base import BaseEstimator, ClassifierMixin


class RecallOptimizedSolarWindBaseline(BaseEstimator, ClassifierMixin):
    def __init__(
        self, 
        theta_event: float = 0.28, 
        theta_sir: float = 0.32, 
        random_state: int = 42
    ):
        self.theta_event = theta_event
        self.theta_sir = theta_sir
        self.random_state = random_state
        
        # Штраф за пропуск редких событий (SIR весит больше всех)
        # 0: background, 1: SIR_CIR, 2: CME_ICME
        self.class_weight = {0: 1.0, 1: 3.5, 2: 2.0}
        
        self.coarse_model = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.07,
            max_leaf_nodes=31,
            class_weight=self.class_weight,
            random_state=random_state
        )
        self.subtype_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            class_weight='balanced',
            random_state=random_state
        )
        self.coarse_feature_cols_: list[str] = []
        self.subtype_feature_cols_: list[str] = []

    def fit(self, X_df: pd.DataFrame, y_coarse: np.ndarray, y_subtype: np.ndarray | None = None):
        self.coarse_feature_cols_ = [c for c in X_df.columns if not c.startswith('subtype_')]
        X_coarse = X_df[self.coarse_feature_cols_].values
        self.coarse_model.fit(X_coarse, y_coarse)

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

    def predict_coarse_proba(self, X_df: pd.DataFrame) -> np.ndarray:
        return self.coarse_model.predict_proba(X_df[self.coarse_feature_cols_].values)

    def predict_coarse_tuned(self, X_df: pd.DataFrame, theta_event: float | None = None, theta_sir: float | None = None) -> np.ndarray:
        th_ev = theta_event if theta_event is not None else self.theta_event
        th_sir = theta_sir if theta_sir is not None else self.theta_sir
        
        probs = self.predict_coarse_proba(X_df)
        p_bg = probs[:, 0]
        p_sir = probs[:, 1]
        p_cme = probs[:, 2]

        p_event = p_sir + p_cme
        preds = np.zeros(len(X_df), dtype=int)  # default: background (0)

        # Условие обнаружения события
        is_event = p_event >= th_ev
        
        # Разделение SIR против CME
        ratio_sir = p_sir / (p_event + 1e-8)
        is_sir = is_event & (ratio_sir >= th_sir)
        is_cme = is_event & (~is_sir)

        preds[is_sir] = 1
        preds[is_cme] = 2
        return preds

    def predict(self, X_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        preds_coarse = self.predict_coarse_tuned(X_df)
        preds_subtype = np.full(len(X_df), None, dtype=object)

        sir_mask = (preds_coarse == 1)
        if np.any(sir_mask) and hasattr(self.subtype_model, 'classes_'):
            X_sub = X_df.loc[sir_mask, self.subtype_feature_cols_].values
            sub_preds = self.subtype_model.predict(X_sub)
            preds_subtype[sir_mask] = np.where(sub_preds == 0, 'FF', 'FR')

        return preds_coarse, preds_subtype

