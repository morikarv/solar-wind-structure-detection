"""Модуль разделения данных без утечек (Purged / Grouped Time-Series Cross-Validation)."""
from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


def compute_overlapping_clusters(
    meta_df: pd.DataFrame,
    pre_hours: float = 2.0,
    post_hours: float = 3.0,
) -> pd.Series:
    """
    Находит все временные пересечения оперативных окон (по умолчанию [-2h, +3h] = 5 часов)
    и группирует перекрывающиеся события в единые кластеры (Connected Components).
    Гарантирует 0% утечки между Train и Test при кросс-валидации.
    """
    df = meta_df.copy()
    if 'event_time' not in df.columns:
        raise ValueError("meta_df must contain 'event_time' column")

    df['event_time'] = pd.to_datetime(df['event_time'])
    df['win_start'] = df['event_time'] - pd.Timedelta(hours=pre_hours)
    df['win_end'] = df['event_time'] + pd.Timedelta(hours=post_hours)

    N = len(df)
    parent = list(range(N))

    def find(i):
        if parent[i] == i:
            return i
        parent[i] = find(parent[i])
        return parent[i]

    def union(i, j):
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    # Поиск пересечений
    for i in range(N - 1):
        curr_end = df.loc[i, 'win_end']
        for j in range(i + 1, N):
            if df.loc[j, 'win_start'] < curr_end and df.loc[i, 'win_start'] < df.loc[j, 'win_end']:
                union(i, j)
            elif df.loc[j, 'win_start'] >= curr_end:
                break

    clusters = [find(i) for i in range(N)]
    return pd.Series(clusters, index=meta_df.index, name='cluster_id')


def audit_cross_fold_leakage(
    meta_df: pd.DataFrame,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    pre_hours: float = 2.0,
    post_hours: float = 3.0,
) -> dict[str, float]:
    """Проверяет количество пар пересекающихся во времени оперативных окон, разделенных между Train и Val."""
    df = meta_df.copy()
    df['event_time'] = pd.to_datetime(df['event_time'])
    df['win_start'] = df['event_time'] - pd.Timedelta(hours=pre_hours)
    df['win_end'] = df['event_time'] + pd.Timedelta(hours=post_hours)

    N = len(df)
    overlaps = []
    for i in range(N - 1):
        curr_end = df.loc[i, 'win_end']
        for j in range(i + 1, N):
            if df.loc[j, 'win_start'] < curr_end and df.loc[i, 'win_start'] < df.loc[j, 'win_end']:
                overlaps.append((i, j))
            elif df.loc[j, 'win_start'] >= curr_end:
                break

    fold_assignments = np.full(N, -1, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(cv_splits):
        fold_assignments[val_idx] = fold_idx

    cross_leak = 0
    same_fold = 0
    for i, j in overlaps:
        if fold_assignments[i] != fold_assignments[j]:
            cross_leak += 1
        else:
            same_fold += 1

    total = len(overlaps)
    return {
        'total_overlapping_pairs': total,
        'cross_fold_leaked_pairs': cross_leak,
        'same_fold_isolated_pairs': same_fold,
        'leakage_percentage': (cross_leak / total * 100.0) if total > 0 else 0.0,
    }


def get_purged_stratified_group_splits(
    meta_df: pd.DataFrame,
    target_col: str = 'coarse_label',
    n_splits: int = 5,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Возвращает 5-Fold разбиение, строго защищенное от утечки во времени."""
    cluster_ids = compute_overlapping_clusters(meta_df)
    y = meta_df[target_col].values

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(sgkf.split(meta_df, y, groups=cluster_ids))
    return splits
