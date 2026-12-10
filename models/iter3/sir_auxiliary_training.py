"""Train a weakly supervised SIR shock subtree, with an independent shock clock.

Interval membership is explicitly a weak driver association. Known IPShocks
FF/FR labels are never copied onto a pre-shock or early HSS-only window.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm.auto import trange

try:
    from .native_physics_experiment import NativePhysicsModel, prepare_native_features
    from .physics_baseline import apply_feature_normalization
    from .continuous_data import atomic_json
    from .resumable_inference import atomic_parquet, file_digest
    from .step_training import _atomic_save
except ImportError:
    from native_physics_experiment import NativePhysicsModel, prepare_native_features
    from physics_baseline import apply_feature_normalization
    from continuous_data import atomic_json
    from resumable_inference import atomic_parquet, file_digest
    from step_training import _atomic_save


def auxiliary_targets(primary_meta, plan, sir, shocks, icme):
    """Build train-only auxiliary labels; 0=no recent catalogued shock,1=FF,2=FR.

    Negatives are existing endpoints uniquely inside one HSS interval, outside
    ICME intervals, with no Wind catalog shock in their last 180 minutes.
    Positive windows end after a known shock, within 180 minutes of THAT shock.
    """
    times = pd.DatetimeIndex(pd.to_datetime(primary_meta.observation_time))
    lower, upper = pd.to_datetime([plan['training_begin'], plan['training_end']])
    owner = np.full(len(times), -1, int)
    sir = sir.copy()
    for name in ['hss_start_time', 'hss_end_time']:
        sir[name] = pd.to_datetime(sir[name], utc=True, errors='coerce', format='mixed').dt.tz_convert(None)
    sir = sir[sir.hss_start_time.between(lower, upper)].sort_values('hss_start_time').reset_index(drop=True)
    for i, event in sir.iterrows():
        mask = (times >= event.hss_start_time)&(times <= event.hss_end_time)
        previous = owner[mask].copy()
        owner[mask] = np.where(previous == -1, i, -2)
    contaminated = np.zeros(len(times), bool)
    for event in icme.itertuples():
        a, b = pd.to_datetime([event.interval_start, event.interval_end], utc=True).tz_convert(None)
        contaminated |= (times >= a)&(times <= b)
    if 'Spacecraft' in shocks:
        shocks = shocks[shocks.Spacecraft.astype(str).str.casefold().eq('wind')]
    st = pd.DatetimeIndex(pd.to_datetime(shocks.shock_time, utc=True, format='mixed')).tz_convert(None).sort_values().asi8
    previous = np.searchsorted(st, times.asi8, side='right')-1
    age = (np.where(previous >= 0, (times.asi8-st[np.maximum(previous, 0)])/60e9, np.inf)
           if len(st) else np.full(len(times), np.inf))
    negative = (owner >= 0)&~contaminated&(age > 180)
    rows = [dict(observation_time=t, event_id=str(sir.iloc[owner[i]].sircat_id),
        target=0, shock_time=pd.NaT, shock_lag_min=np.nan,
        provenance='unique train HSS interval; no recent catalogued Wind shock; weak negative')
        for i, t in enumerate(times) if negative[i]]
    for row in plan['auxiliary_rows']:
        t, shock = pd.Timestamp(row['observation_time']), pd.Timestamp(row['shock_time'])
        age = (t-shock).total_seconds()/60
        if not 0 <= age <= 180:
            raise ValueError('Auxiliary label outside its own causal shock horizon')
        rows.append(dict(observation_time=t, event_id=row['event_id'],
            target={'FF':1, 'FR':2}[row['shock_type']], shock_time=shock,
            shock_lag_min=age, provenance=row['label_provenance']))
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError('No SIR auxiliary supervision')
    # Conflicting labels at one time are unknown, not a forced class.
    conflict = result.groupby('observation_time').target.nunique().gt(1)
    result = result[~result.observation_time.isin(conflict.index[conflict])]
    return result.drop_duplicates('observation_time').sort_values('observation_time').reset_index(drop=True)


def split_auxiliary_events(targets, fraction=.8):
    """Chronological event-level holdout; never split windows of the same SIR."""
    order = targets.groupby('event_id').observation_time.min().sort_values(kind='stable')
    cutoff = max(1, min(len(order)-1, int(fraction*len(order))))
    train_ids = set(order.index[:cutoff])
    train = targets.event_id.isin(train_ids).to_numpy()
    if set(targets.loc[train, 'target']) != {0, 1, 2}:
        raise ValueError('Need no-shock, FF and FR training examples; no labels fabricated')
    if not (~train).any():
        raise ValueError('No event-level auxiliary holdout')
    return train


def train_sir_auxiliary(experiment, iter_dir, native_directory, steps=500, seed=42):
    experiment, root = Path(experiment), Path(iter_dir)
    comparison = pd.read_csv(experiment/'comparison.csv')
    selected = comparison.sort_values('val_loss').iloc[0]
    folder = experiment/str(selected.variant)
    saved = torch.load(folder/'best.pt', map_location='cpu', weights_only=True)
    cfg, tm, vm, tr, val, aux, families, plan, output = prepare_native_features(root, native_directory)
    sir = pd.read_csv(root/'data/raw/HELIO4CAST_SIRCAT_v10.csv')
    sir = sir[sir.sc_insitu.astype(str).str.casefold().eq('wind')]
    shocks = pd.read_csv(root.parent/'data/processed/wind_shocks.csv')
    catalog = pd.read_parquet(root/'data/raw/wind_continuous_v3/catalog.parquet')
    icme = catalog[catalog.coarse_label.eq('CME_ICME')]
    targets = auxiliary_targets(tm, plan, sir, shocks, icme)
    available = pd.concat([tr, aux]).loc[lambda x: ~x.index.duplicated(keep='first')]
    features = available.reindex(pd.DatetimeIndex(targets.observation_time))
    good = features.history_fraction.ge(.5).to_numpy()
    targets, features = targets.loc[good].reset_index(drop=True), features.loc[good]
    train_mask = split_auxiliary_events(targets)
    targets['subset'] = np.where(train_mask, 'train', 'train_event_holdout')
    targets.to_csv(folder/'sir_auxiliary_targets.csv', index=False)
    x = torch.from_numpy(apply_feature_normalization(features[saved['input_features']], saved['normalization']))
    labels = torch.tensor(targets.target.to_numpy(), dtype=torch.long)
    torch.manual_seed(seed)
    try:
        from .native_physics_inference import load_native_model
    except ImportError:
        from native_physics_inference import load_native_model
    model, _ = load_native_model(folder/'best.pt')
    # Only this subtree gets gradients/updates; primary outputs remain identical.
    head = model.fine_heads['SIR_CIR']
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=.01)
    pools = [np.flatnonzero(train_mask & targets.target.eq(k).to_numpy()) for k in [0, 1, 2]]
    prior = np.array([len(p) for p in pools], float)
    prior /= prior.sum()
    weights = torch.tensor(prior*3, dtype=torch.float32)
    rng = np.random.default_rng(seed)
    losses = []
    head.train()
    for step in trange(steps, desc='SIR auxiliary FF/FR', unit='step'):
        indices = np.r_[*[rng.choice(p, 16, replace=len(p)<16) for p in pools]]
        logits = head(x[indices])
        loss = (nn.functional.cross_entropy(logits, labels[indices], reduction='none')*weights[labels[indices]]).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    with torch.no_grad():
        probabilities = head(x).softmax(-1).numpy()
    targets['predicted_target'] = probabilities.argmax(1)
    targets['p_no_recent_catalogued_shock'] = probabilities[:, 0]
    targets['p_FF'] = probabilities[:, 1]
    targets['p_FR'] = probabilities[:, 2]
    targets['correct'] = targets.predicted_target.eq(targets.target)
    holdout = targets[~train_mask]
    recall = holdout.groupby('target').correct.mean()
    positive = holdout.target.gt(0)
    conditional = probabilities[~train_mask, 1:].argmax(1)+1
    metrics = dict(label_provenance='weak SIR interval association; local IPShocks FF/FR clock',
        validation_scope='chronological SIR-event holdout inside train; not a full-system test',
        steps=steps, seed=seed, training_windows=int(train_mask.sum()), holdout_windows=int((~train_mask).sum()),
        train_events=int(targets.loc[train_mask, 'event_id'].nunique()),
        holdout_events=int(holdout.event_id.nunique()),
        train_counts=targets[train_mask].target.value_counts().sort_index().to_dict(),
        holdout_counts=holdout.target.value_counts().sort_index().to_dict(),
        balanced_accuracy=float(recall.mean()),
        positive_conditional_FF_FR_accuracy=float((conditional[positive] == holdout.loc[positive, 'target']).mean()) if positive.any() else None,
        primary_checkpoint_sha256=file_digest(folder/'best.pt'), primary_weights_unchanged=True,
        classes=['no_recent_catalogued_SIR_shock', 'FF', 'FR'],
        fine_schema={'SIR_CIR':['FF','FR'], 'CME_ICME':[]},
        auxiliary_code_sha256=file_digest(__file__))
    atomic_json(metrics, folder/'sir_auxiliary_metrics.json')
    atomic_parquet(targets, folder/'sir_auxiliary_predictions.parquet')
    pd.DataFrame(dict(step=np.arange(1, steps+1), loss=losses)).to_csv(folder/'sir_auxiliary_loss.csv', index=False)
    for name, value in saved['state_dict'].items():
        if not name.startswith('fine_heads.') and not torch.equal(value, model.state_dict()[name]):
            raise RuntimeError('Auxiliary optimization changed primary weights')
    _atomic_save(dict(saved, state_dict=model.state_dict(), fine_trained=True,
        fine_metadata=metrics, primary_checkpoint_sha256=metrics['primary_checkpoint_sha256']), folder/'with_auxiliary.pt')
    return metrics, targets, folder/'with_auxiliary.pt'
