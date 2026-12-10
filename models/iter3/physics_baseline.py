"""Small native-minute baseline: raw, proton physics and causal Haar changes.

Separate experiment; never replaces active router checkpoints or cache config.
All feature construction depends on measurements and now only, never catalog GT.
"""
from pathlib import Path
from hashlib import sha256
import json
from time import monotonic

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from tqdm.auto import tqdm

try:
    from .physics_eda import physical_quantities
    from .continuous_data import read_continuous, atomic_json
    from .rare_train_cache import load_train_pool
    from .resumable_inference import atomic_parquet, file_digest
    from .training_data import StratifiedBatchSampler
    from .three_head_router import three_head_loss
    from .step_training import train_steps
    from .temporal_experiment import average_precision
except ImportError:
    from physics_eda import physical_quantities
    from continuous_data import read_continuous, atomic_json
    from rare_train_cache import load_train_pool
    from resumable_inference import atomic_parquet, file_digest
    from training_data import StratifiedBatchSampler
    from three_head_router import three_head_loss
    from step_training import train_steps
    from temporal_experiment import average_precision


RAW = ['B', 'Bx', 'By', 'Bz', 'V', 'Vx', 'Vy', 'Vz', 'Np', 'Tp']
PHYSICS = ['Pdyn_nPa', 'PB_nPa', 'Pp_nPa', 'beta_p', 'VA_kms', 'entropy_proxy']
MAPPING = {'background': 0, 'SIR_CIR': 1, 'CME_ICME': 2}
VARIANTS = ['raw', 'raw_physics', 'raw_physics_haar']


def minute_features(raw, endpoints, *, progress=True):
    """Past-only time-based statistics; no interpolation or forward fill.

    Haar coefficient = mean last s minutes minus mean preceding s minutes.
    Strongest coefficient is sought ONLY in the last 180 minutes, using scales
    s<=60. Thus even the oldest candidate uses at most the last 300 minutes.
    No normalization is fitted in this function. Missing features stay NaN.
    """
    frame = raw[['time', *RAW]].copy()
    frame['time'] = pd.to_datetime(frame.time, utc=True).dt.tz_convert(None)
    frame = frame.sort_values('time').set_index('time')
    if not frame.index.is_unique:
        raise ValueError('Duplicate measurement timestamps')
    if not (frame.index == frame.index.floor('min')).all():
        raise ValueError('Measurements must be aligned to causal minute timestamps')
    frame = physical_quantities(frame)
    target = pd.DatetimeIndex(pd.to_datetime(endpoints, utc=True)).tz_convert(None)
    if not target.is_unique:
        raise ValueError('Duplicate forecast endpoints')
    if not (target == target.floor('min')).all():
        raise ValueError('Forecast endpoints must be minute aligned')
    features, families = {}, {}
    def store(name, values, family):
        features[name] = np.asarray(values, dtype=np.float32)
        families[name] = family
    raw_observed = frame[RAW].notna().mean(axis=1)
    # Normalizing by 300, not observed rows, penalizes missing timestamps too.
    quality = raw_observed.rolling('300min', closed='right', min_periods=1).sum()/300
    store('history_fraction', quality.reindex(target), 'raw')
    store('history_elapsed_fraction', np.minimum(1, (target-frame.index.min()).total_seconds()/60/299), 'raw')
    haar_jumps = {s: {} for s in [5, 15, 60]}
    for name in tqdm([*RAW, *PHYSICS], desc='Causal physical features', disable=not progress):
        a = frame[name]
        family = 'raw' if name in RAW else 'physics'
        means = {}
        for span in [5, 15, 60, 180, 300]:
            r = a.rolling(f'{span}min', closed='right', min_periods=1)
            count = r.count()
            mean = r.mean().where(count >= max(2, span*.4))
            means[span] = mean
            store(f'{name}:mean_{span}', mean.reindex(target), family)
            if span in [15, 60, 300]:
                store(f'{name}:std_{span}', r.std(ddof=0).where(count >= max(2, span*.4)).reindex(target), family)
            if span in [15, 300]:
                store(f'{name}:coverage_{span}', (count/span).reindex(target), family)
        store(f'{name}:recent_minus_60', (means[5]-means[60]).reindex(target), family)
        if name not in ['B', 'V', 'Np', 'Tp']:
            continue
        for span in haar_jumps:
            before = means[span].shift(freq=f'{span}min').reindex(frame.index)
            # Log ratio retains direction and limits dependence on physical units.
            delta = np.log(means[span].where(means[span] > 0)/before.where(before > 0))
            haar_jumps[span][name] = delta
            store(f'{name}:haar_signed_{span}', delta.reindex(target), 'haar')
    for span, columns in haar_jumps.items():
        changes = pd.DataFrame(columns)
        score = changes.abs().mean(axis=1).where(changes.notna().sum(axis=1) >= 3)
        age = np.full(len(target), np.nan, np.float32)
        strength = age.copy()
        signed = {name: age.copy() for name in changes}
        for start in range(0, len(target), 512):
            now = target[start:start+512]
            # Latest point first: resolve plateaus toward the most recent change.
            ticks = now.asi8[:, None]-np.arange(180)[None, :]*60_000_000_000
            ix = frame.index.get_indexer(pd.DatetimeIndex(ticks.ravel())).reshape(len(now), 180)
            valid = ix >= 0
            values = np.where(valid, score.to_numpy()[np.maximum(ix, 0)], np.nan)
            valid &= np.isfinite(values)
            best = np.argmax(np.where(valid, values, -np.inf), axis=1)
            has = valid.any(axis=1)
            ids = np.arange(len(now))
            # A step's maximal Haar response is delayed by approximately s-1.
            # This is a signal-based candidate age, not the regression target.
            age[start:start+len(now)] = np.where(has, best+span-1, np.nan)
            strength[start:start+len(now)] = np.where(has, values[ids, best], np.nan)
            selected = np.maximum(ix[ids, best], 0)
            for name in signed:
                signed[name][start:start+len(now)] = np.where(has, changes[name].to_numpy()[selected], np.nan)
        store(f'haar_peak_age_{span}', age, 'haar')
        store(f'haar_peak_strength_{span}', strength, 'haar')
        for name in signed:
            store(f'{name}:haar_at_peak_{span}', signed[name], 'haar')
    result = pd.DataFrame(features, index=target).replace([np.inf, -np.inf], np.nan)
    result.index.name = 'time'
    return result, families


def normalize_features(train, validation):
    """Fit only on train; features never observed in train remain disabled.

    A finite held-out value cannot make a previously all-missing column usable:
    neither its value nor its presence flag has trained weights/normalization.
    """
    a, b = train.to_numpy(np.float32), validation.to_numpy(np.float32)
    finite = np.isfinite(a)
    supported = finite.any(0)
    count = np.maximum(1, finite.sum(0))
    mean = np.where(finite, a, 0).sum(0, dtype=np.float64)/count
    sd = np.sqrt(np.where(finite, (a-mean)**2, 0).sum(0, dtype=np.float64)/count)
    sd = np.maximum(sd, 1e-5)
    normalization = dict(mean=mean.tolist(), std=sd.tolist(), supported=supported.tolist())
    return apply_feature_normalization(a, normalization), apply_feature_normalization(b, normalization), normalization


def apply_feature_normalization(values, normalization):
    """Apply a saved train-only transform identically for validation and live."""
    x = np.asarray(values, dtype=np.float32)
    supported = np.asarray(normalization.get('supported', [True]*x.shape[1]), dtype=bool)
    observed = np.isfinite(x) & supported[None, :]
    z = np.clip(np.where(observed, (x-np.asarray(normalization['mean'])) /
                         np.asarray(normalization['std']), 0), -8, 8).astype(np.float32)
    return np.concatenate([z, observed.astype(np.float32)], axis=1)


class PhysicalMLP(nn.Module):
    architecture = 'native_physics_mlp_v1'
    router_balance_enabled = False

    def __init__(self, inputs, hidden=64):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.objectness = nn.Linear(hidden, 1)
        self.classification = nn.Linear(hidden, 2)
        self.localization = nn.Linear(hidden, 1)

    def forward(self, x):
        z = self.encoder(x)
        lag = self.localization(z).squeeze(-1).sigmoid()
        return dict(objectness=self.objectness(z).squeeze(-1), classification=self.classification(z),
                    lag=lag*180, lag_normalized=lag, fine={}, router=z.new_ones((len(z), 1)))


def _dataset(x, meta):
    coarse = torch.tensor(meta.coarse_label.map(MAPPING).to_numpy(), dtype=torch.long)
    return TensorDataset(torch.from_numpy(x), coarse,
        torch.tensor(meta.lag_s.to_numpy()/60, dtype=torch.float32), coarse.clone(),
        torch.full((len(meta),), -1, dtype=torch.long),
        torch.tensor(meta.eventness.to_numpy(), dtype=torch.float32))


def _predict(model, values, times):
    rows = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(values), 2048):
            out = model(torch.from_numpy(values[start:start+2048]))
            p = out['classification'].softmax(-1).numpy()
            rows.append(pd.DataFrame(dict(p_objectness=out['objectness'].sigmoid().numpy(),
                p_type_SIR_CIR=p[:, 0], p_type_CME_ICME=p[:, 1], lag_pred_min=out['lag'].numpy())))
    frame = pd.concat(rows, ignore_index=True)
    frame.insert(0, 'observation_time', pd.to_datetime(times).to_numpy())
    return frame


def prepare_features(iter_dir, *, progress=True):
    root = Path(iter_dir).resolve()
    cache = root/'data/cache/hier_decomp_v3_5h'
    cfg = json.loads((cache/'config.json').read_text())
    identity = dict(cache_build_id=cfg['build_id'],
        feature_code=file_digest(Path(__file__)), physics_code=file_digest(root/'physics_eda.py'),
        plan_sha256=file_digest(root/'data/raw/wind_continuous_v3/plan.json'),
        train_only_normalization=True, history_min=300, target_horizon_min=180,
        train_alignment='legacy_rounded_conservative_1min_delay',
        validation_alignment='native_causal_backward')
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    output = cache/'reports/fast_physics'/key
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(identity, output/'feature_identity.json')
    data = cache/cfg['storage_dir']
    train_meta = pd.read_parquet(data/'train_meta.parquet')
    val_meta = pd.read_parquet(data/'validation_meta.parquet')
    train_path, val_path = output/'train_features.parquet', output/'validation_minute_features.parquet'
    schema_path = output/'feature_families.json'
    if train_path.exists() and val_path.exists() and schema_path.exists():
        train = pd.read_parquet(train_path).set_index('time')
        val = pd.read_parquet(val_path).set_index('time')
        return cfg, train_meta, val_meta, train, val, json.loads(schema_path.read_text()), output
    raw, _, _, _ = load_train_pool(cache, root/'data/raw/wind_hierarchical_events', cfg,
        progress=tqdm if progress else lambda x, **kw: x)
    train, families = minute_features(raw, train_meta.observation_time, progress=progress)
    atomic_parquet(train.reset_index(), train_path)
    del raw
    stream = read_continuous(root/'data/raw/wind_continuous_v3', 'validation')
    plan = json.loads((root/'data/raw/wind_continuous_v3/plan.json').read_text())
    block = plan['splits']['validation']
    times = pd.date_range(block['start'], block['end'], freq='min', inclusive='left').tz_convert(None)
    val, val_families = minute_features(stream, times, progress=progress)
    if val_families != families:
        raise ValueError('Feature schemas differ')
    atomic_parquet(val.reset_index(), val_path)
    atomic_json(families, schema_path)
    return cfg, train_meta, val_meta, train, val, families, output


def run_fast_experiment(iter_dir, steps=1000, validate_every=500, seed=42, progress=True):
    """Three equal-budget ablations, full natural-time validation, no test reads.

    Cached 10-minute validation grid selects best step by population loss.
    A separate minute score table is saved for event-policy evaluation.
    """
    torch.set_num_threads(2)
    cfg, tm, vm, train, val_all, families, output = prepare_features(iter_dir, progress=progress)
    exp = output/f'steps_{steps}_seed_{seed}'
    exp.mkdir(exist_ok=True)
    val = val_all.reindex(pd.DatetimeIndex(vm.observation_time))
    if train.index.tolist() != pd.DatetimeIndex(tm.observation_time).tolist():
        raise ValueError('Train feature endpoints differ')
    comparison = []
    for variant in VARIANTS:
        allowed = {'raw'} | ({'physics'} if variant != 'raw' else set()) | ({'haar'} if variant.endswith('_haar') else set())
        names = [name for name in train if families[name] in allowed]
        x, v, norm = normalize_features(train[names], val[names])
        torch.manual_seed(seed)
        model = PhysicalMLP(x.shape[1])
        tr, va = _dataset(x, tm), _dataset(v, vm)
        sampler = StratifiedBatchSampler(tr.tensors[1], tr.tensors[5], {0:96, 1:16, 2:16}, seed)
        weights = sampler.objectness_weights(tr.tensors[1], tr.tensors[5], float(tm.eventness.mean()))
        def loss_fn(out, batch, training):
            return three_head_loss(out, *batch[1:], lag_scale_min=180, router_balance=0,
                objectness_weights=weights if training else None)
        folder = exp/variant
        folder.mkdir(exist_ok=True)
        checkpoint = folder/'best.pt'
        metadata = dict(architecture=model.architecture, input_features=names, feature_families=families,
            normalization=norm, input_size=x.shape[1], hidden=64, cache_build_id=cfg['build_id'],
            target_semantics=cfg['target_semantics'], feature_identity=file_digest(output/'feature_identity.json'),
            coarse_to_id=MAPPING, fine_schema={}, label_scope='ICME/SIR; FF/FR unavailable in current cache',
            validation_scope='full fixed 90-day validation, cached 10min grid for checkpoint selection')
        started = monotonic()
        result = train_steps(model, torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.01),
            DataLoader(tr, batch_sampler=sampler), DataLoader(va, batch_size=1024), loss_fn,
            max_steps=steps, validate_every=validate_every, checkpoint_path=checkpoint,
            checkpoint_metadata=metadata, resume=checkpoint.with_suffix('.last.pt').exists(), progress=progress)
        if result['interrupted']:
            raise KeyboardInterrupt('Saved optimizer state; rerun this experiment to resume')
        predictions = _predict(model, v, vm.observation_time)
        positive = vm.eventness.eq(1).to_numpy()
        predicted = np.where(predictions.p_type_SIR_CIR.ge(predictions.p_type_CME_ICME), 1, 2)
        actual = vm.coarse_label.map(MAPPING).to_numpy()
        record = dict(variant=variant, parameters=sum(p.numel() for p in model.parameters()),
            features=len(names), steps=steps, best_step=result['best_step'],
            val_loss=result['best_val_loss'], runtime_seconds=monotonic()-started,
            objectness_AP=average_precision(positive, predictions.p_objectness),
            positive_type_accuracy=float((predicted[positive] == actual[positive]).mean()),
            positive_lag_MAE_min=float(abs(predictions.lag_pred_min.to_numpy()[positive]-vm.lag_s.to_numpy()[positive]/60).mean()),
            validation_events=int(vm.loc[vm.eventness.eq(1), 'event'].nunique()))
        for name, label in MAPPING.items():
            if not label: continue
            mask = positive & (actual == label)
            record[name+'_windows'] = int(mask.sum())
            record[name+'_type_accuracy'] = float((predicted[mask] == label).mean()) if mask.any() else None
        atomic_json(record, folder/'summary.json')
        atomic_parquet(predictions, folder/'validation_grid_predictions.parquet')
        # Generate full minute scores with exactly the train-fitted normalization.
        values = apply_feature_normalization(val_all[names], norm)
        scores = _predict(model, values, val_all.index)
        scores['history_fraction'] = val_all.history_fraction.to_numpy()
        scores['score_available'] = scores.history_fraction.ge(.5)
        scores['checkpoint_sha256'] = file_digest(checkpoint)
        atomic_parquet(scores, folder/'validation_minute_scores.parquet')
        comparison.append(record)
        pd.DataFrame(comparison).to_csv(exp/'comparison.csv', index=False)
    return pd.DataFrame(comparison), exp


def fast_causal_alarms(scores, threshold, confirm_windows=1, cooldown_min=180.):
    """Vectorized run lengths and greedy causal cooldown, same policy as 05.

    Does not look at event boundaries or reset at day boundaries. Equivalence to
    continuous_evaluation.causal_alarms is tested across gaps, types and ties.
    """
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError('Invalid threshold')
    if confirm_windows < 1 or int(confirm_windows) != confirm_windows or cooldown_min < 0:
        raise ValueError('Invalid policy')
    z = scores.sort_values('observation_time').copy()
    classes = np.array(['SIR_CIR', 'CME_ICME'])
    labels = classes[z[['p_type_SIR_CIR', 'p_type_CME_ICME']].fillna(-1).to_numpy().argmax(1)]
    z['predicted_class'] = labels
    candidate = (z.score_available & z.lag_pred_min.between(0, 180) & z.p_objectness.ge(threshold)
                 if threshold is not None else pd.Series(False, index=z.index)).to_numpy()
    z['candidate'] = candidate
    times = pd.DatetimeIndex(z.observation_time).asi8
    gap = np.r_[np.inf, np.diff(times)/1e9]
    previous = np.r_[False, candidate[:-1]]
    same_class = np.r_[False, labels[1:] == labels[:-1]]
    new_run = candidate & (~previous | ~same_class | (gap <= 0) | (gap > 90))
    indices = np.arange(len(z))
    starts = np.maximum.accumulate(np.where(new_run, indices, 0))
    eligible = np.flatnonzero(candidate & (indices-starts+1 >= confirm_windows))
    accepted = np.zeros(len(z), bool)
    cursor = 0
    while cursor < len(eligible):
        i = eligible[cursor]
        accepted[i] = True
        cursor = max(cursor+1, int(np.searchsorted(times[eligible], times[i]+cooldown_min*60e9)))
    z['alarm'] = accepted
    z['predicted_event_time'] = z.observation_time-pd.to_timedelta(z.lag_pred_min.where(
        np.isfinite(z.lag_pred_min)&z.lag_pred_min.abs().lt(1e8)), unit='min')
    return z


def calibrate_best(experiment, iter_dir, checkpoint_name='best.pt', selection_metric='val_loss', selection_ascending=True):
    """Full validation calibration, never an independent quality estimate."""
    try:
        from .continuous_diagnostics import adaptive_thresholds
        from .continuous_evaluation import score_alarms
    except ImportError:
        from continuous_diagnostics import adaptive_thresholds
        from continuous_evaluation import score_alarms
    try:
        from .decomposition_cache import function_signature
    except ImportError:
        from decomposition_cache import function_signature
    experiment, root = Path(experiment), Path(iter_dir)
    comparison = pd.read_csv(experiment/'comparison.csv')
    best = comparison.sort_values(selection_metric, ascending=selection_ascending).iloc[0]
    folder = experiment/str(best.variant)
    scores_path = folder/'validation_minute_scores.parquet'
    scores = pd.read_parquet(scores_path)
    catalog = pd.read_parquet(root/'data/raw/wind_continuous_v3/catalog.parquet')
    block = json.loads((root/'data/raw/wind_continuous_v3/plan.json').read_text())['splits']['validation']
    contract = dict(checkpoint_sha256=file_digest(folder/checkpoint_name), scores_sha256=file_digest(scores_path),
        catalog_sha256=file_digest(root/'data/raw/wind_continuous_v3/catalog.parquet'),
        validation_range=block, threshold_grid=function_signature(adaptive_thresholds),
        alarm_code=function_signature(fast_causal_alarms), metric_code=function_signature(score_alarms),
        max_false_per_day=0., min_precision=.95, cooldown_min=180., confirm_options=[1, 2, 3],
        ranking=['typed_recall_desc', 'false_per_day_asc', 'threshold_desc'],
        model_selection=dict(metric=selection_metric, ascending=selection_ascending,
            comparison_sha256=file_digest(experiment/'comparison.csv')))
    complete_path = folder/'calibration.complete.json'
    if complete_path.exists():
        complete = json.loads(complete_path.read_text())
        if (complete.get('contract') == contract and all((folder/name).exists() and
                file_digest(folder/name) == checksum for name, checksum in complete.get('outputs', {}).items())
                and len(complete.get('outputs', {})) == 4):
            return (json.loads((folder/'policy.json').read_text()),
                pd.read_csv(folder/'validation_event_summary.csv').iloc[0].to_dict(),
                pd.read_csv(folder/'validation_events.csv'), folder)
    thresholds = adaptive_thresholds(scores)
    records = []
    for confirm in tqdm([1, 2, 3], desc='Fast baseline: validation policy'):
        for threshold in thresholds:
            decisions = fast_causal_alarms(scores, float(threshold), confirm)
            summary, _, _ = score_alarms(decisions, catalog, block['start'], block['end'])
            records.append(dict(threshold=float(threshold), confirm_windows=confirm,
                                cooldown_min=180., **summary))
    curve = pd.DataFrame(records)
    curve.to_csv(folder/'validation_policy_search.csv', index=False)
    good = curve[curve.false_alarms_per_exposure_day.le(0) & curve.alarm_precision.ge(.95) &
                 curve.timely_typed_detections.ge(1)]
    policy = dict(threshold=None, confirm_windows=1, cooldown_min=180., constraints_met=False)
    if len(good):
        chosen = good.sort_values(['typed_recall_within_180min', 'false_alarms_per_exposure_day', 'threshold'],
            ascending=[False, True, False]).iloc[0]
        policy.update(threshold=float(chosen.threshold), confirm_windows=int(chosen.confirm_windows), constraints_met=True)
    policy.update(variant=str(best.variant), selection=f'{"minimum" if selection_ascending else "maximum"} full-validation {selection_metric}, then policy calibration',
        checkpoint_sha256=file_digest(folder/checkpoint_name), calibration_range=block,
        max_false_per_day=0., min_precision=.95, threshold_grid_size=len(thresholds),
        evaluated_on_calibration=True, independent_evaluation=False)
    atomic_json(policy, folder/'policy.json')
    decisions = fast_causal_alarms(scores, policy['threshold'], policy['confirm_windows'])
    summary, events, alarms = score_alarms(decisions, catalog, block['start'], block['end'])
    pd.DataFrame([summary]).to_csv(folder/'validation_event_summary.csv', index=False)
    events.to_csv(folder/'validation_events.csv', index=False)
    alarms.to_csv(folder/'validation_alarms.csv', index=False)
    names = ['policy.json', 'validation_event_summary.csv', 'validation_events.csv', 'validation_alarms.csv']
    atomic_json(dict(contract=contract, outputs={name:file_digest(folder/name) for name in names}), complete_path)
    return policy, summary, events, folder
