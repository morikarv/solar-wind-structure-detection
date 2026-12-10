"""Native-time, rare-event physical baseline and a separate SIR shock head.

Primary onset GT stays ICME/HSS onset within 180 minutes. The auxiliary task
has its OWN shock clock; a late FR never becomes an early HSS label.
"""
from hashlib import sha256
from pathlib import Path
from time import monotonic
import json

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from .native_training import read_native_training
    from .physics_eda import physical_quantities
    from .physics_baseline import (minute_features, normalize_features, apply_feature_normalization,
        PhysicalMLP, MAPPING, _dataset, _predict)
    from .continuous_data import read_continuous, atomic_json
    from .resumable_inference import atomic_parquet, file_digest
    from .decomposition_cache import function_signature
    from .training_data import StratifiedBatchSampler
    from .three_head_router import three_head_loss
    from .step_training import train_steps
    from .temporal_experiment import average_precision
except ImportError:
    from native_training import read_native_training
    from physics_eda import physical_quantities
    from physics_baseline import (minute_features, normalize_features, apply_feature_normalization,
        PhysicalMLP, MAPPING, _dataset, _predict)
    from continuous_data import read_continuous, atomic_json
    from resumable_inference import atomic_parquet, file_digest
    from decomposition_cache import function_signature
    from training_data import StratifiedBatchSampler
    from three_head_router import three_head_loss
    from step_training import train_steps
    from temporal_experiment import average_precision


class NativePhysicsModel(PhysicalMLP):
    architecture = 'native_rare_physics_mlp_v2'

    def __init__(self, inputs, event_prior, fitted_prior=.5, hidden=64, fine_schema=None):
        if not 0 < event_prior < 1 or not 0 < fitted_prior < 1:
            raise ValueError('Invalid objectness prior')
        super().__init__(inputs, hidden)
        self.register_buffer('objectness_log_odds_shift', torch.tensor(
            float(np.log(event_prior/(1-event_prior))-np.log(fitted_prior/(1-fitted_prior)))))
        self.fine_schema = fine_schema or {'SIR_CIR': ['FF', 'FR'], 'CME_ICME': []}
        self.fine_heads = nn.ModuleDict()
        for parent, labels in self.fine_schema.items():
            if labels:
                # One extra class gates absence of a recent catalogued shock.
                # It is separate from the conditional FF/FR probabilities.
                self.fine_heads[parent] = nn.Sequential(nn.Linear(inputs, 32), nn.SiLU(),
                    nn.Linear(32, len(labels)+1))

    def forward(self, x):
        out = super().forward(x)
        if not self.training:
            out['objectness'] = out['objectness']+self.objectness_log_odds_shift
        # Primary loss never sees weak auxiliary labels. The auxiliary subtree
        # is trained separately; random logits are not exposed by primary replay.
        out['fine'] = {}
        return out

    def auxiliary_logits(self, x, parent='SIR_CIR'):
        return self.fine_heads[parent](x)


def prepare_native_features(iter_dir, native_directory, progress=True):
    root, native_directory = Path(iter_dir).resolve(), Path(native_directory).resolve()
    cache = root/'data/cache/hier_decomp_v3_5h'
    cfg = json.loads((cache/'config.json').read_text())
    plan = json.loads((native_directory/'plan.json').read_text())
    if plan['cache_build_id'] != cfg['build_id']:
        raise ValueError('Native plan and current cache generation differ')
    data = cache/cfg['storage_dir']
    tm = pd.read_parquet(data/'train_meta.parquet')
    vm = pd.read_parquet(data/'validation_meta.parquet')
    if file_digest(data/'train_meta.parquet') != plan['train_meta_sha256']:
        raise ValueError('Native train endpoints changed')
    identity = dict(native_plan_sha256=file_digest(native_directory/'plan.json'),
        cache_build_id=cfg['build_id'], feature_function=function_signature(minute_features),
        physical_function=function_signature(physical_quantities), history_min=300,
        min_forecast_history_fraction=.5, target_semantics='onset_within_last_180min',
        test_used=False)
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    output = cache/'reports/native_physics'/key
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(identity, output/'feature_identity.json')
    tr_path, val_path, aux_path = [output/name for name in
        ['train_features.parquet', 'validation_minute_features.parquet', 'aux_features.parquet']]
    if all(p.exists() for p in [tr_path, val_path, aux_path, output/'feature_families.json']):
        return cfg, tm, vm, pd.read_parquet(tr_path).set_index('time'), \
            pd.read_parquet(val_path).set_index('time'), pd.read_parquet(aux_path).set_index('time'), \
            json.loads((output/'feature_families.json').read_text()), plan, output
    raw = read_native_training(native_directory)
    auxiliary = pd.DataFrame(plan['auxiliary_rows'])
    aux_times = pd.DatetimeIndex(pd.to_datetime(auxiliary.observation_time)) if len(auxiliary) else pd.DatetimeIndex([])
    requested = pd.DatetimeIndex(tm.observation_time).union(aux_times).sort_values()
    features, families = minute_features(raw, requested, progress=progress)
    train = features.reindex(pd.DatetimeIndex(tm.observation_time))
    aux = features.reindex(aux_times.drop_duplicates())
    train.index.name = aux.index.name = 'time'
    atomic_parquet(train.reset_index(), tr_path)
    atomic_parquet(aux.reset_index(), aux_path)
    del raw, features
    stream = read_continuous(root/'data/raw/wind_continuous_v3', 'validation')
    block = json.loads((root/'data/raw/wind_continuous_v3/plan.json').read_text())['splits']['validation']
    times = pd.date_range(block['start'], block['end'], freq='min', inclusive='left').tz_convert(None)
    val, schema = minute_features(stream, times, progress=progress)
    if families != schema:
        raise ValueError('Native train and validation feature schema mismatch')
    atomic_parquet(val.reset_index(), val_path)
    atomic_json(families, output/'feature_families.json')
    return cfg, tm, vm, train, val, aux, families, plan, output


def _metrics(predictions, meta):
    positive = meta.eventness.eq(1).to_numpy()
    types = np.where(predictions.p_type_SIR_CIR.ge(predictions.p_type_CME_ICME), 1, 2)
    truth = meta.coarse_label.map(MAPPING).to_numpy()
    result = dict(objectness_AP=average_precision(positive, predictions.p_objectness),
        positive_type_accuracy=float((types[positive] == truth[positive]).mean()),
        positive_lag_MAE_min=float(abs(predictions.lag_pred_min.to_numpy()[positive]-meta.lag_s.to_numpy()[positive]/60).mean()))
    for name, label in MAPPING.items():
        if label:
            subset = positive & (truth == label)
            result[name+'_windows'] = int(subset.sum())
            result[name+'_type_accuracy'] = float((types[subset] == label).mean()) if subset.any() else None
    return result


def run_native_experiment(iter_dir, native_directory, steps=1000, validate_every=500, seed=42, progress=True, on_start=None):
    """Fixed-budget source/prior/decomposition controls, before test evaluation."""
    torch.set_num_threads(2)
    cfg, tm, vm, tr, val_all, aux, families, plan, output = prepare_native_features(
        iter_dir, native_directory, progress)
    identity = dict(steps=steps, validate_every=validate_every, seed=seed,
        code_sha256=file_digest(__file__), normalizer_signature=function_signature(normalize_features),
        normalizer_apply_signature=function_signature(apply_feature_normalization),
        quality_cut=.5, variants=['population_physics', 'balanced_physics', 'balanced_physics_haar'])
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    experiment = output/f'experiment_{key}'
    experiment.mkdir(exist_ok=True)
    atomic_json(identity, experiment/'identity.json')
    quality = tr.history_fraction.ge(.5).to_numpy()
    report = dict(original_train_windows=len(tm), usable_train_windows=int(quality.sum()),
        rejected_history_below_50pct=int((~quality).sum()), usable_positive_windows=int(tm.loc[quality, 'eventness'].sum()),
        mean_train_history_fraction=float(tr.history_fraction.mean()),
        mean_validation_history_fraction=float(val_all.history_fraction.mean()))
    atomic_json(report, experiment/'source_quality.json')
    tm, tr = tm.loc[quality].reset_index(drop=True), tr.loc[quality]
    v = val_all.reindex(pd.DatetimeIndex(vm.observation_time))
    comparison = []
    for variant in identity['variants']:
        folder = experiment/variant
        folder.mkdir(exist_ok=True)
        checkpoint = folder/'best.pt'
        if (folder/'summary.json').exists() and (folder/'validation_minute_scores.parquet').exists():
            old = json.loads((folder/'summary.json').read_text())
            if old.get('checkpoint_sha256') == file_digest(checkpoint):
                comparison.append(old)
                continue
        allowed = {'raw', 'physics'} | ({'haar'} if variant.endswith('_haar') else set())
        names = [name for name in tr if families[name] in allowed]
        x, values, norm = normalize_features(tr[names], v[names])
        torch.manual_seed(seed)
        prior = float(tm.eventness.mean())
        fitted_prior = prior if variant.startswith('population') else .5
        model = NativePhysicsModel(x.shape[1], prior, fitted_prior)
        train, validation = _dataset(x, tm), _dataset(values, vm)
        sampler = StratifiedBatchSampler(train.tensors[1], train.tensors[5], {0:96, 1:16, 2:16}, seed)
        weights = sampler.objectness_weights(train.tensors[1], train.tensors[5], fitted_prior)
        def loss_fn(out, batch, training):
            return three_head_loss(out, *batch[1:], lag_scale_min=180, router_balance=0,
                objectness_weights=weights if training else None)
        metadata = dict(architecture=model.architecture, input_features=names, normalization=norm,
            input_size=x.shape[1], hidden=64, event_prior=prior, fitted_prior=fitted_prior,
            fine_schema=model.fine_schema, fine_trained=False,
            feature_identity=file_digest(output/'feature_identity.json'), cache_build_id=cfg['build_id'],
            target_semantics=cfg['target_semantics'], lookback_min=300, horizon_min=180,
            native_training_plan_sha256=file_digest(Path(native_directory)/'plan.json'),
            feature_function=function_signature(minute_features), physical_function=function_signature(physical_quantities),
            normalizer_apply_signature=function_signature(apply_feature_normalization),
            coarse_to_id=MAPPING, population_loss_after_prior_shift=True)
        started = monotonic()
        result = train_steps(model, torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.01),
            DataLoader(train, batch_sampler=sampler), DataLoader(validation, batch_size=1024), loss_fn,
            max_steps=steps, validate_every=validate_every, checkpoint_path=checkpoint,
            checkpoint_metadata=metadata, resume=checkpoint.with_suffix('.last.pt').exists(), progress=progress,
            on_validation=on_start(variant) if on_start is not None else None)
        if result['interrupted']:
            raise KeyboardInterrupt('Native experiment saved; rerun to resume')
        predictions = _predict(model, values, vm.observation_time)
        record = dict(variant=variant, best_step=result['best_step'], val_loss=result['best_val_loss'],
            steps=steps, runtime_seconds=monotonic()-started, parameters=sum(p.numel() for p in model.parameters()),
            train_windows=len(tm), train_prior=prior, fitted_prior=fitted_prior,
            checkpoint_sha256=file_digest(checkpoint), **_metrics(predictions, vm))
        atomic_parquet(predictions, folder/'validation_grid_predictions.parquet')
        minute_x = apply_feature_normalization(val_all[names], norm)
        scores = _predict(model, minute_x, val_all.index)
        scores['history_fraction'] = val_all.history_fraction.to_numpy()
        scores['score_available'] = scores.history_fraction.ge(.5)
        scores['checkpoint_sha256'] = file_digest(checkpoint)
        atomic_parquet(scores, folder/'validation_minute_scores.parquet')
        atomic_json(record, folder/'summary.json')
        comparison.append(record)
        pd.DataFrame(comparison).to_csv(experiment/'comparison.csv', index=False)
    pd.DataFrame(comparison).to_csv(experiment/'comparison.csv', index=False)
    return pd.DataFrame(comparison), experiment
