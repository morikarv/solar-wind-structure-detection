"""A validation-driven control for the overly confident native MLP.

Protocol: smaller batches, lower LR and input dropout, fixed BEFORE consulting
any test output. Test telemetry, scores and metrics are never read here.
"""
from pathlib import Path
from hashlib import sha256
import json
from time import monotonic

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

try:
    from .native_physics_experiment import NativePhysicsModel, prepare_native_features, _metrics
    from .physics_baseline import normalize_features, apply_feature_normalization, _dataset, _predict, MAPPING
    from .training_data import StratifiedBatchSampler
    from .three_head_router import three_head_loss
    from .step_training import train_steps
    from .continuous_data import atomic_json
    from .resumable_inference import atomic_parquet, file_digest
    from .decomposition_cache import function_signature
    from .physics_baseline import minute_features
    from .physics_eda import physical_quantities
except ImportError:
    from native_physics_experiment import NativePhysicsModel, prepare_native_features, _metrics
    from physics_baseline import normalize_features, apply_feature_normalization, _dataset, _predict, MAPPING
    from training_data import StratifiedBatchSampler
    from three_head_router import three_head_loss
    from step_training import train_steps
    from continuous_data import atomic_json
    from resumable_inference import atomic_parquet, file_digest
    from decomposition_cache import function_signature
    from physics_baseline import minute_features
    from physics_eda import physical_quantities


class RegularizedNativeModel(NativePhysicsModel):
    """Same inference architecture/state; input dropout is training-only."""
    def forward(self, x):
        x = nn.functional.dropout(x, .25, self.training)
        return super().forward(x)


PROTOCOL = dict(steps=3000, validate_every=500, seed=42, batch_strata={0:6, 1:1, 2:1},
    learning_rate=.0002, weight_decay=.01, training_input_dropout=.25,
    variants=['population_physics', 'balanced_physics', 'balanced_physics_haar'],
    motivation='native validation conditional loss shows overconfidence; no test outputs consulted',
    selection='minimum natural-prior population validation loss', test_used=False)


def freeze_protocol(iter_dir):
    root = Path(iter_dir)/'data/cache/hier_decomp_v3_5h/reports/native_physics'
    key = sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest()[:12]
    folder = root/'protocols'
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(PROTOCOL, folder/f'{key}.json')
    return folder/f'{key}.json'


def run_regularized_experiment(iter_dir, native_directory, on_start=None, progress=True):
    freeze_protocol(iter_dir)
    cfg, tm, vm, tr, val_all, aux, families, plan, output = prepare_native_features(iter_dir, native_directory, progress)
    identity = dict(**PROTOCOL, code_sha256=file_digest(__file__),
        normalizer_signature=function_signature(normalize_features),
        normalizer_apply_signature=function_signature(apply_feature_normalization))
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    experiment = output/f'regularized_{key}'
    experiment.mkdir(exist_ok=True)
    atomic_json(identity, experiment/'identity.json')
    good = tr.history_fraction.ge(.5).to_numpy()
    tm, tr = tm.loc[good].reset_index(drop=True), tr.loc[good]
    val = val_all.reindex(pd.DatetimeIndex(vm.observation_time))
    records = []
    torch.set_num_threads(2)
    for variant in PROTOCOL['variants']:
        folder = experiment/variant
        folder.mkdir(exist_ok=True)
        checkpoint = folder/'best.pt'
        if (folder/'summary.json').exists() and (folder/'validation_minute_scores.parquet').exists():
            record = json.loads((folder/'summary.json').read_text())
            if record['checkpoint_sha256'] == file_digest(checkpoint):
                records.append(record)
                continue
        allowed = {'raw', 'physics'} | ({'haar'} if variant.endswith('_haar') else set())
        names = [name for name in tr if families[name] in allowed]
        x, v, norm = normalize_features(tr[names], val[names])
        torch.manual_seed(PROTOCOL['seed'])
        prior = float(tm.eventness.mean())
        fitted = prior if variant.startswith('population') else .5
        model = RegularizedNativeModel(x.shape[1], prior, fitted)
        train, validation = _dataset(x, tm), _dataset(v, vm)
        sampler = StratifiedBatchSampler(train.tensors[1], train.tensors[5], PROTOCOL['batch_strata'], PROTOCOL['seed'])
        weights = sampler.objectness_weights(train.tensors[1], train.tensors[5], fitted)
        def loss_fn(out, batch, training):
            return three_head_loss(out, *batch[1:], lag_scale_min=180, router_balance=0,
                objectness_weights=weights if training else None)
        metadata = dict(architecture=model.architecture, input_size=x.shape[1], input_features=names,
            normalization=norm, event_prior=prior, fitted_prior=fitted, hidden=64, fine_schema=model.fine_schema,
            fine_trained=False, training_input_dropout=.25, cache_build_id=cfg['build_id'],
            feature_function=function_signature(minute_features), physical_function=function_signature(physical_quantities),
            normalizer_apply_signature=function_signature(apply_feature_normalization),
            native_training_plan_sha256=file_digest(Path(native_directory)/'plan.json'),
            feature_identity=file_digest(output/'feature_identity.json'), coarse_to_id=MAPPING,
            target_semantics='onset_within_last_180min', lookback_min=300, horizon_min=180,
            training_protocol=identity)
        started = monotonic()
        result = train_steps(model, torch.optim.AdamW(model.parameters(), lr=PROTOCOL['learning_rate'],
            weight_decay=PROTOCOL['weight_decay']), DataLoader(train, batch_sampler=sampler),
            DataLoader(validation, batch_size=1024), loss_fn, max_steps=PROTOCOL['steps'],
            validate_every=PROTOCOL['validate_every'], checkpoint_path=checkpoint, checkpoint_metadata=metadata,
            resume=checkpoint.with_suffix('.last.pt').exists(), progress=progress,
            on_validation=on_start(variant) if on_start is not None else None)
        if result['interrupted']:
            raise KeyboardInterrupt('Regularized control saved; rerun to resume')
        predictions = _predict(model, v, vm.observation_time)
        record = dict(variant=variant, best_step=result['best_step'], val_loss=result['best_val_loss'],
            steps=PROTOCOL['steps'], runtime_seconds=monotonic()-started,
            checkpoint_sha256=file_digest(checkpoint), **_metrics(predictions, vm))
        scores = _predict(model, apply_feature_normalization(val_all[names], norm), val_all.index)
        scores['history_fraction'] = val_all.history_fraction.to_numpy()
        scores['score_available'] = scores.history_fraction.ge(.5)
        scores['checkpoint_sha256'] = record['checkpoint_sha256']
        atomic_parquet(predictions, folder/'validation_grid_predictions.parquet')
        atomic_parquet(scores, folder/'validation_minute_scores.parquet')
        atomic_json(record, folder/'summary.json')
        records.append(record)
        pd.DataFrame(records).to_csv(experiment/'comparison.csv', index=False)
    pd.DataFrame(records).to_csv(experiment/'comparison.csv', index=False)
    return pd.DataFrame(records), experiment
