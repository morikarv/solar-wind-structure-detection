"""Small temporal physical model with cheap, signed multiscale decomposition.

Only a 300-minute window is supplied. Convolutions may inspect both sides of
an earlier point INSIDE that observed window; no sample after now is available.
"""
from pathlib import Path
from hashlib import sha256
from time import monotonic
import json

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm

try:
    from .native_training import read_native_training
    from .native_physics_experiment import prepare_native_features, _metrics
    from .physics_eda import physical_quantities
    from .physics_baseline import normalize_features, apply_feature_normalization, minute_features, MAPPING
    from .continuous_data import read_continuous, atomic_json
    from .resumable_inference import atomic_parquet, file_digest
    from .decomposition_cache import function_signature
    from .training_data import StratifiedBatchSampler
    from .three_head_router import three_head_loss
    from .loss_aggregation import LossParts
    from .step_training import train_steps
except ImportError:
    from native_training import read_native_training
    from native_physics_experiment import prepare_native_features, _metrics
    from physics_eda import physical_quantities
    from physics_baseline import normalize_features, apply_feature_normalization, minute_features, MAPPING
    from continuous_data import read_continuous, atomic_json
    from resumable_inference import atomic_parquet, file_digest
    from decomposition_cache import function_signature
    from training_data import StratifiedBatchSampler
    from three_head_router import three_head_loss
    from loss_aggregation import LossParts
    from step_training import train_steps


COLUMNS = ['B', 'Bx', 'By', 'Bz', 'V', 'Vy', 'Vz', 'Np', 'Tp', 'Pdyn_nPa', 'beta_p', 'entropy_proxy']
LOG_COLUMNS = {'B', 'V', 'Np', 'Tp', 'Pdyn_nPa', 'beta_p'}


def sequence_features(raw, endpoints, output_path=None, progress=True):
    """60 disjoint 5-minute bins, ending at now; values and observed fractions.

    A mean needs two measurements. No interpolation, FFT resampling or future
    observations; each channel retains its physical identity and time order.
    Positive quantities are log1p transformed, signed vector components are not.
    """
    frame = raw.copy()
    frame['time'] = pd.to_datetime(frame.time, utc=True).dt.tz_convert(None)
    frame = physical_quantities(frame).sort_values('time').set_index('time')
    if not frame.index.is_unique:
        raise ValueError('Duplicate sequence source timestamps')
    target = pd.DatetimeIndex(pd.to_datetime(endpoints, utc=True)).tz_convert(None)
    shape = (len(target), len(COLUMNS)*2, 60)
    result = (np.lib.format.open_memmap(output_path, mode='w+', dtype=np.float16, shape=shape)
              if output_path else np.empty(shape, dtype=np.float16))
    ticks = target.asi8[:, None]-np.arange(59, -1, -1)[None, :]*5*60_000_000_000
    # This index lookup is shared by all physical quantities.
    indices = frame.index.get_indexer(pd.DatetimeIndex(ticks.ravel())).reshape(len(target), 60)
    valid = indices >= 0
    for channel, name in enumerate(tqdm(COLUMNS, desc='Native ordered sequences', disable=not progress)):
        rolling = frame[name].rolling('5min', closed='right', min_periods=1)
        count = rolling.count()
        means = rolling.mean().where(count >= 2)
        if name in LOG_COLUMNS:
            means = np.log1p(means.where(means >= 0))
        values = np.where(valid, means.to_numpy()[np.maximum(indices, 0)], np.nan)
        coverage = np.where(valid & np.isfinite(values), count.to_numpy()[np.maximum(indices, 0)]/5, 0.)
        result[:, channel, :] = values.astype(np.float16)
        result[:, channel+len(COLUMNS), :] = coverage.astype(np.float16)
    if output_path:
        result.flush()
    return result


def fit_sequence_normalization(sequence, indices):
    c = len(COLUMNS)
    sums, squares, counts = (np.zeros(c) for _ in range(3))
    for start in range(0, len(indices), 1024):
        block = np.asarray(sequence[indices[start:start+1024]], np.float32)
        values, mask = block[:, :c], block[:, c:]
        observed = np.isfinite(values)&(mask > 0)
        weights = np.where(observed, mask, 0.)
        safe = np.where(observed, values, 0.)
        sums += (safe*weights).sum(axis=(0, 2), dtype=np.float64)
        squares += (safe*safe*weights).sum(axis=(0, 2), dtype=np.float64)
        counts += weights.sum(axis=(0, 2), dtype=np.float64)
    mean = sums/np.maximum(counts, 1)
    std = np.sqrt(np.maximum(squares/np.maximum(counts, 1)-mean**2, 1e-6))
    return dict(mean=mean.tolist(), std=std.tolist(), supported=(counts > 0).tolist())


def normalize_sequence(sequence, normalization):
    c = len(COLUMNS)
    a = np.asarray(sequence, np.float32)
    observed = np.isfinite(a[:, :c]) & np.asarray(normalization['supported'])[None, :, None]
    z = np.clip(np.where(observed, (a[:, :c]-np.asarray(normalization['mean'])[None, :, None])/
        np.asarray(normalization['std'])[None, :, None], 0), -8, 8).astype(np.float32)
    mask = np.where(observed, a[:, c:], 0).astype(np.float32)
    return np.concatenate([z, mask], axis=1)


class TemporalResidual(nn.Module):
    def __init__(self, d, dilation, dropout):
        super().__init__()
        self.conv1 = nn.Conv1d(d, d, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(d, d, 3, padding=dilation, dilation=dilation)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        y = self.norm1(self.conv1(x).transpose(1, 2)).transpose(1, 2)
        y = self.dropout(nn.functional.silu(y))
        y = self.norm2(self.conv2(y).transpose(1, 2)).transpose(1, 2)
        return x+self.dropout(nn.functional.silu(y))


class TemporalPhysicsModel(nn.Module):
    architecture = 'native_temporal_physics_v1'
    router_balance_enabled = False

    def __init__(self, fine_input_size, event_prior, fitted_prior=.5, use_physics=True,
                 use_haar=True, d=32, dropout=.1, fine_schema=None):
        super().__init__()
        self.use_physics, self.use_haar = use_physics, use_haar
        self.signal_count = len(COLUMNS) if use_physics else 9
        incoming = self.signal_count*(8 if use_haar else 2)
        self.stem = nn.Conv1d(incoming, d, 1)
        self.blocks = nn.Sequential(*[TemporalResidual(d, dilation, dropout) for dilation in [1, 2, 4]])
        self.onset = nn.Conv1d(d, 1, 1)
        self.decoder = nn.Sequential(nn.Linear(d*4, 64), nn.SiLU(), nn.Dropout(dropout))
        self.objectness, self.classification = nn.Linear(64, 1), nn.Linear(64, 2)
        self.register_buffer('lag_centers', torch.arange(35, -1, -1, dtype=torch.float32)*5+2.)
        self.register_buffer('objectness_log_odds_shift', torch.tensor(float(
            np.log(event_prior/(1-event_prior))-np.log(fitted_prior/(1-fitted_prior)))))
        self.fine_schema = fine_schema or {'SIR_CIR':['FF','FR'], 'CME_ICME':[]}
        self.fine_heads = nn.ModuleDict({parent:nn.Sequential(nn.Linear(fine_input_size, 32),
            nn.SiLU(), nn.Linear(32, len(labels)+1)) for parent, labels in self.fine_schema.items() if labels})

    @staticmethod
    def decomposition(values, mask, span):
        numerator = nn.functional.avg_pool1d(nn.functional.pad(values*mask, (span-1, 0)), span, stride=1)*span
        denominator = nn.functional.avg_pool1d(nn.functional.pad(mask, (span-1, 0)), span, stride=1)*span
        mean = numerator/denominator.clamp_min(1e-6)
        previous = nn.functional.pad(mean, (span, 0))[:, :, :values.shape[-1]]
        previous_count = nn.functional.pad(denominator, (span, 0))[:, :, :values.shape[-1]]
        valid = (denominator >= span*.4)&(previous_count >= span*.4)
        return torch.where(valid, mean-previous, 0.), valid.to(values.dtype)

    def forward(self, x):
        c = len(COLUMNS)
        values, mask = x[:, :self.signal_count], x[:, c:c+self.signal_count]
        features = [values, mask]
        if self.use_haar:
            for span in [1, 3, 12]:
                band, usable = self.decomposition(values, mask, span)
                features.extend([band, usable])
        memory = self.blocks(self.stem(torch.cat(features, dim=1)))
        onset_logits = self.onset(memory[:, :, -36:]).squeeze(1)
        distribution = onset_logits.softmax(-1)
        onset_context = (memory[:, :, -36:]*distribution[:, None, :]).sum(-1)
        context = torch.cat([memory[:, :, -1], memory[:, :, -36:].mean(-1), memory.mean(-1), onset_context], dim=1)
        decoded = self.decoder(context)
        objectness = self.objectness(decoded).squeeze(-1)
        if not self.training:
            objectness = objectness+self.objectness_log_odds_shift
        lag = (distribution*self.lag_centers).sum(-1)
        return dict(objectness=objectness, classification=self.classification(decoded), lag=lag,
            lag_normalized=lag/180, onset_logits=onset_logits, fine={}, router=x.new_ones((len(x), 1)))

    def auxiliary_logits(self, x, parent='SIR_CIR'):
        return self.fine_heads[parent](x)


class PositionedJointTemporalModel(TemporalPhysicsModel):
    """Explicit recency and a joint background/SIR/ICME decision surface."""
    architecture = 'native_temporal_physics_joint_v2'

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        d = kwargs.get('d', 32)
        self.time_position = nn.Parameter(torch.randn(1, d, 60)*.02)
        self.decoder = nn.Sequential(nn.Linear(d*4+3, 64), nn.SiLU(), nn.Dropout(kwargs.get('dropout', .1)))
        del self.objectness, self.classification
        self.joint_head = nn.Linear(64, 3)

    def forward(self, x):
        c = len(COLUMNS)
        values, mask = x[:, :self.signal_count], x[:, c:c+self.signal_count]
        features = [values, mask]
        if self.use_haar:
            for span in [1, 3, 12]:
                band, usable = self.decomposition(values, mask, span)
                features.extend([band, usable])
        memory = self.blocks(self.stem(torch.cat(features, dim=1))+self.time_position)
        onset_logits = self.onset(memory[:, :, -36:]).squeeze(1)
        probability = onset_logits.softmax(-1)
        lag = (probability*self.lag_centers).sum(-1)
        local = (memory[:, :, -36:]*probability[:, None, :]).sum(-1)
        entropy = -(probability*probability.clamp_min(1e-8).log()).sum(-1)/np.log(36)
        recency = torch.stack([lag/180, probability.max(-1).values, entropy], dim=1)
        context = torch.cat([memory[:, :, -1], memory[:, :, -36:].mean(-1), memory.mean(-1), local, recency], dim=1)
        joint = self.joint_head(self.decoder(context))
        if not self.training:
            joint = torch.cat([joint[:, :1], joint[:, 1:]+self.objectness_log_odds_shift], dim=1)
        objectness = joint[:, 1:].logsumexp(-1)-joint[:, 0]
        return dict(objectness=objectness, classification=joint[:, 1:], lag=lag, lag_normalized=lag/180,
            onset_logits=onset_logits, fine={}, router=x.new_ones((len(x), 1)))


def temporal_loss(out, batch, training, weights, onset_weight=.1):
    total, parts = three_head_loss(out, *batch[1:], lag_scale_min=180, router_balance=0,
        objectness_weights=weights if training else None)
    positive = batch[5].bool()
    extra = out['onset_logits'].sum()*0
    if positive.any():
        target = (35-torch.floor(batch[2][positive]/5).long()).clamp(0, 35)
        extra = nn.functional.cross_entropy(out['onset_logits'][positive], target)*onset_weight
    statistics = dict(parts.statistics)
    statistics['lag_sum'] += float(extra.detach())*int(positive.sum())
    changed = list(parts)
    changed[2] = changed[2]+extra.detach()
    return total+extra, LossParts(tuple(changed), statistics)


class SequenceDataset(Dataset):
    def __init__(self, sequence, metadata, normalization, indices=None):
        self.sequence, self.normalization = sequence, normalization
        self.indices = np.arange(len(metadata)) if indices is None else np.asarray(indices)
        self.meta = metadata.iloc[self.indices].reset_index(drop=True)
        self.coarse = torch.tensor(self.meta.coarse_label.map(MAPPING).to_numpy(), dtype=torch.long)
        self.eventness = torch.tensor(self.meta.eventness.to_numpy(), dtype=torch.float32)
        self.lag = torch.tensor(self.meta.lag_s.to_numpy()/60, dtype=torch.float32)

    def __len__(self): return len(self.meta)

    def __getitem__(self, i):
        x = normalize_sequence(self.sequence[self.indices[i]:self.indices[i]+1], self.normalization)[0]
        return torch.from_numpy(x), self.coarse[i], self.lag[i], self.coarse[i], torch.tensor(-1), self.eventness[i]


def sequence_predictions(model, sequence, normalization, times):
    rows = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(sequence), 512):
            x = normalize_sequence(sequence[start:start+512], normalization)
            out = model(torch.from_numpy(x))
            classes = out['classification'].softmax(-1).numpy()
            rows.append(pd.DataFrame(dict(p_objectness=out['objectness'].sigmoid().numpy(),
                p_type_SIR_CIR=classes[:, 0], p_type_CME_ICME=classes[:, 1], lag_pred_min=out['lag'].numpy())))
    result = pd.concat(rows, ignore_index=True)
    result.insert(0, 'observation_time', pd.to_datetime(times).to_numpy())
    return result


def run_temporal_physics(iter_dir, native_directory, steps=1500, seed=42, on_start=None, progress=True,
                         variants=None, model_variant='separate'):
    torch.set_num_threads(2)
    root = Path(iter_dir)
    cfg, tm, vm, compact, val_compact, aux, families, plan, output = prepare_native_features(root, native_directory, progress)
    feature_identity = dict(sequence_function=function_signature(sequence_features), columns=COLUMNS, log_columns=sorted(LOG_COLUMNS),
        raw_native_plan=file_digest(Path(native_directory)/'plan.json'))
    feature_key = sha256(json.dumps(feature_identity, sort_keys=True).encode()).hexdigest()[:12]
    seq_dir = output/f'sequences_{feature_key}'
    seq_dir.mkdir(exist_ok=True)
    atomic_json(feature_identity, seq_dir/'identity.json')
    train_path, val_path = seq_dir/'train.npy', seq_dir/'validation_minute.npy'
    marker = seq_dir/'complete.json'
    if not marker.exists():
        raw = read_native_training(native_directory)
        sequence_features(raw, tm.observation_time, train_path, progress)
        del raw
        raw = read_continuous(root/'data/raw/wind_continuous_v3', 'validation')
        sequence_features(raw, val_compact.index, val_path, progress)
        atomic_json(dict(train_windows=len(tm), validation_minutes=len(val_compact)), marker)
    train_sequence, val_sequence = np.load(train_path, mmap_mode='r'), np.load(val_path, mmap_mode='r')
    good = np.flatnonzero(compact.history_fraction.ge(.5))
    snorm = fit_sequence_normalization(train_sequence, good)
    vm_positions = pd.DatetimeIndex(val_compact.index).get_indexer(pd.DatetimeIndex(vm.observation_time))
    if (vm_positions < 0).any(): raise ValueError('Missing regular-grid validation endpoints')
    # A copied 10-minute grid is small and avoids arbitrary repeated mmap reads.
    grid_sequence = np.asarray(val_sequence[vm_positions])
    _, _, compact_norm = normalize_features(compact.iloc[good], val_compact.iloc[vm_positions])
    identity = dict(steps=steps, validation_every=500, seed=seed, batch_strata={0:6,1:1,2:1},
        learning_rate=.0002, weight_decay=.01, onset_bin_weight=.1, code_sha256=file_digest(__file__),
        sequence_identity=feature_identity, test_used=False, model_variant=model_variant,
        variants=list(variants) if variants is not None else ['raw_temporal','physics_temporal','physics_haar_temporal'])
    model_class = {'separate':TemporalPhysicsModel, 'positioned_joint':PositionedJointTemporalModel}[model_variant]
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    experiment = output/f'temporal_{key}'
    experiment.mkdir(exist_ok=True)
    atomic_json(identity, experiment/'identity.json')
    records = []
    for variant in identity['variants']:
        folder = experiment/variant
        folder.mkdir(exist_ok=True)
        checkpoint = folder/'best.pt'
        if (folder/'summary.json').exists():
            record = json.loads((folder/'summary.json').read_text())
            if record['checkpoint_sha256'] == file_digest(checkpoint):
                records.append(record); continue
        torch.manual_seed(seed)
        prior = float(tm.iloc[good].eventness.mean())
        model_config = dict(fine_input_size=len(compact.columns)*2, event_prior=prior, fitted_prior=.5,
            use_physics=variant != 'raw_temporal', use_haar='haar' in variant, d=32, dropout=.1)
        model = model_class(**model_config)
        train = SequenceDataset(train_sequence, tm, snorm, good)
        validation = SequenceDataset(grid_sequence, vm, snorm)
        sampler = StratifiedBatchSampler(train.coarse, train.eventness, {0:6,1:1,2:1}, seed)
        weights = sampler.objectness_weights(train.coarse, train.eventness, .5)
        def loss_fn(out, batch, training): return temporal_loss(out, batch, training, weights)
        metadata = dict(architecture=model.architecture, model_config=model_config,
            input_size=len(compact.columns)*2, input_features=compact.columns.tolist(), normalization=compact_norm,
            event_prior=prior, fitted_prior=.5, hidden=32, fine_schema=model.fine_schema, fine_trained=False,
            sequence_normalization=snorm, sequence_function=function_signature(sequence_features),
            sequence_normalizer_signature=function_signature(normalize_sequence),
            sequence_columns=COLUMNS, sequence_log_columns=sorted(LOG_COLUMNS),
            model_function=function_signature(model_class.forward),
            model_constructor=function_signature(model_class.__init__),
            model_decomposition=function_signature(model_class.decomposition),
            feature_function=function_signature(minute_features),
            physical_function=function_signature(physical_quantities),
            normalizer_apply_signature=function_signature(apply_feature_normalization),
            cache_build_id=cfg['build_id'], target_semantics='onset_within_last_180min',
            lookback_min=300, horizon_min=180, training_protocol=identity)
        started = monotonic()
        result = train_steps(model, torch.optim.AdamW(model.parameters(), lr=.0002, weight_decay=.01),
            DataLoader(train, batch_sampler=sampler), DataLoader(validation, batch_size=128), loss_fn,
            max_steps=steps, validate_every=500, checkpoint_path=checkpoint, checkpoint_metadata=metadata,
            resume=checkpoint.with_suffix('.last.pt').exists(), progress=progress,
            on_validation=on_start(variant) if on_start else None)
        if result['interrupted']: raise KeyboardInterrupt('Temporal experiment saved; rerun to resume')
        grid = sequence_predictions(model, grid_sequence, snorm, vm.observation_time)
        record = dict(variant=variant, steps=steps, best_step=result['best_step'], val_loss=result['best_val_loss'],
            runtime_seconds=monotonic()-started, checkpoint_sha256=file_digest(checkpoint), **_metrics(grid, vm))
        scores = sequence_predictions(model, val_sequence, snorm, val_compact.index)
        scores['history_fraction'] = val_compact.history_fraction.to_numpy()
        scores['score_available'] = scores.history_fraction.ge(.5)
        scores['checkpoint_sha256'] = record['checkpoint_sha256']
        atomic_parquet(grid, folder/'validation_grid_predictions.parquet')
        atomic_parquet(scores, folder/'validation_minute_scores.parquet')
        atomic_json(record, folder/'summary.json')
        records.append(record)
        pd.DataFrame(records).to_csv(experiment/'comparison.csv', index=False)
    pd.DataFrame(records).to_csv(experiment/'comparison.csv', index=False)
    return pd.DataFrame(records), experiment
