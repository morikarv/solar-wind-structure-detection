"""Restore the native physical baseline and infer from measurements only."""
from collections import deque
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

try:
    from .native_physics_experiment import NativePhysicsModel
    from .physics_baseline import (RAW, minute_features, apply_feature_normalization, _predict, fast_causal_alarms)
    from .physics_eda import physical_quantities
    from .continuous_data import read_continuous, atomic_json
    from .continuous_evaluation import score_alarms
    from .resumable_inference import atomic_parquet, file_digest
    from .decomposition_cache import function_signature
except ImportError:
    from native_physics_experiment import NativePhysicsModel
    from physics_baseline import (RAW, minute_features, apply_feature_normalization, _predict, fast_causal_alarms)
    from physics_eda import physical_quantities
    from continuous_data import read_continuous, atomic_json
    from continuous_evaluation import score_alarms
    from resumable_inference import atomic_parquet, file_digest
    from decomposition_cache import function_signature


def load_native_model(checkpoint):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    temporal = saved.get('architecture') in {'native_temporal_physics_v1','native_temporal_physics_joint_v2'}
    if saved.get('architecture') != NativePhysicsModel.architecture and not temporal:
        raise ValueError('Not a supported native physical checkpoint')
    if saved.get('target_semantics') != 'onset_within_last_180min':
        raise ValueError('Wrong primary target semantics')
    for name, function in [('feature_function', minute_features), ('physical_function', physical_quantities),
                           ('normalizer_apply_signature', apply_feature_normalization)]:
        if saved.get(name) != function_signature(function):
            raise ValueError(f'Feature code differs from trained checkpoint: {name}')
    if temporal:
        try:
            from .temporal_physics import (TemporalPhysicsModel, PositionedJointTemporalModel, COLUMNS, LOG_COLUMNS,
                sequence_features, normalize_sequence)
        except ImportError:
            from temporal_physics import (TemporalPhysicsModel, PositionedJointTemporalModel, COLUMNS, LOG_COLUMNS,
                sequence_features, normalize_sequence)
        model_class = (PositionedJointTemporalModel if saved['architecture']=='native_temporal_physics_joint_v2' else TemporalPhysicsModel)
        contracts = [('sequence_function', sequence_features), ('sequence_normalizer_signature', normalize_sequence),
            ('model_function', model_class.forward), ('model_constructor', model_class.__init__),
            ('model_decomposition', model_class.decomposition)]
        if saved.get('sequence_columns') != COLUMNS or saved.get('sequence_log_columns') != sorted(LOG_COLUMNS):
            raise ValueError('Temporal sequence channel contract differs')
        for name, function in contracts:
            if saved.get(name) != function_signature(function):
                raise ValueError(f'Temporal inference code differs: {name}')
        model = model_class(**saved['model_config'], fine_schema=saved['fine_schema'])
    else:
        model = NativePhysicsModel(saved['input_size'], saved['event_prior'], saved['fitted_prior'],
            saved['hidden'], saved['fine_schema'])
    model.load_state_dict(saved['state_dict'], strict=True)
    return model.eval(), saved


def predict_native_measurements(raw, endpoints, model, saved, progress=False):
    features, _ = minute_features(raw, endpoints, progress=progress)
    x = apply_feature_normalization(features[saved['input_features']], saved['normalization'])
    if saved['architecture'] in {'native_temporal_physics_v1','native_temporal_physics_joint_v2'}:
        try:
            from .temporal_physics import sequence_features, sequence_predictions
        except ImportError:
            from temporal_physics import sequence_features, sequence_predictions
        sequence = sequence_features(raw, endpoints, progress=progress)
        predictions = sequence_predictions(model, sequence, saved['sequence_normalization'], features.index)
    else:
        predictions = _predict(model, x, features.index)
    predictions['history_fraction'] = features.history_fraction.to_numpy()
    predictions['score_available'] = (features.history_fraction.ge(.5)&features.history_elapsed_fraction.ge(1)).to_numpy()
    predictions['predicted_event_time'] = predictions.observation_time-pd.to_timedelta(predictions.lag_pred_min, unit='min')
    if saved.get('fine_trained'):
        with torch.no_grad():
            for parent, names in saved['fine_schema'].items():
                if not names:
                    continue
                blocks = []
                for start in range(0, len(x), 2048):
                    blocks.append(model.auxiliary_logits(torch.from_numpy(x[start:start+2048]), parent).softmax(-1).numpy())
                probabilities = np.concatenate(blocks)
                shock_probability = probabilities[:, 1:].sum(1)
                predictions[f'p_recent_catalogued_shock_{parent}'] = shock_probability
                for j, name in enumerate(names):
                    predictions[f'p_{name}_given_shock_{parent}'] = probabilities[:, j+1]/np.maximum(1e-12, shock_probability)
    return predictions


class LiveNativePredictor:
    """One aligned minute in, a prediction after 300 minutes of past history.

    Keep at most 300 minute records. Gaps stay missing. Sample GT fields are
    ignored, and missing minutes are never interpolated or filled from future.
    """
    def __init__(self, checkpoint):
        self.model, self.saved = load_native_model(checkpoint)
        self.rows = deque()
        self.first_time = self.last_time = None

    def push(self, sample):
        now = pd.to_datetime(sample['time'], utc=True).tz_convert(None)
        if now != now.floor('min') or (self.last_time is not None and now <= self.last_time):
            raise ValueError('Expected strictly increasing aligned minute samples')
        if self.first_time is None:
            self.first_time = now
        self.last_time = now
        self.rows.append(dict(time=now, **{name:sample.get(name, np.nan) for name in RAW}))
        lo = now-pd.Timedelta(minutes=299)
        while self.rows and self.rows[0]['time'] < lo:
            self.rows.popleft()
        if (now-self.first_time).total_seconds() < 299*60:
            return None
        grid = pd.date_range(lo, now, freq='min')
        raw = pd.DataFrame(self.rows).set_index('time').reindex(grid).rename_axis('time').reset_index()
        return predict_native_measurements(raw, [now], self.model, self.saved).iloc[0].to_dict()


def verify_native_policy(checkpoint, saved, policy):
    checkpoint = Path(checkpoint)
    actual_sha = file_digest(checkpoint)
    primary_sha = saved.get('primary_checkpoint_sha256', actual_sha)
    if policy['checkpoint_sha256'] != primary_sha:
        raise ValueError('Policy was selected for different primary weights')
    if primary_sha != actual_sha:
        base = checkpoint.parent/'best.pt'
        if not base.exists() or file_digest(base) != primary_sha:
            raise ValueError('Cannot verify unchanged primary weights of auxiliary checkpoint')
        original = torch.load(base, map_location='cpu', weights_only=True)
        for name, value in original['state_dict'].items():
            if not name.startswith('fine_heads.') and not torch.equal(value, saved['state_dict'][name]):
                raise ValueError('Auxiliary checkpoint changed primary model weights')
    return actual_sha


class LiveNativeDetector:
    """Complete live path: bounded-history prediction plus frozen alarm policy."""
    def __init__(self, checkpoint, policy_path):
        try:
            from .live_alarm_policy import CausalAlarmPolicy
        except ImportError:
            from live_alarm_policy import CausalAlarmPolicy
        self.predictor = LiveNativePredictor(checkpoint)
        policy = json.loads(Path(policy_path).read_text())
        verify_native_policy(checkpoint, self.predictor.saved, policy)
        self.alarm_policy = CausalAlarmPolicy(policy['threshold'], policy['confirm_windows'], policy['cooldown_min'])

    def push(self, sample):
        score = self.predictor.push(sample)
        return None if score is None else {**score, **self.alarm_policy.update(score)}


def evaluate_frozen_test(checkpoint, policy_path, iter_dir):
    """No tuning on test. Verify the selected primary weights before reading it."""
    checkpoint, policy_path, root = Path(checkpoint), Path(policy_path), Path(iter_dir)
    policy = json.loads(policy_path.read_text())
    model, saved = load_native_model(checkpoint)
    actual_sha = verify_native_policy(checkpoint, saved, policy)
    plan_path = root/'data/raw/wind_continuous_v3/plan.json'
    plan = json.loads(plan_path.read_text())
    block = plan['splits']['test']
    identity = dict(checkpoint_sha256=actual_sha, policy_sha256=file_digest(policy_path),
        frozen_plan_sha256=file_digest(plan_path), split='test', test_range=block,
        feature_function=function_signature(minute_features), alarm_code=function_signature(fast_causal_alarms))
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    output = checkpoint.parent/'frozen_test'/key
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(identity, output/'identity.json')
    score_path = output/'scores.parquet'
    if score_path.exists():
        scores = pd.read_parquet(score_path)
    else:
        raw = read_continuous(root/'data/raw/wind_continuous_v3', 'test')
        times = pd.date_range(block['start'], block['end'], freq='min', inclusive='left').tz_convert(None)
        scores = predict_native_measurements(raw, times, model, saved, progress=True)
        scores['checkpoint_sha256'] = actual_sha
        atomic_parquet(scores, score_path)
    decisions = fast_causal_alarms(scores, policy['threshold'], policy['confirm_windows'], policy['cooldown_min'])
    catalog = pd.read_parquet(root/'data/raw/wind_continuous_v3/catalog.parquet')
    summary, events, alarms = score_alarms(decisions, catalog, block['start'], block['end'])
    summary.update(independent_primary_evaluation=True, policy_frozen=True, tuned_on_test=False,
        auxiliary_labels='weak SIR interval association; not scored as confirmed driver labels')
    pd.DataFrame([summary]).to_csv(output/'summary.csv', index=False)
    events.to_csv(output/'events.csv', index=False)
    alarms.to_csv(output/'alarms.csv', index=False)
    return summary, events, scores, output
