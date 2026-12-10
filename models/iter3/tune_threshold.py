"""Select an objectness threshold using validation only, never test outcomes."""
import argparse
import json
from pathlib import Path
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

try:
    from .checkpoint_io import restore_checkpoint
    from .three_head_router import HierarchicalDecoupledRouter
    from .prediction_review import predict_windows, search_operating_points, select_operating_point, apply_policy, summarize
    from .resumable_inference import file_digest, atomic_parquet, load_predictions, episode_status
except ImportError:
    from checkpoint_io import restore_checkpoint
    from three_head_router import HierarchicalDecoupledRouter
    from prediction_review import predict_windows, search_operating_points, select_operating_point, apply_policy, summarize
    from resumable_inference import file_digest, atomic_parquet, load_predictions, episode_status


class ValidationDataset(Dataset):
    def __init__(self, directory):
        self.x = np.load(directory / 'validation.npy', mmap_mode='r')
        self.m = pd.read_parquet(directory / 'validation_meta.parquet')
        if len(self.x) != len(self.m):
            raise ValueError('Validation cache/metadata count mismatch')

    def __len__(self):
        return len(self.m)

    def __getitem__(self, index):
        return (torch.from_numpy(np.array(self.x[index], dtype=np.float32, copy=True)),)


def tune(iter_dir, mode='cached', max_false_alerts=0, min_precision=.95):
    iter_dir = Path(iter_dir).resolve()
    cache = iter_dir / 'data/cache/hier_decomp_v3_5h'
    cfg = json.loads((cache / 'config.json').read_text())
    if cfg.get('evaluation_sampling') == 'continuous_time_grid':
        raise ValueError('Validation/test cache now contains continuous time blocks. Use notebook 05 for causal alarms and false alarms/day; episode tuning is diagnostic only.')
    checkpoint = cache / 'hierarchical_router_objectness_v1.pt'
    digest = file_digest(checkpoint)
    root = cache / 'reports/resumable_errors' / digest[:16]
    output = root / f'threshold_selection_{mode}'
    output.mkdir(parents=True, exist_ok=True)
    data = cache / cfg.get('storage_dir', '.')
    if mode == 'rolling':
        status = episode_status(root / 'validation')
        expected = set(pd.read_parquet(data / 'validation_meta.parquet').event.astype(str))
        if status.empty or not expected.issubset(set(status.loc[status.complete, 'event'].astype(str))):
            raise ValueError('Finish minute inference for ALL validation episodes in notebook 04 first')
        predictions = load_predictions(root / 'validation')
        if set(predictions.event.astype(str)) != expected:
            raise ValueError('Minute validation prediction coverage mismatch')
        confirmation_options = [1, 2, 3, 5]
        gap = 1.5
    else:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        model, _ = restore_checkpoint(checkpoint, cfg,
            {'background': 0, 'SIR_CIR': 1, 'CME_ICME': 2}, HierarchicalDecoupledRouter)
        dataset = ValidationDataset(data)
        saved_predictions = output / 'validation_predictions.parquet'
        provenance = output / 'prediction_identity.json'
        identity = dict(checkpoint_sha256=digest, cache_build_id=cfg.get('build_id'))
        if (saved_predictions.is_file() and provenance.is_file()
                and json.loads(provenance.read_text()) == identity):
            predictions = pd.read_parquet(saved_predictions)
        else:
            predictions, _ = predict_windows(model, DataLoader(dataset, batch_size=8, shuffle=False),
                'cpu', iter_dir / 'data/raw/wind_hierarchical_events', 'Validation cached inference')
            atomic_parquet(predictions, saved_predictions)
            provenance.write_text(json.dumps(identity))
        # No confirmation/skip tuning on sparse background episodes with one window.
        confirmation_options = [1]
        gap = 1.5
    atomic_parquet(predictions, output / 'validation_predictions.parquet')
    curve = search_operating_points(predictions, max_lag_min=float(cfg['max_lag_min']),
        confirmation_options=confirmation_options, max_confirmation_gap_min=gap,
        skip_first_alarm_options=[0], progress=True, deadline_min=180.,
        thresholds=None if mode == 'cached' else np.unique(np.r_[np.linspace(0, 1, 501), np.linspace(.9, 1, 501)]))
    curve.to_csv(output / 'validation_operating_points.csv', index=False)
    selected = select_operating_point(curve, max_false_alerts, min_precision, min_alerts=1,
                                      require_timely=True)
    params = selected or dict(threshold=None, confirm_windows=1, skip_first_alarm=0)
    decisions = apply_policy(predictions, **params, max_lag_min=float(cfg['max_lag_min']),
                             max_confirmation_gap_min=gap)
    summary = summarize(decisions)
    policy = dict(**params, evaluation_mode='every_minute_measurement' if mode == 'rolling' else 'sparse_validation_for_minute_inference',
        selection_split='validation', threshold_source='validation',
        objective='maximize_typed_recall_within_180min', deadline_min=180.,
        maximum_late_first_alerts=0,
        validation_sampling=mode, validation_constraints_met=selected is not None,
        time_tolerance_min=30., max_lag_min=float(cfg['max_lag_min']), max_confirmation_gap_min=gap,
        checkpoint_path=str(checkpoint), checkpoint_sha256_prefix=digest[:12],
        cache_build_id=cfg.get('build_id'), max_false_alerts=max_false_alerts,
        minimum_alert_precision=min_precision, minimum_validation_alerts=1,
        validation_summary=summary,
        validation_deadline_summary=(None if selected is None else curve[
            curve.threshold.eq(selected['threshold'])
            & curve.confirm_windows.eq(selected['confirm_windows'])
            & curve.skip_first_alarm.eq(selected['skip_first_alarm'])
        ][['timely_type_hits', 'late_type_hits', 'timely_type_recall', 'deadline_misses']].iloc[0].to_dict()),
        limitation=None if mode == 'rolling' else 'False alarm budget verified on sparse validation cache only; minute stream not yet validated.')
    # No feasible policy means abstention, not silently relaxing the false-alarm budget.
    destination = root / 'selected_policy.json'
    temp = destination.with_suffix('.tmp')
    temp.write_text(json.dumps(policy, ensure_ascii=False, indent=2))
    os.replace(temp, destination)
    (output / 'policy.json').write_text(json.dumps(policy, ensure_ascii=False, indent=2))
    print(json.dumps(policy, ensure_ascii=False, indent=2), flush=True)
    return policy, curve


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['cached', 'rolling'], default='cached')
    args = parser.parse_args()
    tune(Path(__file__).resolve().parent, args.mode)
