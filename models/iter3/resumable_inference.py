"""Disk-backed minute inference; atomic snapshots survive kernel termination."""
from hashlib import sha256
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

try:
    from .rolling_inference import RollingPredictor, load_cached_preprocessor
    from .prediction_review import three_head_prediction_frame
except ImportError:
    from rolling_inference import RollingPredictor, load_cached_preprocessor
    from prediction_review import three_head_prediction_frame


def atomic_parquet(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        frame.to_parquet(temp, index=False)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def file_digest(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_predictions(directory):
    """Read completed AND partial episodes without loading a model."""
    parts = [pd.read_parquet(p) for p in sorted(Path(directory).glob('*/predictions.parquet'))]
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def episode_status(directory):
    records = []
    for path in sorted(Path(directory).glob('*/progress.json')):
        record = json.loads(path.read_text())
        prediction_path = path.parent / 'predictions.parquet'
        record['saved_windows'] = len(pd.read_parquet(prediction_path)) if prediction_path.exists() else 0
        records.append(record)
    return pd.DataFrame(records)


def _progress(path, **record):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    os.replace(temp, path)


def run_resumable(model, metadata, config, events_dir, notebook_path, directory,
                  checkpoint_sha256, device='cpu', save_every=30, event_ids=None, max_events=None):
    """Resume after last durable window; replay history without feature computation.

    Evaluation span always comes from the FULL split, including when event_ids
    selects a single episode. Progress is never marked complete on interruption.
    Run only one writer per directory. A killed process loses at most save_every
    newly computed windows; ordinary interruptions flush in finally.
    """
    if not isinstance(save_every, int) or save_every < 1:
        raise ValueError('save_every must be a positive integer')
    meta = metadata.reset_index(drop=True)
    if meta.empty:
        raise ValueError('Empty split')
    span = meta[meta.coarse_label.ne('background')]
    span = span if len(span) else meta
    begin, end = float(span.endpoint_min.min()), float(span.endpoint_min.max())
    decompose = load_cached_preprocessor(notebook_path, config)
    groups = list(meta.groupby('event', sort=False))
    if event_ids is not None:
        wanted = {str(e) for e in event_ids}
        missing = wanted - {str(e) for e, _ in groups}
        if missing:
            raise ValueError(f'Unknown event IDs: {sorted(missing)}')
        groups = [(e, g) for e, g in groups if str(e) in wanted]
    if max_events is not None:
        if not isinstance(max_events, int) or max_events < 1:
            raise ValueError('max_events must be positive or None')
        groups = groups[:max_events]
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    for event, group in tqdm(groups, desc='Episodes', unit='episode'):
        base = group.iloc[0]
        source_path = Path(events_dir) / f'{event}.parquet'
        identity = dict(checkpoint_sha256=checkpoint_sha256, config=config,
                        source_sha256=file_digest(source_path),
                        preprocessor_sha256=file_digest(notebook_path),
                        metadata=group.to_json(date_format='iso'), span=[begin, end],
                        implementation_sha256=file_digest(__file__),
                        rolling_sha256=file_digest(Path(__file__).with_name('rolling_inference.py')))
        key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        folder = root / sha256(str(event).encode()).hexdigest()[:24]
        folder.mkdir(exist_ok=True)
        manifest = folder / 'identity.json'
        if manifest.exists() and json.loads(manifest.read_text())['key'] != key:
            raise ValueError(f'Inputs changed for {event}; choose a new output directory')
        if not manifest.exists():
            manifest.write_text(json.dumps({'key': key, 'event': str(event)}))
        state_path = folder / 'progress.json'
        output_path = folder / 'predictions.parquet'
        if state_path.exists() and json.loads(state_path.read_text())['complete']:
            continue
        previous = pd.read_parquet(output_path) if output_path.exists() else pd.DataFrame()
        last_saved = previous.observation_time.max() if len(previous) else pd.NaT
        raw = pd.read_parquet(source_path)
        raw['time'] = pd.to_datetime(raw.time, utc=True).dt.tz_convert(None)
        raw = raw.sort_values('time').reset_index(drop=True)
        anchor = pd.to_datetime(base.event_time, utc=True).tz_convert(None)
        rel = (raw.time - anchor).dt.total_seconds().to_numpy() / 60
        first = raw.time.iloc[int(np.argmin(abs(rel - begin)))]
        last = raw.time.iloc[int(np.argmin(abs(rel - end)))]
        start = first - pd.Timedelta(minutes=int(config['lookback']) - 1)
        source = raw[raw.time.between(start, last)]
        predictor = RollingPredictor(model, config, decompose, device)
        pending = []

        def flush():
            nonlocal previous, pending
            if pending:
                labels = pd.DataFrame([dict(event=event, event_time=anchor,
                    coarse_label=base.coarse_label, fine_label=base.get('fine_label', 'UNKNOWN'),
                    endpoint_min=(p['observation_time'] - anchor).total_seconds() / 60) for p in pending])
                frame = three_head_prediction_frame(labels, [p['objectness'] for p in pending],
                    np.stack([p['class_probabilities'] for p in pending]),
                    [p['lag_pred_min'] for p in pending], [p['observation_time'] for p in pending])
                for j in range(len(pending[0]['router'])):
                    frame[f'router_{j}'] = [p['router'][j] for p in pending]
                combined = pd.concat([previous, frame], ignore_index=True) if len(previous) else frame
                atomic_parquet(combined, output_path)
                previous, pending = combined, []

        _progress(state_path, event=str(event), complete=False)
        complete = False
        try:
            with tqdm(total=len(source), desc=str(event), unit='minute', leave=False) as bar:
                for sample in source.to_dict('records'):
                    now = sample['time']
                    needed = now >= first and (pd.isna(last_saved) or now > last_saved)
                    result = predictor.push(sample, predict=needed)
                    if result is not None:
                        pending.append(result)
                        if len(pending) >= save_every:
                            flush()
                    bar.update(1)
                    bar.set_postfix(saved=len(previous), pending=len(pending), refresh=False)
            complete = True
        finally:
            flush()
            _progress(state_path, event=str(event), complete=complete)
    return episode_status(root)
