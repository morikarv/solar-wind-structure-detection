"""One causal prediction per new minute sample, with a bounded history buffer."""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
from scipy import signal
import torch
from tqdm.auto import tqdm

try:
    from .decomposition_cache import function_signature
    from .prediction_review import three_head_prediction_frame
except ImportError:
    from decomposition_cache import function_signature
    from prediction_review import three_head_prediction_frame


def load_cached_preprocessor(notebook_path, config):
    """Load only feature functions from trusted notebook 02, never execute cells.

    Verify function fingerprints against the training cache before inference.
    This keeps streaming preprocessing identical to the notebook's cached inputs.
    """
    names = {'resize1', 'plane', 'resize2', 'ssa_components', 'decompose_one', 'decomp'}
    definitions = {}
    notebook = json.loads(Path(notebook_path).read_text())
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            for node in ast.parse(''.join(cell['source'])).body:
                if isinstance(node, ast.FunctionDef) and node.name in names:
                    definitions[node.name] = node
    if definitions.keys() != names:
        raise ValueError('Notebook 02 feature definitions are incomplete')
    ns = dict(np=np, pd=pd, pywt=pywt, signal=signal,
              H=config['shape'][0], W=config['shape'][1], SIGNALS=config['signals'],
              REPS=config['representations'],
              MU=np.asarray(config['normalization']['mean'], dtype=np.float32),
              SD=np.asarray(config['normalization']['std'], dtype=np.float32))
    exec(compile(ast.Module(body=list(definitions.values()), type_ignores=[]), str(notebook_path), 'exec'), ns)
    for name in names:
        if function_signature(ns[name]) != config['code'].get(name):
            raise ValueError(f'Preprocessing differs from the training cache: {name}; rebuild cache and retrain')
    return ns['decomp']


class RollingPredictor:
    """push(sample) -> prediction; one sample is one minute row, not a catalog event.

    Warmup requires one full history interval; missing minutes inside it remain
    missing. No event time, class label or future rows enter the prediction.
    """
    def __init__(self, model, config, decompose, device='cpu'):
        self.model = model.eval()
        self.config = config
        self.decompose = decompose
        self.device = device
        self.lookback = int(config['lookback'])
        if self.lookback < 1:
            raise ValueError('lookback must be positive')
        self._rows = []
        self._first_time = None
        self._last_time = None

    @torch.no_grad()
    def push(self, sample, *, predict=True):
        now = pd.Timestamp(sample['time'])
        if now.tzinfo is not None:
            now = now.tz_convert('UTC').tz_localize(None)
        if pd.isna(now) or now != now.floor('min'):
            raise ValueError('Expected a timestamp on the one-minute data grid')
        if self._last_time is not None and now <= self._last_time:
            raise ValueError('Measurements must arrive in strictly increasing time order')
        self._last_time = now
        if self._first_time is None:
            self._first_time = now
        lo = now - pd.Timedelta(minutes=self.lookback - 1)
        row = {name: sample[name] for name in self.config['signals']}
        self._rows = [r for r in self._rows if r['time'] >= lo]
        self._rows.append({'time': now, **row})
        if self._first_time > lo or not predict:
            return None
        grid = pd.date_range(lo, now, freq='1min')
        window = pd.DataFrame(self._rows).set_index('time').reindex(grid).rename_axis('time').reset_index()
        features, names = self.decompose(window)
        if list(names) != self.config['channels'] or features.shape != (len(names), *self.config['shape']):
            raise ValueError('Streaming feature schema differs from the model cache')
        if not np.isfinite(features).all():
            raise ValueError('Nonfinite streaming features')
        # Match float16 cache quantization followed by float32 model input.
        quantized = features.astype(np.float16)
        if not np.isfinite(quantized).all():
            raise ValueError('Streaming features overflow the float16 cache format')
        x = torch.from_numpy(quantized.astype(np.float32)).unsqueeze(0).to(self.device)
        out = self.model(x)
        return {'observation_time': now,
                'objectness': float(out['objectness'].sigmoid()[0].cpu()),
                'class_probabilities': out['classification'].softmax(-1)[0].cpu().numpy(),
                'lag_pred_min': float(out['lag'][0].cpu()),
                'router': out['router'][0].cpu().numpy()}


def predict_every_measurement(model, episode_metadata, config, events_dir, notebook_path,
                              device='cpu', description='Rolling inference'):
    """Replay held-out episodes minute by minute; store scores, not feature frames.

    Use the cached evaluation span for all episodes, including background, with
    enough earlier rows for warmup. Catalog labels are attached only for scoring.
    """
    meta = episode_metadata.reset_index(drop=True)
    nonbackground = meta[meta.coarse_label.ne('background')]
    span = nonbackground if len(nonbackground) else meta
    begin, end = float(span.endpoint_min.min()), float(span.endpoint_min.max())
    decompose = load_cached_preprocessor(notebook_path, config)
    outputs, labels = [], []
    groups = list(meta.groupby('event', sort=False))
    with tqdm(total=len(groups), desc=description, unit='episode') as progress:
        for event, group in groups:
            base = group.iloc[0]
            anchor = pd.Timestamp(base.event_time)
            if anchor.tzinfo is not None:
                anchor = anchor.tz_convert('UTC').tz_localize(None)
            raw = pd.read_parquet(Path(events_dir) / f'{event}.parquet')
            raw['time'] = pd.to_datetime(raw.time, utc=True).dt.tz_convert(None)
            raw = raw.sort_values('time').reset_index(drop=True)
            rel = (raw.time - anchor).dt.total_seconds() / 60
            first = raw.time.iloc[int(np.argmin(abs(rel - begin)))]
            last = raw.time.iloc[int(np.argmin(abs(rel - end)))]
            start = first - pd.Timedelta(minutes=int(config['lookback']) - 1)
            source = raw[raw.time.between(start, last)]
            predictor = RollingPredictor(model, config, decompose, device)
            for number, sample in enumerate(source.to_dict('records')):
                prediction = predictor.push(sample)
                if prediction is not None and prediction['observation_time'] >= first:
                    elapsed = (prediction['observation_time'] - anchor).total_seconds() / 60
                    labels.append({'event': event, 'event_time': anchor, 'coarse_label': base.coarse_label,
                                   'fine_label': base.get('fine_label', 'UNKNOWN'), 'endpoint_min': elapsed})
                    outputs.append(prediction)
                if number % 60 == 0:
                    progress.set_postfix(event=event, frame=number, refresh=True)
            progress.update(1)
    if not outputs:
        raise ValueError('No predictions after five-hour warmup; check source coverage')
    predictions = three_head_prediction_frame(
        pd.DataFrame(labels), [p['objectness'] for p in outputs],
        np.stack([p['class_probabilities'] for p in outputs]), [p['lag_pred_min'] for p in outputs],
        [p['observation_time'] for p in outputs])
    return predictions, np.stack([p['router'] for p in outputs])
