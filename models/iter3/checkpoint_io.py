"""Restore analysis models from self-describing checkpoints, without training."""
from pathlib import Path
from hashlib import sha256
import json
import os
from uuid import uuid4
import torch


def read_checkpoint(path, cache_config, coarse_to_id, expected_architecture=None):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {path}. Set CHECKPOINT_TO_LOAD; analysis never starts training automatically.')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    required = {'state_dict', 'model_config', 'fine_schema', 'coarse_to_id',
                'channels', 'reps', 'channel_rep_ids', 'shape'}
    if not isinstance(saved, dict) or not required.issubset(saved):
        raise ValueError('Expected a checkpoint with model_config, state_dict and feature/schema metadata')
    if expected_architecture is not None and saved.get('architecture') != expected_architecture:
        raise ValueError(f"Checkpoint architecture {saved.get('architecture')!r} is incompatible with "
                         f"{expected_architecture!r}. Train the new heads before analysis.")
    if cache_config.get('target_semantics') is not None:
        for key in ['target_semantics', 'detection_horizon_min']:
            if saved.get(key) != cache_config.get(key):
                raise ValueError(f'Checkpoint/cache mismatch: {key}; retrain for the new live target')
    comparisons = {'channels': cache_config['channels'], 'shape': cache_config['shape'],
                   'reps': cache_config['representations'],
                   'channel_rep_ids': cache_config['channel_rep_ids'],
                   'coarse_to_id': coarse_to_id}
    for key, expected in comparisons.items():
        if saved[key] != expected:
            raise ValueError(f'Checkpoint/cache mismatch: {key}')
    if saved.get('cache_build_id') is not None and saved['cache_build_id'] != cache_config.get('build_id'):
        raise ValueError('Checkpoint was trained on a different cache generation')
    if saved.get('lookback') is not None and saved['lookback'] != cache_config.get('lookback'):
        raise ValueError('Checkpoint/cache mismatch: input history (lookback)')
    if (cache_config.get('lookback') is not None and saved.get('lookback') is None
            and saved.get('cache_build_id') is None):
        raise ValueError('Cannot verify input history: checkpoint has neither lookback nor cache generation metadata')
    return saved


def restore_checkpoint(path, cache_config, coarse_to_id, model_factory=None, device='cpu', expected_architecture=None):
    expected_architecture = expected_architecture or getattr(model_factory, 'architecture', None)
    saved = read_checkpoint(path, cache_config, coarse_to_id, expected_architecture)
    if model_factory is None:
        try:
            from .temporal_models import model_factory as lookup_factory
        except ImportError:
            from temporal_models import model_factory as lookup_factory
        model_factory = lookup_factory(saved.get('architecture'))
    model = model_factory(
        len(saved['channels']), *saved['shape'],
        reps=saved['reps'], rep_ids=torch.tensor(saved['channel_rep_ids'], dtype=torch.long),
        fine_schema=saved['fine_schema'], **saved['model_config'],
    ).to(device)
    model.load_state_dict(saved['state_dict'], strict=True)
    model.eval()
    return model, saved


def activate_checkpoint(path, cache, config, coarse_to_id):
    """Publish the selected 03 checkpoint; pilots deliberately never call this."""
    path,cache = Path(path).resolve(),Path(cache).resolve()
    saved = read_checkpoint(path,config,coarse_to_id)
    record = dict(checkpoint=str(path.relative_to(cache)),cache_build_id=config.get('build_id'),
                  architecture=saved.get('architecture'),sha256=sha256(path.read_bytes()).hexdigest())
    marker = cache/'active_model.json'
    temp = marker.with_name(f'.{marker.name}.{uuid4().hex}.tmp')
    try:
        temp.write_text(json.dumps(record,indent=2))
        os.replace(temp,marker)
    finally:
        temp.unlink(missing_ok=True)
    return record


def resolve_checkpoint(cache, config, requested=None):
    """Explicit selection, then the completed 03 run, then the legacy model."""
    cache=Path(cache)
    if requested is not None:
        return cache/Path(requested)
    marker=cache/'active_model.json'
    if marker.exists():
        record=json.loads(marker.read_text())
        if record['cache_build_id']!=config.get('build_id'):
            raise ValueError('Active model belongs to another cache generation; finish 03 or select CHECKPOINT_FILE explicitly')
        path=cache/record['checkpoint']
        if not path.is_file() or sha256(path.read_bytes()).hexdigest()!=record['sha256']:
            raise ValueError('Active weights changed since 03 finished; wait for training or select CHECKPOINT_FILE explicitly')
        return path
    return cache/'hierarchical_router_objectness_v1.pt'
