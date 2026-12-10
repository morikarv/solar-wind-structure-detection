"""Iteration-based training, validation checkpoints and an in-cell loss plot."""
from contextlib import nullcontext
from pathlib import Path
from time import monotonic
from uuid import uuid4
import os
import random

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
try:
    from .loss_aggregation import LossAccumulator
except ImportError:
    from loss_aggregation import LossAccumulator


METRICS = ('loss', 'objectness', 'classification', 'lag_scaled', 'fine', 'router')


def _atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        torch.save(value, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _save_history(history, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        pd.DataFrame(history, columns=['step', *[f'{s}_{m}' for s in ('train', 'val') for m in METRICS]]).to_csv(temp, index=False)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _rng_state():
    np_state = np.random.get_state()
    return dict(torch=torch.get_rng_state(), python=random.getstate(),
                numpy=[np_state[0], np_state[1].tolist(), *np_state[2:]])


def _restore_rng(state):
    torch.set_rng_state(state['torch'].cpu())
    random.setstate(state['python'])
    name, keys, position, has_gauss, cached_gauss = state['numpy']
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gauss))


def _batch_loss(model, batch, loss_fn, device, training):
    batch = tuple(value.to(device) for value in batch)
    with nullcontext() if training else torch.no_grad():
        loss, parts = loss_fn(model(batch[0]), batch, training)
    values = np.asarray([loss.detach().item(), *[part.detach().item() for part in parts]])
    if values.shape != (len(METRICS),) or not np.isfinite(values).all():
        raise ValueError('Expected finite total loss and five loss components')
    return loss, values, len(batch[0]), getattr(parts,'statistics',None)


def evaluate_loss(model, loader, loss_fn, device='cpu', on_batch=None):
    """Full validation, with no optimizer updates or training prior correction."""
    training = model.training
    model.eval()
    accumulator = LossAccumulator()
    try:
        for index, batch in enumerate(loader, 1):
            _, values, size, statistics = _batch_loss(model, batch, loss_fn, device, False)
            accumulator.update(values,size,statistics)
            if on_batch is not None:
                on_batch(index, len(loader))
    finally:
        model.train(training)
    if not accumulator.examples:
        raise ValueError('Empty validation loader')
    return accumulator.values()


class LiveLossPlot:
    """Update one display handle; leave the tqdm output intact."""
    def __init__(self, max_steps):
        import matplotlib.pyplot as plt
        from IPython.display import display

        self.figure, self.ax = plt.subplots(figsize=(9, 4))
        self.train, = self.ax.plot([], [], '.-', label='Train: interval mean')
        self.validation, = self.ax.plot([], [], '.-', label='Validation: full cache')
        self.ax.set(xlabel='Optimizer step', ylabel='Loss', xlim=(0, max_steps),
                    title='Training / validation loss')
        self.ax.grid(alpha=.25)
        self.ax.legend()
        self.figure.tight_layout()
        self.handle = display(self.figure, display_id=True)
        plt.close(self.figure)  # avoid a second automatic inline rendering

    def __call__(self, history):
        steps = [row['step'] for row in history]
        self.train.set_data(steps, [row['train_loss'] for row in history])
        self.validation.set_data(steps, [row['val_loss'] for row in history])
        self.ax.relim()
        self.ax.autoscale_view(scalex=False)
        if self.handle is not None:
            self.handle.update(self.figure)


def train_steps(model, optimizer, train_loader, val_loader, loss_fn, *, max_steps,
                validate_every=500, checkpoint_path, checkpoint_metadata,
                latest_path=None, history_path=None, resume=False, device='cpu',
                on_validation=None, progress=True, grad_clip=1.):
    """One step = one optimizer update; cycle/re-shuffle the loader as needed.

    Conditional task metrics use positive/known-label counts, independent of
    batch ordering. Train metrics cover the interval since last validation.
    Validate at multiples of validate_every and at the final requested step.
    The best inference checkpoint and the latest resumable state are separate.
    Resume restores optimizer, step, history, pending averages and RNG states;
    data loading starts a new shuffled pass (not the previous batch order).
    """
    for name, value in [('max_steps', max_steps), ('validate_every', validate_every)]:
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    if not len(train_loader) or not len(val_loader):
        raise ValueError('Training and validation loaders must be nonempty')
    checkpoint_path = Path(checkpoint_path)
    latest_path = Path(latest_path) if latest_path is not None else checkpoint_path.with_suffix('.last.pt')
    history_path = Path(history_path) if history_path is not None else checkpoint_path.with_suffix('.history.csv')
    if len({checkpoint_path.resolve(), latest_path.resolve(), history_path.resolve()}) != 3:
        raise ValueError('Best, latest and history paths must differ')
    step, best_step, best_val, history = 0, None, float('inf'), []
    accumulator = LossAccumulator()
    best_state = None
    sampler = train_loader.batch_sampler
    sampler_state = sampler.state_dict() if hasattr(sampler,'state_dict') else None
    run_id = uuid4().hex
    settings = dict(validate_every=validate_every, batch_size=train_loader.batch_size,
                    train_examples=len(train_loader.dataset), validation_examples=len(val_loader.dataset),
                    sampler_signature=getattr(sampler,'signature',None))
    if resume:
        if not latest_path.is_file():
            raise FileNotFoundError(f'No resumable checkpoint: {latest_path}')
        saved = torch.load(latest_path, map_location=device, weights_only=True)
        if saved.get('training_format') != 'step_training_v2':
            raise ValueError('Loss aggregation changed: start a new experiment; legacy checkpoints remain available for inference')
        if any(saved.get(key) != value for key, value in checkpoint_metadata.items()):
            raise ValueError('Training checkpoint metadata differs from the current cache/model')
        if saved['training_settings'] != settings:
            raise ValueError('Validation cadence, batch size or dataset size changed on resume')
        step = int(saved['step'])
        if step > max_steps:
            raise ValueError('max_steps is smaller than the saved step')
        best_step, best_val, history = saved['best_step'], saved['best_val_loss'], saved['history']
        run_id = saved['training_run_id']
        best_state = saved.get('best_state_dict')
        if best_step is not None and best_state is None:
            raise ValueError('Resumable checkpoint has no best model snapshot')
        model.load_state_dict(saved['state_dict'])
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        accumulator = LossAccumulator(saved['pending_loss_statistics'])
        sampler_state = saved.get('sampler_state')
        if sampler_state is not None:
            sampler.load_state_dict(sampler_state)
        _restore_rng(saved['rng_state'])
    if on_validation is not None and history:
        on_validation(history)

    def save_latest():
        _atomic_save(dict(checkpoint_metadata, state_dict=model.state_dict(),
            training_format='step_training_v2', training_run_id=run_id,
            step=step, max_steps=max_steps, best_step=best_step, best_val_loss=best_val,
            training_settings=settings, optimizer_state_dict=optimizer.state_dict(),
            history=history, pending_loss_statistics=accumulator.state_dict(),
            pending_train_total=accumulator.legacy_total.tolist(),pending_train_examples=accumulator.examples,
            best_state_dict=best_state,sampler_state=sampler_state,
            rng_state=_rng_state()), latest_path)
        _save_history(history, history_path)

    interrupted = False
    with tqdm(total=max_steps, initial=step, desc='Training', unit='step',
              dynamic_ncols=True, disable=not progress) as bar:
        def validate():
            nonlocal accumulator, best_val, best_step, best_state
            if not accumulator.examples:
                raise ValueError('No training interval to validate')
            tr = accumulator.values()
            last_refresh = 0.
            def validation_progress(index, count):
                nonlocal last_refresh
                now = monotonic()
                if now - last_refresh >= .5 or index == count:
                    bar.set_postfix(train=f'{tr[0]:.4f}', phase=f'val {index}/{count}')
                    last_refresh = now
            va = evaluate_loss(model, val_loader, loss_fn, device, validation_progress)
            record = dict(step=step, **{f'train_{k}':float(v) for k,v in zip(METRICS,tr)},
                          **{f'val_{k}':float(v) for k,v in zip(METRICS,va)})
            if va[0] < best_val:
                # Save before committing the history point, so interrupted writes
                # can retry this validation without treating it as completed.
                _atomic_save(dict(checkpoint_metadata, state_dict=model.state_dict(),
                    training_run_id=run_id, step=step, best_step=step, best_val_loss=float(va[0])), checkpoint_path)
                best_val, best_step = float(va[0]), step
                best_state = {key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
            history.append(record)
            accumulator = LossAccumulator()
            save_latest()
            bar.set_postfix(train=f'{tr[0]:.4f}', val=f'{va[0]:.4f}', best=best_step, phase='train')
            if on_validation is not None:
                on_validation(history)

        try:
            last_validation = history[-1]['step'] if history else 0
            # An interruption during validation leaves the completed train
            # interval pending; finish it before the next optimizer update.
            if step > last_validation and (step % validate_every == 0 or step == max_steps):
                validate()
            iterator = iter(train_loader)
            while step < max_steps:
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(train_loader)
                    batch = next(iterator)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss, values, size, statistics = _batch_loss(model, batch, loss_fn, device, True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                step += 1
                accumulator.update(values,size,statistics)
                if hasattr(sampler,'state_dict'):
                    sampler_state = sampler.state_dict()
                bar.set_postfix(train=f'{accumulator.values()[0]:.4f}',
                    val=f'{history[-1]["val_loss"]:.4f}' if history else '—', phase='train', refresh=False)
                bar.update(1)
                if step % validate_every == 0 or step == max_steps:
                    validate()
        except KeyboardInterrupt:
            interrupted = True
        finally:
            save_latest()
    # Latest state stays at the final optimizer step; inference uses the best.
    if best_step is not None:
        model.load_state_dict(best_state)
        _atomic_save(dict(checkpoint_metadata,state_dict=best_state,training_run_id=run_id,
            step=best_step,best_step=best_step,best_val_loss=best_val),checkpoint_path)
    model.eval()
    return dict(step=step, best_step=best_step, best_val_loss=best_val,
                history=history, interrupted=interrupted, latest_path=latest_path)
