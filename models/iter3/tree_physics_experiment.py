"""Fast tabular control with joint rare-event probabilities and physical EDA.

No random validation split: the fixed chronological validation is scored after
each boosting block. Test is never read or used for model selection here.
"""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from time import monotonic
import json
import os
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

try:
    from .native_physics_experiment import prepare_native_features
    from .native_training import read_native_training
    from .physics_baseline import MAPPING
    from .physics_eda import physical_quantities
    from .alfvenic_features import alfvenic_features
    from .continuous_data import read_continuous, atomic_json
    from .resumable_inference import atomic_parquet, file_digest
    from .decomposition_cache import function_signature
    from .temporal_experiment import average_precision
except ImportError:
    from native_physics_experiment import prepare_native_features
    from native_training import read_native_training
    from physics_baseline import MAPPING
    from physics_eda import physical_quantities
    from alfvenic_features import alfvenic_features
    from continuous_data import read_continuous, atomic_json
    from resumable_inference import atomic_parquet, file_digest
    from decomposition_cache import function_signature
    from temporal_experiment import average_precision


def save_joblib(value, path):
    path = Path(path)
    temp = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        joblib.dump(value, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def natural_probabilities(fitted, natural_prior, fitted_prior=None):
    fitted = np.asarray(fitted, float)
    target = np.asarray(natural_prior, float)
    source = np.full(len(target), 1/len(target)) if fitted_prior is None else np.asarray(fitted_prior, float)
    values = fitted*(target/source)
    return values/np.maximum(values.sum(1, keepdims=True), 1e-300)


def typed_metrics(y, joint):
    result = {name+'_AP':average_precision(y == label, joint[:, label])
              for name, label in [('SIR_CIR',1), ('CME_ICME',2)]}
    result['macro_typed_AP'] = float(np.mean([result['SIR_CIR_AP'], result['CME_ICME_AP']]))
    result['objectness_AP'] = average_precision(y > 0, joint[:, 1:].sum(1))
    result['val_loss'] = float(-np.log(np.maximum(1e-15, joint[np.arange(len(y)), y])).mean())
    return result


def tree_predictions(bundle, features, times):
    x = features[bundle['input_features']].to_numpy(np.float32).copy()
    x[:, ~np.asarray(bundle['supported'], bool)] = np.nan
    joint = natural_probabilities(bundle['classifier'].predict_proba(x), bundle['natural_prior'])
    event = joint[:, 1:].sum(1)
    conditional = joint[:, 1:]/np.maximum(event[:, None], 1e-300)
    classes = conditional.argmax(1)+1
    lag = np.empty(len(x), np.float32)
    for label in [1, 2]:
        where = classes == label
        if where.any(): lag[where] = np.clip(bundle['lag_models'][label].predict(x[where]), 0, 180)
    return pd.DataFrame(dict(observation_time=pd.to_datetime(times).to_numpy(), p_objectness=event,
        p_type_SIR_CIR=conditional[:, 0], p_type_CME_ICME=conditional[:, 1], lag_pred_min=lag))


def run_tree_physics(iter_dir, native_directory, iterations=200, seed=42, progress=True):
    root = Path(iter_dir)
    cfg, tm, vm, train, validation, aux, families, plan, output = prepare_native_features(root, native_directory, progress)
    fkey = function_signature(alfvenic_features)[:12]
    alfven_dir = output/f'alfvenic_{fkey}'
    alfven_dir.mkdir(exist_ok=True)
    tr_path, val_path = alfven_dir/'train.parquet', alfven_dir/'validation.parquet'
    if not tr_path.exists() or not val_path.exists():
        raw = read_native_training(native_directory)
        af = alfvenic_features(raw, tm.observation_time)
        atomic_parquet(af.reset_index(), tr_path)
        del raw, af
        raw = read_continuous(root/'data/raw/wind_continuous_v3', 'validation')
        af = alfvenic_features(raw, validation.index)
        atomic_parquet(af.reset_index(), val_path)
        del raw, af
    af_train, af_val = pd.read_parquet(tr_path).set_index('time'), pd.read_parquet(val_path).set_index('time')
    identity = dict(iterations=iterations, validation_every=20, learning_rate=.05, max_leaf_nodes=15,
        min_samples_leaf=20, l2_regularization=10., max_bins=64, early_stopping=False,
        class_weight='balanced', posterior_correction='three-class train prior', seed=seed,
        sklearn_version=sklearn.__version__, code_sha256=file_digest(__file__),
        alfvenic_signature=function_signature(alfvenic_features), test_used=False,
        selection='maximum macro AP of joint SIR/ICME scores on fixed natural validation',
        variants=['physics','physics_haar','physics_haar_alfvenic'])
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    experiment = output/f'trees_{key}'
    experiment.mkdir(exist_ok=True)
    atomic_json(identity, experiment/'identity.json')
    good = train.history_fraction.ge(.5).to_numpy()
    tm, train, af_train = tm.loc[good].reset_index(drop=True), train.loc[good], af_train.loc[good]
    validation_all = pd.concat([validation, af_val], axis=1)
    train_all = pd.concat([train, af_train], axis=1)
    val_grid = validation_all.reindex(pd.DatetimeIndex(vm.observation_time))
    y, vy = tm.coarse_label.map(MAPPING).to_numpy(), vm.coarse_label.map(MAPPING).to_numpy()
    prior = np.bincount(y, minlength=3)/len(y)
    records = []
    with threadpool_limits(limits=2):
        for variant in identity['variants']:
            folder = experiment/variant
            folder.mkdir(exist_ok=True)
            checkpoint = folder/'best.joblib'
            if (folder/'summary.json').exists() and checkpoint.exists():
                record = json.loads((folder/'summary.json').read_text())
                if record['checkpoint_sha256'] == file_digest(checkpoint):
                    records.append(record); continue
            allowed = {'raw', 'physics'} | ({'haar'} if 'haar' in variant else set())
            names = [name for name in train if families[name] in allowed]
            if 'alfvenic' in variant: names += af_train.columns.tolist()
            x, v = train_all[names].to_numpy(np.float32), val_grid[names].to_numpy(np.float32)
            supported = np.isfinite(x).any(0)
            x[:, ~supported] = np.nan; v[:, ~supported] = np.nan
            latest = folder/'latest_classifier.joblib'
            if latest.exists():
                saved = joblib.load(latest)
                classifier, best_classifier, history = saved['classifier'], saved['best_classifier'], saved['history']
                best_metric = max(row['macro_typed_AP'] for row in history)
                completed = history[-1]['iteration']
            else:
                classifier = HistGradientBoostingClassifier(max_iter=20, learning_rate=.05, max_leaf_nodes=15,
                    min_samples_leaf=20, l2_regularization=10., max_bins=64, early_stopping=False,
                    class_weight='balanced', warm_start=True, random_state=seed)
                best_classifier, best_metric, completed, history = None, -np.inf, 0, []
            started = monotonic()
            with tqdm(total=iterations, initial=completed, desc='Trees: '+variant, unit='iteration', disable=not progress) as bar:
                for stop in range(completed+20, iterations+1, 20):
                    classifier.set_params(max_iter=stop)
                    classifier.fit(x, y)
                    p = natural_probabilities(classifier.predict_proba(v), prior)
                    metrics = typed_metrics(vy, p)
                    train_prob = natural_probabilities(classifier.predict_proba(x), prior)
                    train_loss = float(-np.log(np.maximum(1e-15, train_prob[np.arange(len(y)), y])).mean())
                    history.append(dict(iteration=stop, train_loss=train_loss, **metrics))
                    if metrics['macro_typed_AP'] > best_metric:
                        best_metric, best_classifier = metrics['macro_typed_AP'], deepcopy(classifier)
                    save_joblib(dict(classifier=classifier, best_classifier=best_classifier, history=history), latest)
                    pd.DataFrame(history).to_csv(folder/'history.csv', index=False)
                    bar.update(20); bar.set_postfix(macro_AP=f'{metrics["macro_typed_AP"]:.3f}')
            lag_models = {}
            for label in [1, 2]:
                positive = y == label
                lag_models[label] = HistGradientBoostingRegressor(loss='absolute_error', max_iter=100,
                    max_leaf_nodes=15, learning_rate=.05, min_samples_leaf=10, l2_regularization=1.,
                    early_stopping=False, random_state=seed).fit(x[positive], tm.loc[positive, 'lag_s'].to_numpy()/60)
            bundle = dict(architecture='native_hist_physics_v1', classifier=best_classifier, lag_models=lag_models,
                input_features=names, supported=supported.tolist(), natural_prior=prior.tolist(),
                fitted_prior=[1/3]*3, sklearn_version=sklearn.__version__, target_semantics='onset_within_last_180min',
                feature_families=families, uses_alfvenic='alfvenic' in variant, training_protocol=identity,
                cache_build_id=cfg['build_id'], fine_schema={'SIR_CIR':['FF','FR'], 'CME_ICME':[]},
                auxiliary_scope='separate SIR subtree from 09; own shock clock, weak labels')
            save_joblib(bundle, checkpoint)
            scores = tree_predictions(bundle, validation_all, validation_all.index)
            scores['history_fraction'] = validation.history_fraction.to_numpy()
            scores['score_available'] = scores.history_fraction.ge(.5)
            scores['checkpoint_sha256'] = file_digest(checkpoint)
            atomic_parquet(scores, folder/'validation_minute_scores.parquet')
            grid = tree_predictions(bundle, val_grid, vm.observation_time)
            joint = natural_probabilities(best_classifier.predict_proba(v), prior)
            metrics = typed_metrics(vy, joint)
            positive = vy > 0
            predicted = grid[['p_type_SIR_CIR','p_type_CME_ICME']].to_numpy().argmax(1)+1
            record = dict(variant=variant, best_iteration=best_classifier.n_iter_, runtime_seconds=monotonic()-started,
                checkpoint_sha256=file_digest(checkpoint), positive_type_accuracy=float((predicted[positive]==vy[positive]).mean()),
                positive_lag_MAE_min=float(abs(grid.lag_pred_min.to_numpy()[positive]-vm.lag_s.to_numpy()[positive]/60).mean()),
                **metrics)
            for name, label in [('SIR_CIR',1), ('CME_ICME',2)]:
                record[name+'_type_accuracy'] = float((predicted[vy == label] == label).mean())
            atomic_json(record, folder/'summary.json')
            records.append(record)
            pd.DataFrame(records).to_csv(experiment/'comparison.csv', index=False)
    pd.DataFrame(records).to_csv(experiment/'comparison.csv', index=False)
    return pd.DataFrame(records), experiment
