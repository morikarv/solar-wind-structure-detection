"""Fast native-minute shock baseline with independent, masked driver/subtype heads.

No legacy HSS target or decomposition cache is consumed. Every feature is
computed inside the last 300 past minutes. Test is not opened during training.
"""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from time import monotonic
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

try:
    from .shock_targets import EVENT_DEFINITION, shock_labels
    from .native_training import read_native_training, native_status
    from .physics_baseline import minute_features, RAW
    from .alfvenic_features import alfvenic_features
    from .physics_eda import physical_quantities
    from .continuous_data import read_continuous, atomic_json
    from .resumable_inference import atomic_parquet, file_digest
    from .decomposition_cache import function_signature
    from .tree_physics_experiment import save_joblib, natural_probabilities
    from .temporal_experiment import average_precision
except ImportError:
    from shock_targets import EVENT_DEFINITION, shock_labels
    from native_training import read_native_training, native_status
    from physics_baseline import minute_features, RAW
    from alfvenic_features import alfvenic_features
    from physics_eda import physical_quantities
    from continuous_data import read_continuous, atomic_json
    from resumable_inference import atomic_parquet, file_digest
    from decomposition_cache import function_signature
    from tree_physics_experiment import save_joblib, natural_probabilities
    from temporal_experiment import average_precision


def read_shock_training(iter_dir, shock_directory):
    root, folder = Path(iter_dir).resolve(), Path(shock_directory).resolve()
    plan = json.loads((folder/'plan.json').read_text())
    base = root/plan['base_native_directory']
    if file_digest(base/'plan.json') != plan['base_plan_sha256']:
        raise ValueError('Base native source plan changed')
    raw = read_native_training(base)
    status = native_status(folder)
    if len(status):
        raw = pd.concat([raw, read_native_training(folder)], ignore_index=True).sort_values('time')
    if raw.time.duplicated().any(): raise ValueError('Native source ranges overlap')
    return raw.reset_index(drop=True)


def training_endpoints(raw, catalog, begin, end, seed=42):
    """Rare train: five phases per shock and time-sampled no-recent-shock rows.

    Prior = union of 180-minute shock intervals / TRAIN calendar duration.
    It is explicitly a catalog-calendar proxy, not a measured exposure rate.
    Include pre-front and stale hard negatives only when no other recent shock.
    """
    begin, end = pd.Timestamp(begin), pd.Timestamp(end)
    events = catalog[catalog.event_time.between(begin,end)]
    positive_times = pd.DatetimeIndex([t.ceil('min')+pd.Timedelta(minutes=lag)
        for t in events.event_time for lag in [2,20,60,110,170]])
    hard = pd.DatetimeIndex([t.ceil('min')+pd.Timedelta(minutes=lag)
        for t in events.event_time for lag in [-1,181,300,600]])
    available = pd.DatetimeIndex(raw.time)
    grid = available[available.minute%10 == 0]
    candidate = grid.union(positive_times).union(hard).sort_values()
    candidate = candidate[(candidate >= begin)&(candidate <= end)]
    observed = raw.set_index('time')[RAW].notna().mean(1)
    quality = observed.rolling('300min', closed='right', min_periods=1).sum()/300
    candidate = candidate[quality.reindex(candidate).fillna(0).to_numpy() >= .5]
    labels = shock_labels(candidate, catalog)
    positive = labels.eventness.eq(1)&labels.observation_time.isin(positive_times)
    negative = labels.eventness.eq(0)
    intervals = sorted((max(t,begin), min(t+pd.Timedelta(minutes=180),end)) for t in events.event_time)
    union, cursor = 0., begin
    for a,b in intervals:
        union += max(0., (b-max(a,cursor)).total_seconds())
        cursor = max(cursor,b)
    prior = union/(end-begin).total_seconds()
    if not 0 < prior < 1: raise ValueError('Invalid shock prevalence')
    rng = np.random.default_rng(seed)
    desired = min(int(negative.sum()), int(round(positive.sum()*(1-prior)/prior)))
    forced = labels.index[negative&labels.observation_time.isin(hard)].to_numpy()
    pool = labels.index[negative&~labels.observation_time.isin(hard)].to_numpy()
    choose = rng.choice(pool, size=max(0,desired-len(forced)), replace=False)
    selected = np.concatenate([labels.index[positive].to_numpy(), forced, choose])
    meta = labels.loc[selected].sort_values('observation_time').reset_index(drop=True)
    # Clock-based held-out head evaluation, no windows of one driver structure
    # can appear on both sides. Detector is still fitted on all train examples.
    cut = begin+(end-begin)*.8
    group_times = events.assign(group=events.source_event_id.fillna(events.event_id)).groupby('group').event_time.max()
    heldout_groups = set(group_times[group_times >= cut].index)
    mapping = events.set_index('event_id').source_event_id.copy()
    mapping = mapping.where(mapping.notna(), pd.Series(mapping.index,index=mapping.index))
    meta['driver_group'] = meta.event_id.map(mapping)
    meta['head_holdout'] = meta.driver_group.isin(heldout_groups)
    audit = dict(event_definition=EVENT_DEFINITION, train_calendar_begin=str(begin), train_calendar_end=str(end),
        train_shocks=len(events), usable_positive_events=int(meta.loc[meta.eventness.eq(1),'event_id'].nunique()),
        usable_windows=len(meta), positive_windows=int(meta.eventness.sum()),
        background_windows=int(meta.eventness.eq(0).sum()),
        unknown_driver_positive_windows=int((meta.eventness.eq(1)&meta.coarse_id.eq(-1)).sum()),
        calendar_event_prior=prior, sampled_event_fraction=float(meta.eventness.mean()),
        frequency_interpretation='catalog 180-minute interval union / calendar time; catalog incompleteness and exposure not corrected',
        head_holdout_cut=str(cut), head_holdout_scope='driver and FF/FR heads only; not independent detector evaluation',
        known_driver_counts=meta[meta.eventness.eq(1)].coarse_label.value_counts().to_dict())
    return meta, audit


def full_features(raw, endpoints, progress=True):
    f, families = minute_features(raw, endpoints, progress=progress)
    a = alfvenic_features(raw, endpoints)
    f = pd.concat([f,a], axis=1)
    families.update({n:'alfvenic' for n in a})
    return f, families


def prepare_shock_features(iter_dir, shock_directory, progress=True):
    root, folder = Path(iter_dir).resolve(), Path(shock_directory).resolve()
    plan = json.loads((folder/'plan.json').read_text())
    holdout_path = root/'data/raw/wind_continuous_v3/plan.json'
    if file_digest(holdout_path) != plan['holdout_plan_sha256']:
        raise ValueError('Frozen held-out dates changed')
    identity = dict(plan_sha256=file_digest(folder/'plan.json'), catalog_sha256=file_digest(folder/'shock_catalog.parquet'),
        minute_features=function_signature(minute_features), physics=function_signature(physical_quantities),
        alfvenic=function_signature(alfvenic_features), endpoints=function_signature(training_endpoints),
        event_definition=EVENT_DEFINITION, quality_min=.5, seed=42, lookback_min=300, test_used=False)
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    output = root/'data/cache/shock_jump_v3'/key
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(identity, output/'feature_identity.json')
    paths = [output/x for x in ['train_meta.parquet','train_features.parquet','validation_features.parquet','families.json','train_audit.json']]
    if not all(p.exists() for p in paths):
        catalog = pd.read_parquet(folder/'shock_catalog.parquet')
        raw = read_shock_training(root, folder)
        meta, audit = training_endpoints(raw, catalog, plan['training_begin'],plan['training_end'])
        train, families = full_features(raw, meta.observation_time, progress)
        atomic_parquet(meta, paths[0]); atomic_parquet(train.reset_index(), paths[1])
        del raw, train
        block = json.loads(holdout_path.read_text())['splits']['validation']
        times = pd.date_range(block['start'], block['end'], freq='min', inclusive='left').tz_convert(None)
        raw = read_continuous(root/'data/raw/wind_continuous_v3','validation')
        val, schema = full_features(raw,times,progress)
        if schema != families: raise ValueError('Feature schema differs')
        atomic_parquet(val.reset_index(), paths[2]); atomic_json(families, paths[3]); atomic_json(audit, paths[4])
    return (pd.read_parquet(paths[0]),pd.read_parquet(paths[1]).set_index('time'),
        pd.read_parquet(paths[2]).set_index('time'),json.loads(paths[3].read_text()),output)


def _classifier(iterations, seed, small=False):
    return HistGradientBoostingClassifier(max_iter=iterations, learning_rate=.05,
        max_leaf_nodes=7 if small else 15, min_samples_leaf=3 if small else 15,
        l2_regularization=3. if small else 10., max_bins=64, class_weight='balanced',
        early_stopping=False, random_state=seed)


def _matrix(bundle, features):
    x = features[bundle['input_features']].to_numpy(np.float32).copy()
    x[:, ~np.asarray(bundle['supported'],bool)] = np.nan
    return x


def predict_shock_features(bundle, features):
    x = _matrix(bundle,features)
    event = natural_probabilities(bundle['detector'].predict_proba(x),[1-bundle['event_prior'],bundle['event_prior']])[:,1]
    kind = bundle['driver'].predict_proba(x)
    fine = bundle['SIR_subtype'].predict_proba(x)
    return pd.DataFrame(dict(observation_time=features.index, p_objectness=event,
        p_type_SIR_CIR=kind[:,0], p_type_CME_ICME=kind[:,1],
        lag_pred_min=np.clip(bundle['lag'].predict(x),0,180),
        p_SIR_FF=fine[:,0],p_SIR_FR=fine[:,1],history_fraction=features.history_fraction.to_numpy(),
        score_available=features.history_fraction.ge(.5).to_numpy()))


def _balanced_accuracy(y, predictions):
    return float(np.mean([(predictions[y == k] == k).mean() for k in np.unique(y)])) if len(y) else None


def train_shock_baselines(iter_dir, shock_directory, iterations=200, seed=42, progress=True, on_validation=None):
    root, source = Path(iter_dir).resolve(), Path(shock_directory).resolve()
    meta, train, val, families, output = prepare_shock_features(root,source,progress)
    catalog = pd.read_parquet(source/'shock_catalog.parquet')
    vm = shock_labels(val.index,catalog)
    protocol = dict(event_definition=EVENT_DEFINITION, iterations=iterations, validation_every=25,
        code_sha256=file_digest(__file__), feature_identity_sha256=file_digest(output/'feature_identity.json'),
        seed=seed, detector_selection='maximum validation objectness AP; head hyperparameters fixed',
        head_holdout='last 20% train calendar; group disjoint; detector sees all train',
        variants=['physics','physics_haar','physics_haar_alfvenic'], test_used=False)
    key = sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()[:12]
    experiment = output/f'boosting_{key}'
    experiment.mkdir(exist_ok=True); atomic_json(protocol,experiment/'protocol.json')
    audit = json.loads((output/'train_audit.json').read_text()); prior = audit['calendar_event_prior']
    records = []
    # Fixed regular time grid for inexpensive checkpoint selection; calibration
    # later sees every minute, including the complete natural background.
    grid = np.arange(0,len(vm),10)
    vy = vm.eventness.to_numpy()[grid]
    with threadpool_limits(limits=2):
        for variant in protocol['variants']:
            folder = experiment/variant; folder.mkdir(exist_ok=True)
            if (folder/'summary.json').exists():
                record = json.loads((folder/'summary.json').read_text())
                if record['checkpoint_sha256'] == file_digest(folder/'best.joblib'):
                    records.append(record); continue
            names = [n for n in train if families[n] in {'raw','physics'}
                or ('haar' in variant and families[n]=='haar') or ('alfvenic' in variant and families[n]=='alfvenic')]
            x, v = train[names].to_numpy(np.float32),val.iloc[grid][names].to_numpy(np.float32)
            supported = np.isfinite(x).any(0); x[:,~supported]=np.nan; v[:,~supported]=np.nan
            y = meta.eventness.to_numpy()
            latest = folder/'latest.joblib'; completed=0; history=[]; best=None; best_ap=-np.inf
            detector = _classifier(25,seed); detector.set_params(warm_start=True)
            if latest.exists():
                state = joblib.load(latest)
                detector,best,history=state['detector'],state['best'],state['history']
                completed=history[-1]['iteration'];best_ap=max(h['objectness_AP'] for h in history)
            started=monotonic()
            with tqdm(total=iterations,initial=completed,desc='Shock '+variant,unit='iteration',disable=not progress) as bar:
                for stop in list(range(completed+25,iterations,25))+([iterations] if completed < iterations else []):
                    detector.set_params(max_iter=stop); detector.fit(x,y)
                    p=natural_probabilities(detector.predict_proba(v),[1-prior,prior])[:,1]
                    ap=average_precision(vy,p)
                    pt=natural_probabilities(detector.predict_proba(x),[1-prior,prior])[:,1]
                    eps=1e-12
                    row=dict(iteration=stop,objectness_AP=ap,
                        train_loss=float(-(y*np.log(pt+eps)+(1-y)*np.log(1-pt+eps)).mean()),
                        val_loss=float(-(vy*np.log(p+eps)+(1-vy)*np.log(1-p+eps)).mean()))
                    history.append(row)
                    if ap > best_ap: best_ap,best=ap,deepcopy(detector)
                    save_joblib(dict(detector=detector,best=best,history=history),latest)
                    pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
                    if on_validation is not None: on_validation(variant,pd.DataFrame(history))
                    bar.update(stop-bar.n);bar.set_postfix(AP=f'{ap:.3f}')
            known=meta.coarse_id.isin([1,2]).to_numpy()&(y==1)
            holdout=meta.head_holdout.to_numpy();fit=known&~holdout;test=known&holdout
            if set(meta.loc[fit,'coarse_id']) != {1,2}: raise ValueError('Both driver classes needed in train')
            driver=_classifier(100,seed,True).fit(x[fit],meta.coarse_id.to_numpy()[fit])
            si=fit&meta.coarse_id.eq(1).to_numpy()&meta.fine_id.ge(0).to_numpy()
            if set(meta.loc[si,'fine_id']) != {0,1}: raise ValueError('Both SIR FF/FR classes needed in train')
            fine=_classifier(100,seed,True).fit(x[si],meta.fine_id.to_numpy()[si])
            lag=HistGradientBoostingRegressor(loss='absolute_error',max_iter=150,learning_rate=.05,
                max_leaf_nodes=7,min_samples_leaf=5,l2_regularization=3,early_stopping=False,random_state=seed)
            lag.fit(x[y==1],meta.loc[y==1,'lag_s'].to_numpy()/60)
            bundle=dict(architecture='native_shock_physics_boosting_v1',event_definition=EVENT_DEFINITION,
                detector=best,driver=driver,SIR_subtype=fine,lag=lag,event_prior=prior,
                input_features=names,supported=supported.tolist(),feature_families=families,
                feature_signatures=dict(minute=function_signature(minute_features),alfvenic=function_signature(alfvenic_features),
                                        physics=function_signature(physical_quantities)),
                fine_schema={'SIR_CIR':['FF','FR'],'CME_ICME':[]},parent_labels={1:'SIR_CIR',2:'CME_ICME'},
                lookback_min=300,horizon_min=180,plan_directory=str(source.relative_to(root)),
                catalog_sha256=file_digest(source/'shock_catalog.parquet'),protocol=protocol)
            save_joblib(bundle,folder/'best.joblib')
            scores=predict_shock_features(bundle,val);scores['checkpoint_sha256']=file_digest(folder/'best.joblib')
            atomic_parquet(scores,folder/'validation_minute_scores.parquet')
            driver_pred=driver.predict(x[test]) if test.any() else np.array([])
            fine_test=test&meta.coarse_id.eq(1).to_numpy()&meta.fine_id.ge(0).to_numpy()
            fine_pred=fine.predict(x[fine_test]) if fine_test.any() else np.array([])
            head=meta.loc[test].copy();head['predicted_driver']=driver_pred
            head['predicted_subtype']=-1
            head.loc[fine_test[test],'predicted_subtype']=fine_pred
            atomic_parquet(head,folder/'head_holdout_predictions.parquet')
            pos=vm.eventness.eq(1).to_numpy()
            record=dict(variant=variant,best_iteration=best.n_iter_,objectness_AP=best_ap,
                runtime_seconds=monotonic()-started,checkpoint_sha256=file_digest(folder/'best.joblib'),
                validation_lag_MAE_min=float(abs(scores.lag_pred_min.to_numpy()[pos]-vm.lag_s.to_numpy()[pos]/60).mean()),
                head_holdout_driver_windows=int(test.sum()),head_holdout_driver_events=int(meta.loc[test,'event_id'].nunique()),
                head_holdout_driver_accuracy=float((driver_pred==meta.coarse_id.to_numpy()[test]).mean()) if test.any() else None,
                head_holdout_driver_balanced_accuracy=_balanced_accuracy(meta.coarse_id.to_numpy()[test],driver_pred),
                head_holdout_SIR_subtype_windows=int(fine_test.sum()),
                head_holdout_SIR_subtype_events=int(meta.loc[fine_test,'event_id'].nunique()),
                head_holdout_SIR_subtype_accuracy=float((fine_pred==meta.fine_id.to_numpy()[fine_test]).mean()) if fine_test.any() else None,
                head_holdout_SIR_subtype_balanced_accuracy=_balanced_accuracy(meta.fine_id.to_numpy()[fine_test],fine_pred))
            atomic_json(record,folder/'summary.json');records.append(record)
            pd.DataFrame(records).to_csv(experiment/'comparison.csv',index=False)
    return pd.DataFrame(records),experiment
