"""Jittered rare-shock training and a causal front-aligned physical branch.

The old disclosed test is never opened. Head selection uses group folds inside
early train; the last 20% train calendar remains a head development holdout.
"""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from time import monotonic
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

try:
    from .shock_targets import EVENT_DEFINITION,shock_labels
    from .shock_baseline import read_shock_training,full_features
    from .shock_front_features import front_features
    from .physics_baseline import RAW,minute_features
    from .physics_eda import physical_quantities
    from .alfvenic_features import alfvenic_features
    from .continuous_data import read_continuous,atomic_json
    from .resumable_inference import atomic_parquet,file_digest
    from .decomposition_cache import function_signature
    from .tree_physics_experiment import natural_probabilities,save_joblib
    from .temporal_experiment import average_precision
except ImportError:
    from shock_targets import EVENT_DEFINITION,shock_labels
    from shock_baseline import read_shock_training,full_features
    from shock_front_features import front_features
    from physics_baseline import RAW,minute_features
    from physics_eda import physical_quantities
    from alfvenic_features import alfvenic_features
    from continuous_data import read_continuous,atomic_json
    from resumable_inference import atomic_parquet,file_digest
    from decomposition_cache import function_signature
    from tree_physics_experiment import natural_probabilities,save_joblib
    from temporal_experiment import average_precision


def jitter_metadata(raw,catalog,audit,seed=42,positive_per_event=8,review=None):
    begin,end=pd.Timestamp(audit['train_calendar_begin']),pd.Timestamp(audit['train_calendar_end'])
    c=catalog[catalog.event_time.between(begin,end)].copy()
    rng=np.random.default_rng(seed)
    edges=np.linspace(0,180,positive_per_event+1,dtype=int)
    positive_times=pd.DatetimeIndex([t.ceil('min')+pd.Timedelta(minutes=int(rng.integers(a,b)))
        for t in c.event_time for a,b in zip(edges[:-1],edges[1:])])
    hard=pd.DatetimeIndex([t.ceil('min')+pd.Timedelta(minutes=m) for t in c.event_time for m in [-1,181,300,600]])
    available=pd.DatetimeIndex(raw.time)
    # pandas Index.union preserves multiplicity when one input has duplicates;
    # nearby fronts can legitimately propose the same forecast minute.
    times=available[available.minute%5==0].union(positive_times).union(hard).drop_duplicates().sort_values()
    times=times[(times>=begin)&(times<=end)]
    quality=raw.set_index('time')[RAW].notna().mean(1).rolling('300min',min_periods=1,closed='right').sum()/300
    times=times[quality.reindex(times).fillna(0).to_numpy()>=.5]
    if review is not None and len(review):
        available=np.ones(len(times),bool)
        for t in pd.to_datetime(review.shock_time,utc=True).dt.tz_convert(None):
            available&=~((times>=t-pd.Timedelta(minutes=30))&(times<=t+pd.Timedelta(minutes=210)))
        times=times[available]
    meta=shock_labels(times,catalog)
    yes=meta.eventness.eq(1)&meta.observation_time.isin(positive_times)
    no=meta.eventness.eq(0)
    # Recompute from the actual catalog version, rather than carrying the old
    # IP-only prior into a union with additional independently listed fronts.
    duration=0.;cursor=begin
    for t in c.event_time.sort_values():
        a,b=max(t,begin),min(t+pd.Timedelta(minutes=180),end)
        duration+=max(0.,(b-max(a,cursor)).total_seconds());cursor=max(cursor,b)
    prior=duration/(end-begin).total_seconds()
    count=min(int(no.sum()),int(round(yes.sum()*(1-prior)/prior)))
    forced=meta.index[no&meta.observation_time.isin(hard)].to_numpy()
    pool=meta.index[no&~meta.observation_time.isin(hard)].to_numpy()
    choose=rng.choice(pool,size=max(0,count-len(forced)),replace=False)
    selected=np.concatenate([meta.index[yes].to_numpy(),forced,choose])
    meta=meta.loc[selected].sort_values('observation_time').reset_index(drop=True)
    mapping=c.set_index('event_id').source_event_id.copy()
    mapping=mapping.where(mapping.notna(),pd.Series(mapping.index,index=mapping.index))
    meta['driver_group']=meta.event_id.map(mapping)
    groups=c.assign(group=c.event_id.map(mapping)).groupby('group').event_time.max()
    heldout=set(groups[groups>=pd.Timestamp(audit['head_holdout_cut'])].index)
    meta['head_holdout']=meta.driver_group.isin(heldout)
    # Direction is known for ALL catalog shocks, even when driver is unknown.
    modes=catalog.set_index('event_id').shock_type
    meta['shock_type']=meta.event_id.map(modes).fillna('NONE')
    meta['shock_type_id']=meta.shock_type.map({'NONE':0,'FF':1,'FR':2}).fillna(3).astype(int)
    if not meta.loc[meta.eventness.eq(0),'shock_type_id'].eq(0).all():raise AssertionError('Background direction leak')
    report=dict(positive_per_event=positive_per_event,seed=seed,train_windows=len(meta),
        positive_windows=int(meta.eventness.sum()),background_windows=int(meta.eventness.eq(0).sum()),
        usable_shocks=int(meta.loc[meta.eventness.eq(1),'event_id'].nunique()),
        known_driver_positive_windows=int(meta.coarse_id.isin([1,2]).sum()),
        calendar_event_prior=prior,sampled_event_fraction=float(meta.eventness.mean()),
        lag_min=float(meta.loc[meta.eventness.eq(1),'lag_s'].min()/60),
        lag_max=float(meta.loc[meta.eventness.eq(1),'lag_s'].max()/60),
        distinct_positive_lag_minutes=int(np.floor(meta.loc[meta.eventness.eq(1),'lag_s']/60).nunique()),
        head_holdout_cut=audit['head_holdout_cut'])
    return meta,report


def feature_contract():
    return dict(minute=function_signature(minute_features),physics=function_signature(physical_quantities),
        alfvenic=function_signature(alfvenic_features),front_code_sha256=file_digest(Path(__file__).with_name('shock_front_features.py')),
        raw_columns=RAW,lookback_min=300)


def expanded_features(raw,times,progress=False):
    base,_=full_features(raw,times,progress)
    front=front_features(raw,times)
    return pd.concat([base,front],axis=1)


def prepare_front_features(iter_dir,shock_directory,base_feature_directory,blind_directory,progress=True):
    root,source,base,blind=map(lambda p:Path(p).resolve(),[iter_dir,shock_directory,base_feature_directory,blind_directory])
    source_plan=json.loads((source/'plan.json').read_text())
    identity=dict(event_definition=source_plan.get('event_definition',EVENT_DEFINITION),source_plan_sha256=file_digest(source/'plan.json'),
        catalog_sha256=file_digest(source/'shock_catalog.parquet'),base_audit_sha256=file_digest(base/'train_audit.json'),
        feature_contract=feature_contract(),metadata_signature=function_signature(jitter_metadata),
        positive_per_event=8,seed=42,blind_dates_sha256=file_digest(blind/'plan.json'),test_used=False)
    key=sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    out=root/'data/cache/shock_front_v3'/key;out.mkdir(parents=True,exist_ok=True)
    atomic_json(identity,out/'feature_identity.json')
    meta_path,train_path,val_path=[out/n for n in ['train_meta.parquet','train_features.parquet','validation_features.parquet']]
    catalog=pd.read_parquet(source/'shock_catalog.parquet')
    if not (meta_path.exists() and train_path.exists() and (out/'sampling.json').exists()):
        if 'previous_shock_directory' in source_plan:
            try:from .shock_union_training import read_union_training
            except ImportError:from shock_union_training import read_union_training
            raw=read_union_training(root,source)
        else:raw=read_shock_training(root,source)
        review=pd.read_parquet(source/'requires_review.parquet') if (source/'requires_review.parquet').exists() else None
        meta,report=jitter_metadata(raw,catalog,json.loads((base/'train_audit.json').read_text()),review=review)
        f=expanded_features(raw,meta.observation_time,progress)
        atomic_parquet(meta,meta_path);atomic_parquet(f.reset_index(),train_path);atomic_json(report,out/'sampling.json')
        del raw,f
    if not val_path.exists():
        raw=read_continuous(root/'data/raw/wind_continuous_v3','validation')
        dates=json.loads((root/'data/raw/wind_continuous_v3/plan.json').read_text())['splits']['validation']
        times=pd.date_range(dates['start'],dates['end'],freq='min',inclusive='left').tz_convert(None)
        f=expanded_features(raw,times,progress)
        atomic_parquet(f.reset_index(),val_path)
    return pd.read_parquet(meta_path),pd.read_parquet(train_path).set_index('time'),pd.read_parquet(val_path).set_index('time'),out


def head_features(features,include_front=True):
    """A small physical representation; no GSE orientation/coverage shortcuts."""
    result={}
    for name in ['B','V','Np','Tp','Pdyn_nPa','beta_p','VA_kms','entropy_proxy']:
        for span in [5,60,300]:
            key=f'{name}:mean_{span}'
            a=features[key].astype(float)
            result[key]=a/100 if name=='V' else (a if name=='entropy_proxy' else np.log(a.where(a>0)))
        mean=features[f'{name}:mean_300'].abs().clip(lower=1e-5)
        result[f'{name}:relative_std_300']=features[f'{name}:std_300']/mean
    for name in features:
        if name.startswith('alfven_') and any(name.endswith(':'+s) for s in ['abs_sigma_c','sigma_r','magnetic_compressibility']):
            result[name]=features[name]
        if ':haar_at_peak_' in name or name.startswith('haar_peak_'):
            result[name]=features[name]
        if include_front and name.startswith('front_') and 'coverage' not in name:
            result[name]=features[name]
    return pd.DataFrame(result,index=features.index).replace([np.inf,-np.inf],np.nan)


def _event_weights(meta):
    n=meta.groupby('event_id').event_id.transform('size').to_numpy(float)
    return (1/n)/(1/n).mean()


def _head_candidates(seed):
    impute=lambda:SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
    result={f'logistic_C{c}':make_pipeline(impute(),StandardScaler(),LogisticRegression(
        C=c,class_weight='balanced',max_iter=1000,random_state=seed)) for c in [.03,.3]}
    result.update({f'shallow_trees_{n}':HistGradientBoostingClassifier(max_iter=n,max_leaf_nodes=3,
        min_samples_leaf=15,l2_regularization=10,learning_rate=.05,early_stopping=False,
        class_weight='balanced',random_state=seed) for n in [25,75]})
    return result


def _fit_head(model,x,y,weights):
    if hasattr(model,'named_steps'):
        return model.fit(x,y,logisticregression__sample_weight=weights)
    return model.fit(x,y,sample_weight=weights)


def select_driver_head(features,meta,output,seed=42):
    """Select only inside pre-cutoff known-driver train, never on head holdout."""
    output=Path(output)
    good=meta.coarse_id.isin([1,2])&~meta.head_holdout
    tr=meta.loc[good].reset_index(drop=True)
    x=features.loc[good.to_numpy()].to_numpy(np.float32)
    y=tr.coarse_id.to_numpy();groups=tr.driver_group.to_numpy()
    folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=seed).split(x,y,groups))
    report=[];candidates=_head_candidates(seed)
    for name,prototype in candidates.items():
        probabilities=np.zeros((len(x),2))
        for fit,held in folds:
            assert set(groups[fit]).isdisjoint(groups[held])
            model=_fit_head(clone(prototype),x[fit],y[fit],_event_weights(tr.iloc[fit]))
            probabilities[held]=model.predict_proba(x[held])
        check=tr[['event_id','coarse_id']].copy();check['p_SIR']=probabilities[:,0]
        event=check.groupby('event_id').agg(coarse_id=('coarse_id','first'),p_SIR=('p_SIR','mean'))
        predicted=np.where(event.p_SIR.ge(.5),1,2)
        report.append(dict(candidate=name,OOF_event_balanced_accuracy=float(balanced_accuracy_score(event.coarse_id,predicted)),
            OOF_event_accuracy=float((predicted==event.coarse_id).mean()),training_events=len(event)))
    table=pd.DataFrame(report).sort_values(['OOF_event_balanced_accuracy','candidate'],ascending=[False,True])
    table.to_csv(output/'driver_inner_cv.csv',index=False)
    winner=table.iloc[0].candidate
    model=_fit_head(clone(candidates[winner]),x,y,_event_weights(tr))
    return model,winner,table


def predict_front_features(bundle,features):
    x=features[bundle['input_features']].to_numpy(np.float32).copy()
    x[:,~np.asarray(bundle['supported'],bool)]=np.nan
    joint=natural_probabilities(bundle['detector'].predict_proba(x),bundle['detector_prior'])
    p=joint[:,1:].sum(1)
    h=head_features(features,bundle['include_front'])[bundle['head_features']].to_numpy(np.float32)
    source=bundle['driver'].predict_proba(h)
    fine_raw=bundle['SIR_subtype'].predict_proba(h)
    if 'fine_prior' in bundle:fine_raw=natural_probabilities(fine_raw,bundle['fine_prior'])
    classes=list(bundle['SIR_subtype'].classes_)
    fine=fine_raw[:,[classes.index(0),classes.index(1)]]
    fine_supported=fine.sum(1)
    fine=fine/np.maximum(fine_supported[:,None],1e-15)
    return pd.DataFrame(dict(observation_time=features.index,p_objectness=p,
        p_type_SIR_CIR=source[:,0],p_type_CME_ICME=source[:,1],
        lag_pred_min=np.clip(bundle['lag'].predict(x),0,180),p_SIR_FF=fine[:,0],p_SIR_FR=fine[:,1],
        p_SIR_subtype_supported=fine_supported,
        history_fraction=features.history_fraction.to_numpy(),score_available=features.history_fraction.ge(.5).to_numpy()))


def train_front_experiment(iter_dir,shock_directory,base_features,blind_directory,
                           iterations=150,seed=42,progress=True,on_validation=None,variants=None):
    import sklearn
    root,source,blind=map(lambda p:Path(p).resolve(),[iter_dir,shock_directory,blind_directory])
    meta,train,val,output=prepare_front_features(root,source,base_features,blind,progress)
    event_definition=json.loads((source/'plan.json').read_text()).get('event_definition',EVENT_DEFINITION)
    protocol=dict(event_definition=event_definition,iterations=iterations,validation_every=25,seed=seed,
        code_sha256=file_digest(__file__),feature_identity_sha256=file_digest(output/'feature_identity.json'),
        sklearn_version=sklearn.__version__,blind_plan_sha256=file_digest(blind/'plan.json'),
        variants=variants or ['jitter_physics_haar','jitter_front_binary','jitter_front_direction'],
        model_selection='checkpoint by validation window AP; final variant by event recall at zero validation FP',
        head_selection='3 stratified driver-group folds inside early known-driver train only',
        head_holdout='last 20% train calendar; heads only, detector fitted on full train',test_used=False)
    key=sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()[:12]
    experiment=output/f'experiment_{key}';experiment.mkdir(exist_ok=True)
    atomic_json(protocol,experiment/'protocol.json')
    catalog=pd.read_parquet(source/'shock_catalog.parquet')
    vm=shock_labels(val.index,catalog)
    grid=np.arange(0,len(vm),10);vy=vm.eventness.to_numpy()[grid]
    prior=json.loads((output/'sampling.json').read_text())['calendar_event_prior']
    records=[]
    with threadpool_limits(limits=2):
        for variant in protocol['variants']:
            folder=experiment/variant;folder.mkdir(exist_ok=True)
            best_path=folder/'best.joblib'
            if (folder/'summary.json').exists() and best_path.exists():
                record=json.loads((folder/'summary.json').read_text())
                if record['checkpoint_sha256']==file_digest(best_path):records.append(record);continue
            include_front=variant in ['jitter_front_binary','jitter_front_direction']
            direction=variant.endswith('direction')
            names=[n for n in train if (include_front or not n.startswith('front_')) and
                (variant!='jitter_physics_no_haar' or ('haar' not in n))]
            x,v=train[names].to_numpy(np.float32),val.iloc[grid][names].to_numpy(np.float32)
            supported=np.isfinite(x).any(0);x[:,~supported]=np.nan;v[:,~supported]=np.nan
            y=meta.shock_type_id.to_numpy() if direction else meta.eventness.to_numpy()
            if direction:
                split=meta.loc[meta.eventness.eq(1),'shock_type_id'].value_counts(normalize=True)
                target_prior=[1-prior]+[prior*float(split.get(int(k),0)) for k in sorted(np.unique(y)) if k>0]
            else:target_prior=[1-prior,prior]
            detector=HistGradientBoostingClassifier(max_iter=25,max_leaf_nodes=15,min_samples_leaf=15,
                max_bins=64,learning_rate=.05,l2_regularization=10,class_weight='balanced',
                early_stopping=False,warm_start=True,random_state=seed)
            latest=folder/'latest.joblib';completed=0;history=[];best=None;best_ap=-np.inf
            if latest.exists():
                state=joblib.load(latest);detector,best,history=state['detector'],state['best'],state['history']
                completed=history[-1]['iteration'];best_ap=max(r['objectness_AP'] for r in history)
            started=monotonic()
            with tqdm(total=iterations,initial=completed,desc=variant,unit='iteration',disable=not progress) as bar:
                for stop in list(range(completed+25,iterations,25))+([iterations] if completed<iterations else []):
                    detector.set_params(max_iter=stop);detector.fit(x,y)
                    p=natural_probabilities(detector.predict_proba(v),target_prior)[:,1:].sum(1)
                    trp=natural_probabilities(detector.predict_proba(x),target_prior)[:,1:].sum(1)
                    ty=meta.eventness.to_numpy();eps=1e-12
                    row=dict(iteration=stop,objectness_AP=average_precision(vy,p),
                        train_loss=float(-(ty*np.log(trp+eps)+(1-ty)*np.log(1-trp+eps)).mean()),
                        val_loss=float(-(vy*np.log(p+eps)+(1-vy)*np.log(1-p+eps)).mean()))
                    history.append(row)
                    if row['objectness_AP']>best_ap:best_ap,best=row['objectness_AP'],deepcopy(detector)
                    save_joblib(dict(detector=detector,best=best,history=history),latest)
                    pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
                    if on_validation is not None:on_validation(variant,pd.DataFrame(history))
                    bar.update(stop-bar.n);bar.set_postfix(AP=f'{row["objectness_AP"]:.3f}')
            heads=head_features(train,include_front)
            driver,winner,cv=select_driver_head(heads,meta,folder,seed)
            hx=heads.to_numpy(np.float32)
            fine_targets=np.where(meta.shock_type.isin(['SF','SR']),2,meta.fine_id)
            fit=meta.coarse_id.eq(1)&(fine_targets>=0)&~meta.head_holdout
            fine=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,min_samples_leaf=5,
                learning_rate=.05,l2_regularization=3,class_weight='balanced',early_stopping=False,random_state=seed)
            fine.fit(hx[fit],fine_targets[fit],sample_weight=_event_weights(meta.loc[fit]))
            fine_prior=pd.Series(fine_targets[fit]).value_counts(normalize=True).reindex(fine.classes_).to_numpy(float)
            positive=meta.eventness.eq(1).to_numpy()
            lag=HistGradientBoostingRegressor(loss='absolute_error',max_iter=150,max_leaf_nodes=7,
                min_samples_leaf=5,learning_rate=.05,l2_regularization=3,early_stopping=False,random_state=seed)
            lag.fit(x[positive],meta.loc[positive,'lag_s'].to_numpy()/60,sample_weight=_event_weights(meta.loc[positive]))
            bundle=dict(architecture='native_shock_front_v2',event_definition=event_definition,
                detector=best,detector_mode='direction_joint' if direction else 'binary',detector_prior=target_prior,
                driver=driver,SIR_subtype=fine,fine_prior=fine_prior.tolist(),lag=lag,input_features=names,supported=supported.tolist(),
                include_front=include_front,head_features=heads.columns.tolist(),driver_model=winner,
                feature_contract=feature_contract(),head_transform_signature=function_signature(head_features),
                lookback_min=300,horizon_min=180,fine_schema={'SIR_CIR':['FF','FR'],'CME_ICME':[]},
                plan_directory=str(source.relative_to(root)),catalog_sha256=file_digest(source/'shock_catalog.parquet'),
                blind_directory=str(blind.relative_to(root)),protocol=protocol)
            save_joblib(bundle,best_path)
            scores=predict_front_features(bundle,val);scores['checkpoint_sha256']=file_digest(best_path)
            atomic_parquet(scores,folder/'validation_minute_scores.parquet')
            held=meta.head_holdout&meta.coarse_id.isin([1,2])
            head=meta.loc[held].copy()
            head['p_SIR']=driver.predict_proba(hx[held])[:,0]
            head['predicted_driver']=np.where(head.p_SIR.ge(.5),1,2)
            fine_held=natural_probabilities(fine.predict_proba(hx[held]),fine_prior);fine_classes=list(fine.classes_)
            known=fine_held[:,[fine_classes.index(0),fine_classes.index(1)]]
            head['predicted_subtype']=np.where(known.sum(1)>=.5,np.where(known[:,0]>=known[:,1],0,1),2)
            atomic_parquet(head,folder/'head_holdout_predictions.parquet')
            # Same event-level voting as the previous head report, separate
            # from the causal N-of-M policy which is evaluated later.
            event=head.groupby('event_id').agg(coarse_id=('coarse_id','first'),p_SIR=('p_SIR','mean'))
            event_pred=np.where(event.p_SIR.ge(.5),1,2)
            record=dict(variant=variant,objectness_AP=best_ap,best_iteration=best.n_iter_,
                runtime_seconds=monotonic()-started,checkpoint_sha256=file_digest(best_path),
                validation_lag_MAE_min=float(abs(scores.lag_pred_min.to_numpy()[vm.eventness.eq(1)]-
                    vm.loc[vm.eventness.eq(1),'lag_s'].to_numpy()/60).mean()),
                driver_model=winner,driver_inner_CV_balanced_accuracy=float(cv.iloc[0].OOF_event_balanced_accuracy),
                head_development_events=len(event),head_development_accuracy=float((event_pred==event.coarse_id).mean()),
                head_development_balanced_accuracy=float(balanced_accuracy_score(event.coarse_id,event_pred)))
            atomic_json(record,folder/'summary.json');records.append(record)
            pd.DataFrame(records).to_csv(experiment/'comparison.csv',index=False)
    return pd.DataFrame(records),experiment
