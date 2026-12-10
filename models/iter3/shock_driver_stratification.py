"""Control calendar/source confounding in the masked ICME/SIR head.

Unknown driver is never background. Detection, timing and SIR FF/FR training
retain their full training samples. Only driver-head supervision is restricted
to calendar years with FF shocks associated with BOTH driver classes.
"""
from hashlib import sha256
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

try:
    from .shock_front_experiment import head_features,_head_candidates,_fit_head
    from .continuous_data import atomic_json
    from .resumable_inference import atomic_parquet,file_digest
    from .tree_physics_experiment import save_joblib,natural_probabilities
    from .decomposition_cache import function_signature
except ImportError:
    from shock_front_experiment import head_features,_head_candidates,_fit_head
    from continuous_data import atomic_json
    from resumable_inference import atomic_parquet,file_digest
    from tree_physics_experiment import save_joblib,natural_probabilities
    from decomposition_cache import function_signature


def shared_driver_support(meta):
    events=meta[meta.coarse_id.isin([1,2])&~meta.head_holdout].drop_duplicates('event_id').copy()
    events['year']=events.event_time.dt.year
    forward=events[events.shock_type_id.eq(1)]
    support=forward.groupby('year').coarse_id.agg(lambda a:set(a)=={1,2})
    years=set(support[support].index)
    good=meta.coarse_id.isin([1,2])&~meta.head_holdout&meta.event_time.dt.year.isin(years)
    if not years:raise ValueError('No same-year forward-shock support for both source classes')
    return good,sorted(int(y) for y in years)


def year_class_weights(meta):
    """Each year/class cell has equal mass; each shock has equal mass inside it."""
    m=meta.copy();m['year']=m.event_time.dt.year
    events=m.drop_duplicates('event_id').groupby(['year','coarse_id']).event_id.count()
    sizes=m.groupby('event_id').event_id.transform('size').to_numpy(float)
    n=np.asarray([events.loc[(r.year,r.coarse_id)] for r in m.itertuples()],float)
    weights=1/(n*sizes)
    return weights/weights.mean()


def fit_shared_driver_heads(feature_directory,seed=42):
    source=Path(feature_directory).resolve()
    meta=pd.read_parquet(source/'train_meta.parquet')
    features=pd.read_parquet(source/'train_features.parquet').set_index('time')
    identity=dict(code_sha256=file_digest(__file__),head_features=function_signature(head_features),
        feature_identity_sha256=file_digest(source/'feature_identity.json'),seed=seed,
        support='early train years with known FF shocks from both ICME and SIR',
        weight='equal year/source cell mass and equal shock mass within cell',
        group_cv='three folds stratified by year and source; whole driver groups',test_used=False)
    key=sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:12]
    output=source/f'shared_driver_{key}';output.mkdir(exist_ok=True)
    atomic_json(identity,output/'protocol.json')
    good,years=shared_driver_support(meta);tr=meta.loc[good].reset_index(drop=True)
    counts=meta[meta.coarse_id.isin([1,2])].drop_duplicates('event_id').copy()
    counts['year']=counts.event_time.dt.year
    counts.groupby(['year','coarse_label','shock_type_id','head_holdout']).size().rename('shocks').to_csv(output/'calendar_source_counts.csv')
    atomic_json(dict(shared_years=years,training_shocks=int(tr.event_id.nunique()),
        training_driver_groups=int(tr.driver_group.nunique()),training_windows=len(tr),
        used_for_detection_filtering=False),output/'support.json')
    with threadpool_limits(limits=2):
        for representation in ['physics','front']:
            folder=output/representation;folder.mkdir(exist_ok=True)
            if (folder/'driver.joblib').exists() and (folder/'summary.json').exists():continue
            h=head_features(features,representation=='front')
            x=h.loc[good.to_numpy()].to_numpy(np.float32);y=tr.coarse_id.to_numpy()
            strata=tr.event_time.dt.year.astype(str)+'_'+tr.coarse_id.astype(str)
            groups=tr.driver_group.to_numpy()
            folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=seed).split(x,strata,groups))
            candidates=_head_candidates(seed)
            # Explicit sample weights already balance classes inside each year.
            for model in candidates.values():
                if hasattr(model,'named_steps'):model.set_params(logisticregression__class_weight=None)
                else:model.set_params(class_weight=None)
            rows=[]
            for name,prototype in candidates.items():
                probabilities=np.zeros(len(tr))
                for fit,held in folds:
                    if not set(groups[fit]).isdisjoint(groups[held]):raise AssertionError('Driver-group leakage')
                    fitted=_fit_head(clone(prototype),x[fit],y[fit],year_class_weights(tr.iloc[fit]))
                    probabilities[held]=fitted.predict_proba(x[held])[:,0]
                check=tr[['event_id','coarse_id']].copy();check['p_SIR']=probabilities
                event=check.groupby('event_id').agg(coarse_id=('coarse_id','first'),p_SIR=('p_SIR','mean'))
                predicted=np.where(event.p_SIR.ge(.5),1,2)
                rows.append(dict(candidate=name,OOF_event_balanced_accuracy=float(balanced_accuracy_score(event.coarse_id,predicted)),
                    OOF_event_accuracy=float((event.coarse_id==predicted).mean())))
            cv=pd.DataFrame(rows).sort_values(['OOF_event_balanced_accuracy','candidate'],ascending=[False,True])
            cv.to_csv(folder/'inner_cv.csv',index=False)
            winner=cv.iloc[0].candidate
            model=_fit_head(clone(candidates[winner]),x,y,year_class_weights(tr))
            held=meta.coarse_id.isin([1,2])&meta.head_holdout
            report=meta.loc[held].copy();report['p_SIR']=model.predict_proba(h.loc[held.to_numpy()].to_numpy(np.float32))[:,0]
            report['predicted_driver']=np.where(report.p_SIR.ge(.5),1,2)
            event=report.groupby('event_id').agg(coarse_id=('coarse_id','first'),p_SIR=('p_SIR','mean'))
            prediction=np.where(event.p_SIR.ge(.5),1,2)
            artifact=dict(driver=model,head_features=h.columns.tolist(),include_front=representation=='front',
                selected_model=winner,identity=identity,shared_years=years)
            save_joblib(artifact,folder/'driver.joblib');atomic_parquet(report,folder/'development_predictions.parquet')
            summary=dict(representation=representation,selected_model=winner,shared_years=years,
                train_shocks=int(tr.event_id.nunique()),development_shocks=len(event),
                OOF_event_balanced_accuracy=float(cv.iloc[0].OOF_event_balanced_accuracy),
                development_accuracy=float((prediction==event.coarse_id).mean()),
                development_balanced_accuracy=float(balanced_accuracy_score(event.coarse_id,prediction)))
            atomic_json(summary,folder/'summary.json')
    return output


def combine_shared_drivers(experiment,driver_directory,feature_directory):
    """Separate bundles: never overwrite root checkpoints or their summaries."""
    experiment,heads,features=map(lambda p:Path(p).resolve(),[experiment,driver_directory,feature_directory])
    comparison=pd.read_csv(experiment/'comparison.csv')
    identity=dict(root_protocol_sha256=file_digest(experiment/'protocol.json'),
        root_checkpoints={v:file_digest(experiment/v/'best.joblib') for v in comparison.variant},
        driver_protocol_sha256=file_digest(heads/'protocol.json'),
        drivers={r:file_digest(heads/r/'driver.joblib') for r in ['physics','front']},code_sha256=file_digest(__file__))
    key=sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:12]
    output=experiment/f'shared_driver_{key}';output.mkdir(exist_ok=True)
    atomic_json(identity,output/'protocol.json')
    val=pd.read_parquet(features/'validation_features.parquet').set_index('time')
    rows=[]
    with threadpool_limits(limits=2):
        for record in comparison.to_dict('records'):
            variant=record['variant'];folder=output/variant;folder.mkdir(exist_ok=True)
            bundle=joblib.load(experiment/variant/'best.joblib')
            representation='front' if bundle['include_front'] else 'physics'
            artifact=joblib.load(heads/representation/'driver.joblib')
            unchanged={name:joblib.hash(bundle[name]) for name in ['detector','SIR_subtype','lag']}
            bundle['driver']=artifact['driver'];bundle['driver_model']=artifact['selected_model']
            bundle['driver_stratification']=dict(identity=artifact['identity'],shared_years=artifact['shared_years'])
            if bundle['head_features']!=artifact['head_features']:raise ValueError('Head feature schema mismatch')
            if any(joblib.hash(bundle[name])!=value for name,value in unchanged.items()):raise AssertionError('Changed primary/aux weights')
            save_joblib(bundle,folder/'best.joblib')
            score=pd.read_parquet(experiment/variant/'validation_minute_scores.parquet')
            h=head_features(val,bundle['include_front'])[bundle['head_features']].to_numpy(np.float32)
            source=bundle['driver'].predict_proba(h)
            score['p_type_SIR_CIR']=source[:,0];score['p_type_CME_ICME']=source[:,1]
            score['checkpoint_sha256']=file_digest(folder/'best.joblib')
            atomic_parquet(score,folder/'validation_minute_scores.parquet')
            report=pd.read_parquet(experiment/variant/'head_holdout_predictions.parquet')
            correction=pd.read_parquet(heads/representation/'development_predictions.parquet')
            report=report.drop(columns=['p_SIR','predicted_driver']).merge(
                correction[['observation_time','p_SIR','predicted_driver']],on='observation_time',validate='one_to_one')
            atomic_parquet(report,folder/'head_holdout_predictions.parquet')
            summary=json.loads((heads/representation/'summary.json').read_text())
            record.update(driver_model=artifact['selected_model'],checkpoint_sha256=file_digest(folder/'best.joblib'),
                head_development_accuracy=summary['development_accuracy'],
                head_development_balanced_accuracy=summary['development_balanced_accuracy'],
                driver_inner_CV_balanced_accuracy=summary['OOF_event_balanced_accuracy'],
                driver_shared_train_shocks=summary['train_shocks'])
            atomic_json(record,folder/'summary.json');rows.append(record)
    pd.DataFrame(rows).to_csv(output/'comparison.csv',index=False)
    return pd.DataFrame(rows),output


def finalize_classification(experiment,driver_directory,feature_directory):
    """Choose representation on development, then refit on ALL eligible train.

    Pre-refit development predictions remain the reported development result.
    The refitted heads are evaluated independently only on the new blind block.
    """
    experiment,heads,cache=map(lambda p:Path(p).resolve(),[experiment,driver_directory,feature_directory])
    comparison=pd.read_csv(experiment/'comparison.csv')
    root_protocol=json.loads((experiment/'protocol.json').read_text())
    if set(comparison.variant)!=set(root_protocol['variants']):raise ValueError('Finish all root variants before final refit')
    summaries={r:json.loads((heads/r/'summary.json').read_text()) for r in ['physics','front']}
    representation=max(summaries,key=lambda r:(summaries[r]['development_balanced_accuracy'],r=='physics'))
    selected=joblib.load(heads/representation/'driver.joblib')
    identity=dict(version=2,root_protocol_sha256=file_digest(experiment/'protocol.json'),
        root_checkpoints={v:file_digest(experiment/v/'best.joblib') for v in comparison.variant},
        driver_artifact_sha256=file_digest(heads/representation/'driver.joblib'),
        chosen_representation=representation,selection='chronological head development balanced accuracy; inner group CV for model',
        final_refit='all known-source train in shared FF-source calendar years; SIR subtype on all known SIR train',
        code_sha256=file_digest(__file__),test_used=False)
    key=sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:12]
    output=experiment/f'final_classification_{key}';output.mkdir(exist_ok=True)
    atomic_json(identity,output/'protocol.json')
    if (output/'comparison.csv').exists():
        old=pd.read_csv(output/'comparison.csv')
        if all(file_digest(output/r.variant/'best.joblib')==r.checkpoint_sha256 for r in old.itertuples()):return old,output
    meta=pd.read_parquet(cache/'train_meta.parquet')
    train=pd.read_parquet(cache/'train_features.parquet').set_index('time')
    val=pd.read_parquet(cache/'validation_features.parquet').set_index('time')
    all_meta=meta.copy();all_meta['head_holdout']=False
    good,years=shared_driver_support(all_meta)
    htrain=head_features(train,representation=='front')
    hval=head_features(val,representation=='front')
    hx=htrain.to_numpy(np.float32);hv=hval.to_numpy(np.float32)
    with threadpool_limits(limits=2):
        driver=_fit_head(clone(selected['driver']),hx[good],meta.loc[good,'coarse_id'].to_numpy(),year_class_weights(meta.loc[good]))
        donor_variant=next(v for v in comparison.variant
            if joblib.load(experiment/v/'best.joblib')['include_front']==(representation=='front'))
        donor=joblib.load(experiment/donor_variant/'best.joblib')
        fine=clone(donor['SIR_subtype'])
        fine_targets=np.where(meta.shock_type.isin(['SF','SR']),2,meta.fine_id)
        sir=meta.coarse_id.eq(1)&(fine_targets>=0)
        sizes=meta.loc[sir].groupby('event_id').event_id.transform('size').to_numpy(float)
        weights=(1/sizes)/(1/sizes).mean()
        fine.fit(hx[sir],fine_targets[sir],sample_weight=weights)
        source=driver.predict_proba(hv)
        fine_prior=pd.Series(fine_targets[sir]).value_counts(normalize=True).reindex(fine.classes_).to_numpy(float)
        fine_raw=natural_probabilities(fine.predict_proba(hv),fine_prior)
        fine_classes=list(fine.classes_)
        subtypes=fine_raw[:,[fine_classes.index(0),fine_classes.index(1)]]
        supported=subtypes.sum(1)
        subtypes=subtypes/np.maximum(supported[:,None],1e-15)
        selection_report=dict(prefit_development=summaries,selected_representation=representation,
            final_driver_train_years=years,final_driver_train_shocks=int(meta.loc[good,'event_id'].nunique()),
            final_SIR_subtype_train_shocks=int(meta.loc[sir,'event_id'].nunique()),
            development_reused_for_representation_selection=True,
            independent_evaluation='new blind forward block only')
        atomic_json(selection_report,output/'classification_refit.json')
        atomic_parquet(meta.loc[good].reset_index(drop=True),output/'driver_refit_meta.parquet')
        atomic_parquet(meta.loc[sir].reset_index(drop=True),output/'SIR_subtype_refit_meta.parquet')
        rows=[]
        for record in comparison.to_dict('records'):
            variant=record['variant'];folder=output/variant;folder.mkdir(exist_ok=True)
            bundle=joblib.load(experiment/variant/'best.joblib')
            unchanged={n:joblib.hash(bundle[n]) for n in ['detector','lag']}
            bundle.update(detector_has_front_features=bundle['include_front'],
                # Existing prediction contract uses include_front for the
                # classification subtree; detector columns are explicit.
                include_front=representation=='front',head_has_front_features=representation=='front',
                driver=driver,SIR_subtype=fine,fine_prior=fine_prior.tolist(),head_features=htrain.columns.tolist(),
                driver_model=selected['selected_model'],classification_refit=selection_report)
            if any(joblib.hash(bundle[n])!=value for n,value in unchanged.items()):raise AssertionError('Changed detector/lag')
            save_joblib(bundle,folder/'best.joblib')
            scores=pd.read_parquet(experiment/variant/'validation_minute_scores.parquet')
            scores['p_type_SIR_CIR']=source[:,0];scores['p_type_CME_ICME']=source[:,1]
            scores['p_SIR_FF']=subtypes[:,0];scores['p_SIR_FR']=subtypes[:,1]
            scores['p_SIR_subtype_supported']=supported
            scores['checkpoint_sha256']=file_digest(folder/'best.joblib')
            atomic_parquet(scores,folder/'validation_minute_scores.parquet')
            # Report pre-refit head predictions; do not score refit training
            # rows as if they were still held-out validation.
            report=pd.read_parquet(experiment/donor_variant/'head_holdout_predictions.parquet')
            correction=pd.read_parquet(heads/representation/'development_predictions.parquet')
            report=report.drop(columns=['p_SIR','predicted_driver']).merge(
                correction[['observation_time','p_SIR','predicted_driver']],on='observation_time',validate='one_to_one')
            atomic_parquet(report,folder/'head_holdout_predictions.parquet')
            (folder/'history.csv').write_bytes((experiment/variant/'history.csv').read_bytes())
            (folder/'driver_inner_cv.csv').write_bytes((heads/representation/'inner_cv.csv').read_bytes())
            record.update(checkpoint_sha256=file_digest(folder/'best.joblib'),driver_model=selected['selected_model'],
                head_development_accuracy=summaries[representation]['development_accuracy'],
                head_development_balanced_accuracy=summaries[representation]['development_balanced_accuracy'],
                driver_inner_CV_balanced_accuracy=summaries[representation]['OOF_event_balanced_accuracy'],
                head_development_used_for_representation_selection=True,
                final_driver_train_shocks=selection_report['final_driver_train_shocks'])
            atomic_json(record,folder/'summary.json');rows.append(record)
    pd.DataFrame(rows).to_csv(output/'comparison.csv',index=False)
    return pd.DataFrame(rows),output
