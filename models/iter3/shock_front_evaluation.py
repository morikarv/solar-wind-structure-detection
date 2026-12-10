"""Select each variant at the actual zero-FP operating point, then freeze.

All trial rows are saved atomically and resumed. Forward test data is opened
only after the complete model/policy/feature/catalog contract is verified.
"""
from hashlib import sha256
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

try:
    from .shock_alarm import accumulated_alarms,score_shock_alarms
    from .shock_front_policy import fast_accumulated_alarms
    from .shock_front_experiment import feature_contract,expanded_features,predict_front_features,head_features
    from .shock_targets import EVENT_DEFINITION
    from .continuous_data import atomic_json
    from .native_training import read_native_training
    from .resumable_inference import atomic_parquet,file_digest
    from .decomposition_cache import function_signature
except ImportError:
    from shock_alarm import accumulated_alarms,score_shock_alarms
    from shock_front_policy import fast_accumulated_alarms
    from shock_front_experiment import feature_contract,expanded_features,predict_front_features,head_features
    from shock_targets import EVENT_DEFINITION
    from continuous_data import atomic_json
    from native_training import read_native_training
    from resumable_inference import atomic_parquet,file_digest
    from decomposition_cache import function_signature


def _rank(record):
    return (-int(record['TP']),-int(record['SIR_CIR_correctly_typed'])-int(record['CME_ICME_correctly_typed']),
        float(record['mean_delay_min']) if record['mean_delay_min'] is not None else np.inf,
        float(record['onset_MAE_min']) if record['onset_MAE_min'] is not None else np.inf,
        -record['votes_required'],-record['threshold'],record['variant'])


def calibrate_front_variants(experiment,iter_dir,progress=True):
    experiment,root=Path(experiment).resolve(),Path(iter_dir).resolve()
    comparison=pd.read_csv(experiment/'comparison.csv')
    variants=comparison.variant.tolist()
    models={v:experiment/v/'best.joblib' for v in variants}
    bundle=joblib.load(models[variants[0]])
    catalog_path=root/bundle['plan_directory']/'shock_catalog.parquet'
    dates_path=root/'data/raw/wind_continuous_v3/plan.json'
    dates=json.loads(dates_path.read_text())['splits']['validation']
    contract=dict(version=2,event_definition=bundle['event_definition'],
        checkpoints={v:file_digest(p) for v,p in models.items()},
        scores={v:file_digest(p.parent/'validation_minute_scores.parquet') for v,p in models.items()},
        catalog_sha256=file_digest(catalog_path),dates_sha256=file_digest(dates_path),
        comparison_sha256=file_digest(experiment/'comparison.csv'),code_sha256=file_digest(__file__),
        policy_code_sha256=file_digest(Path(__file__).with_name('shock_front_policy.py')),
        live_policy_code_sha256=file_digest(Path(__file__).with_name('shock_alarm.py')),
        quantiles=[.95,.98,.99,.995,.998,.999,.9995,.9998],
        evidence=[[3,5,0],[5,10,0],[10,20,0],[10,30,10],[15,60,20]],tolerances_min=[5,10,20],
        matching_onset_tolerance_min=60,dedup_tolerance_min=90,
        selection='FP=0, highest event TP, highest correctly typed known-driver TP, lowest delay/lag error',test_used=False)
    key=sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()[:16]
    output=experiment/'operating_point'/key;output.mkdir(parents=True,exist_ok=True)
    atomic_json(contract,output/'contract.json')
    path=output/'selected_policy.json'
    if path.exists() and (output/'complete.json').exists():
        marker=json.loads((output/'complete.json').read_text())
        if marker['policy_sha256']==file_digest(path):
            return json.loads(path.read_text()),pd.read_parquet(output/'policy_trials.parquet'),output
    catalog=pd.read_parquet(catalog_path)
    records=[]
    if (output/'policy_trials.parquet').exists():records=pd.read_parquet(output/'policy_trials.parquet').to_dict('records')
    done={r['trial_id'] for r in records}
    for variant in variants:
        scores=pd.read_parquet(models[variant].parent/'validation_minute_scores.parquet')
        eligible=scores.loc[scores.score_available&scores.lag_pred_min.between(0,180),'p_objectness']
        thresholds=np.unique(np.quantile(eligible,contract['quantiles']))
        jobs=[]
        for threshold in thresholds:
            for n,m,span in contract['evidence']:
                for tol in contract['tolerances_min']:
                    policy=dict(threshold=float(threshold),votes_required=n,window_min=m,min_span_min=span,
                        onset_tolerance_min=tol,dedup_tolerance_min=90)
                    tid=sha256(json.dumps(dict(variant=variant,**policy),sort_keys=True).encode()).hexdigest()
                    if tid not in done:jobs.append((tid,policy))
        for tid,policy in tqdm(jobs,desc='Zero-FP '+variant,disable=not progress):
            alarms=fast_accumulated_alarms(scores,**policy)
            summary,_,_=score_shock_alarms(alarms,catalog,dates['start'],dates['end'],60)
            records.append(dict(trial_id=tid,variant=variant,**policy,**summary))
            atomic_parquet(pd.DataFrame(records),output/'policy_trials.parquet')
    viable=[r for r in records if r['FP']==0 and r['TP']>0]
    if viable:
        chosen=min(viable,key=_rank);variant=chosen['variant']
        policy={k:chosen[k] for k in ['threshold','votes_required','window_min','min_span_min','onset_tolerance_min','dedup_tolerance_min']}
        status='empirical_zero_FP_validation'
    else:
        variant=comparison.sort_values('objectness_AP',ascending=False).iloc[0].variant
        policy=dict(threshold=None,votes_required=10,window_min=30,min_span_min=10,
            onset_tolerance_min=10,dedup_tolerance_min=90)
        status='disabled_no_nontrivial_zero_FP_validation_policy'
    scores=pd.read_parquet(models[variant].parent/'validation_minute_scores.parquet')
    # Verify selected accelerated offline result with the actual live state.
    alarms=accumulated_alarms(scores,**policy)
    accelerated=fast_accumulated_alarms(scores,**policy)
    if alarms.alarm_time.tolist()!=accelerated.alarm_time.tolist() or alarms.estimated_onset_time.tolist()!=accelerated.estimated_onset_time.tolist():
        raise AssertionError('Selected offline and live policies differ')
    summary,matches,events=score_shock_alarms(alarms,catalog,dates['start'],dates['end'],60)
    selected=dict(event_definition=bundle['event_definition'],status=status,variant=variant,policy=policy,
        checkpoint=str(models[variant]),checkpoint_sha256=file_digest(models[variant]),catalog=str(catalog_path),
        catalog_sha256=file_digest(catalog_path),contract_sha256=file_digest(output/'contract.json'),
        validation=summary,matching_onset_tolerance_min=60,
        interpretation='zero observed validation FP; correlated votes are not independent evidence; no live guarantee')
    atomic_parquet(alarms,output/'validation_alarms.parquet');atomic_parquet(matches,output/'validation_matches.parquet')
    atomic_parquet(events,output/'validation_events.parquet')
    pd.DataFrame(records).to_csv(output/'policy_trials.csv',index=False)
    best_rows=[]
    for v in variants:
        candidates=[r for r in viable if r['variant']==v]
        if candidates:best_rows.append(min(candidates,key=_rank))
    pd.DataFrame(best_rows).to_csv(output/'variant_operating_points.csv',index=False)
    atomic_json(selected,path);atomic_json(dict(policy_sha256=file_digest(path)),output/'complete.json')
    atomic_json(dict(policy=str(path),model=str(models[variant])),experiment/'selected.json')
    return selected,pd.DataFrame(records),output


def verified_front_bundle(checkpoint):
    import sklearn
    bundle=joblib.load(checkpoint)
    accepted={EVENT_DEFINITION,'Wind_observed_shock_jump_union_v2_all_confirmed','Wind_observed_shock_jump_union_v2_fast_only'}
    if bundle.get('architecture')!='native_shock_front_v2' or bundle.get('event_definition') not in accepted:
        raise ValueError('Wrong architecture/event clock')
    if bundle['feature_contract']!=feature_contract() or bundle['head_transform_signature']!=function_signature(head_features):
        raise ValueError('Saved front feature contract changed')
    if bundle['protocol']['sklearn_version']!=sklearn.__version__:
        raise ValueError('Use saved model sklearn version '+bundle['protocol']['sklearn_version'])
    if list(bundle['driver'].classes_)!=[1,2] or not {0,1}.issubset(set(bundle['SIR_subtype'].classes_)):
        raise ValueError('Wrong source/subtype class mapping')
    return bundle


def evaluate_front_blind(policy_path,iter_dir,progress=True):
    root,policy_path=Path(iter_dir).resolve(),Path(policy_path).resolve()
    selected=json.loads(policy_path.read_text());model=Path(selected['checkpoint'])
    if selected['status']!='empirical_zero_FP_validation' or selected['validation']['TP']<1:
        raise ValueError('Blind remains closed: no useful zero-unmatched-alarm validation policy')
    if file_digest(model)!=selected['checkpoint_sha256']:raise ValueError('Frozen weights changed')
    if json.loads((policy_path.parent/'complete.json').read_text())['policy_sha256']!=file_digest(policy_path):
        raise ValueError('Frozen policy changed')
    if selected['contract_sha256']!=file_digest(policy_path.parent/'contract.json'):
        raise ValueError('Frozen selection contract changed')
    contract=json.loads((policy_path.parent/'contract.json').read_text())
    if contract['policy_code_sha256']!=file_digest(Path(__file__).with_name('shock_front_policy.py')) or contract['live_policy_code_sha256']!=file_digest(Path(__file__).with_name('shock_alarm.py')):
        raise ValueError('Frozen voting implementation changed')
    bundle=verified_front_bundle(model)
    source=root/bundle['blind_directory'];plan=json.loads((source/'plan.json').read_text())
    if file_digest(source/'plan.json')!=bundle['protocol']['blind_plan_sha256']:raise ValueError('Blind dates changed')
    catalog_path=Path(selected['catalog'])
    if file_digest(catalog_path)!=selected['catalog_sha256'] or file_digest(catalog_path)!=plan['catalog_sha256']:
        raise ValueError('Blind GT changed')
    key=file_digest(policy_path)[:16]
    output=policy_path.parent/'blind_forward'/key;output.mkdir(parents=True,exist_ok=True)
    if (output/'summary.json').exists():return json.loads((output/'summary.json').read_text()),output
    atomic_json(dict(policy_sha256=file_digest(policy_path),checkpoint_sha256=file_digest(model),
        blind_plan_sha256=file_digest(source/'plan.json'),frozen_before_data_read=True),output/'frozen.json')
    scores_path=output/'scores.parquet';features_path=output/'features.parquet'
    if scores_path.exists():scores=pd.read_parquet(scores_path)
    else:
        if features_path.exists():features=pd.read_parquet(features_path).set_index('time')
        else:
            raw=read_native_training(source)
            times=pd.date_range(plan['start'],plan['end'],freq='min',inclusive='left')
            features=expanded_features(raw,times,progress)
            atomic_parquet(features.reset_index(),features_path)
        with threadpool_limits(limits=2):scores=predict_front_features(bundle,features)
        atomic_parquet(scores,scores_path)
    alarms=accumulated_alarms(scores,**selected['policy'])
    catalog=pd.read_parquet(catalog_path)
    summary,matches,events=score_shock_alarms(alarms,catalog,plan['start'],plan['end'],60)
    summary.update(split='new_blind_forward_test',start=plan['start'],end=plan['end'],
        policy_sha256=file_digest(policy_path),event_definition=bundle['event_definition'])
    atomic_parquet(alarms,output/'alarms.parquet');atomic_parquet(matches,output/'matches.parquet')
    atomic_parquet(events,output/'events.parquet');atomic_json(summary,output/'summary.json')
    return summary,output
