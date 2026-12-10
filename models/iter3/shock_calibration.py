"""Freeze one accumulated zero-FP validation policy, then evaluate test once."""
from hashlib import sha256
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

try:
    from .shock_targets import EVENT_DEFINITION, shock_labels
    from .shock_alarm import accumulated_alarms, score_shock_alarms
    from .shock_baseline import full_features, predict_shock_features
    from .continuous_data import read_continuous, atomic_json
    from .resumable_inference import atomic_parquet, file_digest
except ImportError:
    from shock_targets import EVENT_DEFINITION, shock_labels
    from shock_alarm import accumulated_alarms, score_shock_alarms
    from shock_baseline import full_features, predict_shock_features
    from continuous_data import read_continuous, atomic_json
    from resumable_inference import atomic_parquet, file_digest


def calibrate_shock_policy(experiment, iter_dir, progress=True):
    experiment,root=Path(experiment).resolve(),Path(iter_dir).resolve()
    comparison=pd.read_csv(experiment/'comparison.csv').sort_values(['objectness_AP','variant'],ascending=[False,True])
    variant=comparison.iloc[0].variant
    model=experiment/variant/'best.joblib';scores_path=model.parent/'validation_minute_scores.parquet'
    bundle=joblib.load(model)
    source=root/bundle['plan_directory']; catalog_path=source/'shock_catalog.parquet'
    if bundle['catalog_sha256'] != file_digest(catalog_path): raise ValueError('Shock catalog changed')
    contract=dict(event_definition=EVENT_DEFINITION, checkpoint_sha256=file_digest(model),
        scores_sha256=file_digest(scores_path),catalog_sha256=file_digest(catalog_path),
        comparison_sha256=file_digest(experiment/'comparison.csv'),code_sha256=file_digest(__file__),
        alarm_code_sha256=file_digest(Path(__file__).with_name('shock_alarm.py')),
        holdout_plan_sha256=file_digest(root/'data/raw/wind_continuous_v3/plan.json'),
        constraint='FP == 0 on full validation; no requirement of independent votes',
        quantiles=[.95,.98,.99,.995,.998,.999,.9995,.9998,.9999],
        vote_windows=[[3,5,0],[5,10,0],[10,20,0],[15,30,0],
                      [5,15,5],[10,30,10],[15,60,20],[20,60,30]],onset_tolerances_min=[5,10,20,40],
        dedup_tolerance_min=90,matching_onset_tolerance_min=60, test_used=False)
    key=sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()[:16]
    output=experiment/'calibration'/key;output.mkdir(parents=True,exist_ok=True)
    policy_path=output/'selected_policy.json'
    if policy_path.exists() and (output/'complete.json').exists():
        marker=json.loads((output/'complete.json').read_text())
        if marker['policy_sha256']==file_digest(policy_path):
            return json.loads(policy_path.read_text()),pd.read_csv(output/'policy_tradeoff.csv'),output
    atomic_json(contract,output/'contract.json')
    scores=pd.read_parquet(scores_path);catalog=pd.read_parquet(catalog_path)
    dates=json.loads((root/'data/raw/wind_continuous_v3/plan.json').read_text())['splits']['validation']
    eligible=scores.loc[scores.score_available&scores.lag_pred_min.between(0,180),'p_objectness']
    thresholds=np.unique(np.quantile(eligible,contract['quantiles']))
    jobs=[dict(threshold=float(t),votes_required=n,window_min=m,min_span_min=span,
               onset_tolerance_min=tol,dedup_tolerance_min=90)
        for t in thresholds for n,m,span in contract['vote_windows'] for tol in contract['onset_tolerances_min']]
    records=[]
    for policy in tqdm(jobs,desc='Accumulated zero-FP policy',disable=not progress):
        alarms=accumulated_alarms(scores,**policy)
        summary,_,_=score_shock_alarms(alarms,catalog,dates['start'],dates['end'],60)
        records.append(dict(**policy,**summary))
        pd.DataFrame(records).to_csv(output/'policy_tradeoff.partial.csv',index=False)
    table=pd.DataFrame(records)
    viable=table[table.FP.eq(0)&table.TP.gt(0)]
    if len(viable):
        selected=viable.sort_values(['TP','mean_delay_min','onset_MAE_min','votes_required','threshold'],
            ascending=[False,True,True,False,False]).iloc[0]
        policy={k:float(selected[k]) for k in ['threshold','window_min','onset_tolerance_min','dedup_tolerance_min','min_span_min']}
        policy['votes_required']=int(selected.votes_required)
        status='empirical_zero_FP_validation'
    else:
        policy=dict(threshold=None,votes_required=5,window_min=15,onset_tolerance_min=20,dedup_tolerance_min=90)
        status='disabled_no_nontrivial_zero_FP_validation_policy'
    alarms=accumulated_alarms(scores,**policy)
    summary,matches,events=score_shock_alarms(alarms,catalog,dates['start'],dates['end'],60)
    selected=dict(event_definition=EVENT_DEFINITION,status=status,variant=variant,
        checkpoint=str(model),checkpoint_sha256=file_digest(model),catalog_sha256=file_digest(catalog_path),
        catalog=str(catalog_path),contract_sha256=file_digest(output/'contract.json'),
        policy=policy,validation=summary,matching_onset_tolerance_min=60,
        interpretation='Votes are overlapping causal windows; zero observed validation FP is not a guarantee in live data.')
    atomic_parquet(alarms,output/'validation_alarms.parquet')
    atomic_parquet(matches,output/'validation_matches.parquet')
    atomic_parquet(events,output/'validation_events.parquet')
    table.to_csv(output/'policy_tradeoff.csv',index=False)
    atomic_json(selected,policy_path)
    atomic_json(dict(policy_sha256=file_digest(policy_path)),output/'complete.json')
    atomic_json(dict(policy=str(policy_path),model=str(model)),experiment/'selected.json')
    return selected,table,output


def evaluate_shock_test(policy_path, iter_dir, progress=True):
    """Verify frozen weights/policy/catalog before opening any test telemetry."""
    root,policy_path=Path(iter_dir).resolve(),Path(policy_path).resolve()
    selected=json.loads(policy_path.read_text());model=Path(selected['checkpoint'])
    catalog_path=Path(selected['catalog'])
    if selected['event_definition'] != EVENT_DEFINITION or file_digest(model) != selected['checkpoint_sha256']:
        raise ValueError('Frozen shock model changed')
    if file_digest(catalog_path) != selected['catalog_sha256']: raise ValueError('Frozen shock GT changed')
    marker=json.loads((policy_path.parent/'complete.json').read_text())
    if marker['policy_sha256'] != file_digest(policy_path): raise ValueError('Frozen policy changed')
    bundle=joblib.load(model)
    plan=root/'data/raw/wind_continuous_v3/plan.json'
    contract=json.loads((policy_path.parent/'contract.json').read_text())
    if file_digest(Path(__file__).with_name('shock_alarm.py')) != contract['alarm_code_sha256']:
        raise ValueError('Frozen alarm implementation changed; recalibrate before test')
    if file_digest(plan) != contract['holdout_plan_sha256']: raise ValueError('Test dates changed')
    key=file_digest(policy_path)[:16];out=policy_path.parent/'frozen_test'/key;out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists(): return json.loads((out/'summary.json').read_text()),out
    # Identity is written before test is opened. This function never tunes.
    atomic_json(dict(policy_sha256=file_digest(policy_path),checkpoint_sha256=file_digest(model),
        catalog_sha256=file_digest(catalog_path),frozen_before_test=True),out/'frozen.json')
    dates=json.loads(plan.read_text())['splits']['test']
    features_path=out/'features.parquet'
    if not features_path.exists():
        raw=read_continuous(root/'data/raw/wind_continuous_v3','test')
        times=pd.date_range(dates['start'],dates['end'],freq='min',inclusive='left').tz_convert(None)
        features,_=full_features(raw,times,progress)
        atomic_parquet(features.reset_index(),features_path)
    else: features=pd.read_parquet(features_path).set_index('time')
    with threadpool_limits(limits=2): scores=predict_shock_features(bundle,features)
    atomic_parquet(scores,out/'scores.parquet')
    alarms=accumulated_alarms(scores,**selected['policy'])
    catalog=pd.read_parquet(catalog_path)
    summary,matches,events=score_shock_alarms(alarms,catalog,dates['start'],dates['end'],selected['matching_onset_tolerance_min'])
    summary.update(split='frozen_test',policy_sha256=file_digest(policy_path),event_definition=EVENT_DEFINITION)
    atomic_parquet(alarms,out/'alarms.parquet');atomic_parquet(matches,out/'matches.parquet');atomic_parquet(events,out/'events.parquet')
    atomic_json(summary,out/'summary.json')
    return summary,out
