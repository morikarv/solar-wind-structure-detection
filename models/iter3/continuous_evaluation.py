"""Causal replay and alarm-level scoring on a continuous held-out timeline."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

try:
    from .continuous_data import utc, atomic_json, read_continuous
    from .resumable_inference import atomic_parquet, file_digest
    from .rolling_inference import RollingPredictor, load_cached_preprocessor
except ImportError:
    from continuous_data import utc, atomic_json, read_continuous
    from resumable_inference import atomic_parquet, file_digest
    from rolling_inference import RollingPredictor, load_cached_preprocessor


# The pre-range implementation computes identical per-minute predictions. Its
# saved scores remain reusable after adding bounded replay and cache readers.
_COMPATIBLE_REPLAY_CODE = {'d8b06a487556ca2b046041f049c0fd5e67a458b30b53fdf8fd171b3cf5aa22d2'}


def _replay_inputs(config, checkpoint, directory, split, min_history_fraction, start, end):
    directory = Path(directory)
    if split not in {'validation','test'}:
        raise ValueError('split must be validation or test')
    if not 0<=min_history_fraction<=1:
        raise ValueError('Invalid quality fraction')
    plan=json.loads((directory/'plan.json').read_text())
    if config.get('target_semantics')!='onset_within_last_180min':
        raise ValueError('Retrain on the recent-onset target before continuous evaluation')
    origin=config.get('train_origin_build_id',config.get('build_id'))
    if origin!=plan['source_generation'] and config.get('continuous_plan_sha256')!=file_digest(directory/'plan.json'):
        raise ValueError('Frozen stream split differs from checkpoint/cache generation; review the date boundaries')
    block=plan['splits'][split]
    full_begin,full_end=utc(block['start']).tz_localize(None),utc(block['end']).tz_localize(None)
    begin=full_begin if start is None else utc(start).tz_localize(None)
    stop=full_end if end is None else utc(end).tz_localize(None)
    if not full_begin<=begin<stop<=full_end or begin!=begin.floor('min') or stop!=stop.floor('min'):
        raise ValueError('Replay range must be a nonempty minute-aligned interval inside the frozen split')
    identity=dict(checkpoint_sha256=file_digest(checkpoint), cache_build_id=config['build_id'],
        plan_sha256=file_digest(directory/'plan.json'), split=split,
        min_history_fraction=min_history_fraction, code_sha256=file_digest(__file__),
        preprocessing_functions=config['code'],
        sources={p.name:file_digest(p) for p in sorted((directory/split/'chunks').glob('*.parquet'))})
    if begin!=full_begin or stop!=full_end:
        identity['score_range']={'start':begin.isoformat(),'end':stop.isoformat()}
    return begin,stop,identity


def _checked_scores(output, identity, *, allow_full=False):
    output=Path(output)
    path=output/'identity.json'
    if not path.exists():
        if any(output.glob('????????.parquet')):
            raise ValueError(f'Scores have no input identity: {output}')
        return pd.DataFrame()
    saved=json.loads(path.read_text())
    if saved.get('code_sha256') in _COMPATIBLE_REPLAY_CODE:
        saved['code_sha256']=identity['code_sha256']
    expected=dict(identity)
    if allow_full and 'score_range' not in saved:
        expected.pop('score_range',None)
    if saved!=expected:
        raise ValueError(f'Inference inputs changed; choose a new score output directory: {output}')
    bounds=identity.get('score_range',{})
    return load_scores(output,start=bounds.get('start'),end=bounds.get('end'))


def load_replay_scores(config, checkpoint, directory, split, output, *,
                       min_history_fraction=.5, start=None, end=None, reuse_output=None):
    """Read compatible saved minutes without loading a model; optionally reuse a full replay."""
    begin,stop,identity=_replay_inputs(config,checkpoint,directory,split,min_history_fraction,start,end)
    parts=[]
    if reuse_output is not None and Path(reuse_output)!=Path(output):
        parts.append(_checked_scores(reuse_output,identity,allow_full=True))
    parts.append(_checked_scores(output,identity))
    parts=[p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame()
    combined=pd.concat(parts,ignore_index=True).drop_duplicates('observation_time',keep='last')
    return combined[combined.observation_time.between(begin,stop,inclusive='left')].sort_values('observation_time').reset_index(drop=True)


def scores_complete(scores, start, end):
    """Require the entire selected minute grid, including unavailable minutes."""
    begin,stop=utc(start).tz_localize(None),utc(end).tz_localize(None)
    expected=pd.date_range(begin,stop,freq='min',inclusive='left')
    return (not scores.empty and len(scores)==len(expected)
            and pd.DatetimeIndex(scores.observation_time).sort_values().equals(expected))


def replay_continuous(model, config, checkpoint, directory, split, notebook_path,
                      output, device='cpu', save_every=30, min_history_fraction=.5,
                      *, start=None, end=None, reuse_output=None):
    """Causal scores for [start,end), with past-only warmup and atomic resumption.

    Bounds must be fixed before replay, independently of labels/model scores.
    GT is deliberately not an argument. Unavailable minutes remain in the output.
    A bounded run uses its own directory; a full run can supply compatible scores.
    """
    directory,output=Path(directory),Path(output)
    if not isinstance(save_every,int) or save_every<1:
        raise ValueError('Invalid save cadence')
    begin,end,identity=_replay_inputs(config,checkpoint,directory,split,min_history_fraction,start,end)
    cached=load_replay_scores(config,checkpoint,directory,split,output,
        min_history_fraction=min_history_fraction,start=begin,end=end,reuse_output=reuse_output)
    output.mkdir(parents=True,exist_ok=True)
    atomic_json(identity,output/'identity.json')
    # Materialize reused minutes in the scoped directory, preserving the full run.
    if len(cached):
        for date,day in cached.groupby(cached.observation_time.dt.floor('D')):
            atomic_parquet(day,output/f'{date:%Y%m%d}.parquet')
    if scores_complete(cached,begin,end):
        return cached
    if model is None:
        raise ValueError('Model is needed for the remaining unsaved minutes')
    lookback=int(config['lookback'])
    raw=read_continuous(directory,split)
    raw=raw[raw.time.between(begin-pd.Timedelta(minutes=lookback),end,inclusive='left')].copy()
    quality=raw[['B','V','Np']].notna().rolling(lookback,min_periods=lookback).mean().min(axis=1)
    raw=raw.assign(history_fraction=quality)
    decompose=load_cached_preprocessor(notebook_path,config)
    predictor=RollingPredictor(model,config,decompose,device)
    forecast=raw[raw.time.between(begin,end,inclusive='left')]
    all_dates=forecast.time.dt.floor('D').unique()
    history=raw[raw.time.lt(begin)]
    for sample in history.to_dict('records'):
        predictor.push(sample,predict=False)
    for date in tqdm(all_dates,desc=f'{split}: continuous days',unit='day'):
        date=pd.Timestamp(date)
        day=forecast[forecast.time.dt.floor('D').eq(date)]
        path=output/f'{date:%Y%m%d}.parquet'
        marker=output/f'{date:%Y%m%d}.complete.json'
        previous=pd.read_parquet(path) if path.exists() else pd.DataFrame()
        saved_times=set(previous.observation_time) if len(previous) else set()
        pending=[]
        complete=False
        def flush():
            nonlocal previous,pending
            if pending:
                new=pd.DataFrame(pending)
                combined=pd.concat([previous,new],ignore_index=True).sort_values('observation_time') if len(previous) else new
                atomic_parquet(combined,path)
                previous,pending=combined,[]
        try:
            for sample in tqdm(day.to_dict('records'),desc=str(date.date()),unit='minute',leave=False):
                saved=sample['time'] in saved_times
                eligible=pd.notna(sample['history_fraction']) and sample['history_fraction']>=min_history_fraction
                result=predictor.push(sample,predict=eligible and not saved)
                if saved:
                    continue
                row=dict(observation_time=sample['time'],history_fraction=sample['history_fraction'],
                    score_available=result is not None, p_objectness=np.nan,
                    p_type_SIR_CIR=np.nan,p_type_CME_ICME=np.nan,lag_pred_min=np.nan)
                if result is not None:
                    row.update(p_objectness=result['objectness'],
                        p_type_SIR_CIR=float(result['class_probabilities'][0]),
                        p_type_CME_ICME=float(result['class_probabilities'][1]),lag_pred_min=result['lag_pred_min'])
                pending.append(row)
                if len(pending)>=save_every:
                    flush()
            complete=True
        finally:
            flush()
            if complete:
                atomic_json(dict(rows=len(previous)),marker)
    return load_scores(output)


def load_scores(output, *, start=None, end=None):
    paths=sorted(Path(output).glob('????????.parquet'))
    begin=None if start is None else utc(start).tz_localize(None)
    stop=None if end is None else utc(end).tz_localize(None)
    paths=[p for p in paths if (begin is None or pd.Timestamp(p.stem)+pd.Timedelta(days=1)>begin)
           and (stop is None or pd.Timestamp(p.stem)<stop)]
    if not paths:
        return pd.DataFrame()
    scores=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True).sort_values('observation_time')
    if scores.observation_time.duplicated().any():
        raise ValueError('Duplicate score timestamps')
    if begin is not None:scores=scores[scores.observation_time.ge(begin)]
    if stop is not None:scores=scores[scores.observation_time.lt(stop)]
    return scores.reset_index(drop=True)


def causal_alarms(scores, threshold, confirm_windows=1, cooldown_min=180., max_lag_min=180.):
    """A global cooldown deduplicates alarms; never resets at a catalog event/day.

    Refractory time can suppress close real events; they remain misses in scoring.
    Every emitted alarm is counted, including repeated late/wrong alarms.
    """
    if threshold is not None and not 0<=threshold<=1:
        raise ValueError('threshold must be None or in [0,1]')
    if confirm_windows<1 or int(confirm_windows)!=confirm_windows or cooldown_min<0:
        raise ValueError('Invalid alarm policy')
    z=scores.sort_values('observation_time').copy()
    classes=np.asarray(['SIR_CIR','CME_ICME'])
    probabilities=z[['p_type_SIR_CIR','p_type_CME_ICME']].fillna(-1).to_numpy()
    z['predicted_class']=classes[probabilities.argmax(1)]
    valid=z.score_available & z.lag_pred_min.between(0,max_lag_min)
    z['candidate']=valid & z.p_objectness.ge(threshold) if threshold is not None else False
    run=0;last_time=None;last_class=None;last_alarm=None;accepted=[]
    for row in z.itertuples():
        now=pd.Timestamp(row.observation_time)
        continues=(last_time is not None and 0<(now-last_time).total_seconds()<=90 and row.predicted_class==last_class)
        run=(run+1 if continues else 1) if row.candidate else 0
        emits=run>=confirm_windows and (last_alarm is None or (now-last_alarm).total_seconds()>=cooldown_min*60)
        accepted.append(emits)
        if emits:last_alarm=now
        last_time,last_class=now,row.predicted_class
    z['alarm']=accepted
    z['predicted_event_time']=z.observation_time-pd.to_timedelta(z.lag_pred_min.where(np.isfinite(z.lag_pred_min)&z.lag_pred_min.abs().lt(1e8)),unit='min')
    return z


def score_alarms(decisions, catalog, start, end, deadline_min=180., min_event_coverage=.9):
    """Retrospective one-to-one matching; only [GT,GT+deadline] can be a hit.

    All unmatched alarms are FP. Event boundaries and unavailable measurements
    produce explicitly censored events; no claim of full event recall is made.
    """
    start,end=utc(start).tz_localize(None),utc(end).tz_localize(None)
    z=decisions[decisions.observation_time.between(start,end,inclusive='left')].copy()
    if z.empty:raise ValueError('No scored timeline')
    # Exposure counts actual eligible minute-grid rows, not the calendar span.
    if z.observation_time.duplicated().any():raise ValueError('Duplicate score timestamps')
    events=catalog[catalog.coarse_label.isin(['SIR_CIR','CME_ICME'])].copy()
    events['event_time']=pd.to_datetime(events.event_time,utc=True).dt.tz_convert(None)
    events=events[events.event_time.between(start-pd.Timedelta(minutes=deadline_min),end,inclusive='left')].sort_values('event_time').reset_index(drop=True)
    events['matched_alarm_time']=pd.NaT
    events['detection_delay_min']=np.nan
    events['onset_error_min']=np.nan
    events['coverage_fraction']=0.
    events['evaluable']=False
    for i,event in events.iterrows():
        stop=event.event_time+pd.Timedelta(minutes=deadline_min)
        mask=z.observation_time.between(event.event_time,stop)
        expected_minutes = len(pd.date_range(event.event_time.ceil('min'), stop.floor('min'), freq='min'))
        coverage=float(z.loc[mask,'score_available'].sum())/expected_minutes if expected_minutes else 0.
        coverage=min(1.,coverage)
        events.loc[i,'coverage_fraction']=coverage
        events.loc[i,'evaluable']=event.event_time>=start and stop<end and coverage>=min_event_coverage
    alerts=z[z.alarm].copy()
    alerts['matched_event_id']=None
    alerts['outcome']='false_alarm'
    for index,alarm in alerts.iterrows():
        elapsed=(alarm.observation_time-events.event_time).dt.total_seconds()/60
        candidates=events[events.coarse_label.eq(alarm.predicted_class)&events.matched_alarm_time.isna()&elapsed.between(0,deadline_min)]
        if not candidates.empty:
            best=(candidates.event_time-alarm.predicted_event_time).abs().idxmin()
            events.loc[best,'matched_alarm_time']=alarm.observation_time
            events.loc[best,'detection_delay_min']=elapsed.loc[best]
            events.loc[best,'onset_error_min']=(alarm.predicted_event_time-events.loc[best,'event_time']).total_seconds()/60
            alerts.loc[index,'matched_event_id']=str(events.loc[best,'event_id'])
            alerts.loc[index,'outcome']='timely_typed_detection'
    observed=events[events.evaluable]
    hits=observed[observed.matched_alarm_time.notna()]
    matched=int(alerts.matched_event_id.notna().sum())
    exposure_days=float(z.score_available.sum())/1440
    false=int(len(alerts)-matched)
    summary=dict(calendar_days=(end-start).total_seconds()/86400,score_exposure_days=exposure_days,
        forecast_minutes=len(z),unavailable_minutes=int((~z.score_available).sum()),
        catalog_events=len(events),evaluable_events=len(observed),censored_events=int((~events.evaluable).sum()),
        timely_typed_detections=len(hits),typed_recall_within_180min=len(hits)/len(observed) if len(observed) else np.nan,
        emitted_alarms=len(alerts),false_alarms=false,false_alarms_per_exposure_day=false/exposure_days if exposure_days else np.nan,
        alarm_precision=matched/len(alerts) if len(alerts) else np.nan,
        median_detection_delay_min=float(hits.detection_delay_min.median()) if len(hits) else np.nan,
        onset_mae_min=float(hits.onset_error_min.abs().mean()) if len(hits) else np.nan)
    for name in ['SIR_CIR','CME_ICME']:
        sub=observed[observed.coarse_label.eq(name)]
        summary[f'{name}_events']=len(sub)
        summary[f'{name}_recall_180min']=float(sub.matched_alarm_time.notna().mean()) if len(sub) else np.nan
    return summary,events,alerts


def tune_continuous(scores,catalog,start,end,thresholds=None,confirm_options=(1,2,3),
                    max_false_per_day=0.,min_precision=.95,cooldown_min=180.):
    """Validation ONLY; caller freezes the result before reading test results."""
    thresholds=np.linspace(0,1,101) if thresholds is None else np.asarray(thresholds)
    rows=[]
    for confirm in tqdm(confirm_options,desc='Continuous validation policy'):
        for threshold in thresholds:
            decisions=causal_alarms(scores,float(threshold),confirm,cooldown_min)
            summary,_,_=score_alarms(decisions,catalog,start,end)
            rows.append(dict(threshold=float(threshold),confirm_windows=int(confirm),cooldown_min=cooldown_min,**summary))
    curve=pd.DataFrame(rows)
    good=curve[curve.false_alarms_per_exposure_day.le(max_false_per_day)&curve.alarm_precision.ge(min_precision)&curve.timely_typed_detections.ge(1)]
    if good.empty:return None,curve
    best=good.sort_values(['typed_recall_within_180min','false_alarms_per_exposure_day','threshold'],ascending=[False,True,False]).iloc[0]
    return dict(threshold=float(best.threshold),confirm_windows=int(best.confirm_windows),cooldown_min=float(best.cooldown_min)),curve
