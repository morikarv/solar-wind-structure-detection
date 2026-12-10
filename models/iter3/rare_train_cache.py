"""Sample a rare-onset train dataset from TRAIN-only measurement windows."""
from hashlib import sha256
from pathlib import Path
import json
import math
import os
import shutil

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

try:
    from .continuous_cache import metadata_at_times, _build_split
    from .decomposition_cache import digest, atomic_json, file_digest
except ImportError:
    from continuous_cache import metadata_at_times, _build_split
    from decomposition_cache import digest, atomic_json, file_digest


def load_train_pool(cache,events_dir,config,progress=tqdm):
    """Only the original train source manifest; held-out files never enter pool."""
    source_dir=config.get('train_episode_source_storage_dir',config.get('train_origin_storage_dir',config['storage_dir']))
    original=pd.read_parquet(Path(cache)/source_dir/'train_meta.parquet')
    if 'observation_time' in original:
        lower=pd.to_datetime(original.observation_time,utc=True).min()
        upper=pd.to_datetime(original.observation_time,utc=True).max()
    else:
        lower=pd.to_datetime(original.event_time,utc=True).min()
        upper=(pd.to_datetime(original.event_time,utc=True)+pd.to_timedelta(original.endpoint_min,unit='min')).max()
    lower,upper=lower.tz_convert(None),upper.tz_convert(None)
    frames=[]
    for source in progress(sorted(config['sources']['train'],key=lambda x:x['file']),desc='Train: existing measurements',unit='file'):
        path=Path(events_dir)/source['file']
        if file_digest(path)!=source['sha256']:
            raise ValueError(f'Train source changed: {path}; rebuild the original train first')
        frame=pd.read_parquet(path,columns=['time',*config['signals']])
        frame['time']=pd.to_datetime(frame.time,utc=True).dt.tz_convert(None)
        for name in config['signals']:
            values=pd.to_numeric(frame[name],errors='coerce')
            frame[name]=values.where(np.isfinite(values)&values.abs().lt(1e30))
        frames.append(frame)
    raw=pd.concat(frames,ignore_index=True)
    # Merge overlapping requests deterministically; never count one timestamp twice.
    raw['_quality']=raw[config['signals']].notna().sum(axis=1).astype('int8')
    raw=raw.sort_values(['time','_quality'],ascending=[True,False],kind='stable').drop_duplicates('time',keep='first').drop(columns='_quality').reset_index(drop=True)
    # Original episode files rounded native timestamps to the nearest minute.
    # Their values may contain observations up to 30 seconds after that label.
    # A conservative 1-minute delay makes their source timestamps strictly past;
    # it cannot recover the original native samples. Reindex prevents carrying a
    # record across an actual gap in the available train timeline.
    delayed=raw.set_index('time')[config['signals']].shift(freq='1min')
    raw.loc[:,config['signals']]=delayed.reindex(pd.DatetimeIndex(raw.time)).to_numpy()
    return raw,lower,upper,source_dir


def sample_rare_train(raw,catalog,begin,end,lookback,target_fraction,positive_per_event=3,stride_min=10,seed=42,horizon_min=180):
    """Select distinct negatives uniformly in available train time, without replacement.

    Positive examples are stratified across the first 180 minutes per event.
    Matching a desired prior is controlled sampling, not a claim of complete
    natural-time coverage. Gaps and the train cut are respected before sampling.
    """
    if (not 0<target_fraction<1 or not isinstance(positive_per_event,int) or positive_per_event<1
            or not isinstance(stride_min,int) or stride_min<1):
        raise ValueError('Invalid prior or sampling settings')
    raw=raw.sort_values('time').reset_index(drop=True)
    times=pd.DatetimeIndex(raw.time)
    if not times.is_unique:raise ValueError('Duplicate source timestamps')
    begin=pd.to_datetime(begin,utc=True).tz_convert(None)
    end=pd.to_datetime(end,utc=True).tz_convert(None)
    indices=np.arange(len(raw))
    starts=np.r_[True,np.diff(times.asi8)!=60_000_000_000]
    run_starts=np.maximum.accumulate(np.where(starts,indices,0))
    eligible=(indices-run_starts>=lookback-1)&(times>=begin)&(times<=end)
    eligible &= (times.asi8 % (stride_min*60_000_000_000))==0
    positions=indices[eligible]
    meta=metadata_at_times(times[eligible],catalog,'train',horizon_min)
    # Remove wholly unobserved histories using availability only, never labels.
    signal_columns=[name for name in raw if name!='time' and pd.api.types.is_numeric_dtype(raw[name])]
    available=raw[signal_columns].notna().any(axis=1)
    if not len(available):raise ValueError('No training measurements')
    past=available.rolling(lookback,min_periods=lookback).sum().to_numpy()[positions]
    usable=past>0
    meta=meta.loc[usable].reset_index(drop=True);positions=positions[usable]
    rng=np.random.default_rng(seed)
    positive=[]
    for _,group in meta[meta.eventness.eq(1)].groupby('event',sort=True):
        group=group.sort_values('endpoint_min')
        # Equal-sized chronological bins retain early/middle/late examples.
        bins=np.array_split(group.index.to_numpy(),min(positive_per_event,len(group)))
        positive.extend(int(rng.choice(part)) for part in bins if len(part))
    positive=np.asarray(positive,dtype=int)
    if not len(positive):raise ValueError('No positive training events in available train data')
    negatives=meta.index[meta.eventness.eq(0)].to_numpy()
    required=math.ceil(len(positive)*(1-target_fraction)/target_fraction)
    if required>len(negatives):
        # Keep one example per event before removing events or duplicating negatives.
        per_event=meta.loc[positive].groupby('event').size()
        while required>len(negatives) and (per_event>1).any():
            remove=[]
            for event in sorted(per_event.index[per_event>1]):
                choices=positive[meta.loc[positive,'event'].to_numpy()==event]
                remove.append(int(rng.choice(choices)))
            positive=np.setdiff1d(positive,np.asarray(remove))
            per_event=meta.loc[positive].groupby('event').size()
            required=math.ceil(len(positive)*(1-target_fraction)/target_fraction)
        if required>len(negatives):
            raise ValueError('Insufficient distinct negative train windows. Decrease TRAIN_POOL_STRIDE_MIN or download more TRAIN-only background; negatives will not be duplicated.')
    negative=rng.choice(negatives,size=required,replace=False)
    chosen=np.sort(np.r_[positive,negative])
    selected=meta.loc[chosen].reset_index(drop=True)
    selected['sampling_mode']='rare_onset_train'
    report=dict(target_fraction=target_fraction,actual_fraction=float(selected.eventness.mean()),
        positive_windows=int(selected.eventness.sum()),negative_windows=int(selected.eventness.eq(0).sum()),
        negative_to_positive_ratio=float(selected.eventness.eq(0).sum()/selected.eventness.sum()),
        positive_events=int(selected.loc[selected.eventness.eq(1),'event'].nunique()),
        candidate_positive_windows=int(meta.eventness.sum()),candidate_negative_windows=len(negatives),
        wholly_missing_history_candidates=int((~usable).sum()),
        selected_ambiguous_type_windows=int(selected.ambiguous_types.sum()),
        positive_windows_by_class=selected.loc[selected.eventness.eq(1),'coarse_label'].value_counts().to_dict(),
        positive_events_by_class=selected.loc[selected.eventness.eq(1)].groupby('coarse_label').event.nunique().to_dict(),
        positive_windows_per_event_limit=positive_per_event,pool_stride_min=stride_min,seed=seed,
        covered_train_minutes=len(raw),sampling_basis='train-only available time; configured calendar prior; no negative replacement')
    report['train_alignment']='rounded_episode_measurements_delayed_1min_conservatively'
    return selected,positions[chosen],report


def build_rare_train_cache(cache,events_dir,catalog_path,decompose,feature_config,
                           target_fraction=None,positive_per_event=3,stride_min=10,seed=42,
                           checkpoint_every=16,progress=tqdm,plan_only=False):
    cache=Path(cache);base=json.loads((cache/'config.json').read_text())
    if base.get('evaluation_sampling')!='continuous_time_grid':
        raise ValueError('Build continuous validation/test in 02 first')
    for name in ['channels','signals','shape','lookback','normalization','representations','versions']:
        if feature_config[name]!=base[name]:raise ValueError(f'Feature contract changed: {name}')
    for name in ['resize1','plane','resize2','ssa_components','decompose_one','decomp','causal_window']:
        if feature_config['code'].get(name)!=base['code'].get(name):raise ValueError(f'Feature function changed: {name}')
    prior_basis='train_calendar_proxy_unverified' if target_fraction is None else 'explicit_train_sampling_configuration'
    target_fraction=float(base['train_recent_event_prior_estimate'] if target_fraction is None else target_fraction)
    settings=dict(target_fraction=target_fraction,positive_per_event=int(positive_per_event),stride_min=int(stride_min),seed=int(seed))
    if (base.get('train_sampling')=='rare_onset_train' and base.get('train_sampling_settings')==settings
            and base.get('train_sampler_sha256')==file_digest(__file__)):
        print('Train уже пересобран с выбранным соотношением; повторный расчёт не требуется.',flush=True)
        return base
    raw,begin,end,origin=load_train_pool(cache,events_dir,base,progress)
    # Labels and prior use only the training interval; no held-out telemetry is read.
    catalog=pd.read_parquet(catalog_path)
    meta,positions,report=sample_rare_train(raw,catalog,begin,end,int(base['lookback']),target_fraction,
        positive_per_event,stride_min,seed,float(base['detection_horizon_min']))
    if meta.observation_time.max()>end:raise ValueError('Train sampling crossed the original train cut')
    print('TRAIN SAMPLING PLAN:',json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    if plan_only:return report
    plan=json.loads((Path(base['continuous_stream_dir'])/'plan.json').read_text())
    if pd.Timestamp(meta.observation_time.max()).tz_localize('UTC')>=pd.Timestamp(plan['splits']['validation']['download_start']):
        raise ValueError('New train overlaps held-out history')
    meta_hash=sha256(pd.util.hash_pandas_object(meta,index=False).to_numpy().tobytes()).hexdigest()
    build_id=digest(dict(train_origin=origin,sources=base['sources']['train'],feature_id=base['feature_id'],
        sampler_sha256=file_digest(__file__),settings=settings,meta_hash=meta_hash,
        validation_sources=base['continuous_sources'],continuous_plan_sha256=base['continuous_plan_sha256'],
        eval_stride_min=base['eval_stride_min']))
    generation=cache/'generations'/build_id;generation.mkdir(parents=True,exist_ok=True)
    cursor_path=generation/'train.progress.json'
    done=json.loads(cursor_path.read_text())['completed'] if cursor_path.exists() else 0
    needed=(len(meta)-done)*len(base['channels'])*int(np.prod(base['shape']))*2
    print(f'Новый train: {len(meta):,} окон, осталось записать ≈ {needed/1e9:.2f} GB. Validation/test не пересчитываются.',flush=True)
    if shutil.disk_usage(cache).free<needed+1024**3:raise OSError('Not enough space for the new train cache')
    atomic_json(generation/'train_sampling_plan.json',report)
    stats={**base['stats']}
    stats['train']=_build_split(raw,meta,positions,base,decompose,generation,'train',build_id,checkpoint_every,progress)
    current=cache/base['storage_dir']
    for split in ['validation','test']:
        if not (current/f'{split}.complete.json').exists():raise ValueError(f'{split} is not complete')
        for suffix in ['npy','_meta.parquet']:
            name=f'{split}.{suffix}' if suffix=='npy' else f'{split}{suffix}'
            target=generation/name
            if not target.exists():
                try:os.link(current/name,target)
                except OSError:shutil.copyfile(current/name,target)
        atomic_json(generation/f'{split}.complete.json',dict(build_id=build_id,windows=base['stats'][split]['windows'],reused=True))
        stats[split]={**base['stats'][split],'computed':0,'cached':base['stats'][split]['windows']}
    published={**base, 'build_id':build_id,'storage_dir':str(generation.relative_to(cache)),
        'train_origin_build_id':build_id,'train_origin_storage_dir':str(generation.relative_to(cache)),
        'train_episode_source_storage_dir':origin,'train_sampling':'rare_onset_train',
        'train_alignment':'rounded_episode_measurements_delayed_1min_conservatively',
        'train_objectness_reference_prior':target_fraction,'train_prior_sampling_basis':prior_basis,
        'train_sampling_settings':settings,'train_sampling_report':report,'train_sampler_sha256':file_digest(__file__),
        'stats':stats}
    published['sources']={**base['sources'],'train':[
        dict(file=row['file'],sha256=row['sha256']) for row in base['sources']['train']]}
    atomic_json(cache/'config.json',published)
    print(f'Готово: {generation.resolve()}. Validation/test переиспользованы без пересчёта.',flush=True)
    return published
