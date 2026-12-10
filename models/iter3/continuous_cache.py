"""Publish a combined cache: reuse train, build continuous held-out feature arrays."""
from pathlib import Path
import json
import os
import shutil

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

try:
    from .continuous_data import read_continuous, label_continuous, utc
    from .decomposition_cache import digest, atomic_json, file_digest
except ImportError:
    from continuous_data import read_continuous, label_continuous, utc
    from decomposition_cache import digest, atomic_json, file_digest


def stream_metadata(raw, catalog, block, split, horizon_min, stride_min):
    begin,end=utc(block['start']).tz_localize(None),utc(block['end']).tz_localize(None)
    grid=pd.date_range(begin,end,freq=f'{stride_min}min',inclusive='left')
    positions=pd.Index(raw.time).get_indexer(grid)
    if (positions<0).any():
        raise ValueError('Continuous source has holes in its timestamp grid; missing values must stay as rows')
    return metadata_at_times(grid,catalog,split,horizon_min),positions


def metadata_at_times(grid,catalog,split,horizon_min):
    grid=pd.DatetimeIndex(grid)
    real=catalog[catalog.coarse_label.isin(['SIR_CIR','CME_ICME'])].copy()
    real['event_time']=pd.to_datetime(real.event_time,utc=True).dt.tz_convert(None)
    real=real.dropna(subset=['event_time']).sort_values(['event_time','event_id']).reset_index(drop=True)
    indices=np.searchsorted(real.event_time.to_numpy(),grid.to_numpy(),side='right')-1
    matched=indices>=0
    elapsed=np.full(len(grid),np.inf)
    elapsed[matched]=(grid.asi8[matched]-pd.DatetimeIndex(real.event_time).asi8[indices[matched]])/60e9
    positive=matched & (elapsed>=0) & (elapsed<=horizon_min)
    meta=pd.DataFrame(dict(observation_time=grid,event=[f'{split}:no_recent_onset']*len(grid),
        event_time=grid,coarse_label='background',fine_label='UNKNOWN',endpoint_min=0.,
        eventness=positive.astype('int8'),lag_s=np.where(positive,elapsed*60,0.)))
    if positive.any():
        selected=real.iloc[indices[positive]]
        meta.loc[positive,'event']=selected.event_id.astype(str).to_numpy()
        meta.loc[positive,'event_time']=selected.event_time.to_numpy()
        meta.loc[positive,'coarse_label']=selected.coarse_label.to_numpy()
        if 'fine_label' in selected:
            meta.loc[positive,'fine_label']=selected.fine_label.fillna('UNKNOWN').to_numpy()
        meta.loc[positive,'endpoint_min']=elapsed[positive]
    labels=label_continuous(grid,catalog,horizon_min)
    meta['ambiguous_types']=labels.ambiguous_types.to_numpy()
    meta['sampling_mode']='continuous_time_grid'
    return meta


def _link_train(source,generation,build_id):
    for name in ['train.npy','train_meta.parquet']:
        src,dst=source/name,generation/name
        if not src.exists():raise FileNotFoundError(f'Missing reusable train: {src}')
        if not dst.exists():
            try:os.link(src,dst)
            except OSError:shutil.copyfile(src,dst)
        if dst.stat().st_size!=src.stat().st_size:
            raise ValueError('Reusable train file size mismatch')
    rows=len(pd.read_parquet(source/'train_meta.parquet'))
    atomic_json(generation/'train.complete.json',dict(build_id=build_id,windows=rows,reused=True))
    return dict(windows=rows,cached=rows,computed=0,empty=0,reused_from=str(source))


def _build_split(raw,meta,positions,config,decompose,generation,split,build_id,checkpoint_every,progress):
    shape=(len(meta),len(config['channels']),*config['shape'])
    output=generation/f'{split}.npy'
    partial=generation/f'.{split}.partial.npy'
    cursor_path=generation/f'{split}.progress.json'
    marker=generation/f'{split}.complete.json'
    meta_path=generation/f'{split}_meta.parquet'
    if marker.exists() and output.exists() and meta_path.exists():
        check=np.load(output,mmap_mode='r')
        valid=check.shape==shape and check.dtype==np.float16 and len(pd.read_parquet(meta_path))==len(meta)
        del check
        if not valid:raise ValueError(f'{split}: completed cache schema mismatch')
        return dict(windows=len(meta),cached=len(meta),computed=0,empty=0)
    cursor=json.loads(cursor_path.read_text())['completed'] if cursor_path.exists() else 0
    if cursor==len(meta) and output.exists() and not partial.exists():
        check=np.load(output,mmap_mode='r')
        valid=check.shape==shape and check.dtype==np.float16
        del check
        if not valid:raise ValueError(f'{split}: final array schema mismatch')
        meta.to_parquet(meta_path,index=False)
        atomic_json(marker,dict(windows=len(meta),build_id=build_id))
        cursor_path.unlink(missing_ok=True)
        return dict(windows=len(meta),cached=len(meta),computed=0,empty=0)
    if cursor and not partial.exists():raise ValueError(f'{split}: resume file is missing')
    array=np.lib.format.open_memmap(partial,mode='r+' if partial.exists() else 'w+',dtype=np.float16,shape=shape)
    if array.shape!=shape:raise ValueError(f'{split}: partial cache shape mismatch')
    initial=cursor
    lookback=int(config['lookback'])
    def checkpoint():
        array.flush()
        atomic_json(cursor_path,dict(completed=cursor,total=len(meta),build_id=build_id))
    try:
        with progress(total=len(meta),initial=cursor,desc=f'{split}: continuous cache',unit='window') as bar:
            for i in range(cursor,len(meta)):
                pos=int(positions[i])
                window=raw.iloc[max(0,pos-lookback+1):pos+1]
                if len(window)!=lookback or (window.time.iloc[-1]-window.time.iloc[0])!=pd.Timedelta(minutes=lookback-1):
                    raise ValueError(f'{split}: not enough causal history for {meta.observation_time.iloc[i]}')
                features,names=decompose(window)
                if list(names)!=config['channels'] or features.shape!=shape[1:] or not np.isfinite(features).all():
                    raise ValueError(f'{split}: invalid feature schema at row {i}')
                quantized=features.astype(np.float16)
                if not np.isfinite(quantized).all():raise ValueError('Feature overflow in float16')
                array[i]=quantized
                cursor=i+1
                if cursor % checkpoint_every==0:checkpoint()
                bar.update(1)
    finally:
        checkpoint()
        del array
    os.replace(partial,output)
    temporary=meta_path.with_suffix('.tmp.parquet')
    meta.to_parquet(temporary,index=False)
    os.replace(temporary,meta_path)
    atomic_json(marker,dict(windows=len(meta),build_id=build_id))
    cursor_path.unlink(missing_ok=True)
    return dict(windows=len(meta),cached=initial,computed=len(meta)-initial,empty=0)


def build_continuous_cache(cache,stream_dir,decompose,feature_config,stride_min=10,checkpoint_every=16,progress=tqdm):
    """Reuse train bytes/normalization; atomically publish all three splits.

    stride_min affects cached validation/test for epoch loss. Notebook 05 still
    evaluates every minute. Partial arrays checkpoint in-place, without a second
    full copy of the held-out feature tensors. One writer per cache is supported.
    """
    if not isinstance(stride_min,int) or stride_min<1 or not isinstance(checkpoint_every,int) or checkpoint_every<1:
        raise ValueError('stride_min and checkpoint_every must be positive integers')
    cache,stream_dir=Path(cache),Path(stream_dir)
    base=json.loads((cache/'config.json').read_text())
    if base.get('target_semantics')!='onset_within_last_180min':
        raise ValueError('First rebuild train for the recent-onset target')
    for key in ['channels','signals','representations','shape','lookback','normalization','versions']:
        if feature_config[key]!=base[key]:
            raise ValueError(f'Train feature contract changed: {key}. Rebuild train first; it cannot be reused')
    # The event-file reader is not used when reusing train or reading the new
    # stream. Its bytecode can also differ between Jupyter cell compilation and
    # a whole-cell CLI compile because imported module calls are compiled differently.
    for name in ['resize1','plane','resize2','ssa_components','decompose_one','decomp','causal_window']:
        if feature_config['code'].get(name)!=base['code'].get(name):
            raise ValueError(f'Train feature contract changed: {name}; rebuild train first')
    plan=json.loads((stream_dir/'plan.json').read_text())
    if file_digest(stream_dir/'catalog.parquet')!=plan['catalog_sha256']:
        raise ValueError('Frozen continuous catalog changed')
    train_storage=base.get('train_origin_storage_dir',base['storage_dir'])
    train_build_id=base.get('train_origin_build_id',base['build_id'])
    train_source=cache/train_storage
    train_meta=pd.read_parquet(train_source/'train_meta.parquet')
    last=(pd.to_datetime(train_meta.event_time,utc=True)+pd.to_timedelta(train_meta.endpoint_min,unit='min')).max()
    if last+pd.Timedelta(minutes=1)>=utc(plan['splits']['validation']['download_start']):
        raise ValueError('Continuous validation history overlaps training inputs')
    if utc(plan['splits']['validation']['end'])>utc(plan['splits']['test']['download_start']):
        raise ValueError('Validation and test inputs overlap')
    catalog=pd.read_parquet(stream_dir/'catalog.parquet')
    raw={};metadata={};positions={};source_hashes={}
    for split in ['validation','test']:
        raw[split]=read_continuous(stream_dir,split,require_complete=True)
        metadata[split],positions[split]=stream_metadata(raw[split],catalog,plan['splits'][split],split,
            float(base['detection_horizon_min']),stride_min)
        source_hashes[split]={p.name:file_digest(p) for p in sorted((stream_dir/split/'chunks').glob('*.parquet'))}
    plan_hash=file_digest(stream_dir/'plan.json')
    if (base.get('evaluation_sampling')=='continuous_time_grid'
            and base.get('eval_stride_min')==stride_min
            and base.get('continuous_plan_sha256')==plan_hash
            and base.get('continuous_sources')==source_hashes):
        current=cache/base['storage_dir']
        for split in ['validation','test']:
            if not (current/f'{split}.complete.json').exists():
                raise ValueError(f'{split}: published cache lacks a completion marker')
            check=np.load(current/f'{split}.npy',mmap_mode='r')
            valid=check.shape==(len(metadata[split]),len(base['channels']),*base['shape']) and check.dtype==np.float16
            del check
            if not valid:raise ValueError(f'{split}: published cache schema mismatch')
        print('Готовые непрерывные validation/test переиспользованы; пересчёт не требуется.',flush=True)
        return base
    build_id=digest(dict(feature_id=base['feature_id'],train_origin_build_id=train_build_id,
        continuous_plan_sha256=plan_hash,sources=source_hashes,stride_min=stride_min,
        cache_builder_sha256=file_digest(__file__)))
    generation=cache/'generations'/build_id
    generation.mkdir(parents=True,exist_ok=True)
    bytes_per=np.prod([len(base['channels']),*base['shape']])*2
    pending=0
    for split in ['validation','test']:
        if not (generation/f'{split}.complete.json').exists():
            cursor_path=generation/f'{split}.progress.json'
            done=json.loads(cursor_path.read_text())['completed'] if cursor_path.exists() else 0
            pending+=(len(metadata[split])-done)*bytes_per
    print(f'Continuous held-out cache: stride={stride_min} min, new writes ≈ {pending/1e9:.2f} GB. Train reused: {train_source}',flush=True)
    if shutil.disk_usage(cache).free < pending+1024**3:
        raise OSError('Not enough free space for continuous cache; increase EVAL_STRIDE_MIN')
    stats={'train':_link_train(train_source,generation,build_id)}
    for split in ['validation','test']:
        stats[split]=_build_split(raw[split],metadata[split],positions[split],base,decompose,generation,split,build_id,checkpoint_every,progress)
        print(split,stats[split],flush=True)
        print(metadata[split].coarse_label.value_counts().to_dict(),flush=True)
        print('eventness:',metadata[split].eventness.value_counts(normalize=True).round(5).to_dict(),flush=True)
    published={**base,'build_id':build_id,'storage_dir':str(generation.relative_to(cache)),
        'train_origin_build_id':train_build_id,'train_origin_storage_dir':train_storage,
        'evaluation_sampling':'continuous_time_grid','eval_stride_min':stride_min,
        'continuous_plan_sha256':plan_hash,'continuous_stream_dir':str(stream_dir.resolve()),
        'continuous_sources':source_hashes,'stats':stats}
    published['sources']={'train':base['sources']['train'],**{
        split:[dict(file=f'continuous/{split}/{name}',sha256=value) for name,value in hashes.items()]
        for split,hashes in source_hashes.items()}}
    atomic_json(cache/'config.json',published)
    print(f'Готово: {generation.resolve()}',flush=True)
    return published
