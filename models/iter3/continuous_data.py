"""Independent, resumable Wind time blocks for realistic validation/test."""
from pathlib import Path
import json
import os
import time
from uuid import uuid4

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

try:
    from .resumable_inference import atomic_parquet, file_digest
except ImportError:
    from resumable_inference import atomic_parquet, file_digest

DATASETS = {
    'mfi': ('WI_H0_MFI', ['BF1', 'BGSE'], {'B': ('BF1', None), 'Bx': ('BGSE', 0), 'By': ('BGSE', 1), 'Bz': ('BGSE', 2)}),
    'swe': ('WI_H1_SWE', ['Proton_Np_nonlin', 'Proton_V_nonlin', 'Proton_VX_nonlin', 'Proton_VY_nonlin', 'Proton_VZ_nonlin', 'Proton_W_nonlin'],
            {'Np': ('Proton_Np_nonlin', None), 'V': ('Proton_V_nonlin', None), 'Vx': ('Proton_VX_nonlin', None),
             'Vy': ('Proton_VY_nonlin', None), 'Vz': ('Proton_VZ_nonlin', None), 'W': ('Proton_W_nonlin', None)})}


def create_plan(iter_dir, days=90):
    """Freeze dates before model selection. Existing plan is never overwritten."""
    iter_dir = Path(iter_dir).resolve()
    root = iter_dir/'data/raw/wind_continuous_v3'
    if (root/'plan.json').exists():
        return json.loads((root/'plan.json').read_text())
    cache = iter_dir/'data/cache/hier_decomp_v3_5h'
    candidates = [p for p in (cache/'generations').iterdir()
        if (p/'train.complete.json').exists() and (p/'validation.complete.json').exists()]
    if not candidates:
        raise ValueError('Finish train and validation cache first to freeze held-out dates')
    generation = max(candidates, key=lambda p: (p/'validation.complete.json').stat().st_mtime)
    train = pd.read_parquet(generation/'train_meta.parquet')
    val = pd.read_parquet(generation/'validation_meta.parquet')
    if (generation/'test_meta.parquet').exists():
        test_start = utc(pd.read_parquet(generation/'test_meta.parquet').event_time.min())
    else:
        rows=[]
        for path in (iter_dir/'data/raw/wind_hierarchical_events').glob('*.parquet'):
            row=pd.read_parquet(path,columns=['event_time','coarse_label']).iloc[0]
            rows.append(dict(event_time=utc(row.event_time),coarse_label=row.coarse_label))
        frame=pd.DataFrame(rows)
        coverage=frame[frame.coarse_label.ne('background')].groupby('coarse_label').event_time.agg(['min','max'])
        frame=frame[frame.event_time.between(coverage['min'].max(),coverage['max'].min())].sort_values('event_time')
        index=int(.7*len(frame))+int(.15*len(frame))
        test_start=frame.iloc[index].event_time
    blocks={}
    for name, start in [('validation',utc(val.event_time.min())),('test',test_start)]:
        first=(start+pd.offsets.MonthBegin(1)).normalize()
        blocks[name]=dict(start=str(first),end=str(first+pd.Timedelta(days=days)),
                          download_start=str(first-pd.Timedelta(minutes=300)))
    train_end=(pd.to_datetime(train.event_time,utc=True)+pd.to_timedelta(train.endpoint_min,unit='min')).max()
    if utc(blocks['validation']['download_start'])<=train_end:
        raise ValueError('Stream warmup overlaps training data')
    if utc(blocks['validation']['end'])>test_start or utc(blocks['test']['download_start'])<=utc(blocks['validation']['end']):
        raise ValueError('Blocks overlap held-out split boundaries; reduce days')
    plan=dict(version=1,source_generation=generation.name,training_latest_endpoint=str(train_end),
        lookback_min=300,horizon_min=180,chunk_days=7,alignment='causal_backward_mfi_90s_swe_120s',
        choice='first full month in held-out split; fixed duration; not selected by scores/event count',splits=blocks)
    catalog=iter_dir/'data/processed/wind_catalog_hierarchical.parquet'
    root.mkdir(parents=True,exist_ok=True)
    atomic_parquet(pd.read_parquet(catalog),root/'catalog.parquet')
    plan['catalog_sha256']=file_digest(root/'catalog.parquet')
    atomic_json(plan,root/'plan.json')
    return plan


def utc(value):
    return pd.Timestamp(value).tz_localize('UTC') if pd.Timestamp(value).tzinfo is None else pd.Timestamp(value).tz_convert('UTC')


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def causal_align(mfi, swe, start, end):
    """Last record at/before grid time; nulls never filled from future records.

    MFI timestamps are at :30 seconds. Rounding to nearest minute can both leak
    future values and create artificial every-other-minute holes. Keep timestamps
    and use a backward join with explicit maximum age instead.
    """
    start, end = utc(start).tz_localize(None), utc(end).tz_localize(None)
    result = pd.DataFrame({'time': pd.date_range(start, end, freq='min', inclusive='left')})
    for name, source, age in [('mfi', mfi, '90s'), ('swe', swe, '2min')]:
        frame = source.copy()
        frame['time'] = pd.to_datetime(frame.time, utc=True).dt.tz_convert(None)
        frame = frame.dropna(subset=['time']).sort_values('time').drop_duplicates('time', keep='last')
        frame = frame.rename(columns={'time': f'{name}_time'})
        result = pd.merge_asof(result, frame, left_on='time', right_on=f'{name}_time',
                               direction='backward', tolerance=pd.Timedelta(age))
    for column in [*DATASETS['mfi'][2], *DATASETS['swe'][2]]:
        values = pd.to_numeric(result[column], errors='coerce')
        result[column] = values.where(np.isfinite(values) & values.abs().lt(1e30))
    result['Tp'] = 60.5734578 * result.W ** 2
    for name in ['mfi', 'swe']:
        result[f'{name}_age_s'] = (result.time - result[f'{name}_time']).dt.total_seconds()
    return result


def decode_source(data, mapping):
    if data is None:
        return pd.DataFrame({'time': pd.Series([], dtype='datetime64[ns]'),
                             **{column: pd.Series([], dtype=float) for column in mapping}})
    epoch = next((key for key in data.coords if 'epoch' in key.lower()), None)
    if epoch is None:
        epoch = next((key for key in data if 'epoch' in key.lower()), None)
    if epoch is None:
        raise ValueError('No source Epoch coordinate')
    times = pd.to_datetime(np.asarray(data[epoch]), utc=True).tz_convert(None)
    result = pd.DataFrame({'time': times})
    for column, (key, component) in mapping.items():
        if key not in data:
            raise ValueError(f'Missing CDAWeb variable: {key}')
        variable = data[key]
        values = np.ma.asarray(variable, dtype=float).filled(np.nan)
        if component is not None:
            values = values[:, component]
        values = np.array(values, copy=True)
        for attr in ['FILLVAL', '_FillValue', 'missing_value']:
            for fill in np.asarray(variable.attrs.get(attr, [])).ravel():
                values[values == float(fill)] = np.nan
        for attr, compare in [('VALIDMIN', np.less), ('VALIDMAX', np.greater)]:
            if attr in variable.attrs:
                bound = np.asarray(variable.attrs[attr], dtype=float).ravel()
                bound = bound[component] if component is not None and len(bound)>1 else bound[0]
                values[compare(values, bound)] = np.nan
        result[column] = np.where(np.isfinite(values) & (abs(values)<1e30), values, np.nan)
    return result


def _request(client, name, start, end, retries=3):
    from cdasws.datarepresentation import DataRepresentation
    dataset, variables, mapping = DATASETS[name]
    last = None
    for attempt in range(retries):
        try:
            status, data = client.get_data(dataset, variables,
                utc(start).strftime('%Y-%m-%dT%H:%M:%SZ'), utc(end).strftime('%Y-%m-%dT%H:%M:%SZ'),
                dataRepresentation=DataRepresentation.XARRAY)
            code = status.get('http', {}).get('status_code')
            if data is not None and code in (None, 200):
                return decode_source(data, mapping), 'data'
            if code in (204, 404):
                return decode_source(None, mapping), 'no_data'
            raise RuntimeError(f'{dataset}: {status}')
        except (Exception,) as error:
            last = error
            if attempt+1 < retries:
                time.sleep(min(10., 2.**attempt))
    raise RuntimeError(f'{dataset}: retries exhausted: {last}') from last


def iter_chunks(plan, split):
    block = plan['splits'][split]
    begin, stop = utc(block['download_start']), utc(block['end'])
    step = pd.Timedelta(days=plan.get('chunk_days', 7))
    while begin < stop:
        end = min(begin+step, stop)
        yield begin, end
        begin = end


def download_continuous(directory, splits=None, max_chunks=None, client=None):
    """Resume instrument-by-instrument. No writes to the existing event cache."""
    directory = Path(directory)
    plan = json.loads((directory/'plan.json').read_text())
    if client is None:
        from cdasws import CdasWs
        client = CdasWs(timeout=60, disable_cache=True)
    done = 0
    jobs = [(split,a,b) for split in (splits or ['validation','test']) for a,b in iter_chunks(plan, split)]
    for split, begin, end in tqdm(jobs, desc='Continuous Wind', unit='chunk'):
        folder = directory/split/'chunks'
        key = begin.strftime('%Y%m%dT%H%M')
        output, marker = folder/f'{key}.parquet', folder/f'{key}.complete.json'
        if marker.exists() and output.exists():
            continue
        if max_chunks is not None and done >= max_chunks:
            break
        sources = {}
        for name in DATASETS:
            source = directory/split/'sources'/f'{key}_{name}.parquet'
            source_marker = source.with_suffix('.json')
            identity = dict(dataset=DATASETS[name][0], start=str(begin-pd.Timedelta(minutes=5)), end=str(end))
            if source.exists() and source_marker.exists() and json.loads(source_marker.read_text()).get('request') == identity:
                sources[name] = pd.read_parquet(source)
            else:
                frame, status = _request(client, name, begin-pd.Timedelta(minutes=5), end)
                atomic_parquet(frame, source)
                atomic_json(dict(request=identity, status=status, rows=len(frame)), source_marker)
                sources[name] = frame
        frame = causal_align(sources['mfi'], sources['swe'], begin, end)
        atomic_parquet(frame, output)
        atomic_json(dict(start=str(begin), end=str(end), rows=len(frame),
            b_valid_fraction=float(frame.B.notna().mean()),
            v_valid_fraction=float(frame.V.notna().mean()),
            joint_valid_fraction=float(frame[['B','V','Np']].notna().all(axis=1).mean())), marker)
        done += 1
    return download_status(directory)


def download_status(directory):
    directory = Path(directory)
    plan = json.loads((directory/'plan.json').read_text())
    rows=[]
    for split in plan['splits']:
        for begin,end in iter_chunks(plan, split):
            marker = directory/split/'chunks'/f'{begin:%Y%m%dT%H%M}.complete.json'
            record = dict(split=split, start=str(begin), end=str(end), complete=marker.exists())
            if marker.exists():
                record.update(json.loads(marker.read_text()))
            rows.append(record)
    return pd.DataFrame(rows)


def read_continuous(directory, split, require_complete=True):
    directory = Path(directory)
    status = download_status(directory)
    status = status[status.split.eq(split)]
    if require_complete and not status.complete.all():
        raise ValueError(f'{split}: download incomplete; resume notebook 01b first')
    parts=[]
    for path in sorted((directory/split/'chunks').glob('*.parquet')):
        if path.with_suffix('.complete.json').exists():
            parts.append(pd.read_parquet(path))
    if not parts:
        return pd.DataFrame()
    frame = pd.concat(parts, ignore_index=True).sort_values('time')
    if frame.time.duplicated().any():
        raise ValueError('Overlapping stream chunks')
    return frame.reset_index(drop=True)


def label_continuous(times, catalog, horizon_min=180):
    """Retrospective labels ONLY. No GT columns are supplied to the predictor.

    Keep both type targets where two catalog onsets overlap; do not invent a
    background sample or silently choose a single class for ambiguous windows.
    """
    now = pd.DatetimeIndex(pd.to_datetime(times, utc=True)).tz_convert(None)
    real = catalog[catalog.coarse_label.isin(['SIR_CIR','CME_ICME'])].copy()
    real['event_time'] = pd.to_datetime(real.event_time, utc=True).dt.tz_convert(None)
    out = pd.DataFrame({'time': now})
    for name in ['SIR_CIR','CME_ICME']:
        starts = pd.DatetimeIndex(real.loc[real.coarse_label.eq(name),'event_time'].dropna().drop_duplicates().sort_values())
        indices = np.searchsorted(starts.asi8, now.asi8, side='right')-1
        elapsed = np.full(len(now), np.inf)
        valid=indices>=0
        elapsed[valid]=(now.asi8[valid]-starts.asi8[indices[valid]])/60e9
        out[f'gt_{name}'] = (valid & (elapsed<=horizon_min)).astype('int8')
    out['gt_recent_event'] = out[['gt_SIR_CIR','gt_CME_ICME']].any(axis=1).astype('int8')
    out['ambiguous_types'] = out.gt_SIR_CIR.eq(1) & out.gt_CME_ICME.eq(1)
    out['target_class'] = np.select([out.ambiguous_types,out.gt_SIR_CIR.eq(1),out.gt_CME_ICME.eq(1)],
                                    ['multiple','SIR_CIR','CME_ICME'], default='no_recent_onset')
    return out
