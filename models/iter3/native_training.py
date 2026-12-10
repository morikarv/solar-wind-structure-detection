"""Resumable native-timestamp training telemetry, isolated from frozen holdouts."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from time import monotonic
import json

import pandas as pd
from tqdm.auto import tqdm

try:
    from .continuous_data import _request, causal_align, atomic_json
    from .resumable_inference import atomic_parquet, file_digest
    from .decomposition_cache import function_signature
except ImportError:
    from continuous_data import _request, causal_align, atomic_json
    from resumable_inference import atomic_parquet, file_digest
    from decomposition_cache import function_signature


def merge_ranges(ranges):
    merged = []
    for begin, end in sorted((pd.Timestamp(a), pd.Timestamp(b)) for a, b in ranges):
        if pd.isna(begin) or pd.isna(end) or end <= begin:
            raise ValueError('Invalid training interval')
        if merged and begin <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((begin, end))
    return merged


def native_plan(iter_dir, include_auxiliary=True):
    """Freeze endpoint-derived ranges; neither validation nor test telemetry read.

    Auxiliary FF/FR rows are explicitly weak interval associations. They are
    windows AFTER the actual shock, never labels for an earlier HSS window.
    """
    root = Path(iter_dir).resolve()
    cache = root/'data/cache/hier_decomp_v3_5h'
    cfg = json.loads((cache/'config.json').read_text())
    meta_path = cache/cfg['storage_dir']/'train_meta.parquet'
    meta = pd.read_parquet(meta_path)
    times = pd.DatetimeIndex(pd.to_datetime(meta.observation_time, utc=True)).tz_convert(None)
    lower, upper = times.min(), times.max()
    intervals = [(t-pd.Timedelta(minutes=299), t+pd.Timedelta(minutes=1)) for t in times]
    auxiliary = []
    candidate_path = cache/'reports/physics_eda'/cfg['build_id'][:16]/'sir_shock_interval_candidates.csv'
    if include_auxiliary and candidate_path.exists():
        candidates = pd.read_csv(candidate_path)
        accepted = candidates[~candidates.icme_overlap & ~candidates.shared_between_SIR_intervals].copy()
        for row in accepted.itertuples():
            shock = pd.to_datetime(row.shock_time, utc=True).tz_convert(None)
            if not lower <= shock <= upper:
                continue
            for lag in [0, 30, 60, 120, 179]:
                t = shock.ceil('min')+pd.Timedelta(minutes=lag)
                if t > upper:
                    continue
                auxiliary.append(dict(observation_time=str(t), event_id=row.event_id,
                    shock_time=str(shock), shock_type=row.shock_type,
                    hss_start_time=str(row.hss_start_time), shock_lag_min=(t-shock).total_seconds()/60,
                    label_provenance='IPShocks type; unique HSS interval; no catalog ICME overlap; weak driver association'))
                intervals.append((t-pd.Timedelta(minutes=299), t+pd.Timedelta(minutes=1)))
    chunks = []
    for a, b in merge_ranges(intervals):
        while a < b:
            stop = min(a+pd.Timedelta(days=7), b)
            chunks.append(dict(start=str(a), end=str(stop)))
            a = stop
    heldout_path = root/'data/raw/wind_continuous_v3/plan.json'
    heldout = json.loads(heldout_path.read_text())
    holdout_begin = pd.to_datetime(heldout['splits']['validation']['download_start'], utc=True).tz_convert(None)
    if max(pd.Timestamp(c['end']) for c in chunks) >= holdout_begin:
        raise ValueError('Native train overlaps held-out warmup')
    identity = dict(version=1, cache_build_id=cfg['build_id'], train_meta_sha256=file_digest(meta_path),
        frozen_holdout_plan_sha256=file_digest(heldout_path), training_begin=str(lower), training_end=str(upper),
        lookback_min=300, horizon_min=180, alignment='causal_backward_mfi_90s_swe_120s',
        alignment_signature=function_signature(causal_align), chunks=chunks,
        auxiliary_candidates_sha256=file_digest(candidate_path) if include_auxiliary and candidate_path.exists() else None,
        auxiliary_rows=auxiliary, test_used=False)
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    folder = root/'data/raw/wind_native_train_v3'/key
    folder.mkdir(parents=True, exist_ok=True)
    plan_path = folder/'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != identity:
        raise ValueError('Existing native train plan differs')
    atomic_json(identity, plan_path)
    atomic_json(dict(plan=str(folder.relative_to(root)), key=key), folder.parent/'active_plan.json')
    return identity, folder


def _key(chunk):
    return pd.Timestamp(chunk['start']).strftime('%Y%m%dT%H%M')


def native_status(directory):
    folder = Path(directory)
    plan = json.loads((folder/'plan.json').read_text())
    rows = []
    for chunk in plan['chunks']:
        key = _key(chunk)
        data, marker = folder/'chunks'/f'{key}.parquet', folder/'chunks'/f'{key}.json'
        complete = data.exists() and marker.exists()
        record = dict(**chunk, key=key, complete=complete)
        if complete:
            record.update(json.loads(marker.read_text()))
        rows.append(record)
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=['start', 'end', 'key', 'complete'])


def _download_chunk(folder, chunk, client_factory=None):
    from cdasws import CdasWs
    key = _key(chunk)
    begin = pd.Timestamp(chunk['start']).tz_localize('UTC')
    end = pd.Timestamp(chunk['end']).tz_localize('UTC')
    client = client_factory() if client_factory else CdasWs(timeout=60, disable_cache=True)
    instruments = {}
    request = dict(start=str(begin-pd.Timedelta(minutes=5)), end=str(end))
    for name in ['mfi', 'swe']:
        path = folder/'sources'/f'{key}_{name}.parquet'
        marker = path.with_suffix('.json')
        if path.exists() and marker.exists() and json.loads(marker.read_text()).get('request') == request:
            frame = pd.read_parquet(path)
        else:
            frame, status = _request(client, name, request['start'], request['end'])
            atomic_parquet(frame, path)
            atomic_json(dict(request=request, status=status, rows=len(frame)), marker)
        instruments[name] = frame
    aligned = causal_align(instruments['mfi'], instruments['swe'], begin, end)
    path = folder/'chunks'/f'{key}.parquet'
    atomic_parquet(aligned, path)
    result = dict(start=chunk['start'], end=chunk['end'], rows=len(aligned),
        B_fraction=float(aligned.B.notna().mean()), SWE_fraction=float(aligned.V.notna().mean()),
        joint_BVN_fraction=float(aligned[['B', 'V', 'Np']].notna().all(axis=1).mean()))
    atomic_json(result, path.with_suffix('.json'))
    return result


def download_native_training(directory, workers=4, max_chunks=None, progress=True):
    """Commit each instrument and aligned chunk independently; restart resumes."""
    if not isinstance(workers, int) or not 1 <= workers <= 4:
        raise ValueError('Use between 1 and 4 CDAWeb workers')
    folder = Path(directory)
    status = native_status(folder)
    jobs = status.loc[~status.complete, ['start', 'end']].to_dict('records')
    if max_chunks is not None:
        jobs = jobs[:max_chunks]
    started, failures = monotonic(), []
    # Write progress before work so it never claims a previous process is live.
    def update():
        current = native_status(folder)
        atomic_json(dict(complete_chunks=int(current.complete.sum()), total_chunks=len(current),
            process_status='running', failures=failures, elapsed_seconds=monotonic()-started), folder/'download_status.json')
    update()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(_download_chunk, folder, chunk): chunk for chunk in jobs}
        for future in tqdm(as_completed(pending), total=len(jobs), disable=not progress, desc='Native train', unit='chunk'):
            try:
                future.result()
            except Exception as error:
                failures.append(dict(**pending[future], error=f'{type(error).__name__}: {error}'))
            update()
    current = native_status(folder)
    atomic_json(dict(complete_chunks=int(current.complete.sum()), total_chunks=len(current),
        process_status='finished_with_errors' if failures else 'finished', failures=failures,
        elapsed_seconds=monotonic()-started), folder/'download_status.json')
    return current


def read_native_training(directory):
    folder = Path(directory)
    status = native_status(folder)
    if not status.complete.all():
        raise ValueError('Native training telemetry is incomplete; resume download first')
    parts = [pd.read_parquet(folder/'chunks'/f'{key}.parquet') for key in status.key]
    frame = pd.concat(parts, ignore_index=True).sort_values('time').reset_index(drop=True)
    if frame.time.duplicated().any():
        raise ValueError('Overlapping native training chunks')
    return frame
