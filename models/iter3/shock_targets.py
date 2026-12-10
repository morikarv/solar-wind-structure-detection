"""Shock-jump GT. Structure intervals identify a possible driver, never t0.

Unknown driver is a positive detection target with masked ICME/SIR loss.
The interval-based SIR association is weak supervision, recorded explicitly.
"""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd

try:
    from .continuous_data import atomic_json
    from .native_training import merge_ranges
    from .resumable_inference import atomic_parquet, file_digest
except ImportError:
    from continuous_data import atomic_json
    from native_training import merge_ranges
    from resumable_inference import atomic_parquet, file_digest


EVENT_DEFINITION = 'IPShocks_Wind_observed_shock_jump_v1'
PARENTS = {0: 'background', 1: 'SIR_CIR', 2: 'CME_ICME', -1: 'UNKNOWN'}


def associate_drivers(shocks, structures):
    """Conservative, predeclared association; no telemetry or predicted scores.

    ICME: unique start within 15 min, no competing SIR interval.
    SIR: unique [HSS start-180min, HSS end], no ICME interval/start overlap.
    Retain every FF/FR shock, including ambiguous and unmatched shocks.
    """
    s, c = shocks.copy(), structures.copy()
    if 'Spacecraft' in s:
        s = s[s.Spacecraft.astype(str).str.casefold().eq('wind')]
    s = s[s.shock_type.isin(['FF', 'FR'])].copy()
    s['shock_time'] = pd.to_datetime(s.shock_time, utc=True).dt.tz_convert(None)
    s = s.drop_duplicates(['shock_time', 'shock_type'])
    if s.shock_time.duplicated().any():
        raise ValueError('Duplicate shock timestamps require catalog review')
    for name in ['event_time', 'interval_start', 'interval_end']:
        c[name] = pd.to_datetime(c[name], utc=True).dt.tz_convert(None)
    icme, sir = c[c.coarse_label.eq('CME_ICME')], c[c.coarse_label.eq('SIR_CIR')]
    rows = []
    for r in s.sort_values('shock_time').itertuples():
        t = r.shock_time
        a = icme[(icme.event_time-t).abs().le(pd.Timedelta(minutes=15))]
        b = sir[(sir.interval_start-pd.Timedelta(minutes=180)).le(t)&sir.interval_end.ge(t)]
        overlap = icme[(icme.interval_start-pd.Timedelta(minutes=15)).le(t)&icme.interval_end.ge(t)]
        parent, source, reason = -1, None, 'unmatched_or_ambiguous_driver'
        if len(a) == 1 and len(b) == 0:
            parent, source, reason = 2, str(a.iloc[0].event_id), 'unique_ICME_start_within_15min'
        elif len(b) == 1 and len(overlap) == 0 and len(a) == 0:
            parent, source, reason = 1, str(b.iloc[0].event_id), 'unique_HSS_interval_no_ICME_overlap_weak'
        rows.append(dict(event_id='Wind_'+t.strftime('%Y%m%dT%H%M%S')+'_'+r.shock_type,
            event_time=t, shock_time=t, shock_type=r.shock_type, coarse_id=parent,
            coarse_label=PARENTS[parent], fine_label=r.shock_type if parent == 1 else 'UNKNOWN',
            source_event_id=source, driver_association=reason, event_definition=EVENT_DEFINITION))
    result = pd.DataFrame(rows)
    # Multiple shocks near the same ICME start do not get asserted driver labels.
    ambiguous = result.coarse_id.eq(2)&result.source_event_id.duplicated(keep=False)
    result.loc[ambiguous, ['coarse_id','coarse_label','source_event_id','driver_association']] = [
        -1, 'UNKNOWN', None, 'multiple_shocks_for_ICME_start']
    return result


def shock_labels(times, catalog, horizon_min=180):
    """Latest observed shock in [now-180min, now]; never label a future front.

    Background targets are ALL zero, including lag_s. Unknown-driver positives
    have coarse_id=-1; they must never be converted to background.
    """
    t = pd.DatetimeIndex(pd.to_datetime(times, utc=True)).tz_convert(None)
    c = catalog.sort_values('event_time').reset_index(drop=True)
    events = pd.DatetimeIndex(pd.to_datetime(c.event_time, utc=True)).tz_convert(None)
    ix = np.searchsorted(events.asi8, t.asi8, side='right')-1
    safe = np.maximum(ix, 0)
    lag = (t.asi8-events.asi8[safe])/60e9 if len(c) else np.full(len(t), np.inf)
    positive = (ix >= 0)&(lag >= 0)&(lag <= horizon_min)
    coarse = np.zeros(len(t), np.int64)
    fine = np.full(len(t), -1, np.int64)
    ids, onset = np.full(len(t), None, object), np.full(len(t), np.datetime64('NaT'), 'datetime64[ns]')
    if len(c):
        coarse[positive] = c.coarse_id.to_numpy()[safe[positive]]
        ids[positive] = c.event_id.to_numpy()[safe[positive]]
        onset[positive] = events.to_numpy()[safe[positive]]
        fine[positive] = np.where(c.fine_label.to_numpy()[safe[positive]] == 'FF', 0,
                                 np.where(c.fine_label.to_numpy()[safe[positive]] == 'FR', 1, -1))
    return pd.DataFrame(dict(observation_time=t, eventness=positive.astype(np.int64),
        coarse_id=coarse, coarse_label=[PARENTS[int(i)] for i in coarse], fine_id=fine,
        lag_s=np.where(positive, lag*60, 0.), event_id=ids, event_time=onset))


def subtract_ranges(requested, existing):
    """Half-open ranges, with no repeated download of existing native minutes."""
    old = merge_ranges(existing)
    result = []
    for a, b in merge_ranges(requested):
        cursor = a
        for x, y in old:
            if y <= cursor: continue
            if x >= b: break
            if x > cursor: result.append((cursor, min(x, b)))
            cursor = max(cursor, y)
            if cursor >= b: break
        if cursor < b: result.append((cursor, b))
    return result


def prepare_shock_plan(iter_dir, base_native_directory):
    root, base = Path(iter_dir).resolve(), Path(base_native_directory).resolve()
    old = json.loads((base/'plan.json').read_text())
    source = root.parent/'data/processed/wind_shocks.csv'
    structures = root/'data/processed/wind_catalog_hierarchical.parquet'
    catalog = associate_drivers(pd.read_csv(source), pd.read_parquet(structures))
    begin, end = pd.Timestamp(old['training_begin']), pd.Timestamp(old['training_end'])
    tr = catalog[catalog.event_time.between(begin, end)]
    # Full past for the first positive; future endpoints here are separate
    # causal training examples, never future inputs to an earlier example.
    requested = [(max(begin-pd.Timedelta(minutes=299), t.ceil('min')-pd.Timedelta(minutes=300)),
                  min(end+pd.Timedelta(minutes=1), t.ceil('min')+pd.Timedelta(minutes=721))) for t in tr.event_time]
    missing = subtract_ranges(requested, [(p['start'],p['end']) for p in old['chunks']])
    chunks = [dict(start=str(a), end=str(b)) for a,b in missing]
    holdout = root/'data/raw/wind_continuous_v3/plan.json'
    identity = dict(version=1, event_definition=EVENT_DEFINITION,
        source_shocks_sha256=file_digest(source), structure_catalog_sha256=file_digest(structures),
        base_native_directory=str(base.relative_to(root)), base_plan_sha256=file_digest(base/'plan.json'),
        holdout_plan_sha256=file_digest(holdout), training_begin=str(begin), training_end=str(end),
        lookback_min=300, horizon_min=180, chunks=chunks,
        association='ICME unique start +/-15min; SIR unique HSS[-180min,end], no ICME overlap; else UNKNOWN',
        driver_labels='catalog-time association; SIR weak, requires scientific review',
        shock_catalog_code_sha256=file_digest(__file__), test_used=False)
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    folder = root/'data/raw/wind_shock_train_v3'/key
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'plan.json').exists() and json.loads((folder/'plan.json').read_text()) != identity:
        raise ValueError('Shock plan changed')
    atomic_json(identity, folder/'plan.json')
    atomic_parquet(catalog, folder/'shock_catalog.parquet')
    catalog.to_csv(folder/'shock_catalog_review.csv', index=False)
    atomic_json(dict(directory=str(folder.relative_to(root)), key=key), folder.parent/'active_plan.json')
    return identity, folder
