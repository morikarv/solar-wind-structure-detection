"""Audit candidate SIR shock labels without inventing FF/FR supervision."""
import pandas as pd


def sir_shock_candidates(sir, shocks, train_begin, train_end, icme=None):
    """Times within HSS intervals are candidates, not confirmed driver labels.

    Keep time of shock separate from HSS start and flag ICME overlap. A late
    reverse shock must never label a pre-shock early HSS window as FR.
    """
    sir, shocks = sir.copy(), shocks.copy()
    if 'Spacecraft' in shocks:
        shocks = shocks[shocks.Spacecraft.astype(str).str.casefold().eq('wind')]
    shocks = shocks[shocks.shock_type.isin(['FF', 'FR'])].copy()
    shocks['shock_time'] = pd.to_datetime(shocks.shock_time, utc=True, format='mixed').dt.tz_convert(None)
    begin, end = pd.to_datetime([train_begin, train_end], utc=True, format='mixed').tz_convert(None)
    shocks = shocks[shocks.shock_time.between(begin, end)].sort_values('shock_time')
    for name in ['hss_start_time', 'hss_end_time']:
        sir[name] = pd.to_datetime(sir[name], utc=True, errors='coerce', format='mixed').dt.tz_convert(None)
    intervals = []
    if icme is not None:
        for row in icme.itertuples():
            a, b = pd.to_datetime([row.interval_start, row.interval_end], utc=True, format='mixed').tz_convert(None)
            if pd.notna(a) and pd.notna(b): intervals.append((a, b))
    rows = []
    for event in sir.itertuples():
        if pd.isna(event.hss_start_time) or pd.isna(event.hss_end_time): continue
        start, stop = event.hss_start_time-pd.Timedelta(minutes=180), event.hss_end_time
        for shock in shocks[shocks.shock_time.between(start, stop)].itertuples():
            offset = (shock.shock_time-event.hss_start_time).total_seconds()/60
            rows.append(dict(event_id=event.sircat_id, hss_start_time=event.hss_start_time,
                hss_end_time=event.hss_end_time, shock_time=shock.shock_time,
                shock_type=shock.shock_type, shock_minus_hss_start_min=offset,
                shock_inside_first_180min=0 <= offset <= 180,
                shock_after_deadline=offset > 180,
                icme_overlap=any(a <= shock.shock_time <= b for a, b in intervals),
                label_status='candidate_only_requires_driver_review'))
    columns = ['event_id', 'hss_start_time', 'hss_end_time', 'shock_time', 'shock_type',
        'shock_minus_hss_start_min', 'shock_inside_first_180min', 'shock_after_deadline',
        'icme_overlap', 'label_status']
    result = pd.DataFrame(rows, columns=columns)
    if len(result):
        result['shared_between_SIR_intervals'] = result.shock_time.duplicated(keep=False)
    return result
