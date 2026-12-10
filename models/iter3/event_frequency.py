"""Event incidence and recent-onset occupancy with explicit exposure intervals."""
import numpy as np
import pandas as pd


def utc(value):
    return pd.to_datetime(value, utc=True)


def merge_intervals(intervals):
    result = []
    for start, end in sorted((utc(a), utc(b)) for a, b in intervals):
        if pd.isna(start) or pd.isna(end) or end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def overlap_seconds(first, second):
    first, second = merge_intervals(first), merge_intervals(second)
    i = j = 0
    total = 0.
    while i < len(first) and j < len(second):
        a, b = first[i]; c, d = second[j]
        total += max(0., (min(b, d) - max(a, c)).total_seconds())
        if b <= d: i += 1
        else: j += 1
    return total


def frequency_summary(times, exposure, horizon_min=180):
    """Exposure must be valid for BOTH measurements and catalog coverage.

    Uses [onset,onset+horizon); overlaps counted once, not N*horizon.
    Event count includes only onsets inside exposure; prior occupancy may include
    the tail of an event just before the observation interval.
    """
    intervals = merge_intervals(exposure)
    duration = sum((b-a).total_seconds() for a,b in intervals)
    times = pd.DatetimeIndex(utc(times)).dropna().drop_duplicates().sort_values()
    inside = np.zeros(len(times), dtype=bool)
    for a,b in intervals:
        inside |= (times >= a) & (times < b)
    observed = times[inside]
    recent = [(t, t + pd.Timedelta(minutes=horizon_min)) for t in times]
    occupied = overlap_seconds(recent, intervals)
    prior = occupied / duration if duration else np.nan
    gaps = pd.Series(observed).diff().dt.total_seconds().dropna() / 86400
    return dict(events=len(observed), exposure_days=duration/86400,
        events_per_365days=len(observed)*365*86400/duration if duration else np.nan,
        median_interevent_days=float(gaps.median()) if len(gaps) else np.nan,
        p90_interevent_days=float(gaps.quantile(.9)) if len(gaps) else np.nan,
        recent_onset_fraction=prior, no_recent_onset_fraction=1-prior,
        negative_to_positive_time_ratio=(1-prior)/prior if prior > 0 else np.nan,
        horizon_min=horizon_min)
