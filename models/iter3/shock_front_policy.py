"""Vectorized cluster selection with exactly the state used by live voting."""
import numpy as np
import pandas as pd

try:
    from .shock_alarm import AccumulatedShockPolicy,ALARM_COLUMNS
except ImportError:
    from shock_alarm import AccumulatedShockPolicy,ALARM_COLUMNS


def fast_accumulated_alarms(scores,threshold,votes_required=5,window_min=15,
                            onset_tolerance_min=20,dedup_tolerance_min=90,min_span_min=0):
    # Reuse validation of the public policy's parameter contract.
    AccumulatedShockPolicy(threshold,votes_required,window_min,onset_tolerance_min,dedup_tolerance_min,min_span_min)
    if threshold is None:return pd.DataFrame(columns=ALARM_COLUMNS)
    s=scores.sort_values('observation_time')
    times=pd.DatetimeIndex(pd.to_datetime(s.observation_time,utc=True)).tz_convert(None)
    if times.floor('min').duplicated().any():raise ValueError('Duplicate scores')
    mask=s.score_available&s.p_objectness.ge(threshold)&s.lag_pred_min.between(0,180)
    s=s.loc[mask].reset_index(drop=True);times=times[np.asarray(mask)]
    if not len(s):return pd.DataFrame(columns=ALARM_COLUMNS)
    clock=times.asi8;minute=60_000_000_000
    # Construct exactly the scalar Timedelta used by the live callback.
    onset=clock-np.asarray([pd.Timedelta(minutes=float(x)).value for x in s.lag_pred_min],np.int64)
    sir,cme=s.p_type_SIR_CIR.to_numpy(),s.p_type_CME_ICME.to_numpy()
    kinds=np.where(sir>=cme,1,2)
    finite=np.isfinite(sir)&np.isfinite(cme)
    accepted=[];records=[];begin=0;tol=onset_tolerance_min*minute
    has_fine='p_SIR_FF' in s and 'p_SIR_FR' in s
    ff=s.p_SIR_FF.to_numpy() if has_fine else None
    support=np.nan_to_num(np.clip(s.p_SIR_subtype_supported.to_numpy(),0,1),nan=0.) if 'p_SIR_subtype_supported' in s else np.ones(len(s))
    for k,now in enumerate(clock):
        while begin<k and now-clock[begin]>=window_min*minute:begin+=1
        if not finite[k]:continue
        pool=np.arange(begin,k+1)
        pool=pool[finite[pool]&(kinds[pool]==kinds[k])&(np.abs(onset[pool]-onset[k])<=tol)]
        values=onset[pool]
        lefts=np.unique(values[(values<=onset[k])&(onset[k]-values<=tol)])
        membership=(values[None,:]>=lefts[:,None])&(values[None,:]<=lefts[:,None]+tol)
        counts=membership.sum(1)
        earliest=np.min(np.where(membership,clock[pool][None,:],np.iinfo(np.int64).max),axis=1)
        latest=np.max(np.where(membership,clock[pool][None,:],np.iinfo(np.int64).min),axis=1)
        spans=latest-earliest
        mature=(counts>=votes_required)&(spans>=min_span_min*minute)
        choose=np.flatnonzero(mature==mature.max())
        choose=choose[counts[choose]==counts[choose].max()]
        choose=choose[spans[choose]==spans[choose].max()]
        best=int(choose[0])
        if not mature[best]:continue
        used=pool[membership[best]]
        estimated=int(np.median(onset[used]))
        age=(now-estimated)/minute
        if not 0<=age<=180:continue
        accepted=[a for a in accepted if now-a[0]<=360*minute]
        if any(abs(estimated-a[1])<=dedup_tolerance_min*minute for a in accepted):continue
        accepted.append((now,estimated))
        row=dict(alarm_time=times[k],estimated_onset_time=pd.Timestamp(estimated),
            predicted_class='SIR_CIR' if kinds[k]==1 else 'CME_ICME',
            p_objectness=float(s.p_objectness.iloc[k]),accumulated_votes=int(counts[best]),lag_at_alarm_min=age)
        if kinds[k]==1 and has_fine:
            mass=float(support[used].sum());p=float((ff[used]*support[used]).sum()/mass) if mass>1e-12 else .5
            probability=float(support[used].mean())
            subtype=('FF' if p>=.5 else 'FR') if probability>=.5 else 'UNKNOWN'
            row.update(p_SIR_FF=p,p_SIR_FR=1-p,predicted_subtype=subtype)
            if 'p_SIR_subtype_supported' in s:row['p_SIR_subtype_supported']=probability
        records.append(row)
    return pd.DataFrame(records) if records else pd.DataFrame(columns=ALARM_COLUMNS)
