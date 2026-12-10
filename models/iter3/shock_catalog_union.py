"""Versioned, prediction-independent reconciliation of two Wind catalogs.

Only spacecraft Wind times are used. ACE/OMNI timestamps are never imported.
Both the all-confirmed and fast-only views are produced before choosing scope.
"""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd

try:
    from .continuous_data import atomic_json
    from .resumable_inference import atomic_parquet,file_digest
except ImportError:
    from continuous_data import atomic_json
    from resumable_inference import atomic_parquet,file_digest


CONFIRMED={'FF','FR','SF','SR'}
FAST={'FF','FR'}


def reconcile_wind_shocks(ip,cfa,tolerance_min=30):
    ip,cfa=ip.copy(),cfa.copy()
    if 'Spacecraft' in ip:ip=ip[ip.Spacecraft.astype(str).str.strip().str.casefold().eq('wind')]
    for f in [ip,cfa]:f['shock_time']=pd.to_datetime(f.shock_time,utc=True).dt.tz_convert(None)
    ip=ip.drop_duplicates(['shock_time','shock_type']).sort_values('shock_time').reset_index(drop=True)
    cfa=cfa.sort_values('shock_time').reset_index(drop=True)
    if ip.shock_time.duplicated().any():raise ValueError('Conflicting IPShocks duplicates require review')
    it=pd.DatetimeIndex(ip.shock_time).asi8;ct=pd.DatetimeIndex(cfa.shock_time).asi8
    distance=np.abs(it[:,None]-ct[None,:])/60e9
    near=distance<=tolerance_min
    pairs={i:int(np.flatnonzero(near[i])[0]) for i in range(len(ip))
        if near[i].sum()==1 and near[:,np.flatnonzero(near[i])[0]].sum()==1}
    used=set(pairs.values());rows=[];uncertain=[]
    def record(t,mode,ip_type,cfa_type,url,status,scope='confirmed',ip_time=pd.NaT,cfa_time=pd.NaT):
        return dict(shock_time=t,shock_type=mode,ip_type=ip_type,cfa_type=cfa_type,
            ip_time=ip_time,cfa_time=cfa_time,Spacecraft='Wind',cfa_detail_url=url,
            merge_status=status,label_status=scope,
            event_id='Wind_'+pd.Timestamp(t).strftime('%Y%m%dT%H%M%S')+'_'+mode)
    for i,r in ip.iterrows():
        if i in pairs:
            s=cfa.iloc[pairs[i]]
            if s.shock_type not in CONFIRMED:
                uncertain.append(record(r.shock_time,'UNKNOWN',r.shock_type,s.shock_type,s.detail_url,
                    'classification_conflict_with_unclassified_CfA','requires_review',r.shock_time,s.shock_time))
                continue
            mode=r.shock_type if r.shock_type==s.shock_type else 'UNKNOWN'
            rows.append(record(r.shock_time,mode,r.shock_type,s.shock_type,s.detail_url,
                'both_same_type' if mode!='UNKNOWN' else 'both_shock_mode_disagreement',
                ip_time=r.shock_time,cfa_time=s.shock_time))
        else:
            rows.append(record(r.shock_time,r.shock_type,r.shock_type,None,None,
                'IPShocks_only' if not near[i].any() else 'ambiguous_multiple_CfA_neighbours',ip_time=r.shock_time))
    for j,s in cfa.iterrows():
        if j in used:continue
        if near[:,j].any():
            uncertain.append(record(s.shock_time,s.shock_type,None,s.shock_type,s.detail_url,
                'ambiguous_multiple_IP_neighbours','requires_review',cfa_time=s.shock_time))
            continue
        item=record(s.shock_time,s.shock_type,None,s.shock_type,s.detail_url,
            'CfA_only' if s.shock_type in CONFIRMED else 'CfA_unclassified_candidate',
            'confirmed' if s.shock_type in CONFIRMED else 'requires_review',cfa_time=s.shock_time)
        (rows if s.shock_type in CONFIRMED else uncertain).append(item)
    confirmed=pd.DataFrame(rows).sort_values('shock_time').reset_index(drop=True)
    review=pd.DataFrame(uncertain).sort_values('shock_time').reset_index(drop=True) if uncertain else pd.DataFrame(columns=confirmed.columns)
    # A distinct candidate within 30 minutes is not silently merged or promoted
    # from a model detection. Ambiguous counterparts stay in a review table.
    return confirmed,review


def attach_drivers(shocks,structures,tolerance_min=30):
    c=structures.copy()
    for name in ['event_time','interval_start','interval_end']:
        c[name]=pd.to_datetime(c[name],utc=True).dt.tz_convert(None)
    icme=c[c.coarse_label.eq('CME_ICME')];sir=c[c.coarse_label.eq('SIR_CIR')]
    result=shocks.copy();coarse=[];ids=[];reasons=[]
    for s in result.itertuples():
        t=s.shock_time
        a=icme[(icme.event_time-t).abs()<=pd.Timedelta(minutes=tolerance_min)]
        b=sir[(sir.interval_start-pd.Timedelta(minutes=180)<=t)&(sir.interval_end>=t)]
        overlap=icme[(icme.interval_start-pd.Timedelta(minutes=tolerance_min)<=t)&(icme.interval_end>=t)]
        if len(a)==1 and not len(b):label,source,reason=2,a.iloc[0].event_id,'unique_ICME_start_within_30min_weak_time_association'
        elif len(b)==1 and not len(a) and not len(overlap):label,source,reason=1,b.iloc[0].event_id,'unique_HSS_interval_no_ICME_overlap_weak'
        else:label,source,reason=-1,None,'unmatched_or_ambiguous_driver'
        coarse.append(label);ids.append(source);reasons.append(reason)
    result['event_time']=result.shock_time
    result['coarse_id']=coarse;result['source_event_id']=ids;result['driver_association']=reasons
    duplicated=result.coarse_id.eq(2)&result.source_event_id.duplicated(keep=False)
    result.loc[duplicated,['coarse_id','source_event_id','driver_association']]=[-1,None,'multiple_shocks_for_ICME_start']
    result['coarse_label']=result.coarse_id.map({-1:'UNKNOWN',1:'SIR_CIR',2:'CME_ICME'})
    result['fine_label']=np.where(result.coarse_id.eq(1)&result.shock_type.isin(FAST),result.shock_type,'UNKNOWN')
    return result


def freeze_union_catalog(iter_dir):
    root=Path(iter_dir).resolve()
    ip_path=root.parent/'data/processed/wind_shocks.csv'
    cfa_path=root/'data/raw/wind_shock_catalog_cfa_v1/cfa_wind_all_candidates.parquet'
    structure_path=root/'data/processed/wind_catalog_hierarchical.parquet'
    identity=dict(version=2,ip_sha256=file_digest(ip_path),cfa_sha256=file_digest(cfa_path),
        structures_sha256=file_digest(structure_path),code_sha256=file_digest(__file__),
        duplicate_tolerance_min=30,driver_association_tolerance_min=30,
        timestamp_rule='Wind IPShocks for matched events, Wind CfA fractional DOY for CfA-only; never ACE or Earth-shifted',
        positive_rule='explicit FF/FR/SF/SR in at least one catalog, no matched NN conflict',
        disagreement_rule='confirmed physical shock with conflicting modes keeps UNKNOWN subtype; NN conflicts require review',
        driver_labels='weak catalog-time/interval associations, not adjudicated solar source',
        predictions_used=False)
    key=sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    folder=root/'data/processed/wind_shock_union_v2'/key;folder.mkdir(parents=True,exist_ok=True)
    confirmed,review=reconcile_wind_shocks(pd.read_csv(ip_path),pd.read_parquet(cfa_path))
    confirmed=attach_drivers(confirmed,pd.read_parquet(structure_path))
    views={'all_confirmed':confirmed,'fast_only':confirmed[confirmed.shock_type.isin(FAST)].copy()}
    for scope,catalog in views.items():
        catalog=catalog.copy();catalog['event_definition']='Wind_observed_shock_jump_union_v2_'+scope
        atomic_parquet(catalog,folder/f'{scope}.parquet');catalog.to_csv(folder/f'{scope}.csv',index=False)
    atomic_parquet(review,folder/'requires_review.parquet');review.to_csv(folder/'requires_review.csv',index=False)
    atomic_json(identity,folder/'identity.json')
    return folder,views,review
