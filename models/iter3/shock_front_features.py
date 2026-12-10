"""Causal, multichannel change-point statistics inside a 300-minute buffer.

Front proposals come from measurements only. A change score compares within-
segment variability with the jump between adjacent pre/post means. Its value
is a diagnostic, not a calibrated probability or proof of an MHD shock.
"""
import numpy as np
import pandas as pd

try:
    from .physics_eda import physical_quantities
except ImportError:
    from physics_eda import physical_quantities


FRONT_COLUMNS = ['B','Np','Tp','V','Pdyn_nPa','beta_p','VA_kms','entropy_proxy']


def _prefix(frame):
    values=frame.to_numpy(float)
    finite=np.isfinite(values)
    x=np.where(finite,values,0.)
    return tuple(np.vstack([np.zeros((1,x.shape[1])), np.cumsum(a,axis=0)])
                 for a in [x,x*x,finite.astype(float)])


def _moments(prefix, ticks, left, right):
    """Closed minute intervals; gaps count against expected coverage."""
    a=np.searchsorted(ticks,left)
    b=np.searchsorted(ticks,right,side='right')
    s,s2,n=[x[b]-x[a] for x in prefix]
    count=np.maximum(n,1)
    mean=s/count
    var=np.maximum(0.,s2/count-mean*mean)
    expected=((right-left)/60_000_000_000+1)[...,None]
    enough=(n>=np.maximum(2.,expected*.5))&(expected>0)
    return np.where(enough,mean,np.nan),np.where(enough,var,np.nan),n/np.maximum(expected,1)


def front_features(raw,endpoints,block_size=256):
    frame=raw[['time','B','V','Np','Tp']].copy()
    frame['time']=pd.to_datetime(frame.time,utc=True).dt.tz_convert(None)
    frame=frame.sort_values('time').set_index('time')
    target=pd.DatetimeIndex(pd.to_datetime(endpoints,utc=True)).tz_convert(None)
    if not frame.index.is_unique or not target.is_unique:raise ValueError('Duplicate measurement/endpoint times')
    if not (frame.index==frame.index.floor('min')).all() or not (target==target.floor('min')).all():
        raise ValueError('Supply causally aligned minute timestamps')
    frame=physical_quantities(frame)
    # Log changes for positive plasma quantities. Speed is scaled linearly;
    # entropy_proxy is already logarithmic and can be signed.
    transformed=pd.DataFrame(index=frame.index)
    for name in FRONT_COLUMNS:
        a=frame[name].astype(float)
        transformed[name]=a/100 if name=='V' else (a if name=='entropy_proxy' else np.log(a.where(a>0)))
    prefix=_prefix(transformed)
    ticks=frame.index.asi8;minute=60_000_000_000
    chunks=[]
    for start in range(0,len(target),block_size):
        now=target[start:start+block_size].asi8
        candidate=now[:,None]-np.arange(180)[None,:]*minute
        rows={}
        for width in [15,30]:
            pre,pre_var,pre_cov=_moments(prefix,ticks,candidate-width*minute,candidate-minute)
            post_end=np.minimum(candidate+(width-1)*minute,now[:,None])
            post,post_var,post_cov=_moments(prefix,ticks,candidate,post_end)
            delta=post-pre
            # Floors specify useful numerical units, not fitted population
            # normalization. Absolute shock amplitudes also remain features.
            floors=np.array([.03,.05,.1,.03,.05,.1,.05,.1])
            snr=delta*delta/(pre_var+post_var+floors*floors)
            core=snr[...,:4]
            valid=np.isfinite(core).sum(-1)>=3
            post_length=(post_end-candidate)/minute+1
            maturity=np.minimum(1,post_length/10)
            terms=np.log1p(core)
            significance=np.nansum(terms,axis=-1)/np.maximum(1,np.isfinite(terms).sum(-1))*maturity
            significance=np.where(valid,significance,-np.inf)
            best=significance.argmax(1)
            ids=np.arange(len(now));has=valid.any(1)
            peak=significance[ids,best]
            rows[f'front_{width}:age']=np.where(has,best,np.nan)
            rows[f'front_{width}:score']=np.where(has,peak,np.nan)
            rows[f'front_{width}:width90']=np.where(has,(significance>=peak[:,None]*.9).sum(1),np.nan)
            # How far the independently preferred B/N/T/V fronts disagree.
            individual=np.argmax(np.where(np.isfinite(core),core,-np.inf),axis=1)
            available=np.isfinite(core).any(axis=1)
            centre=(individual*available).sum(1)/np.maximum(1,available.sum(1))
            spread=np.sqrt((((individual-centre[:,None])**2)*available).sum(1)/np.maximum(1,available.sum(1)))
            rows[f'front_{width}:channel_age_spread']=np.where(has,spread,np.nan)
            chosen=delta[ids,best,:4]
            rows[f'front_{width}:BN_sign_agreement']=np.where(has,np.sign(chosen[:,0]*chosen[:,1]),np.nan)
            rows[f'front_{width}:BNT_direction']=np.where(has,np.sign(chosen[:,:3]).mean(1),np.nan)
            for j,name in enumerate(FRONT_COLUMNS):
                for suffix,values in [('pre',pre),('post',post),('jump',delta),
                                      ('pre_std',np.sqrt(pre_var)),('post_std',np.sqrt(post_var)),
                                      ('pre_coverage',pre_cov),('post_coverage',post_cov)]:
                    rows[f'front_{width}:{name}_{suffix}']=np.where(has,values[ids,best,j],np.nan)
        part=pd.DataFrame(rows,index=target[start:start+block_size]).astype(np.float32)
        chunks.append(part)
    result=pd.concat(chunks) if chunks else pd.DataFrame(index=target)
    result.index.name='time'
    return result.replace([np.inf,-np.inf],np.nan)
