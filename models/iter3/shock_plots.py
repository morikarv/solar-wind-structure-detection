"""Review actual shock GT, causal scores and accepted accumulated alarms."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

try:
    from .continuous_data import read_continuous
    from .shock_targets import shock_labels
except ImportError:
    from continuous_data import read_continuous
    from shock_targets import shock_labels


def plot_shock_validation(iter_dir, selected, policy_directory):
    root,output=Path(iter_dir),Path(policy_directory)
    output=output/'plots';output.mkdir(exist_ok=True)
    raw=read_continuous(root/'data/raw/wind_continuous_v3','validation')
    scores=pd.read_parquet(Path(selected['checkpoint']).parent/'validation_minute_scores.parquet')
    catalog=pd.read_parquet(selected['catalog'])
    events=pd.read_parquet(output.parent/'validation_events.parquet')
    alarms=pd.read_parquet(output.parent/'validation_alarms.parquet')
    return _plot_shock_events(raw,scores,catalog,events,alarms,selected,output)


def plot_shock_forward(iter_dir, selected, results_directory):
    """Read an already evaluated forward block; never fit or select anything."""
    import joblib
    try:
        from .native_training import read_native_training
    except ImportError:
        from native_training import read_native_training
    root,results=Path(iter_dir),Path(results_directory)
    if not (results/'summary.json').exists():raise ValueError('Evaluate the frozen model before plotting forward data')
    bundle=joblib.load(selected['checkpoint'])
    raw=read_native_training(root/bundle['blind_directory'])
    scores=pd.read_parquet(results/'scores.parquet')
    catalog=pd.read_parquet(selected['catalog'])
    events=pd.read_parquet(results/'events.parquet')
    alarms=pd.read_parquet(results/'alarms.parquet')
    output=results/'plots';output.mkdir(exist_ok=True)
    return _plot_shock_events(raw,scores,catalog,events,alarms,selected,output)


def _plot_shock_events(raw,scores,catalog,events,alarms,selected,output):
    import matplotlib.pyplot as plt
    figures=[]
    for event in events.itertuples():
        t0=pd.Timestamp(event.event_time)
        xraw=(pd.to_datetime(raw.time)-t0).dt.total_seconds()/60
        xs=(pd.to_datetime(scores.observation_time)-t0).dt.total_seconds()/60
        r=raw[xraw.between(-180,720)];s=scores[xs.between(-180,720)]
        xr=xraw.loc[r.index];x=xs.loc[s.index]
        gt=shock_labels(s.observation_time,catalog)
        fig,axes=plt.subplots(9,1,figsize=(13,15),sharex=True,layout='constrained')
        for ax,name in zip(axes[:4],['B','V','Np','Tp']):
            ax.plot(xr,r[name],lw=.85);ax.set_ylabel(name)
        axes[4].step(x,gt.eventness,where='post',color='black',label='GT: recent observed shock')
        axes[4].set(ylim=(-.1,1.1),ylabel='GT event');axes[4].legend(loc='upper right')
        axes[5].plot(x,s.p_objectness,label='p(recent shock)',color='tab:orange')
        threshold=selected['policy']['threshold']
        if threshold is not None:axes[5].axhline(threshold,color='black',ls=':',label='threshold')
        axes[5].set_ylabel('Detector');axes[5].legend(loc='upper right')
        axes[6].plot(x,s.p_type_SIR_CIR,label='P(SIR | event)')
        axes[6].plot(x,s.p_type_CME_ICME,label='P(ICME | event)')
        axes[6].set(ylim=(-.05,1.05),ylabel='Driver');axes[6].legend(loc='upper right')
        axes[7].plot(x,s.p_SIR_FF,label='P(FF | SIR)')
        axes[7].plot(x,s.p_SIR_FR,label='P(FR | SIR)')
        if 'p_SIR_subtype_supported' in s:
            axes[7].plot(x,s.p_SIR_subtype_supported,color='gray',ls=':',label='P(FF/FR scope | SIR)')
        axes[7].set(ylim=(-.05,1.05),ylabel='SIR subtype');axes[7].legend(loc='upper right')
        axes[8].plot(x,np.where(gt.eventness.eq(1),gt.lag_s/60,np.nan),color='black',label='GT lag (positive only)')
        active=s.score_available&(s.p_objectness.ge(threshold) if threshold is not None else False)
        axes[8].scatter(x[active],s.loc[active,'lag_pred_min'],s=3,color='tab:orange',label='candidate lag')
        axes[8].set(ylabel='Minutes ago',xlabel='Minutes from local confirmed front',ylim=(-5,185))
        axes[8].legend(loc='upper right')
        for ax in axes:
            ax.axvline(0,color='red',lw=1)
            ax.axvspan(0,180,color='red',alpha=.05)
            ax.axvline(180,color='red',lw=.8,ls=':');ax.grid(alpha=.2)
        for other in catalog[catalog.event_time.between(t0-pd.Timedelta(minutes=180),t0+pd.Timedelta(minutes=720))].itertuples():
            offset=(pd.Timestamp(other.event_time)-t0).total_seconds()/60
            if abs(offset)<1e-6:continue
            for ax in axes:
                ax.axvline(offset,color='purple',lw=.8,ls=':')
                ax.axvspan(offset,offset+180,color='purple',alpha=.025)
            axes[0].text(offset,.98,' GT '+other.shock_type,rotation=90,va='top',color='purple',fontsize=8,
                         transform=axes[0].get_xaxis_transform())
        if len(alarms):
            for a in alarms.itertuples():
                rel=(pd.Timestamp(a.alarm_time)-t0).total_seconds()/60
                if not -180<=rel<=720:continue
                for ax in axes:ax.axvline(rel,color='green',ls='--',lw=1)
                fine=getattr(a,'predicted_subtype',None)
                text=a.predicted_class+(' / '+fine if isinstance(fine,str) else '')
                axes[0].text(rel,.98,f' alarm: {text}',rotation=90,va='top',
                             transform=axes[0].get_xaxis_transform(),color='green',fontsize=8)
        status='detected' if event.detected else 'missed'
        fig.suptitle(f'{event.event_id}: {event.coarse_label} / {event.shock_type}; {status}\n'
                     'Red: physical front; shaded: 180-minute target; green: accepted alarm')
        path=output/f'{event.event_id}.png';fig.savefig(path,dpi=125);plt.close(fig);figures.append(path)
    return figures
