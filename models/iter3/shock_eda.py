"""Train-only event-level physical EDA around the actual observed shock front."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

try:
    from .shock_baseline import read_shock_training
    from .shock_union_training import read_union_training
    from .physics_eda import physical_quantities
    from .continuous_data import atomic_json
    from .resumable_inference import file_digest, atomic_parquet
except ImportError:
    from shock_baseline import read_shock_training
    from shock_union_training import read_union_training
    from physics_eda import physical_quantities
    from continuous_data import atomic_json
    from resumable_inference import file_digest, atomic_parquet


VARIABLES=['B','V','Np','Tp','Pdyn_nPa','beta_p']


def shock_physical_eda(iter_dir, shock_directory, output):
    import matplotlib.pyplot as plt
    root,source,output=Path(iter_dir),Path(shock_directory),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    identity=dict(plan_sha256=file_digest(source/'plan.json'),code_sha256=file_digest(__file__),test_used=False)
    if (output/'complete.json').exists() and json.loads((output/'complete.json').read_text())==identity:
        return pd.read_csv(output/'event_jumps.csv'),pd.read_csv(output/'jump_bootstrap.csv'),sorted(output.glob('*.png'))
    plan=json.loads((source/'plan.json').read_text())
    catalog=pd.read_parquet(source/'shock_catalog.parquet')
    catalog=catalog[catalog.event_time.between(plan['training_begin'],plan['training_end'])]
    reader=read_union_training if 'previous_shock_directory' in plan else read_shock_training
    raw=physical_quantities(reader(root,source)).set_index('time')
    profiles,jumps=[],[]
    for e in catalog.itertuples():
        r=raw.loc[e.event_time-pd.Timedelta(minutes=180):e.event_time+pd.Timedelta(minutes=180)]
        minutes=(r.index-e.event_time).total_seconds()/60
        group=e.coarse_label+('_'+e.shock_type if e.coarse_label=='SIR_CIR' else '')
        for name in VARIABLES:
            values=r[name].where(r[name]>0)
            baseline=values[(minutes>=-120)&(minutes<=-30)]
            before=values[(minutes>=-30)&(minutes<=-5)]
            after=values[(minutes>=5)&(minutes<=30)]
            ratio=float(np.log2(after.median()/before.median())) if before.notna().sum()>=13 and after.notna().sum()>=13 else np.nan
            jumps.append(dict(event_id=e.event_id,group=group,variable=name,log2_post_pre=ratio,
                              before_observed=int(before.notna().sum()),after_observed=int(after.notna().sum())))
            if baseline.notna().sum()<45:continue
            normalized=np.log2(values/baseline.median())
            bins=np.floor(minutes/5)*5
            grouped=pd.DataFrame(dict(bin=bins,value=normalized)).groupby('bin').value
            means=grouped.mean().where(grouped.count()>=2)
            for b,v in means.items():profiles.append(dict(event_id=e.event_id,group=group,variable=name,minute=b,log2_ratio=v))
    jumps=pd.DataFrame(jumps);profiles=pd.DataFrame(profiles)
    jumps.to_csv(output/'event_jumps.csv',index=False);atomic_parquet(profiles,output/'event_profiles.parquet')
    rng=np.random.default_rng(42);summaries=[]
    # Resample shocks, not thousands of correlated windows from each shock.
    for (group,name),part in jumps.groupby(['group','variable']):
        a=part.log2_post_pre.dropna().to_numpy()
        medians=np.median(rng.choice(a,size=(1000,len(a)),replace=True),axis=1) if len(a) else np.array([np.nan])
        summaries.append(dict(group=group,variable=name,total_shocks=len(part),usable_shocks=len(a),
            median_log2_post_pre=float(np.median(a)) if len(a) else np.nan,
            lower95=float(np.nanquantile(medians,.025)),upper95=float(np.nanquantile(medians,.975))))
    summary=pd.DataFrame(summaries);summary.to_csv(output/'jump_bootstrap.csv',index=False)
    colors={'CME_ICME':'tab:red','SIR_CIR_FF':'tab:blue','SIR_CIR_FR':'tab:green',
            'SIR_CIR_SF':'tab:purple','SIR_CIR_SR':'tab:brown','SIR_CIR_UNKNOWN':'tab:olive','UNKNOWN':'gray'}
    fig,axes=plt.subplots(3,2,figsize=(12,10),layout='constrained')
    for ax,name in zip(axes.ravel(),VARIABLES):
        for group,part in profiles[profiles.variable.eq(name)].groupby('group'):
            stats=part.groupby('minute').log2_ratio.agg(['median','count'])
            q=part.groupby('minute').log2_ratio.quantile([.25,.75]).unstack()
            ax.plot(stats.index,stats['median'],label=f'{group} (max n={int(stats["count"].max())})',color=colors[group])
            ax.fill_between(q.index,q[.25],q[.75],alpha=.08,color=colors[group])
        ax.axvline(0,color='black',lw=1);ax.axhline(0,color='black',ls=':',lw=.7)
        ax.set(title=name,xlabel='Minutes from local confirmed front',ylabel='log2(value / pre-front baseline)')
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Actual shock clock: event-level median and IQR; native train only')
    path=output/'shock_physical_profiles.png';fig.savefig(path,dpi=130);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(13,6),layout='constrained')
    for ax,name in zip(axes.ravel(),VARIABLES):
        part=summary[summary.variable.eq(name)]
        for i,r in enumerate(part.itertuples()):
            ax.errorbar(i,r.median_log2_post_pre,
                yerr=[[max(0,r.median_log2_post_pre-r.lower95)],[max(0,r.upper95-r.median_log2_post_pre)]],
                fmt='o',color=colors[r.group],capsize=3)
        ax.set_xticks(range(len(part)),part.group,rotation=25,ha='right',fontsize=8)
        ax.axhline(0,color='black',ls=':');ax.set(title=name,ylabel='log2(post / pre)');ax.grid(alpha=.2)
    fig.suptitle('5–30 min after vs 5–30 min before: shock bootstrap 95% interval')
    path=output/'shock_jump_bootstrap.png';fig.savefig(path,dpi=130);plt.close(fig)
    atomic_json(identity,output/'complete.json')
    return jumps,summary,sorted(output.glob('*.png'))
