"""Make the distinction between structure onset and shock onset reviewable."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

try:
    from .native_training import native_status
    from .physics_eda import physical_quantities, save_figure
except ImportError:
    from native_training import native_status
    from physics_eda import physical_quantities, save_figure


def compare_event_clocks(native_directory, output):
    import matplotlib.pyplot as plt
    folder, output = Path(native_directory), Path(output)
    plan = json.loads((folder/'plan.json').read_text())
    candidates = pd.DataFrame(plan['auxiliary_rows']).drop_duplicates(['event_id','shock_time'])
    candidates['shock_time'] = pd.to_datetime(candidates.shock_time)
    candidates['hss_start_time'] = pd.to_datetime(candidates.hss_start_time)
    status = native_status(folder)
    starts, ends = pd.to_datetime(status.start), pd.to_datetime(status.end)
    records = []
    for kind in ['FF', 'FR']:
        chosen = None
        for candidate in candidates[candidates.shock_type.eq(kind)].sort_values('shock_time').itertuples():
            containing = status[(starts <= candidate.shock_time)&(ends > candidate.shock_time)&status.complete]
            if len(containing) and containing.iloc[0].joint_BVN_fraction >= .9:
                chosen = candidate
                break
        if chosen is None:
            continue
        t0, hss = chosen.shock_time, chosen.hss_start_time
        selected = status[(starts <= t0+pd.Timedelta(minutes=240))&(ends > t0-pd.Timedelta(minutes=180))&status.complete]
        raw = pd.concat([pd.read_parquet(folder/'chunks'/f'{key}.parquet') for key in selected.key], ignore_index=True)
        raw = physical_quantities(raw.sort_values('time'))
        rel = (raw.time-t0).dt.total_seconds()/60
        raw = raw[rel.between(-180, 240)]
        rel = (raw.time-t0).dt.total_seconds()/60
        elapsed_hss = (raw.time-hss).dt.total_seconds()/60
        fig, axes = plt.subplots(5, 1, figsize=(12, 10), sharex=True)
        for ax, name in zip(axes[:4], ['B','V','Np','Tp']):
            ax.plot(rel, raw[name], lw=.9)
            ax.axvline(0, color='red')
            ax.axvline(180, color='green', ls=':')
            ax.set_ylabel(name); ax.grid(alpha=.2)
        grid = np.arange(-180, 241)
        offset = (t0-hss).total_seconds()/60
        axes[4].step(grid, ((grid >= 0)&(grid <= 180)).astype(int), where='post', color='red', label='Recent shock target')
        axes[4].step(grid, ((grid+offset >= 0)&(grid+offset <= 180)).astype(int), where='post', color='blue', ls='--', label='Current recent HSS target')
        axes[4].set(xlabel='Minutes from IPShocks shock time', ylabel='GT', ylim=(-.1,1.1))
        axes[4].legend()
        fig.suptitle(f'{kind} candidate in SIR: {chosen.event_id}; shock {offset/60:.1f} h after HSS start')
        save_figure(fig, output, f'event_clock_SIR_{kind}')
        records.append(dict(event_id=chosen.event_id, shock_type=kind, hss_start_time=str(hss),
            shock_time=str(t0), shock_after_hss_hours=offset/60,
            observation_time=str(t0+pd.Timedelta(minutes=60)),
            elapsed_since_HSS_min=offset+60, elapsed_since_shock_min=60,
            current_structure_target=int(0 <= offset+60 <= 180), shock_target=1,
            label_provenance='weak unique HSS interval association; not confirmed solar driver'))
    result = pd.DataFrame(records)
    result.to_csv(output/'event_clock_comparison.csv', index=False)
    return result
