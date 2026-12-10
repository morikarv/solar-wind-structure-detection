"""Train-only, event-weighted physical EDA for the 180-minute onset task.

No catalog averages, shock normals, downstream parameters or labels are input
features. Post-onset observations below are retrospective EDA, not forecasts.
"""
from pathlib import Path
from time import perf_counter
import json
import warnings

import numpy as np
import pandas as pd
from scipy import signal
import pywt
from tqdm.auto import tqdm

try:
    from .continuous_data import atomic_json
    from .resumable_inference import atomic_parquet, file_digest
except ImportError:
    from continuous_data import atomic_json
    from resumable_inference import atomic_parquet, file_digest


MP = 1.67262192369e-27
KB = 1.380649e-23
MU0 = 1.25663706212e-6
PHYSICAL = ['B', 'V', 'Np', 'Tp', 'Pdyn_nPa', 'PB_nPa', 'Pp_nPa',
            'beta_p', 'VA_kms', 'entropy_proxy']
TIME_REPS = {'raw', 'savgol_trend', 'savgol_residual', 'dwt_approx',
             'dwt_detail', 'ssa_trend', 'ssa_osc', 'observed_fraction', 'cwt'}


def physical_quantities(frame):
    """SI formulae; inputs B[nT], V[km/s], Np[cm^-3], Tp[K].

    Proton-only beta/pressure: electrons and alpha particles are unavailable.
    V/VA is a bulk-flow ratio, never a shock-frame Mach number.
    Invalid/missing measurements propagate, without interpolation.
    """
    out = frame.copy()
    for name in ['B', 'V', 'Np', 'Tp']:
        x = pd.to_numeric(out[name], errors='coerce')
        out[name] = x.where(np.isfinite(x) & (x > 0) & (x < 1e30))
    b, v, n, t = (out[name] for name in ['B', 'V', 'Np', 'Tp'])
    out['Pdyn_nPa'] = MP * n * 1e6 * (v * 1e3)**2 * 1e9
    out['PB_nPa'] = (b * 1e-9)**2 / (2 * MU0) * 1e9
    out['Pp_nPa'] = n * 1e6 * KB * t * 1e9
    out['beta_p'] = out.Pp_nPa / out.PB_nPa
    out['VA_kms'] = b * 1e-9 / np.sqrt(MU0 * MP * n * 1e6) / 1e3
    out['entropy_proxy'] = 1.5 * np.log(t) - np.log(n)
    return out


def match_shocks(events, shocks, tolerance_min=15):
    """Conservative timing association, NOT a proven solar driver assignment.

    Accept exactly one candidate per onset and one onset per shock. Ambiguous
    and unmatched events stay UNKNOWN. Time and type are label/EDA data only.
    """
    if tolerance_min < 0:
        raise ValueError('Negative matching tolerance')
    events = events.copy().reset_index(drop=True)
    shocks = shocks.copy().reset_index(drop=True)
    if 'Spacecraft' in shocks:
        shocks = shocks[shocks.Spacecraft.astype(str).str.casefold().eq('wind')].reset_index(drop=True)
    shocks = shocks[shocks.shock_type.isin(['FF', 'FR'])].reset_index(drop=True)
    st = pd.DatetimeIndex(pd.to_datetime(shocks.shock_time, utc=True)).asi8
    rows = []
    for row in events.itertuples():
        t = pd.Timestamp(row.event_time)
        t = t.tz_localize('UTC') if t.tzinfo is None else t.tz_convert('UTC')
        delta = (st - t.value) / 60e9
        candidates = np.flatnonzero(abs(delta) <= tolerance_min)
        nearest = int(np.argmin(abs(delta))) if len(delta) else None
        j = int(candidates[0]) if len(candidates) == 1 else None
        rows.append(dict(event_id=row.event_id, event_time=t.tz_localize(None),
            coarse_label=row.coarse_label, candidate_count=len(candidates),
            nearest_shock_delta_min=float(delta[nearest]) if nearest is not None else np.nan,
            shock_index=j, shock_time=shocks.iloc[j].shock_time if j is not None else pd.NaT,
            shock_type=str(shocks.iloc[j].shock_type) if j is not None else 'UNKNOWN',
            association='unique_time_match' if j is not None else
                        ('multiple_shocks' if len(candidates) > 1 else 'unmatched')))
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    reused = result.shock_index.notna() & result.shock_index.duplicated(keep=False)
    result.loc[reused, ['shock_type', 'association']] = ['UNKNOWN', 'shared_shock']
    return result.drop(columns='shock_index')


def training_context(iter_dir):
    root = Path(iter_dir).resolve()
    cache = root / 'data/cache/hier_decomp_v3_5h'
    cfg = json.loads((cache / 'config.json').read_text())
    directory = cache / cfg['storage_dir']
    meta = pd.read_parquet(directory / 'train_meta.parquet')
    catalog = pd.read_parquet(root / 'data/raw/wind_continuous_v3/catalog.parquet')
    ids = set(meta.loc[meta.eventness.eq(1), 'event'])
    events = catalog[catalog.event_id.isin(ids)].sort_values('event_time').reset_index(drop=True)
    if set(events.event_id) != ids:
        raise ValueError('Training events do not match the frozen catalog')
    output = cache / 'reports/physics_eda' / cfg['build_id'][:16]
    output.mkdir(parents=True, exist_ok=True)
    return root, cfg, directory, meta, events, output


def catalog_audit(root, cfg, meta, events, output):
    """Inspect train event IDs only; held-out signals and scores remain sealed."""
    root, output = Path(root), Path(output)
    shocks = pd.read_csv(root.parent / 'data/processed/wind_shocks.csv')
    # Prevent a boundary association with a held-out shock.
    times = pd.to_datetime(shocks.shock_time, utc=True).dt.tz_convert(None)
    lower, upper = pd.to_datetime(meta.observation_time).agg(['min', 'max'])
    shocks = shocks[times.between(lower, upper)].copy()
    matches = match_shocks(events, shocks)
    matches.to_csv(output / 'train_shock_associations_15min.csv', index=False)
    sensitivity = []
    for tolerance in [1, 5, 15, 60, 180]:
        x = match_shocks(events, shocks, tolerance)
        for name, group in x.groupby('coarse_label'):
            sensitivity.append(dict(tolerance_min=tolerance, coarse_label=name, events=len(group),
                matched=int(group.shock_type.isin(['FF', 'FR']).sum()),
                FF=int(group.shock_type.eq('FF').sum()), FR=int(group.shock_type.eq('FR').sum()),
                ambiguous=int(group.association.isin(['multiple_shocks', 'shared_shock']).sum())))
    sensitivity = pd.DataFrame(sensitivity)
    sensitivity.to_csv(output / 'shock_matching_sensitivity.csv', index=False)
    timing = events[['event_id', 'event_time', 'coarse_label']].copy()
    sir = pd.read_csv(root / 'data/raw/HELIO4CAST_SIRCAT_v10.csv')
    sir = sir[sir.sircat_id.isin(events.event_id)].copy()
    for name in ['sir_start_time', 'hss_start_time']:
        sir[name] = pd.to_datetime(sir[name], utc=True, errors='coerce').dt.tz_convert(None)
    sir['hss_minus_sir_start_min'] = (sir.hss_start_time-sir.sir_start_time).dt.total_seconds()/60
    sir[['sircat_id', 'sir_start_time', 'hss_start_time', 'hss_minus_sir_start_min']].to_csv(
        output / 'sir_anchor_audit.csv', index=False)
    icme = pd.read_csv(root / 'data/raw/HELIO4CAST_ICMECAT_v23.csv')
    icme = icme[icme.icmecat_id.isin(events.event_id)].copy()
    for name in ['icme_start_time', 'mo_start_time']:
        icme[name] = pd.to_datetime(icme[name], utc=True, errors='coerce').dt.tz_convert(None)
    icme['sheath_until_mo_min'] = (icme.mo_start_time-icme.icme_start_time).dt.total_seconds()/60
    icme[['icmecat_id', 'icme_start_time', 'mo_start_time', 'sheath_until_mo_min']].to_csv(
        output / 'icme_anchor_audit.csv', index=False)
    audit = dict(train_windows=len(meta), positive_windows=int(meta.eventness.sum()),
        positive_fraction=float(meta.eventness.mean()), train_events=len(events),
        known_fine_windows=int((meta.eventness.eq(1)&meta.fine_label.isin(['FF', 'FR'])).sum()),
        SIR_events=len(sir), SIR_with_sir_start=int(sir.sir_start_time.notna().sum()),
        SIR_anchor='Wind HSS start (Grandin); not a measured shock time',
        ICME_events=len(icme), ICME_with_MO_after_180min=int(icme.sheath_until_mo_min.gt(180).sum()),
        conservative_matched_shocks=int(matches.shock_type.isin(['FF', 'FR']).sum()),
        cache_build_id=cfg['build_id'], uses_test=False,
        shock_catalog_sha256=file_digest(root.parent / 'data/processed/wind_shocks.csv'))
    atomic_json(audit, output / 'label_audit.json')
    return audit, matches, sensitivity, sir, icme


def read_training_episode(root, source, signals):
    """Same conservative 1-minute timestamp delay as the rare train cache.

    Apply delay before truncating time. Never carry across missing timestamps.
    Native timestamps were lost in these legacy files; this cannot restore them.
    """
    path = Path(root) / 'data/raw/wind_hierarchical_events' / source['file']
    if file_digest(path) != source['sha256']:
        raise ValueError(f'Train source changed: {path}')
    frame = pd.read_parquet(path)
    frame['time'] = pd.to_datetime(frame.time, utc=True).dt.tz_convert(None)
    if frame.time.duplicated().any():
        raise ValueError(f'Duplicate timestamps: {path}')
    frame = frame.sort_values('time').reset_index(drop=True)
    delayed = frame.set_index('time')[signals].shift(freq='1min')
    frame.loc[:, signals] = delayed.reindex(pd.DatetimeIndex(frame.time)).to_numpy()
    return frame


def event_physics(root, cfg, events, output, progress=True):
    """One summary per train event; an event with many windows gets no extra vote."""
    ids = set(events.event_id)
    profiles, coverage, jumps = [], [], []
    for source in tqdm(cfg['sources']['train'], desc='Physical EDA: train sources',
                       disable=not progress, unit='file'):
        # Event ID in filenames is not parsed: metadata remains authoritative.
        f = read_training_episode(root, source, cfg['signals'])
        event_id = str(f.event_id.iloc[0])
        parent = str(f.coarse_label.iloc[0])
        recent = f[f.minutes_from_event.between(-300, 720)].copy()
        record = dict(event_id=event_id, coarse_label=parent,
            joint_BVN_fraction=float(recent[['B', 'V', 'Np']].notna().all(axis=1).mean()))
        record.update({name: float(recent[name].notna().mean()) for name in cfg['signals']})
        coverage.append(record)
        if event_id not in ids:
            continue
        recent = physical_quantities(recent)
        rel = recent.minutes_from_event.to_numpy(float)
        pre, post = (rel >= -60)&(rel < -5), (rel >= 5)&(rel < 60)
        for name in PHYSICAL:
            before, after = recent.loc[pre, name], recent.loc[post, name]
            a, b = before.median(), after.median()
            jumps.append(dict(event_id=event_id, coarse_label=parent, quantity=name,
                pre_median=a, post_median=b, post_minus_pre=b-a,
                post_over_pre=b/a if name != 'entropy_proxy' and a > 0 else np.nan,
                pre_observed=int(before.notna().sum()), post_observed=int(after.notna().sum())))
        # Non-overlapping bins, each event contributes once to each profile bin.
        recent['relative_bin_min'] = np.floor(rel/10).astype(int)*10 + 5
        grouped = recent.groupby('relative_bin_min')[PHYSICAL].median().reset_index()
        grouped['event_id'], grouped['coarse_label'] = event_id, parent
        profiles.append(grouped)
    profiles = pd.concat(profiles, ignore_index=True)
    coverage, jumps = pd.DataFrame(coverage), pd.DataFrame(jumps)
    atomic_parquet(profiles, Path(output)/'event_profiles.parquet')
    coverage.to_csv(Path(output)/'measurement_coverage.csv', index=False)
    jumps.to_csv(Path(output)/'pre_post_changes.csv', index=False)
    return profiles, coverage, jumps


def representative_windows(root, cfg, directory, meta, coverage):
    """Choose by usable coverage, then chronology; never by model response."""
    examples = {}
    for name in ['SIR_CIR', 'CME_ICME']:
        candidates = meta[meta.coarse_label.eq(name)&meta.eventness.eq(1)].copy()
        candidates = candidates.merge(coverage[['event_id', 'joint_BVN_fraction']],
            left_on='event', right_on='event_id', how='left')
        candidates['distance_60min'] = abs(candidates.endpoint_min-60)
        chosen = candidates.sort_values(['joint_BVN_fraction', 'distance_60min', 'observation_time'],
            ascending=[False, True, True]).iloc[0]
        source = next(x for x in cfg['sources']['train'] if chosen.event in x['file'])
        raw = read_training_episode(root, source, cfg['signals'])
        end = pd.Timestamp(chosen.observation_time)
        grid = pd.date_range(end-pd.Timedelta(minutes=cfg['lookback']-1), end, freq='min')
        window = raw.set_index('time').reindex(grid).rename_axis('time').reset_index()
        index = int(meta.index[(meta.event == chosen.event)&(meta.observation_time == end)][0])
        image = np.array(np.load(Path(directory)/'train.npy', mmap_mode='r')[index], dtype=np.float32)
        examples[name] = dict(row=chosen, window=window, image=image,
            context=raw[raw.minutes_from_event.between(-180, 360)])
    return examples


def representation_statistics(cfg, directory, meta, output, max_negative=2000, seed=42):
    """Descriptive train sample; it is NOT a balanced prevalence/evaluation set."""
    rng = np.random.default_rng(seed)
    negative = np.flatnonzero(meta.eventness.eq(0))
    sample = np.sort(np.r_[np.flatnonzero(meta.eventness.eq(1)),
        rng.choice(negative, min(max_negative, len(negative)), replace=False)])
    x = np.load(Path(directory)/'train.npy', mmap_mode='r')
    rep_ids = np.asarray(cfg['channel_rep_ids'])
    rows = []
    for start in tqdm(range(0, len(sample), 64), desc='EDA: representations', unit='batch'):
        ix = sample[start:start+64]
        batch = np.asarray(x[ix], dtype=np.float32)
        for rep_id, rep in enumerate(cfg['representations']):
            # RMS in normalized representation units, not physical energy.
            rms = np.sqrt(np.mean(batch[:, rep_ids == rep_id]**2, axis=(1, 2, 3)))
            for index, value in zip(ix, rms):
                m = meta.iloc[index]
                label = str(m.coarse_label) if m.eventness else 'no_recent_onset'
                rows.append(dict(index=int(index), event=m.event, target=label,
                    eventness=int(m.eventness), lag_min=float(m.lag_s/60), representation=rep,
                    normalized_RMS=float(value)))
    frame = pd.DataFrame(rows)
    atomic_parquet(frame, Path(output)/'representation_rms.parquet')
    return frame


def benchmark_preprocessor(root, cfg, example, repeats=3):
    try:
        from .rolling_inference import load_cached_preprocessor
    except ImportError:
        from rolling_inference import load_cached_preprocessor
    fn = load_cached_preprocessor(Path(root)/'02_full_decompositions_hierarchical_v3.ipynb', cfg)
    ns = fn.__globals__
    w = example['window'][cfg['signals']].to_numpy(np.float32)
    z = np.where(np.isfinite(w), (w-np.array(cfg['normalization']['mean'])) /
                 np.array(cfg['normalization']['std']), 0.)
    durations = []
    # Same window and number of input signals for each timed family. These
    # estimates overlap work and must not be summed as exact profiling shares.
    operations = {
        'savgol': lambda a: signal.savgol_filter(a, 61, 2),
        'DWT': lambda a: pywt.wavedec(a, 'db4', level=5),
        'FFT': lambda a: np.fft.rfft(signal.detrend(a)),
        'Welch': lambda a: signal.welch(signal.detrend(a), fs=1/60, nperseg=256),
        'STFT': lambda a: signal.stft(signal.detrend(a), fs=1/60, nperseg=128, noverlap=96, boundary=None),
        'CWT': lambda a: pywt.cwt(signal.detrend(a), np.geomspace(1, 128, cfg['shape'][0]), 'morl'),
        'SSA': ns['ssa_components']}
    for name, operation in operations.items():
        elapsed = []
        for _ in range(repeats):
            t = perf_counter()
            for a in z.T:
                operation(a)
            elapsed.append(perf_counter()-t)
        durations.append(dict(family=name, median_seconds=float(np.median(elapsed)), repeats=repeats))
    t = perf_counter()
    fn(example['window'])
    durations.append(dict(family='complete_02_pipeline', median_seconds=perf_counter()-t, repeats=1))
    return pd.DataFrame(durations)


def save_figure(fig, output, name):
    fig.tight_layout()
    fig.savefig(Path(output)/f'{name}.png', dpi=140, bbox_inches='tight')
    return fig


def plot_physics(profiles, coverage, jumps, output):
    import matplotlib.pyplot as plt
    colors = {'SIR_CIR': '#2874a6', 'CME_ICME': '#b34b37'}
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True)
    for ax, name in zip(axes.flat, ['B', 'V', 'Np', 'Tp', 'Pdyn_nPa', 'beta_p']):
        for parent, color in colors.items():
            g = profiles[profiles.coarse_label.eq(parent)].groupby('relative_bin_min')[name]
            q = g.quantile([.25, .5, .75]).unstack()
            ax.plot(q.index, q[.5], label=parent, color=color)
            ax.fill_between(q.index, q[.25], q[.75], alpha=.15, color=color)
        ax.axvline(0, color='red', label='catalog t0')
        ax.axvspan(0, 180, alpha=.06, color='green')
        ax.axvline(180, color='green', ls=':')
        ax.set_title(name); ax.grid(alpha=.2)
        if name in ['Tp', 'beta_p']: ax.set_yscale('log')
    axes[0, 0].legend(fontsize=8)
    for ax in axes[-1]: ax.set_xlabel('Minutes from catalog onset (retrospective EDA)')
    fig.suptitle('Train events: median and interquartile range; equal weight per event')
    save_figure(fig, output, '01_event_physics')
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    matrix = coverage.groupby('coarse_label')[[*['B', 'V', 'Np', 'Tp'], 'joint_BVN_fraction']].mean()
    im = axes[0].imshow(matrix, vmin=0, vmax=1, cmap='viridis', aspect='auto')
    axes[0].set_xticks(range(len(matrix.columns)), matrix.columns, rotation=25, ha='right')
    axes[0].set_yticks(range(len(matrix)), matrix.index)
    for i in range(len(matrix)):
        for j in range(len(matrix.columns)):
            axes[0].text(j, i, f'{matrix.iloc[i,j]:.2f}', ha='center', va='center', color='white')
    axes[0].set_title('Observed fraction (legacy rounded train sources)')
    fig.colorbar(im, ax=axes[0])
    selected = jumps[jumps.quantity.isin(['B', 'V', 'Np', 'Tp']) &
                     jumps.pre_observed.ge(10)&jumps.post_observed.ge(10)]
    groups, positions, labels = [], [], []
    for i, name in enumerate(['B', 'V', 'Np', 'Tp']):
        for j, parent in enumerate(colors):
            a = selected.loc[selected.quantity.eq(name)&selected.coarse_label.eq(parent), 'post_over_pre']
            groups.append(a.dropna().to_numpy()); positions.append(i*3+j); labels.append(name+'\n'+parent)
    axes[1].boxplot(groups, positions=positions, showfliers=False)
    axes[1].set_xticks(positions, labels, rotation=40, ha='right', fontsize=8)
    axes[1].axhline(1, color='gray', ls=':'); axes[1].set_yscale('log')
    axes[1].set_title('After/before medians: +5..60 / -60..-5 minutes')
    save_figure(fig, output, '02_coverage_and_jumps')
    return matrix, selected


def plot_examples(cfg, examples, output):
    import matplotlib.pyplot as plt
    for parent, ex in examples.items():
        f, row = physical_quantities(ex['context']), ex['row']
        fig, axes = plt.subplots(6, 1, figsize=(13, 11), sharex=True)
        for ax, name in zip(axes, ['B', 'V', 'Np', 'Tp', 'Pdyn_nPa', 'beta_p']):
            ax.plot(f.minutes_from_event, f[name], lw=.8)
            ax.axvline(0, color='red', label='GT onset')
            ax.axvline(row.endpoint_min, color='black', ls='--', label='snapshot now')
            ax.axvline(180, color='green', ls=':')
            ax.axvspan(0, 180, color='green', alpha=.07)
            ax.set_ylabel(name); ax.grid(alpha=.2)
        axes[0].legend(fontsize=8)
        axes[-1].set_xlabel('Minutes from catalog t0; measurements after now shown for EDA only')
        fig.suptitle(f'{parent}: {row.event}; snapshot uses only t <= {row.endpoint_min:g} min')
        save_figure(fig, output, f'03_example_{parent}')
        image = ex['image']
        fig, axes = plt.subplots(4, 3, figsize=(15, 10))
        for ax, rep in zip(axes.flat, cfg['representations']):
            a = image[cfg['channels'].index('B:'+rep)]
            if rep == 'observed_fraction':
                ax.plot(np.linspace(-299, 0, a.shape[-1]), a.mean(0)); ax.set_ylim(-.05, 1.05)
            elif rep in TIME_REPS and rep != 'cwt':
                ax.plot(np.linspace(-299, 0, a.shape[-1]), a.mean(0))
                ax.axvline(-row.endpoint_min, color='red')
            else:
                # Frequency spectra have NO event-time axis; do not draw GT on them.
                ax.imshow(a, origin='lower', aspect='auto', cmap='magma')
            ax.set_title(rep)
            ax.set_xlabel('Minutes before snapshot (resampled)' if rep in TIME_REPS and rep != 'cwt'
                else ('Resized frequency bin' if rep in ['fft', 'welch'] else 'Stored column (see axis audit)'))
        fig.suptitle(f'{parent}, B representations at one causal snapshot; GT only on time traces')
        save_figure(fig, output, f'04_representations_{parent}')


def plot_representation_statistics(frame, cfg, output):
    import matplotlib.pyplot as plt
    wide = frame.pivot(index='index', columns='representation', values='normalized_RMS')
    corr = np.log1p(wide).corr(method='spearman').reindex(index=cfg['representations'], columns=cfg['representations'])
    corr.to_csv(Path(output)/'representation_spearman.csv')
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap='coolwarm')
    ax.set_xticks(range(len(corr)), corr.columns, rotation=65, ha='right', fontsize=8)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=8)
    ax.set_title('Train sample: correlation of representation RMS; not information gain')
    fig.colorbar(im, ax=ax)
    save_figure(fig, output, '05_representation_redundancy')
    summary = frame.groupby(['target', 'representation']).normalized_RMS.agg(['count', 'median'])
    summary.to_csv(Path(output)/'representation_by_target.csv')
    return corr, summary
