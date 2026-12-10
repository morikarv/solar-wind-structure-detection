"""Validation diagnostics and score-adaptive thresholds; never used by the model."""
import numpy as np
import pandas as pd

try:
    from .continuous_data import label_continuous, utc
    from .continuous_evaluation import causal_alarms, score_alarms
except ImportError:
    from continuous_data import label_continuous, utc
    from continuous_evaluation import causal_alarms, score_alarms


def adaptive_thresholds(scores, quantiles=51, tail_points=64):
    """Cover the eligible range and its rare high-score tail without GT labels.

    Uniform quantiles alone can jump over the entire positive score range when
    events occupy less than one quantile bin. Add logarithmic upper quantiles
    and exact highest distinct scores so confirmation policies are also tested
    between an isolated high false peak and a lower sustained event response.
    """
    if not isinstance(quantiles, int) or quantiles < 2:
        raise ValueError('quantiles must be an integer >= 2')
    if not isinstance(tail_points,int) or tail_points<1:
        raise ValueError('tail_points must be a positive integer')
    eligible = scores.score_available & scores.lag_pred_min.between(0, 180)
    values = scores.loc[eligible, 'p_objectness'].to_numpy(float)
    values = values[np.isfinite(values) & (values >= 0) & (values <= 1)]
    if not len(values):
        return np.array([0., 1.])
    probabilities = np.unique(np.r_[np.linspace(0,1,quantiles),
        1-np.geomspace(1/len(values),.1,quantiles)])
    top = np.unique(values)[-tail_points:]
    return np.unique(np.r_[0.,1.,np.quantile(values,probabilities),top,
                           np.nextafter(values.max(),1.)])


def diagnose_scores(scores, catalog, start, end):
    """Separate missing forecasts, wrong types, invalid lags and policy rejection.

    Correct-type eligible minutes are only an upper bound: a threshold, temporal
    confirmation and cooldown may still prevent detection in those minutes.
    """
    begin, stop = utc(start).tz_localize(None), utc(end).tz_localize(None)
    z = scores[scores.observation_time.between(begin, stop, inclusive='left')].copy()
    quiet = causal_alarms(z, None)
    _, events, _ = score_alarms(quiet, catalog, begin, stop)
    for name in ['available_minutes', 'valid_lag_minutes', 'correct_type_minutes', 'eligible_correct_type_minutes']:
        events[name] = 0
    for name in ['max_objectness', 'median_true_type_probability', 'first_eligible_correct_type_delay_min']:
        events[name] = np.nan
    for index, event in events.iterrows():
        window = quiet[quiet.observation_time.between(event.event_time, event.event_time + pd.Timedelta(minutes=180))]
        available = window[window.score_available]
        valid_lag = available.lag_pred_min.between(0, 180)
        correct_type = available.predicted_class.eq(event.coarse_label)
        eligible = available[valid_lag & correct_type]
        events.loc[index, 'available_minutes'] = len(available)
        events.loc[index, 'valid_lag_minutes'] = int(valid_lag.sum())
        events.loc[index, 'correct_type_minutes'] = int(correct_type.sum())
        events.loc[index, 'eligible_correct_type_minutes'] = len(eligible)
        events.loc[index, 'max_objectness'] = available.p_objectness.max()
        events.loc[index, 'median_true_type_probability'] = available[f'p_type_{event.coarse_label}'].median()
        if len(eligible):
            events.loc[index, 'first_eligible_correct_type_delay_min'] = (eligible.observation_time.min() - event.event_time).total_seconds() / 60
    labels = label_continuous(z.observation_time, catalog, horizon_min=180)
    z['target_group'] = np.where(labels.gt_recent_event.to_numpy().astype(bool), 'recent_onset_0_180', 'no_recent_onset')
    rows = []
    for name, group in z[z.score_available].groupby('target_group'):
        rows.append(dict(target=name, minutes=len(group), objectness_min=group.p_objectness.min(),
            objectness_median=group.p_objectness.median(), objectness_p95=group.p_objectness.quantile(.95),
            objectness_max=group.p_objectness.max(), valid_lag_fraction=group.lag_pred_min.between(0,180).mean()))
    observed = events[events.evaluable]
    summary = dict(evaluable_events=len(observed),
        events_without_correct_type=int(observed.correct_type_minutes.eq(0).sum()),
        events_with_eligible_correct_type=int(observed.eligible_correct_type_minutes.gt(0).sum()),
        available_minutes=int(z.score_available.sum()), unavailable_minutes=int((~z.score_available).sum()))
    return summary, events, pd.DataFrame(rows)


def plot_event_scores(scores, event, threshold=None, context_hours=6):
    """Scores around one GT onset; GT lag exists only in the allowed 0..180 min."""
    import matplotlib.pyplot as plt

    t0 = utc(event.event_time).tz_localize(None)
    z = scores[scores.observation_time.between(t0-pd.Timedelta(hours=context_hours), t0+pd.Timedelta(hours=context_hours))]
    figure, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    axes[0].plot(z.observation_time, z.p_objectness, label='Objectness')
    if threshold is not None:
        axes[0].axhline(threshold, ls='--', color='tab:red', label=f'Threshold {threshold:.6g}')
    axes[0].set_ylabel('p(onset)')
    axes[0].ticklabel_format(axis='y', style='plain', useOffset=False)
    axes[1].plot(z.observation_time, z.p_type_SIR_CIR, label='P(SIR/CIR | onset)')
    axes[1].plot(z.observation_time, z.p_type_CME_ICME, label='P(CME/ICME | onset)')
    axes[1].axhline(.5, color='gray', lw=.8, ls=':')
    axes[1].set(ylabel='Type probability', ylim=(0,1))
    elapsed = (z.observation_time-t0).dt.total_seconds()/60
    gt_lag = elapsed.where(elapsed.between(0,180))
    axes[2].plot(z.observation_time, z.lag_pred_min, label='Predicted lag')
    axes[2].plot(z.observation_time, gt_lag, color='black', ls='--', label='GT lag, only 0..180 min')
    axes[2].set(ylabel='Minutes since onset', xlabel='Observation time (UTC)')
    for ax in axes:
        ax.axvline(t0, color='red', label='GT onset')
        ax.axvline(t0+pd.Timedelta(minutes=180), color='gray', ls=':', label='180 min deadline')
        ax.grid(alpha=.2)
        ax.legend(loc='upper left', fontsize=8)
    axes[0].set_title(f'{event.event_id} — GT: {event.coarse_label}')
    return figure
