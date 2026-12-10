"""Episode-first detection metrics; catalog episodes are not a continuous stream."""
import numpy as np
import pandas as pd

try:
    from .prediction_review import first_alerts, attach_ground_truth
except ImportError:
    from prediction_review import first_alerts, attach_ground_truth

TYPES = ['SIR_CIR', 'CME_ICME']


def deadline_review(episodes, deadline_min=180.):
    """Retrospective scoring only; never changes live acceptance decisions."""
    z = episodes.copy()
    if z.empty:
        return z
    if not np.isfinite(deadline_min) or deadline_min <= 0:
        raise ValueError('deadline_min must be finite and positive')
    observed = z.has_catalog_event & z.post_event_observed
    hit = observed & z.alarm & z.type_correct
    z['timely_detection'] = hit & z.detection_delay_min.between(0, deadline_min)
    z['late_detection'] = hit & z.detection_delay_min.gt(deadline_min)
    z['deadline_missed'] = observed & ~z.timely_detection
    z.loc[z.late_detection, 'verification'] = f'ОПОЗДАНИЕ: первая верная тревога позже {deadline_min:g} минут'
    return z


def _ratio(a, b):
    return float(a / b) if b else np.nan


def task_metrics(decisions, tolerance_min=30.):
    """Only pass COMPLETE episodes. Never select a later alert using truth.

    Wrong-type/early first alerts count against precision AND event recall.
    Conditional type classification is a separate diagnostic on all GT-present
    windows, weighted so that each observed catalog episode contributes one.
    """
    z = attach_ground_truth(decisions)
    if z.empty:
        return dict(summary=pd.DataFrame(), per_class=pd.DataFrame(),
                    episode_confusion=pd.DataFrame(), conditional_type_confusion=pd.DataFrame())
    episodes = first_alerts(z)
    observed = episodes.has_catalog_event & episodes.post_event_observed
    alarm = episodes.alarm
    typed_hit = alarm & episodes.type_correct & observed
    present_hit = alarm & episodes.event_correct & observed
    n_events, n_alerts = int(observed.sum()), int(alarm.sum())
    tp, det_tp = int(typed_hit.sum()), int(present_hit.sum())
    n_bg = int((~episodes.has_catalog_event).sum())
    bg_fp = int((alarm & ~episodes.has_catalog_event).sum())
    rows = []
    for name in TYPES:
        support = int((observed & episodes.true_class.eq(name)).sum())
        predicted = alarm & episodes.predicted_class.eq(name)
        hit = int((typed_hit & episodes.true_class.eq(name)).sum())
        fp, fn = int(predicted.sum()) - hit, support - hit
        precision = _ratio(hit, int(predicted.sum()))
        recall = _ratio(hit, support)
        # Class with no GT support is unassessable even if no predictions exist.
        f1 = _ratio(2 * hit, 2 * hit + fp + fn) if support else np.nan
        within3h = int((typed_hit & episodes.true_class.eq(name) & episodes.detection_delay_min.between(0, 180)).sum())
        rows.append(dict(class_name=name, support_events=support, predicted_first_alerts=int(predicted.sum()),
            tp=hit, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1,
            recall_within_3h=_ratio(within3h, support), status='ok' if support else 'нет GT этого класса'))
    per_class = pd.DataFrame(rows).set_index('class_name')
    delay = episodes.loc[typed_hit, 'detection_delay_min']
    error = episodes.loc[typed_hit, 'time_error_min']
    full_support = per_class.support_events.gt(0).all()
    summary = dict(complete_episodes=len(episodes), observed_catalog_events=n_events,
        background_episodes=n_bg, first_alerts=n_alerts,
        event_detection_precision=_ratio(det_tp, n_alerts), event_detection_recall=_ratio(det_tp, n_events),
        typed_event_precision=_ratio(tp, n_alerts), typed_event_recall=_ratio(tp, n_events),
        typed_event_f1=_ratio(2*tp, n_events+n_alerts),
        typed_event_f05=_ratio(1.25*tp, .25*n_events+n_alerts),
        false_first_alerts=n_alerts-tp, background_false_alert_episodes=bg_fp,
        background_false_alert_fraction=_ratio(bg_fp, n_bg),
        early_first_alerts=int((alarm & episodes.has_catalog_event & ~episodes.event_correct).sum()),
        wrong_type_first_alerts=int((alarm & episodes.event_correct & ~episodes.type_correct).sum()),
        events_without_typed_detection=n_events-tp,
        late_typed_first_alerts=int((typed_hit & episodes.detection_delay_min.gt(180)).sum()),
        deadline_misses_180min=n_events-int((typed_hit & episodes.detection_delay_min.between(0, 180)).sum()),
        macro_f1_both_types=float(per_class.f1.mean()) if full_support else np.nan,
        balanced_type_recall_both_types=float(per_class.recall.mean()) if full_support else np.nan,
        both_types_evaluable=bool(full_support),
        median_detection_delay_min=float(delay.median()) if len(delay) else np.nan,
        p90_detection_delay_min=float(delay.quantile(.9)) if len(delay) else np.nan,
        onset_mae_min=float(error.abs().mean()) if len(error) else np.nan,
        onset_rmse_min=float(np.sqrt((error**2).mean())) if len(error) else np.nan,
        onset_bias_min=float(error.mean()) if len(error) else np.nan,
        onset_p90_abs_error_min=float(error.abs().quantile(.9)) if len(error) else np.nan,
        typed_and_onset_within_tolerance_recall=_ratio(int((typed_hit & episodes.abs_time_error_min.le(tolerance_min)).sum()), n_events))
    for minutes in [30, 60, 180]:
        hit = typed_hit & episodes.detection_delay_min.between(0, minutes)
        summary[f'typed_recall_within_{minutes}min'] = _ratio(int(hit.sum()), n_events)
    # Keep an early alarm distinct from a correct event/type decision.
    outcomes = pd.Series('no_alarm', index=episodes.index)
    outcomes.loc[alarm] = episodes.loc[alarm, 'predicted_class']
    outcomes.loc[alarm & episodes.has_catalog_event & ~episodes.event_correct] = 'early_alarm'
    confusion = pd.crosstab(episodes.true_class, outcomes).reindex(
        index=['background', *TYPES], columns=[*TYPES, 'no_alarm', 'early_alarm'], fill_value=0)
    positive = z[z.event_occurred].copy()
    conditional = pd.DataFrame(0., index=TYPES, columns=TYPES)
    if len(positive):
        weights = 1 / positive.groupby('event').event.transform('size')
        # Derive conditional argmax independently of whether objectness passed.
        pred = np.asarray(TYPES)[positive[['p_type_SIR_CIR', 'p_type_CME_ICME']].to_numpy().argmax(1)]
        for truth in TYPES:
            for guess in TYPES:
                conditional.loc[truth, guess] = weights[positive.coarse_label.eq(truth) & (pred == guess)].sum()
    conditional.index.name = 'GT type (episode-weighted)'
    return dict(summary=pd.DataFrame([summary]), per_class=per_class,
                episode_confusion=confusion, conditional_type_confusion=conditional)
