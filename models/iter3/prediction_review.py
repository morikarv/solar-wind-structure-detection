"""Confidence-gated, chronological review of event/type/time predictions.

Three-head models gate on sigmoid objectness, with conditional type confidence
reported separately. Legacy models retain class-softmax scoring. Ground truth
is used only for scoring and validation threshold selection, never gating.
"""
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import SequentialSampler
from tqdm.auto import tqdm

CLASSES = ['background', 'SIR_CIR', 'CME_ICME']


def attach_ground_truth(frame, deadline_min=180.):
    """Rebuild GT from catalog labels and observation times, never model scores.

    event_time is a legacy episode anchor, also populated for background.
    gt_event_time is NaT for background: it has no catalog onset.
    """
    z = frame.copy()
    if not z.coarse_label.isin(CLASSES).all():
        raise ValueError('Unknown catalog class in ground truth')
    z['anchor_time'] = pd.to_datetime(z.event_time, utc=True).dt.tz_convert(None)
    now = pd.to_datetime(z.observation_time, utc=True).dt.tz_convert(None)
    z['has_catalog_event'] = z.coarse_label.ne('background')
    z['gt_event_time'] = z.anchor_time.where(z.has_catalog_event)
    z['event_occurred'] = z.has_catalog_event & now.ge(z.anchor_time)
    elapsed = (now - z.anchor_time).dt.total_seconds() / 60
    z['gt_onset_point'] = (z.has_catalog_event & elapsed.eq(0)).astype('int8')
    z['gt_recent_event'] = z.has_catalog_event & elapsed.between(0, deadline_min)
    z['gt_objectness'] = z.gt_recent_event.astype('int8')
    z['gt_lag_min'] = elapsed.where(z.gt_recent_event)
    for name in CLASSES[1:]:
        z[f'gt_{name}'] = (z.gt_recent_event & z.coarse_label.eq(name)).astype('int8')
    return z


@torch.no_grad()
def predict_windows(model, loader, device, events_dir, description='Inference'):
    if not isinstance(loader.sampler, SequentialSampler):
        raise ValueError('Evaluation requires shuffle=False to align predictions and metadata')
    model.eval()
    probabilities, objectness, lags, routes = [], [], [], []
    for x, *_ in tqdm(loader, desc=description, unit='batch'):
        out = model(x.to(device))
        if 'objectness' in out:
            probabilities.append(out['classification'].softmax(-1).cpu().numpy())
            objectness.append(out['objectness'].sigmoid().cpu().numpy())
        else:
            probabilities.append(out['coarse'].softmax(-1).cpu().numpy())
        lags.append(out['lag'].cpu().numpy())
        routes.append(out['router'].cpu().numpy())
    meta = loader.dataset.m.reset_index(drop=True).copy()
    prob = np.concatenate(probabilities)
    if len(meta) != len(prob):
        raise ValueError('Metadata and prediction counts differ')
    # Recover exact endpoints: requested endpoint_min may differ after minute rounding.
    now = pd.Series(pd.NaT, index=meta.index, dtype='datetime64[ns]')
    for event, rows in meta.groupby('event', sort=False):
        source = pd.read_parquet(Path(events_dir) / f'{event}.parquet', columns=['time'])
        times = pd.to_datetime(source.time, utc=True).dt.tz_convert(None).sort_values().reset_index(drop=True)
        t = pd.Timestamp(rows.event_time.iloc[0])
        if t.tzinfo is not None:
            t = t.tz_convert('UTC').tz_localize(None)
        rel = (times - t).dt.total_seconds().to_numpy() / 60
        for index, end in rows.endpoint_min.items():
            now.at[index] = times.iloc[int(np.argmin(abs(rel - end)))]
    frame = (three_head_prediction_frame(meta, np.concatenate(objectness), prob, np.concatenate(lags), now)
             if objectness else prediction_frame(meta, prob, np.concatenate(lags), now))
    return frame, np.concatenate(routes)


def three_head_prediction_frame(meta, objectness, class_probabilities, lag_pred, observation_time):
    """Expose P(present), P(type|present) and joint probabilities separately.

    A type is predicted conditionally even for absent events; only objectness is
    thresholded by the alarm policy. Neither this score nor class confidence
    quantifies localization uncertainty.
    """
    obj = np.asarray(objectness, dtype=float)
    cls = np.asarray(class_probabilities, dtype=float)
    if obj.shape != (len(meta),) or not np.isfinite(obj).all() or ((obj < 0) | (obj > 1)).any():
        raise ValueError('Expected finite objectness probabilities [N] in [0, 1]')
    if (cls.shape != (len(meta), 2) or not np.isfinite(cls).all()
            or ((cls < 0) | (cls > 1)).any() or not np.allclose(cls.sum(1), 1)):
        raise ValueError('Expected normalized conditional class probabilities [N, 2]')
    joint = np.column_stack((1 - obj, obj[:, None] * cls))
    z = prediction_frame(meta, joint, lag_pred, observation_time)
    z['p_objectness'] = obj
    z['confidence'] = obj
    z['confidence_source'] = 'sigmoid_objectness'
    z['class_confidence'] = cls.max(1)
    z['predicted_class'] = np.asarray(CLASSES[1:])[cls.argmax(1)]
    for i, name in enumerate(CLASSES[1:]):
        z[f'p_type_{name}'] = cls[:, i]
    return attach_ground_truth(z)


def prediction_frame(meta, probabilities, lag_pred, observation_time):
    z = meta.reset_index(drop=True).copy()
    prob = np.asarray(probabilities, dtype=float)
    if prob.shape != (len(z), 3) or not np.isfinite(prob).all():
        raise ValueError('Expected finite probabilities [N, 3]')
    if (prob < 0).any() or (prob > 1).any() or not np.allclose(prob.sum(1), 1):
        raise ValueError('Invalid class probabilities')
    for i, name in enumerate(CLASSES):
        z[f'p_{name}'] = prob[:, i]
    z['predicted_class'] = np.asarray(CLASSES)[prob.argmax(1)]
    z['confidence'] = prob.max(1)
    z['nonbackground_score'] = 1 - prob[:, 0]
    z['lag_pred_min'] = np.asarray(lag_pred, dtype=float)
    z['observation_time'] = pd.to_datetime(np.asarray(observation_time), utc=True).tz_convert(None)
    z['event_time'] = pd.to_datetime(z.event_time, utc=True).dt.tz_convert(None)
    # Invalid regression outputs must remain visible; they cannot become trusted times.
    finite = np.isfinite(z.lag_pred_min) & z.lag_pred_min.abs().lt(1e8)
    delta = pd.to_timedelta(z.lag_pred_min.where(finite), unit='min')
    z['predicted_event_time'] = z.observation_time - delta
    z['has_catalog_event'] = z.coarse_label.ne('background')
    z['event_occurred'] = z.has_catalog_event & z.observation_time.ge(z.event_time)
    z['actual_endpoint_min'] = (z.observation_time - z.event_time).dt.total_seconds() / 60
    z['time_error_min'] = ((z.predicted_event_time - z.event_time).dt.total_seconds() / 60).where(z.has_catalog_event)
    z['abs_time_error_min'] = z.time_error_min.abs()
    return attach_ground_truth(z)


def _confirmed_matrix(candidates, classes, times, consecutive, max_gap_min):
    """Causal confirmation for one episode; supports one row per threshold."""
    result = np.zeros_like(candidates, dtype=bool)
    run = np.zeros(candidates.shape[0], dtype=int)
    for j in range(candidates.shape[1]):
        continues = j > 0 and classes[j] == classes[j - 1] and 0 < times[j] - times[j - 1] <= max_gap_min
        run = np.where(candidates[:, j], run + 1 if continues else 1, 0)
        result[:, j] = run >= consecutive
    return result


def apply_policy(predictions, threshold, tolerance_min=30., max_lag_min=2880.,
                 confirm_windows=1, max_confirmation_gap_min=45., skip_first_alarm=0):
    """Skip N confirmed windows per observed episode, then accept normally.

    Skips accumulate causally across score/class/gap resets; only the consecutive
    confirmation run resets. No truth labels determine which signals to skip.
    """
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError('threshold must be in [0, 1] or None (abstain)')
    if tolerance_min < 0 or max_lag_min <= 0:
        raise ValueError('Invalid time tolerance or history length')
    if not isinstance(confirm_windows, (int, np.integer)) or confirm_windows < 1 or max_confirmation_gap_min <= 0:
        raise ValueError('Invalid confirmation policy')
    if not isinstance(skip_first_alarm, (int, np.integer)) or skip_first_alarm < 0:
        raise ValueError("skip_first_alarm must be a nonnegative integer")
    z = predictions.copy()
    z["skip_first_alarm"] = int(skip_first_alarm)
    z['confirmation_windows_required'] = int(confirm_windows)
    z['confirmation_gap_min'] = float(max_confirmation_gap_min)
    event_candidate = z.predicted_class.ne('background')
    valid_time = np.isfinite(z.lag_pred_min) & z.lag_pred_min.between(0, max_lag_min)
    enough_confidence = z.confidence.ge(threshold) if threshold is not None else pd.Series(False, index=z.index)
    z['candidate'] = event_candidate & valid_time & enough_confidence
    z['confirmed'] = False
    z['skipped_alarm'] = False
    z['alarm_number'] = 0
    z['accepted'] = False
    for _, group in z.groupby('event', sort=False):
        group = group.sort_values('observation_time', kind='stable')
        times = group.observation_time.astype('int64').to_numpy() / 60e9
        confirmed = _confirmed_matrix(group.candidate.to_numpy()[None, :],
                                      group.predicted_class.to_numpy(), times,
                                      confirm_windows, max_confirmation_gap_min)[0]
        ordinal = confirmed.cumsum()
        z.loc[group.index, 'confirmed'] = confirmed
        z.loc[group.index, 'alarm_number'] = np.where(confirmed, ordinal, 0)
        z.loc[group.index, 'skipped_alarm'] = confirmed & (ordinal <= skip_first_alarm)
        z.loc[group.index, 'accepted'] = confirmed & (ordinal > skip_first_alarm)
    z['decision'] = np.select(
        [~event_candidate, ~valid_time, ~enough_confidence],
        ['фон: нет тревоги', 'отказ: недопустимый лаг', 'отказ: ниже порога'],
        default='ТРЕВОГА',
    )
    if threshold is None:
        z['decision'] = 'отказ: порог не выбран'
    else:
        z.loc[z.candidate & ~z.confirmed, 'decision'] = 'ожидание подтверждения'
    z.loc[z.skipped_alarm, 'decision'] = 'пропуск: skip_first_alarm'
    z['event_correct'] = z.event_occurred
    z['type_correct'] = z.event_occurred & z.predicted_class.eq(z.coarse_label)
    z['time_correct'] = z.event_occurred & z.abs_time_error_min.le(tolerance_min)
    z['joint_correct'] = z.type_correct & z.time_correct
    z['detection_correct'] = z.type_correct
    # All outcomes below are retrospective truth checks, not acceptance filters.
    z['verification'] = np.select(
        [~z.accepted, ~z.event_occurred, ~z.type_correct, ~z.time_correct],
        ['не принято', 'ложная/преждевременная тревога', 'неверный класс', 'событие и класс подтверждены; неточное время'],
        default='событие + класс + время подтверждены',
    )
    return z


def first_alerts(decisions):
    """Freeze the FIRST accepted window per catalog event/background anchor.

    Never choose a later, more accurate alert using ground truth. These are
    catalog-centered episodes, not a count of alerts in a continuous stream.
    """
    rows = []
    for event, group in decisions.groupby('event', sort=False):
        group = group.sort_values('observation_time', kind='stable')
        alarms = group[group.accepted]
        base = group.iloc[0]
        support = _confirmed_matrix(
            np.ones((1, len(group)), dtype=bool), np.zeros(len(group)),
            group.observation_time.astype('int64').to_numpy() / 60e9,
            int(base.get('confirmation_windows_required', 1)), float(base.get('confirmation_gap_min', 45.)),
        ).sum() > int(base.get('skip_first_alarm', 0))
        row = {'event': event, 'true_class': base.coarse_label,
               'event_time': base.event_time if base.has_catalog_event else pd.NaT,
               'has_catalog_event': bool(base.has_catalog_event),
               'post_event_observed': bool(group.event_occurred.any()),
               'accepted_windows': len(alarms), 'alarm': len(alarms) > 0,
               'confirmation_supported': bool(support),
               'skip_first_alarm': int(base.get('skip_first_alarm', 0)),
               'skipped_alarms': int(group.skipped_alarm.sum()) if 'skipped_alarm' in group else 0}
        if len(alarms):
            a = alarms.iloc[0]
            row.update({k: a[k] for k in ['observation_time', 'predicted_class', 'confidence',
                'lag_pred_min', 'predicted_event_time', 'time_error_min', 'abs_time_error_min',
                'event_correct', 'type_correct', 'time_correct', 'joint_correct', 'verification']})
            row['detection_delay_min'] = a.actual_endpoint_min if a.has_catalog_event else np.nan
        else:
            row.update({'observation_time': pd.NaT, 'predicted_class': None, 'confidence': np.nan,
                        'lag_pred_min': np.nan, 'predicted_event_time': pd.NaT,
                        'time_error_min': np.nan, 'abs_time_error_min': np.nan,
                        'detection_delay_min': np.nan,
                        'event_correct': False, 'type_correct': False, 'time_correct': False,
                        'joint_correct': False,
                        'verification': 'пропуск события' if base.has_catalog_event else
                        ('фон: без тревоги' if support else 'фон: недостаточно окон для подтверждения')})
        for field in ['p_objectness', 'class_confidence', 'p_type_SIR_CIR', 'p_type_CME_ICME']:
            if field in group:
                row[field] = alarms.iloc[0][field] if len(alarms) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(decisions, episodes=None):
    episodes = first_alerts(decisions) if episodes is None else episodes
    accepted = decisions[decisions.accepted]
    alerts = episodes[episodes.alarm]
    observed_events = episodes.has_catalog_event & episodes.post_event_observed
    n_events = int(observed_events.sum())
    typed = accepted[accepted.type_correct]
    true_first = alerts[alerts.type_correct]
    type_hits = int((episodes.type_correct & observed_events).sum())
    false_first = int((~alerts.type_correct).sum())
    type_recall = type_hits / n_events if n_events else np.nan
    precision = float(alerts.type_correct.mean()) if len(alerts) else np.nan
    f05 = 1.25 * precision * type_recall / (.25 * precision + type_recall) if len(alerts) and type_hits else 0.
    mean = lambda frame, field: float(frame[field].mean()) if len(frame) else np.nan
    return {
        'skipped_alarms': int(decisions.skipped_alarm.sum()) if 'skipped_alarm' in decisions else 0,
        'windows': len(decisions), 'accepted_windows': len(accepted),
        'coverage': len(accepted) / max(len(decisions), 1),
        'window_joint_precision': mean(accepted, 'joint_correct'),
        'typed_time_mae_min': mean(typed, 'abs_time_error_min'),
        'catalog_events': n_events, 'background_episodes': int((~episodes.has_catalog_event).sum()),
        'background_episodes_with_confirmation_support': int((~episodes.has_catalog_event & episodes.confirmation_supported).sum()),
        'first_alerts': len(alerts),
        'first_event_precision': mean(alerts, 'event_correct'),
        'first_type_precision': mean(alerts, 'type_correct'),
        'first_type_recall': type_recall,
        'first_type_f05': f05,
        'false_first_alerts': false_first,
        'wrong_type_first_alerts': int((alerts.event_correct & ~alerts.type_correct).sum()),
        'background_first_alerts': int((~alerts.has_catalog_event).sum()),
        'early_first_alerts': int((alerts.has_catalog_event & ~alerts.event_correct).sum()),
        'correct_first_alerts': type_hits,
        'mean_detection_delay_min': mean(true_first, 'detection_delay_min'),
        'median_detection_delay_min': float(true_first.detection_delay_min.median()) if len(true_first) else np.nan,
        'first_joint_precision': mean(alerts, 'joint_correct'),
        'first_event_recall': int((episodes.event_correct & observed_events).sum()) / n_events if n_events else np.nan,
        'first_joint_recall': int((episodes.joint_correct & observed_events).sum()) / n_events if n_events else np.nan,
        'false_or_early_first_alerts': int((alerts.event_correct == False).sum()),
        'events_without_alert': int((observed_events & ~episodes.alarm).sum()),
    }


def search_operating_points(predictions, tolerance_min=30., max_lag_min=2880.,
                            confirmation_options=(1, 2, 3, 5), max_confirmation_gap_min=45.,
                            skip_first_alarm_options=(0,), progress=False, thresholds=None,
                            deadline_min=180.):
    """Exact score thresholds on VALIDATION; vectorized across thresholds.

    Each distinct valid candidate score is evaluated. Timely hits are tracked
    separately from eventual hits; the deadline uses the FIRST accepted alert.
    Truth is used for metrics only, never to confirm a prediction.
    """
    if not np.isfinite(deadline_min) or deadline_min <= 0:
        raise ValueError('deadline_min must be finite and positive')
    z = apply_policy(predictions, 0., tolerance_min, max_lag_min)
    if thresholds is None:
        thresholds = np.unique(np.r_[0., z.loc[z.candidate, 'confidence'].to_numpy(), 1.])
    else:
        thresholds = np.asarray(thresholds, dtype=float)
        if (thresholds.ndim != 1 or not len(thresholds) or not np.isfinite(thresholds).all()
                or ((thresholds < 0) | (thresholds > 1)).any()):
            raise ValueError('thresholds must be a nonempty finite vector in [0, 1]')
        thresholds = np.unique(thresholds)
    groups = [g.sort_values('observation_time', kind='stable') for _, g in z.groupby('event', sort=False)]
    n_events = sum(bool(g.has_catalog_event.iloc[0] and g.event_occurred.any()) for g in groups)
    n_bg = sum(not bool(g.has_catalog_event.iloc[0]) for g in groups)
    results = []
    options = list(product(confirmation_options, skip_first_alarm_options))
    if not options:
        raise ValueError("Search options cannot be empty")
    for k, skip in tqdm(options, desc="Validation policy search", unit="policy", disable=not progress):
        if not isinstance(skip, (int, np.integer)) or skip < 0:
            raise ValueError("skip_first_alarm options must be nonnegative integers")
        if not isinstance(k, (int, np.integer)) or k < 1 or max_confirmation_gap_min <= 0:
            raise ValueError('Invalid confirmation settings')
        bg_support = 0
        sums = {name: np.zeros(len(thresholds)) for name in [
            'skipped_alarms', 'accepted_windows', 'window_joint_hits', 'typed_window_count', 'typed_error_sum',
            'first_alerts', 'event_hits', 'type_hits', 'joint_hits', 'false_or_early_first_alerts',
            'wrong_type_first_alerts', 'background_first_alerts', 'early_first_alerts',
            'delay_sum', 'events_without_alert', 'timely_type_hits', 'late_type_hits']}
        for g in groups:
            candidates = (thresholds[:, None] <= g.confidence.to_numpy()[None, :]) & g.candidate.to_numpy()[None, :]
            times = g.observation_time.astype('int64').to_numpy() / 60e9
            accepted = _confirmed_matrix(candidates, g.predicted_class.to_numpy(), times, k, max_confirmation_gap_min)
            skipped = accepted & (accepted.cumsum(1) <= skip)
            sums['skipped_alarms'] += skipped.sum(1)
            accepted = accepted & ~skipped
            exists = accepted.any(1)
            first = accepted.argmax(1)
            event_hit = exists & g.event_correct.to_numpy()[first]
            type_hit = exists & g.type_correct.to_numpy()[first]
            elapsed = g.actual_endpoint_min.to_numpy()[first]
            sums['timely_type_hits'] += type_hit & (elapsed >= 0) & (elapsed <= deadline_min)
            sums['late_type_hits'] += type_hit & (elapsed > deadline_min)
            joint_hit = exists & g.joint_correct.to_numpy()[first]
            is_event = bool(g.has_catalog_event.iloc[0])
            if not is_event:
                bg_support += int(_confirmed_matrix(np.ones((1, len(g)), dtype=bool),
                                  np.zeros(len(g)), times, k, max_confirmation_gap_min).sum() > skip)
            sums['accepted_windows'] += accepted.sum(1)
            sums['window_joint_hits'] += (accepted & g.joint_correct.to_numpy()).sum(1)
            typed = accepted & g.type_correct.to_numpy()
            sums['typed_window_count'] += typed.sum(1)
            sums['typed_error_sum'] += (typed * g.abs_time_error_min.fillna(0).to_numpy()).sum(1)
            sums['first_alerts'] += exists
            sums['event_hits'] += event_hit
            sums['type_hits'] += type_hit
            sums['joint_hits'] += joint_hit
            sums['false_or_early_first_alerts'] += exists & ~event_hit
            sums['wrong_type_first_alerts'] += event_hit & ~type_hit
            sums['background_first_alerts'] += exists & (not is_event)
            sums['early_first_alerts'] += exists & is_event & ~event_hit
            sums['delay_sum'] += np.where(type_hit, g.actual_endpoint_min.to_numpy()[first], 0.)
            if is_event and g.event_occurred.any():
                sums['events_without_alert'] += ~exists
        def ratio(a, b):
            return np.divide(a, b, out=np.full(len(thresholds), np.nan), where=np.asarray(b) != 0)
        frame = pd.DataFrame({'threshold': thresholds, 'confirm_windows': int(k), 'skip_first_alarm': int(skip), **sums})
        frame['windows'] = len(z)
        frame['catalog_events'] = n_events
        frame['background_episodes'] = n_bg
        frame['background_episodes_with_confirmation_support'] = bg_support
        frame['coverage'] = frame.accepted_windows / max(len(z), 1)
        frame['window_joint_precision'] = ratio(sums['window_joint_hits'], sums['accepted_windows'])
        frame['typed_time_mae_min'] = ratio(sums['typed_error_sum'], sums['typed_window_count'])
        frame['first_event_precision'] = ratio(sums['event_hits'], sums['first_alerts'])
        frame['first_type_precision'] = ratio(sums['type_hits'], sums['first_alerts'])
        frame['first_joint_precision'] = ratio(sums['joint_hits'], sums['first_alerts'])
        frame['first_event_recall'] = ratio(sums['event_hits'], n_events)
        frame['first_type_recall'] = ratio(sums['type_hits'], n_events)
        frame['deadline_min'] = float(deadline_min)
        frame['timely_type_recall'] = ratio(sums['timely_type_hits'], n_events)
        frame['timely_type_precision'] = ratio(sums['timely_type_hits'], sums['first_alerts'])
        frame['deadline_misses'] = n_events - sums['timely_type_hits']
        frame['first_joint_recall'] = ratio(sums['joint_hits'], n_events)
        frame['false_first_alerts'] = sums['first_alerts'] - sums['type_hits']
        frame['correct_first_alerts'] = sums['type_hits']
        frame['mean_detection_delay_min'] = ratio(sums['delay_sum'], sums['type_hits'])
        pr, re = frame.first_type_precision.fillna(0), frame.first_type_recall.fillna(0)
        frame['first_type_f05'] = (1.25 * pr * re / (.25 * pr + re).replace(0, np.nan)).fillna(0)
        results.append(frame)
    return pd.concat(results, ignore_index=True)


def select_operating_point(validation_curve, max_false_alerts=0, min_precision=.95, min_alerts=5,
                           require_timely=False):
    """Maximize typed event recall under explicit false-alarm/precision constraints."""
    if max_false_alerts < 0 or not 0 <= min_precision <= 1 or min_alerts < 1:
        raise ValueError('Invalid selection constraints')
    good = validation_curve[
        validation_curve.false_first_alerts.le(max_false_alerts)
        & validation_curve.first_type_precision.ge(min_precision)
        & validation_curve.first_alerts.ge(min_alerts)
    ]
    if require_timely:
        # A late first alert cannot satisfy a live deadline. No fallback to
        # eventual recall when no timely operating point meets constraints.
        good = good[good.late_type_hits.eq(0) & good.timely_type_hits.ge(min_alerts)
                    & good.timely_type_precision.ge(min_precision)]
    if good.empty:
        return None
    order = ['timely_type_recall' if require_timely else 'first_type_recall',
             'false_first_alerts', 'first_type_f05']
    ascending = [False, True, False]
    if 'skip_first_alarm' in good:
        order.append('skip_first_alarm'); ascending.append(True)
    best = good.sort_values(order + ['threshold', 'confirm_windows'],
                           ascending=ascending + [False, True]).iloc[0]
    policy = {'threshold': float(best.threshold), 'confirm_windows': int(best.confirm_windows)}
    if 'skip_first_alarm' in good:
        policy['skip_first_alarm'] = int(best.skip_first_alarm)
    return policy


def threshold_curve(predictions, tolerance_min=30., max_lag_min=2880., thresholds=None):
    thresholds = np.r_[np.linspace(.34, .99, 66), .995, .997, .998, .999, 1.] if thresholds is None else thresholds
    rows = []
    for threshold in thresholds:
        decisions = apply_policy(predictions, float(threshold), tolerance_min, max_lag_min)
        rows.append({'threshold': float(threshold), **summarize(decisions)})
    return pd.DataFrame(rows)


def choose_threshold(validation_curve, target_precision=.8, min_alerts=5):
    if not 0 <= target_precision <= 1 or min_alerts < 1:
        raise ValueError('Invalid precision target or minimum alert count')
    good = validation_curve[
        validation_curve.first_joint_precision.ge(target_precision)
        & validation_curve.first_alerts.ge(min_alerts)
    ]
    if good.empty:
        return None
    # Highest joint event recall under a validation precision constraint.
    best = good.sort_values(['first_joint_recall', 'first_joint_precision', 'threshold'],
                            ascending=[False, False, False]).iloc[0]
    return float(best.threshold)


def confidence_bins(predictions, tolerance_min=30., max_lag_min=2880.):
    z = apply_policy(predictions, 0., tolerance_min, max_lag_min)
    z = z[z.accepted].copy()
    z['bin'] = pd.cut(z.confidence, np.linspace(0, 1, 11), include_lowest=True)
    return z.groupby('bin', observed=True).agg(
        windows=('confidence', 'size'), mean_score=('confidence', 'mean'),
        event_fraction=('event_correct', 'mean'), type_fraction=('type_correct', 'mean'),
        joint_fraction=('joint_correct', 'mean'),
    ).reset_index()


def plot_overview(validation_curve, test_predictions, threshold, tolerance_min=30., max_lag_min=2880.,
                  confirm_windows=1, max_confirmation_gap_min=45., skip_first_alarm=0):
    import matplotlib.pyplot as plt
    score_label = 'Objectness score' if 'p_objectness' in test_predictions else 'Class confidence'
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5), constrained_layout=True)
    curve = validation_curve
    if 'confirm_windows' in curve:
        curve = curve[curve.confirm_windows.eq(confirm_windows)]
    if 'skip_first_alarm' in curve:
        curve = curve[curve.skip_first_alarm.eq(skip_first_alarm)]
    for col, label in [('first_type_precision', 'First-alert precision: event + type'),
                       ('first_type_recall', 'Typed event recall'), ('coverage', 'Accepted window fraction')]:
        axes[0].plot(curve.threshold, curve[col], label=label)
    if threshold is not None:
        axes[0].axvline(threshold, color='black', ls='--', label=f'Frozen threshold {threshold:.6g}')
    axes[0].set(title=f'Validation: confirm={confirm_windows}, skip={skip_first_alarm}', xlabel=score_label, ylim=(-.03, 1.03))
    axes[0].legend(fontsize=8)
    bins = confidence_bins(test_predictions, tolerance_min, max_lag_min)
    for col, label in [('event_fraction', 'Event has occurred'), ('type_fraction', '+ correct class'),
                       ('joint_fraction', '+ onset within tolerance')]:
        axes[1].plot(bins.mean_score, bins[col], 'o-', label=label)
    axes[1].set(title='Test: what confidence actually means', xlabel=f'Mean {score_label.lower()} in bin',
                ylabel='Fraction confirmed', ylim=(-.03, 1.03))
    axes[1].legend(fontsize=8)
    z = apply_policy(test_predictions, threshold, tolerance_min, max_lag_min,
                     confirm_windows, max_confirmation_gap_min, skip_first_alarm)
    positive = z[z.event_occurred]
    for flag, color, label in [(False, 'gray', 'Not accepted'), (True, 'tab:blue', 'Accepted')]:
        points = positive[positive.accepted.eq(flag)]
        axes[2].scatter(points.confidence, points.abs_time_error_min, s=8, alpha=.3, color=color, label=label)
    axes[2].axhline(tolerance_min, color='tab:red', ls='--', label=f'Tolerance {tolerance_min:g} min')
    axes[2].set(title='Test: confidence vs onset error (post-event)', xlabel=score_label, ylabel='Absolute time error, min')
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    return fig


def plot_event(decisions, event, threshold, tolerance_min=30., events_dir=None):
    import matplotlib.pyplot as plt
    z = attach_ground_truth(decisions[decisions.event.eq(event)]).sort_values('observation_time')
    if z.empty:
        raise KeyError(event)
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True, constrained_layout=True)
    origin = z.event_time.iloc[0]
    if events_dir is not None:
        raw = pd.read_parquet(Path(events_dir) / f'{event}.parquet')
        raw_time = pd.to_datetime(raw.time, utc=True).dt.tz_convert(None)
        minutes = (raw_time - origin).dt.total_seconds() / 60
        keep = minutes.between(min(-240., z.actual_endpoint_min.min()), z.actual_endpoint_min.max() + 30)
        for name in ['B', 'V', 'Np']:
            values = raw.loc[keep, name].astype(float)
            scale = values.std()
            if np.isfinite(scale) and scale > 0:
                axes[0].plot(minutes[keep], (values - values.mean()) / scale,
                             marker='.', markersize=2, linewidth=.7,
                             label=f'{name} (z-score)', alpha=.8)
        axes[0].legend(loc='upper right')
    axes[0].set(ylabel='Signals, standardized', title=(
        f'{event} | catalog class: {z.coarse_label.iloc[0]}' +
        (' | background: no GT start; zero is episode anchor' if not z.has_catalog_event.iloc[0] else '')))
    if 'p_objectness' in z:
        axes[1].plot(z.actual_endpoint_min, z.p_objectness, color='tab:blue',
                     linewidth=2.5, label='Model objectness (legacy checkpoint may use persistent target)')
        for name in CLASSES[1:]:
            axes[2].plot(z.actual_endpoint_min, z[f'p_type_{name}'], linewidth=2., alpha=.85,
                         color={'SIR_CIR': 'tab:orange', 'CME_ICME': 'tab:green'}[name],
                         label=f'Model type: P({name} | present)')
    else:
        for name in CLASSES:
            axes[1].plot(z.actual_endpoint_min, z[f'p_{name}'], label=f'P({name})')
    if threshold is not None:
        axes[1].axhline(threshold, color='black', ls='--', label=f'Threshold {threshold:.6g}')
    waiting = z[z.candidate & ~z.get('confirmed', z.accepted)] if 'candidate' in z else z.iloc[:0]
    axes[1].scatter(waiting.actual_endpoint_min, waiting.confidence, marker='o', s=25,
                    facecolors='none', edgecolors='tab:orange', label='Waiting for confirmation')
    skipped = z[z.skipped_alarm] if 'skipped_alarm' in z else z.iloc[:0]
    axes[1].scatter(skipped.actual_endpoint_min, skipped.confidence, marker='x', s=40,
                    color='tab:red', label='Skipped by policy')
    accepted = z[z.accepted]
    axes[1].scatter(accepted.actual_endpoint_min, accepted.confidence, marker='*', s=65, color='black', label='Accepted')
    axes[1].set(ylabel='Head scores' if 'p_objectness' in z else 'Class softmax score', ylim=(-.03, 1.06))
    for name, color in [('SIR_CIR', 'tab:orange'), ('CME_ICME', 'tab:green')]:
        axes[2].step(z.actual_endpoint_min, z[f'gt_{name}'], where='post', color=color,
                     ls='--', linewidth=1.5, label=f'Target {name}: onset in last 180 min')
    axes[2].set(ylabel='Conditional type / GT', ylim=(-.03, 1.06))
    axes[3].plot(z.actual_endpoint_min, z.lag_pred_min, color='gray', alpha=.6, label='Model: minutes since onset')
    for name, color in [('SIR_CIR', 'tab:orange'), ('CME_ICME', 'tab:green')]:
        subset = z[z.accepted & z.predicted_class.eq(name)]
        y = subset.lag_pred_min
        axes[3].scatter(subset.actual_endpoint_min, y, color=color, label=f'Accepted {name}')
    if z.has_catalog_event.iloc[0]:
        valid = z.gt_recent_event
        axes[3].plot(z.loc[valid, 'actual_endpoint_min'], z.loc[valid, 'gt_lag_min'],
                     color='crimson', linewidth=2., label='GT lag: 0..180 min since point event')
        axes[3].fill_between(z.loc[valid, 'actual_endpoint_min'],
                             z.loc[valid, 'gt_lag_min'] - tolerance_min,
                             z.loc[valid, 'gt_lag_min'] + tolerance_min,
                             color='green', alpha=.1, label='Lag tolerance')
        left, right = axes[1].get_xlim()
        # Event itself is a point; the rectangle is a detection target, not duration.
        axes[1].plot([0], [1], marker='*', markersize=12, color='crimson',
                     label='GT event: point at t=0')
        axes[1].plot([left, 0, 0, 180, 180, max(right, 180)], [0, 0, 1, 1, 0, 0],
                     color='purple', ls='--', linewidth=1.5,
                     label='Detection target: onset 0..180 min ago (not event duration)')
        for ax in axes:
            if right > 0 and left < 180:
                ax.axvspan(max(0., left), min(right, 180.), color='purple', alpha=.045)
            ax.axvline(0, color='crimson', ls='-', linewidth=1.6,
                       label=f'GT start: {origin:%Y-%m-%d %H:%M} UTC')
    else:
        axes[1].axhline(0, color='crimson', linewidth=2.2, label='GT: background (no catalog event)')
    if len(accepted):
        a = accepted.iloc[0]
        for ax in axes:
            ax.axvline(a.actual_endpoint_min, color='black', ls=':', alpha=.6)
        axes[3].set_title(f'First alert: score={a.confidence:.3f}, {a.predicted_class}; {a.verification}')
    else:
        axes[3].set_title('No accepted alert')
    axes[3].set(xlabel='Window endpoint relative to catalog event / background anchor, min',
                ylabel='Minutes since onset (lag)')
    axes[3].legend(loc='upper right', fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='upper right', fontsize=8)
    return fig
