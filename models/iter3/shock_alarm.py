"""N-of-M causal evidence about ONE onset, plus one-to-one shock scoring.

Repeated overlapping windows are correlated evidence, not independent trials.
Zero validation FP is an empirical selection constraint, not a live guarantee.
"""
from collections import deque
import numpy as np
import pandas as pd


class AccumulatedShockPolicy:
    def __init__(self, threshold, votes_required=5, window_min=15, onset_tolerance_min=20,
                 dedup_tolerance_min=90, min_span_min=0):
        if threshold is not None and not 0 <= threshold <= 1:
            raise ValueError('Invalid threshold')
        if int(votes_required) != votes_required or votes_required < 1 or window_min < 1:
            raise ValueError('Invalid evidence accumulation')
        if votes_required > int(window_min) or onset_tolerance_min < 0 or dedup_tolerance_min < 0:
            raise ValueError('Invalid evidence window/tolerance')
        if not 0 <= min_span_min < window_min:
            raise ValueError('Evidence span must be smaller than its window')
        self.threshold, self.votes_required = threshold, int(votes_required)
        self.window_min, self.onset_tolerance_min = float(window_min), float(onset_tolerance_min)
        self.dedup_tolerance_min = float(dedup_tolerance_min)
        self.min_span_min = float(min_span_min)
        self.votes, self.accepted = deque(), deque()
        self.last_time = None

    def update(self, score):
        now = pd.to_datetime(score['observation_time'], utc=True).tz_convert(None)
        if self.last_time is not None and now <= self.last_time:
            raise ValueError('Scores must be strictly increasing')
        # Only one score per minute is permitted; duplicating a prediction is
        # not additional evidence even if its timestamp differs by a second.
        if self.last_time is not None and now.floor('min') == self.last_time.floor('min'):
            raise ValueError('At most one independent score per minute')
        self.last_time = now
        while self.votes and (now-self.votes[0][0]).total_seconds()/60 >= self.window_min:
            self.votes.popleft()
        while self.accepted and (now-self.accepted[0][0]).total_seconds()/60 > 360:
            self.accepted.popleft()
        p, lag = float(score['p_objectness']), float(score['lag_pred_min'])
        candidate = bool(self.threshold is not None and score.get('score_available', True)
            and np.isfinite(p) and p >= self.threshold and np.isfinite(lag) and 0 <= lag <= 180)
        output = dict(candidate=candidate, alarm=False, accumulated_votes=0, predicted_class=None,
                      estimated_onset_time=None, lag_at_alarm_min=None)
        if not candidate: return output
        a, b = float(score['p_type_SIR_CIR']), float(score['p_type_CME_ICME'])
        if not np.isfinite(a) or not np.isfinite(b): return output
        label = 'SIR_CIR' if a >= b else 'CME_ICME'
        onset = now-pd.Timedelta(minutes=lag)
        self.votes.append((now, onset, label, score))
        same = [v for v in self.votes if v[2] == label and
                abs((v[1]-onset).total_seconds()/60) <= self.onset_tolerance_min]
        # Diameter of onset cluster <= tolerance, including the current vote.
        best = []
        for left in sorted({v[1] for v in same}):
            if not left <= onset <= left+pd.Timedelta(minutes=self.onset_tolerance_min): continue
            cluster = [v for v in same if left <= v[1] <= left+pd.Timedelta(minutes=self.onset_tolerance_min)]
            # Prefer an already mature cluster; a short dense burst should not
            # hide a slightly smaller cluster spread over the required time.
            span = (cluster[-1][0]-cluster[0][0]).total_seconds()/60 if cluster else 0
            old_span = (best[-1][0]-best[0][0]).total_seconds()/60 if best else 0
            rank = (len(cluster)>=self.votes_required and span>=self.min_span_min, len(cluster),span)
            old_rank = (len(best)>=self.votes_required and old_span>=self.min_span_min,len(best),old_span)
            if rank > old_rank: best = cluster
        output.update(accumulated_votes=len(best), predicted_class=label)
        if len(best) < self.votes_required: return output
        span = (best[-1][0]-best[0][0]).total_seconds()/60
        if span < self.min_span_min: return output
        estimated = pd.Timestamp(int(np.median([v[1].value for v in best])))
        age = (now-estimated).total_seconds()/60
        if not 0 <= age <= 180: return output
        # No blind 3-hour lockout: a distinct second onset can be detected.
        if any(abs(estimated-t).total_seconds()/60 <= self.dedup_tolerance_min for _,t in self.accepted):
            return output
        self.accepted.append((now, estimated))
        output.update(alarm=True, estimated_onset_time=estimated, lag_at_alarm_min=age)
        if label == 'SIR_CIR' and all('p_SIR_FF' in v[3] and 'p_SIR_FR' in v[3] for v in best):
            support=np.asarray([v[3].get('p_SIR_subtype_supported',1.) for v in best],float)
            support=np.nan_to_num(np.clip(support,0,1),nan=0.)
            mass=float(support.sum());probability=float(support.mean())
            ff=float(np.sum(np.asarray([v[3]['p_SIR_FF'] for v in best])*support)/mass) if mass>1e-12 else .5
            subtype=('FF' if ff>=.5 else 'FR') if probability>=.5 else 'UNKNOWN'
            output.update(p_SIR_FF=ff,p_SIR_FR=1-ff,predicted_subtype=subtype)
            if 'p_SIR_subtype_supported' in best[0][3]:output['p_SIR_subtype_supported']=probability
        return output


ALARM_COLUMNS = ['alarm_time','estimated_onset_time','predicted_class','p_objectness','accumulated_votes']


def accumulated_alarms(scores, **policy):
    """Same state as live, skipping low scores which cannot add evidence."""
    state = AccumulatedShockPolicy(**policy)
    threshold = policy['threshold']
    if threshold is None: return pd.DataFrame(columns=ALARM_COLUMNS)
    s = scores.sort_values('observation_time')
    if pd.to_datetime(s.observation_time).dt.floor('min').duplicated().any():
        raise ValueError('Duplicate scores')
    candidates = s[s.score_available&s.p_objectness.ge(threshold)&s.lag_pred_min.between(0,180)]
    rows = []
    for score in candidates.to_dict('records'):
        result = state.update(score)
        if result['alarm']:
            rows.append(dict(alarm_time=score['observation_time'], p_objectness=score['p_objectness'],
                             **{k:v for k,v in result.items() if k not in ['candidate','alarm']}))
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=ALARM_COLUMNS)


def score_shock_alarms(alarms, catalog, start, end, onset_tolerance_min=60):
    """Any-shock detection first; known-driver and subtype metrics separately.

    Alarm must occur after the front and within 180 min. Match at most one
    shock per alarm, one alarm per shock; early, late and repeated alarms are FP.
    Onset estimate must additionally be within the declared matching tolerance.
    """
    start, end = [pd.to_datetime(x, utc=True).tz_convert(None) for x in [start,end]]
    c = catalog.copy()
    c['event_time'] = pd.to_datetime(c.event_time, utc=True).dt.tz_convert(None)
    c = c[c.event_time.ge(start)&c.event_time.lt(end)].sort_values('event_time').reset_index(drop=True)
    found, records, tp, fp = set(), [], 0, 0
    for a in alarms.sort_values('alarm_time').itertuples():
        now = pd.to_datetime(a.alarm_time, utc=True).tz_convert(None)
        estimate = pd.to_datetime(a.estimated_onset_time, utc=True).tz_convert(None)
        if not start <= now < end: continue
        delay = (now-c.event_time).dt.total_seconds()/60
        error = (estimate-c.event_time).dt.total_seconds().abs()/60
        available = c.index.isin(list(set(c.index)-found))&(delay >= 0)&(delay <= 180)&(error <= onset_tolerance_min)
        possible = np.flatnonzero(available)
        if not len(possible):
            fp += 1
            records.append(dict(alarm_time=now, estimated_onset_time=estimate, matched=False,
                                event_id=None, predicted_class=a.predicted_class))
            continue
        j = int(possible[np.argmin(error.to_numpy()[possible])]); found.add(j); tp += 1
        r = c.iloc[j]
        record = dict(alarm_time=now, estimated_onset_time=estimate, matched=True, event_id=r.event_id,
            event_time=r.event_time, coarse_label=r.coarse_label, predicted_class=a.predicted_class,
            delay_min=float(delay.iloc[j]), onset_error_min=float(error.iloc[j]),
            driver_known=bool(r.coarse_id in [1,2]),
            driver_correct=bool(a.predicted_class == r.coarse_label) if r.coarse_id in [1,2] else None,
            fine_label=r.fine_label, predicted_subtype=getattr(a,'predicted_subtype',None))
        record['shock_type']=getattr(r,'shock_type','UNKNOWN')
        records.append(record)
    matched = pd.DataFrame(records)
    hits = matched[matched.matched] if len(matched) else matched
    known = hits[hits.driver_known] if len(hits) else hits
    sir = hits[hits.coarse_label.eq('SIR_CIR')&hits.fine_label.isin(['FF','FR'])] if len(hits) else hits
    nonfast=hits[hits.coarse_label.eq('SIR_CIR')&hits.shock_type.isin(['SF','SR'])&hits.predicted_class.eq('SIR_CIR')] if len(hits) else hits
    summary = dict(events=len(c), TP=tp, FP=fp, FN=len(c)-tp,
        event_recall_180min=tp/len(c) if len(c) else None,
        precision=tp/(tp+fp) if tp+fp else None, FP_per_day=fp/((end-start).total_seconds()/86400),
        mean_delay_min=float(hits.delay_min.mean()) if len(hits) else None,
        onset_MAE_min=float(hits.onset_error_min.mean()) if len(hits) else None,
        matched_known_driver_events=len(known),
        known_driver_accuracy=float(known.driver_correct.mean()) if len(known) else None,
        SIR_subtype_accuracy=float(sir.predicted_subtype.eq(sir.fine_label).mean()) if len(sir) else None,
        matched_SIR_known_subtype_events=len(sir),
        matched_SIR_nonfast_events=len(nonfast),
        unsupported_FF_FR_predictions=int(nonfast.predicted_subtype.isin(['FF','FR']).sum()) if len(nonfast) else 0,
        unmatched_driver_events=int(c.coarse_id.eq(-1).sum()),
        matching_onset_tolerance_min=onset_tolerance_min)
    for label in ['SIR_CIR','CME_ICME','UNKNOWN']:
        all_ids = set(c.loc[c.coarse_label.eq(label),'event_id'])
        seen = set(hits.event_id) if len(hits) else set()
        summary[label+'_events'] = len(all_ids)
        summary[label+'_detected'] = len(all_ids&seen)
        if label != 'UNKNOWN':
            typed = set(hits.loc[hits.predicted_class.eq(label),'event_id']) if len(hits) else set()
            summary[label+'_correctly_typed'] = len(all_ids&typed)
            summary[label+'_typed_recall_180min'] = len(all_ids&typed)/len(all_ids) if all_ids else None
    c['detected'] = c.index.isin(found)
    return summary, matched, c
