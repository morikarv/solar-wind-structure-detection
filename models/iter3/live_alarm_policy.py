"""Stateful causal alarm policy: no catalog, GT, future data or day resets."""
import numpy as np
import pandas as pd


class CausalAlarmPolicy:
    def __init__(self, threshold, confirm_windows=1, cooldown_min=180.):
        if threshold is not None and not 0 <= threshold <= 1:
            raise ValueError('Invalid threshold')
        if confirm_windows < 1 or int(confirm_windows) != confirm_windows or cooldown_min < 0:
            raise ValueError('Invalid alarm policy')
        self.threshold, self.confirm_windows, self.cooldown_min = threshold, int(confirm_windows), float(cooldown_min)
        self.run = 0
        self.last_time = self.last_class = self.last_alarm = None

    def update(self, score):
        now = pd.to_datetime(score['observation_time'], utc=True).tz_convert(None)
        if self.last_time is not None and now <= self.last_time:
            raise ValueError('Scores must arrive in strictly increasing order')
        sir, cme = float(score['p_type_SIR_CIR']), float(score['p_type_CME_ICME'])
        sir, cme = (sir if np.isfinite(sir) else -1), (cme if np.isfinite(cme) else -1)
        label = 'SIR_CIR' if sir >= cme else 'CME_ICME'
        lag, probability = float(score['lag_pred_min']), float(score['p_objectness'])
        candidate = (self.threshold is not None and bool(score['score_available']) and
            np.isfinite(lag) and 0 <= lag <= 180 and np.isfinite(probability) and probability >= self.threshold)
        continues = (self.last_time is not None and (now-self.last_time).total_seconds() <= 90 and label == self.last_class)
        self.run = (self.run+1 if continues else 1) if candidate else 0
        emits = bool(self.run >= self.confirm_windows and
            (self.last_alarm is None or (now-self.last_alarm).total_seconds() >= self.cooldown_min*60))
        if emits: self.last_alarm = now
        self.last_time, self.last_class = now, label
        return dict(candidate=bool(candidate), alarm=emits, predicted_class=label,
            estimated_onset_time=now-pd.Timedelta(minutes=lag) if emits else None)
