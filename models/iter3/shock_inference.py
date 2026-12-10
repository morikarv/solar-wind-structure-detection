"""Load the saved shock model and accumulate causal evidence without GT."""
from collections import deque
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

try:
    from .shock_targets import EVENT_DEFINITION
    from .shock_alarm import AccumulatedShockPolicy
    from .shock_baseline import full_features, predict_shock_features
    from .physics_baseline import RAW, minute_features
    from .physics_eda import physical_quantities
    from .alfvenic_features import alfvenic_features
    from .decomposition_cache import function_signature
    from .resumable_inference import file_digest
except ImportError:
    from shock_targets import EVENT_DEFINITION
    from shock_alarm import AccumulatedShockPolicy
    from shock_baseline import full_features, predict_shock_features
    from physics_baseline import RAW, minute_features
    from physics_eda import physical_quantities
    from alfvenic_features import alfvenic_features
    from decomposition_cache import function_signature
    from resumable_inference import file_digest


def load_shock_bundle(checkpoint):
    bundle=joblib.load(checkpoint)
    if bundle.get('event_definition') != EVENT_DEFINITION:
        raise ValueError('This checkpoint predicts a different event clock; retraining on shock GT is required')
    current=dict(minute=function_signature(minute_features),physics=function_signature(physical_quantities),
                 alfvenic=function_signature(alfvenic_features))
    if bundle['feature_signatures'] != current: raise ValueError('Saved feature contract changed')
    if list(bundle['driver'].classes_) != [1,2] or list(bundle['SIR_subtype'].classes_) != [0,1]:
        raise ValueError('Unexpected driver/subtype class mapping')
    return bundle


def predict_shock_measurements(bundle, raw, times, progress=False):
    # Explicitly select measurements: neither GT nor catalog fields enter features.
    frame=raw[['time',*RAW]].copy()
    features,_=full_features(frame,times,progress)
    with threadpool_limits(limits=2): return predict_shock_features(bundle,features)


class LiveShockDetector:
    """One already causally aligned minute at a time, with a 300-minute buffer."""
    def __init__(self, checkpoint, policy_path):
        self.checkpoint,self.policy_path=Path(checkpoint),Path(policy_path)
        selected=json.loads(self.policy_path.read_text())
        if selected['event_definition'] != EVENT_DEFINITION or selected['checkpoint_sha256'] != file_digest(self.checkpoint):
            raise ValueError('Policy and checkpoint do not match')
        self.bundle=load_shock_bundle(self.checkpoint)
        self.policy=AccumulatedShockPolicy(**selected['policy'])
        self.samples=deque();self.first_time=self.last_time=None

    def push(self, sample):
        now=pd.to_datetime(sample['time'],utc=True).tz_convert(None)
        if now != now.floor('min'): raise ValueError('Supply causally aligned minute timestamps')
        if self.last_time is not None and now <= self.last_time: raise ValueError('Measurements must be strictly increasing')
        if self.first_time is None: self.first_time=now
        self.last_time=now
        self.samples.append(dict(time=now,**{name:sample.get(name,np.nan) for name in RAW}))
        begin=now-pd.Timedelta(minutes=299)
        while self.samples and self.samples[0]['time'] < begin: self.samples.popleft()
        if (now-self.first_time).total_seconds() < 299*60: return None
        raw=pd.DataFrame(self.samples)
        score=predict_shock_measurements(self.bundle,raw,[now]).iloc[0].to_dict()
        decision=self.policy.update(score)
        return {**score,**decision}
