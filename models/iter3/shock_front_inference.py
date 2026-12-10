"""Load the front-aligned baseline and resume the same causal voting state."""
from collections import deque
from pathlib import Path
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

try:
    from .shock_alarm import AccumulatedShockPolicy
    from .shock_front_experiment import expanded_features,predict_front_features
    from .shock_front_evaluation import verified_front_bundle
    from .physics_baseline import RAW
    from .continuous_data import atomic_json
    from .resumable_inference import file_digest
except ImportError:
    from shock_alarm import AccumulatedShockPolicy
    from shock_front_experiment import expanded_features,predict_front_features
    from shock_front_evaluation import verified_front_bundle
    from physics_baseline import RAW
    from continuous_data import atomic_json
    from resumable_inference import file_digest


def predict_front_measurements(bundle,raw,times):
    features=expanded_features(raw[['time',*RAW]],times,False)
    with threadpool_limits(limits=2):return predict_front_features(bundle,features)


def _json_value(value):
    if isinstance(value,dict):return {k:_json_value(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,deque)):return [_json_value(v) for v in value]
    if isinstance(value,pd.Timestamp):return value.isoformat()
    if isinstance(value,np.generic):value=value.item()
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


class LiveFrontDetector:
    def __init__(self,checkpoint,policy_path,state_path=None):
        self.checkpoint,self.policy_path=Path(checkpoint),Path(policy_path)
        self.model_sha,self.policy_sha=file_digest(self.checkpoint),file_digest(self.policy_path)
        selected=json.loads(self.policy_path.read_text())
        if selected['checkpoint_sha256']!=self.model_sha:raise ValueError('Model/policy mismatch')
        marker=json.loads((self.policy_path.parent/'complete.json').read_text())
        if marker['policy_sha256']!=self.policy_sha:raise ValueError('Changed frozen policy')
        if file_digest(self.policy_path.parent/'contract.json')!=selected['contract_sha256']:
            raise ValueError('Changed voting contract')
        self.bundle=verified_front_bundle(checkpoint)
        self.policy=AccumulatedShockPolicy(**selected['policy'])
        self.samples=deque();self.first_time=self.last_time=None
        self.state_path=Path(state_path) if state_path is not None else None
        if self.state_path is not None and self.state_path.exists():self.restore_state(self.state_path)

    def save_state(self,path):
        state=dict(version=1,checkpoint_sha256=self.model_sha,policy_sha256=self.policy_sha,
            first_time=self.first_time,last_time=self.last_time,samples=list(self.samples),
            voting=dict(last_time=self.policy.last_time,votes=list(self.policy.votes),accepted=list(self.policy.accepted)))
        atomic_json(_json_value(state),path)

    def restore_state(self,path):
        state=json.loads(Path(path).read_text())
        if state.get('version')!=1 or state['checkpoint_sha256']!=self.model_sha or state['policy_sha256']!=self.policy_sha:
            raise ValueError('Saved live state belongs to different weights/policy')
        parse=lambda t:pd.Timestamp(t) if t is not None else None
        samples=[dict(r,time=parse(r['time'])) for r in state['samples']]
        times=[r['time'] for r in samples]
        if times!=sorted(set(times)):raise ValueError('Corrupt live timestamp order')
        self.samples=deque(samples)
        self.first_time,self.last_time=parse(state['first_time']),parse(state['last_time'])
        voting=state['voting'];self.policy.last_time=parse(voting['last_time'])
        self.policy.votes=deque((parse(now),parse(onset),label,score) for now,onset,label,score in voting['votes'])
        self.policy.accepted=deque((parse(now),parse(onset)) for now,onset in voting['accepted'])

    def push(self,sample):
        now=pd.to_datetime(sample['time'],utc=True).tz_convert(None)
        if now!=now.floor('min'):raise ValueError('Supply causally aligned minute timestamps')
        if self.last_time is not None and now<=self.last_time:raise ValueError('Measurements must be strictly increasing')
        if self.first_time is None:self.first_time=now
        self.last_time=now
        self.samples.append(dict(time=now,**{name:sample.get(name,np.nan) for name in RAW}))
        while self.samples and self.samples[0]['time']<now-pd.Timedelta(minutes=299):self.samples.popleft()
        result=None
        if (now-self.first_time).total_seconds()>=299*60:
            score=predict_front_measurements(self.bundle,pd.DataFrame(self.samples),[now]).iloc[0].to_dict()
            result={**score,**self.policy.update(score)}
        if self.state_path is not None:self.save_state(self.state_path)
        return result
