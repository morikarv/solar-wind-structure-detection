"""Telemetry reuse for the independently reconciled Wind shock catalog."""
from hashlib import sha256
from pathlib import Path
import json
import os

import pandas as pd

try:
    from .native_training import merge_ranges,native_status,read_native_training
    from .shock_targets import subtract_ranges
    from .continuous_data import atomic_json
    from .resumable_inference import atomic_parquet,file_digest
except ImportError:
    from native_training import merge_ranges,native_status,read_native_training
    from shock_targets import subtract_ranges
    from continuous_data import atomic_json
    from resumable_inference import atomic_parquet,file_digest


def union_training_plan(iter_dir,union_catalog_directory,previous_shock_directory,scope='all_confirmed'):
    root,union,old=map(lambda p:Path(p).resolve(),[iter_dir,union_catalog_directory,previous_shock_directory])
    if scope not in ['all_confirmed','fast_only']:raise ValueError('Unknown shock scope')
    prior=json.loads((old/'plan.json').read_text())
    base=root/prior['base_native_directory']
    earlier=json.loads((base/'plan.json').read_text())
    catalog_path=union/f'{scope}.parquet';review_path=union/'requires_review.parquet'
    catalog=pd.read_parquet(catalog_path)
    begin,end=pd.Timestamp(prior['training_begin']),pd.Timestamp(prior['training_end'])
    events=catalog[catalog.event_time.between(begin,end)]
    existing=[(c['start'],c['end']) for p in [earlier,prior] for c in p['chunks']]
    requested=[(max(begin-pd.Timedelta(minutes=299),t.ceil('min')-pd.Timedelta(minutes=300)),
                min(end+pd.Timedelta(minutes=1),t.ceil('min')+pd.Timedelta(minutes=721))) for t in events.event_time]
    missing=subtract_ranges(requested,existing)
    plan=dict(version=2,event_definition=str(catalog.event_definition.iloc[0]),catalog_scope=scope,
        base_native_directory=str(base.relative_to(root)),base_plan_sha256=file_digest(base/'plan.json'),
        previous_shock_directory=str(old.relative_to(root)),previous_plan_sha256=file_digest(old/'plan.json'),
        catalog_identity_sha256=file_digest(union/'identity.json'),catalog_source_sha256=file_digest(catalog_path),
        requires_review_sha256=file_digest(review_path),training_begin=str(begin),training_end=str(end),
        holdout_plan_sha256=prior['holdout_plan_sha256'],lookback_min=300,horizon_min=180,
        chunks=[dict(start=str(a),end=str(b)) for a,b in missing],
        ignore_ambiguous_training_intervals_min=[-30,210],predictions_used_for_GT=False,
        planner_code_sha256=file_digest(__file__))
    key=sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:16]
    out=root/'data/raw/wind_shock_union_train_v3'/key;out.mkdir(parents=True,exist_ok=True)
    atomic_json(plan,out/'plan.json')
    atomic_parquet(catalog,out/'shock_catalog.parquet')
    atomic_parquet(pd.read_parquet(review_path),out/'requires_review.parquet')
    atomic_json(dict(directory=str(out.relative_to(root)),scope=scope),out.parent/'active_plan.json')
    return plan,out


def read_union_training(iter_dir,directory):
    root,source=Path(iter_dir).resolve(),Path(directory).resolve()
    plan=json.loads((source/'plan.json').read_text())
    parts=[]
    for field,digest in [('base_native_directory','base_plan_sha256'),('previous_shock_directory','previous_plan_sha256')]:
        folder=root/plan[field]
        if file_digest(folder/'plan.json')!=plan[digest]:raise ValueError('Reused native source plan changed')
        if len(native_status(folder)):parts.append(read_native_training(folder))
    if len(native_status(source)):parts.append(read_native_training(source))
    frame=pd.concat(parts,ignore_index=True).sort_values('time').reset_index(drop=True)
    if frame.time.duplicated().any():raise ValueError('Reused train ranges overlap')
    return frame


def reuse_blind_telemetry(previous_directory,new_directory):
    """Same previously fixed dates and alignment; new GT, no data re-download."""
    old,new=Path(previous_directory),Path(new_directory)
    a,b=[json.loads((p/'plan.json').read_text()) for p in [old,new]]
    for key in ['start','end','download_start','chunks','alignment_signature']:
        if a[key]!=b[key]:raise ValueError('Cannot reuse differently requested holdout data')
    if not native_status(old).complete.all():raise ValueError('Previous holdout download is incomplete')
    (new/'chunks').mkdir(exist_ok=True)
    for path in (old/'chunks').iterdir():
        target=new/'chunks'/path.name
        if target.exists():
            if file_digest(target)!=file_digest(path):raise ValueError('Holdout chunk differs')
        else:os.link(path,target)
    return native_status(new)
