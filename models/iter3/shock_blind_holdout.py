"""A new forward holdout fixed BEFORE the next experiment is fitted.

The earlier 2016-Feb/Apr test is already disclosed and stays a historical test.
No new model or threshold is selected by either test's results.
"""
from hashlib import sha256
from pathlib import Path
import json

import pandas as pd

try:
    from .continuous_data import atomic_json,causal_align
    from .decomposition_cache import function_signature
    from .resumable_inference import file_digest
except ImportError:
    from continuous_data import atomic_json,causal_align
    from decomposition_cache import function_signature
    from resumable_inference import file_digest


def create_blind_plan(iter_dir,shock_directory):
    root,source=Path(iter_dir).resolve(),Path(shock_directory).resolve()
    old_path=root/'data/raw/wind_continuous_v3/plan.json'
    old=json.loads(old_path.read_text())
    start=pd.to_datetime(old['splits']['test']['end'],utc=True).tz_convert(None)
    end=start+pd.Timedelta(days=90)
    begin=start-pd.Timedelta(minutes=300)
    chunks=[];cursor=begin
    while cursor<end:
        stop=min(cursor+pd.Timedelta(days=7),end)
        chunks.append(dict(start=str(cursor),end=str(stop)));cursor=stop
    identity=dict(version=1,split='blind_forward_test',start=str(start),end=str(end),
        download_start=str(begin),lookback_min=300,horizon_min=180,
        selection='next 90 calendar days after disclosed old test; fixed before next training, not chosen by event count',
        previous_dates_sha256=file_digest(old_path),catalog=str((source/'shock_catalog.parquet').relative_to(root)),
        catalog_sha256=file_digest(source/'shock_catalog.parquet'),
        alignment_signature=function_signature(causal_align),chunks=chunks,used_for_training_or_tuning=False)
    key=sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    folder=root/'data/raw/wind_shock_blind_v3'/key;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'plan.json').exists() and json.loads((folder/'plan.json').read_text())!=identity:
        raise ValueError('Blind forward dates changed')
    atomic_json(identity,folder/'plan.json')
    atomic_json(dict(directory=str(folder.relative_to(root))),folder.parent/'active_plan.json')
    return identity,folder
