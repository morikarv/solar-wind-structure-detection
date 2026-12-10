"""A fixed validation-prefix pilot: old router, temporal router and causal TCN."""
from hashlib import sha256
from pathlib import Path
from time import monotonic
import json
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

try:
    from .checkpoint_io import restore_checkpoint
    from .continuous_data import atomic_json
    from .resumable_inference import file_digest, atomic_parquet
    from .step_training import train_steps
    from .three_head_router import three_head_loss
    from .temporal_models import model_factory
    from .training_data import CachedDataset, StratifiedBatchSampler
except ImportError:
    from checkpoint_io import restore_checkpoint
    from continuous_data import atomic_json
    from resumable_inference import file_digest, atomic_parquet
    from step_training import train_steps
    from three_head_router import three_head_loss
    from temporal_models import model_factory
    from training_data import CachedDataset, StratifiedBatchSampler


MAPPING = {'background':0,'SIR_CIR':1,'CME_ICME':2}
VARIANTS = {'legacy_router':'hierarchical_router_objectness_v1',
            'temporal_router':'hierarchical_router_temporal_v2','raw_tcn':'causal_onset_tcn_v1'}


def average_precision(target, score):
    """Non-interpolated AP, treating tied scores as one threshold."""
    target,score = np.asarray(target,bool),np.asarray(score,float)
    if not target.sum():
        return float('nan')
    order = np.argsort(-score,kind='stable');target,score = target[order],score[order]
    endpoints = np.r_[np.where(np.diff(score)!=0)[0],len(score)-1]
    tp = np.cumsum(target)[endpoints]
    recall = tp/target.sum()
    precision = tp/(endpoints+1)
    return float(np.sum(np.diff(np.r_[0.,recall])*precision))


def _predictions(model,loader):
    rows=[];model.eval()
    with torch.no_grad():
        for batch in loader:
            out=model(batch[0]);obj=out['objectness'].sigmoid().cpu().numpy()
            types=out['classification'].softmax(-1).cpu().numpy()
            for i in range(len(obj)):
                rows.append(dict(eventness=int(batch[5][i]),coarse_id=int(batch[1][i]),
                    gt_lag_min=float(batch[2][i]),p_objectness=float(obj[i]),
                    p_type_SIR_CIR=float(types[i,0]),p_type_CME_ICME=float(types[i,1]),
                    lag_pred_min=float(out['lag'][i])))
    frame=pd.DataFrame(rows)
    frame.insert(0,'observation_time',loader.dataset.m.observation_time.to_numpy())
    return frame


def _metrics(frame):
    positive=frame.eventness.eq(1)
    predicted=np.where(frame.p_type_SIR_CIR.ge(frame.p_type_CME_ICME),1,2)
    result=dict(validation_windows=len(frame),positive_windows=int(positive.sum()),
        recent_onset_fraction=float(positive.mean()),objectness_AP=average_precision(positive,frame.p_objectness),
        objectness_brier=float(np.square(frame.p_objectness-frame.eventness).mean()),
        positive_type_accuracy=float((predicted[positive]==frame.loc[positive,'coarse_id']).mean()) if positive.any() else np.nan,
        positive_lag_MAE_min=float((frame.loc[positive,'lag_pred_min']-frame.loc[positive,'gt_lag_min']).abs().mean()) if positive.any() else np.nan)
    for name,index in [('SIR_CIR',1),('CME_ICME',2)]:
        mask=positive & frame.coarse_id.eq(index)
        result[f'{name}_windows']=int(mask.sum())
        result[f'{name}_type_accuracy']=float((predicted[mask]==index).mean()) if mask.any() else np.nan
    return result


def run_pilot(iter_dir,steps=1000,validate_every=500,validation_days=14,seed=42,
              variants=None,on_start=None,progress=True):
    """Same full train pools, batch sequence, optimizer and validation dates.

    Metrics use the unchanged regular cached validation grid, NOT a live replay.
    No test data or scores are read; no existing production weights are replaced.
    """
    iter_dir=Path(iter_dir).resolve();cache=iter_dir/'data/cache/hier_decomp_v3_5h'
    cfg=json.loads((cache/'config.json').read_text())
    if cfg.get('train_sampling')!='rare_onset_train' or cfg.get('target_semantics')!='onset_within_last_180min':
        raise ValueError('Build the recent-onset rare train cache in 02 first')
    plan_path=iter_dir/'data/raw/wind_continuous_v3/plan.json'
    if cfg.get('continuous_plan_sha256')!=file_digest(plan_path):
        raise ValueError('Continuous split plan and cache differ')
    plan=json.loads(plan_path.read_text());vb=plan['splits']['validation']
    begin=pd.Timestamp(vb['start']).tz_convert(None)
    end=min(pd.Timestamp(vb['end']).tz_convert(None),begin+pd.Timedelta(days=validation_days))
    data=cache/cfg['storage_dir'];meta=pd.read_parquet(data/'train_meta.parquet')
    fine_schema={'SIR_CIR':['FF','FR'],'CME_ICME':[]}
    for parent in fine_schema:
        found={str(v).upper() for v in meta.loc[meta.coarse_label.eq(parent),'fine_label']}
        fine_schema[parent]=sorted(set(fine_schema[parent])| (found-{'UNKNOWN','NAN','NONE',''}))
    train=CachedDataset(data,'train',MAPPING,fine_schema)
    validation_meta=pd.read_parquet(data/'validation_meta.parquet')
    indices=np.flatnonzero(validation_meta.observation_time.between(begin,end,inclusive='left'))
    validation=CachedDataset(data,'validation',MAPPING,fine_schema,indices)
    val_loader=DataLoader(validation,batch_size=8,num_workers=0)
    code_files=['temporal_experiment.py','temporal_models.py','three_head_router.py','training_data.py','step_training.py','loss_aggregation.py']
    identity=dict(cache_build_id=cfg['build_id'],steps=steps,validate_every=validate_every,seed=seed,
        validation_start=begin.isoformat(),validation_end=end.isoformat(),validation_stride_min=cfg['eval_stride_min'],
        loss_aggregation='conditional_population_v2',strata={0:6,1:1,2:1},
        code={name:file_digest(iter_dir/name) for name in code_files})
    experiment_id=sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    output=cache/'reports/temporal_experiment'/experiment_id;output.mkdir(parents=True,exist_ok=True)
    atomic_json(identity,output/'identity.json')
    variants=list(VARIANTS) if variants is None else list(variants)
    comparison=[]
    for variant in variants:
        architecture=VARIANTS[variant];folder=output/variant;folder.mkdir(exist_ok=True)
        checkpoint=folder/'best.pt';summary_path=folder/'summary.json'
        if summary_path.exists():
            summary=json.loads(summary_path.read_text())
            if summary.get('checkpoint_sha256')==file_digest(checkpoint):
                comparison.append(summary);continue
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        config=(dict(d=32,levels=5,kernel_size=3,dropout=.1,lag_scale_min=180.) if variant=='raw_tcn' else
            dict(d=32,heads=4,enc_layers=1,dec_layers=1,time_patch=8,ff_mult=2,dropout=.1,top_k=4,rep_drop=.15,lag_scale_min=180.))
        model=model_factory(architecture)(len(cfg['channels']),*cfg['shape'],reps=cfg['representations'],
            rep_ids=torch.tensor(cfg['channel_rep_ids']),fine_schema=fine_schema,**config)
        sampler=StratifiedBatchSampler(train.coarse,train.eventness,{0:6,1:1,2:1},seed)
        train_loader=DataLoader(train,batch_sampler=sampler,num_workers=0)
        prior=cfg.get('train_objectness_reference_prior',float(train.eventness.mean()))
        weights=sampler.objectness_weights(train.coarse,train.eventness,prior)
        balance=.02 if getattr(model,'router_balance_enabled',True) else 0.
        def loss_fn(out,batch,training):
            _,coarse,lag,parent,fine,obj=batch
            return three_head_loss(out,coarse,lag,parent,fine,obj,lag_scale_min=180.,router_balance=balance,
                objectness_weights=weights if training else None)
        metadata=dict(architecture=architecture,model_config=config,coarse_to_id=MAPPING,fine_schema=fine_schema,
            channels=cfg['channels'],reps=cfg['representations'],channel_rep_ids=cfg['channel_rep_ids'],shape=cfg['shape'],
            cache_build_id=cfg['build_id'],lookback=cfg['lookback'],target_semantics=cfg['target_semantics'],
            detection_horizon_min=cfg['detection_horizon_min'],train_sampling=cfg['train_sampling'],
            experiment_id=experiment_id,loss_aggregation='conditional_population_v2',
            batch_stratification={0:6,1:1,2:1},objectness_importance_weights=weights,prior_correction=True,
            target_event_prior=prior,router_balance=balance,validation_range=identity['validation_start']+'/'+identity['validation_end'])
        callback=on_start(variant) if on_start is not None else None
        started=monotonic()
        result=train_steps(model,torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4),
            train_loader,val_loader,loss_fn,max_steps=steps,validate_every=validate_every,
            checkpoint_path=checkpoint,checkpoint_metadata=metadata,
            resume=checkpoint.with_suffix('.last.pt').exists(),on_validation=callback,progress=progress)
        if result['interrupted']:
            raise KeyboardInterrupt('Pilot paused; saved variants and optimizer states can be resumed')
        frame=_predictions(model,val_loader);atomic_parquet(frame,folder/'validation_predictions.parquet')
        summary=dict(variant=variant,architecture=architecture,steps=steps,best_step=result['best_step'],
            population_val_loss=result['best_val_loss'],parameters=sum(p.numel() for p in model.parameters()),
            runtime_seconds=monotonic()-started,checkpoint=str(checkpoint),checkpoint_sha256=file_digest(checkpoint),
            **_metrics(frame))
        atomic_json(summary,summary_path);comparison.append(summary)
        pd.DataFrame(comparison).to_csv(output/'comparison.csv',index=False)
    return pd.DataFrame(comparison),output
