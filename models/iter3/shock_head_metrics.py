"""Classification metrics over whole held-out shocks, not only their windows."""
from pathlib import Path
import json
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, balanced_accuracy_score, matthews_corrcoef

try:
    from .continuous_data import atomic_json
    from .resumable_inference import atomic_parquet
except ImportError:
    from continuous_data import atomic_json
    from resumable_inference import atomic_parquet


def head_holdout_metrics(model_directory):
    folder=Path(model_directory)
    predictions=pd.read_parquet(folder/'head_holdout_predictions.parquet')
    events=[]
    for event_id,part in predictions.groupby('event_id'):
        if part.coarse_id.nunique()!=1:raise ValueError('Mixed drivers within one shock')
        events.append(dict(event_id=event_id,driver_group=part.driver_group.iloc[0],
            coarse_id=int(part.coarse_id.iloc[0]),
            predicted_driver=(1 if part.p_SIR.mean()>=.5 else 2) if 'p_SIR' in part else int(part.predicted_driver.mode().iloc[0]),
            fine_id=int(part.fine_id.iloc[0]),predicted_subtype=int(part.predicted_subtype.mode().iloc[0])))
    events=pd.DataFrame(events)
    atomic_parquet(events,folder/'head_holdout_events.parquet')
    rows=[];matrices={}
    for name,subset,true,pred,labels,names in [
        ('driver',events,'coarse_id','predicted_driver',[1,2],['SIR_CIR','CME_ICME']),
        ('SIR_FF_FR',events[events.coarse_id.eq(1)&events.fine_id.ge(0)],'fine_id','predicted_subtype',[0,1],['FF','FR'])]:
        a,b=subset[true],subset[pred]
        extra=sorted(set(b)-set(labels))
        columns=names+['UNKNOWN']*len(extra)
        matrix=pd.DataFrame(confusion_matrix(a,b,labels=labels+extra)[:len(labels)],index=names,columns=columns)
        matrices[name]=matrix;matrix.to_csv(folder/f'{name}_event_confusion.csv')
        rows.append(dict(head=name,heldout_shocks=len(subset),accuracy=float(a.eq(b).mean()),
            balanced_accuracy=float(balanced_accuracy_score(a,b)),macro_F1=float(f1_score(a,b,labels=labels,average='macro')),
            MCC=float(matthews_corrcoef(a,b)),supported_fraction=float(b.isin(labels).mean())))
    result=pd.DataFrame(rows);result.to_csv(folder/'head_event_metrics.csv',index=False)
    return result,matrices,events
