"""Independent Wind catalog snapshots; never create GT from model alarms.

CfA yearly pages include FF/FR, slow shocks and unclassified candidates. All
rows and original type codes are retained for audit; they are not all asserted
to be positive shock labels by this download/parser module.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from io import StringIO
from pathlib import Path
from urllib.parse import urljoin
import re

from bs4 import BeautifulSoup
import pandas as pd
import requests
from tqdm.auto import tqdm

try:
    from .continuous_data import atomic_json
    from .resumable_inference import file_digest,atomic_parquet
except ImportError:
    from continuous_data import atomic_json
    from resumable_inference import file_digest,atomic_parquet


CFA_WIND='https://lweb.cfa.harvard.edu/shocks/wi_data/'


def parse_cfa_year(html,year,source_url=None):
    source_url=source_url or urljoin(CFA_WIND,f'wi_{year}.html')
    soup=BeautifulSoup(html,'html.parser');rows=[]
    for tr in soup.find_all('tr'):
        cells=tr.find_all(['td','th'],recursive=False)
        text=[c.get_text(' ',strip=True) for c in cells]
        if len(text)<10 or text[0]!=str(year):continue
        try:
            month,day=int(text[1]),int(text[2]);doy=float(text[3]);ut=text[4].zfill(4)
            x,y,z=map(float,text[5:8]);kind=text[8].strip().upper()
        except (ValueError,IndexError):continue
        link=cells[9].find('a',href=True)
        if link is None:raise ValueError('CfA event has no detail URL')
        t=pd.Timestamp(year,1,1)+pd.to_timedelta(doy-1,unit='D')
        if (t.month,t.day)!=(month,day):raise ValueError('CfA calendar/DOY mismatch')
        if abs((t.hour*60+t.minute)-(int(ut[:2])*60+int(ut[2:])) )>1:
            raise ValueError('CfA UT/DOY mismatch')
        detail=urljoin(source_url,link['href'])
        rows.append(dict(event_id='CfA_Wind_'+Path(detail).stem.replace('wi_',''),shock_time=t,
            shock_type=kind,Spacecraft='Wind',spacecraft_x_Re=x,spacecraft_y_Re=y,spacecraft_z_Re=z,
            source='CfA_Wind_yearly',source_url=source_url,detail_url=detail,
            time_source='fractional day of year; no Earth propagation shift applied'))
    if not rows and 'Yearly Summary' not in soup.get_text():raise ValueError('Not a CfA yearly summary page')
    frame=pd.DataFrame(rows,columns=['event_id','shock_time','shock_type','Spacecraft','spacecraft_x_Re',
        'spacecraft_y_Re','spacecraft_z_Re','source','source_url','detail_url','time_source'])
    if frame.event_id.duplicated().any():raise ValueError('Duplicate CfA event IDs in year page')
    return frame


def download_cfa_wind(iter_dir,years=range(1995,2025),workers=3,progress=True):
    root=Path(iter_dir).resolve()/'data/raw/wind_shock_catalog_cfa_v1';root.mkdir(parents=True,exist_ok=True)
    years=list(years)
    def one(year):
        path=root/f'wi_{year}.html';url=urljoin(CFA_WIND,path.name)
        if path.exists():html=path.read_text()
        else:
            response=requests.get(url,timeout=45);response.raise_for_status();html=response.text
            parse_cfa_year(html,year,url) # reject error pages before commit
            temp=path.with_suffix('.tmp');temp.write_text(html);temp.replace(path)
        frame=parse_cfa_year(html,year,url)
        frame['page_sha256']=file_digest(path)
        return frame
    frames=[];failures=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(one,y):y for y in years}
        for future in tqdm(as_completed(pending),total=len(pending),desc='CfA Wind catalog',disable=not progress):
            try:frames.append(future.result())
            except Exception as e:failures.append(dict(year=pending[future],error=str(e)))
    atomic_json(dict(years=years,complete_years=len(frames),failures=failures,
        snapshot_time_utc=datetime.now(timezone.utc).isoformat(),source=CFA_WIND),root/'download_status.json')
    if failures:raise RuntimeError('Some CfA year pages failed; rerun to resume: '+str(failures))
    result=pd.concat(frames,ignore_index=True).sort_values('shock_time').reset_index(drop=True)
    atomic_parquet(result,root/'cfa_wind_all_candidates.parquet')
    result.to_csv(root/'cfa_wind_all_candidates.csv',index=False)
    atomic_json(dict(years=years,pages={y:file_digest(root/f'wi_{y}.html') for y in years},
        parsed_rows=len(result),type_counts=result.shock_type.value_counts().to_dict(),
        parser_code_sha256=file_digest(__file__)),root/'snapshot.json')
    return result,root


def compare_wind_catalogs(ip,cfa,tolerance_min=30):
    """Full catalog matching, independent of any predictions or telemetry."""
    a=ip.copy();b=cfa.copy()
    a['shock_time']=pd.to_datetime(a.shock_time,utc=True).dt.tz_convert(None)
    b['shock_time']=pd.to_datetime(b.shock_time,utc=True).dt.tz_convert(None)
    a=a.drop_duplicates(['shock_time','shock_type']).sort_values('shock_time')
    rows=[]
    for r in b.itertuples():
        delta=(a.shock_time-r.shock_time).dt.total_seconds()/60
        ix=delta.abs().idxmin() if len(delta) else None
        matched=ix is not None and abs(delta.loc[ix])<=tolerance_min
        rows.append(dict(cfa_id=r.event_id,cfa_time=r.shock_time,cfa_type=r.shock_type,
            ip_time=a.loc[ix,'shock_time'] if matched else pd.NaT,
            ip_type=a.loc[ix,'shock_type'] if matched else None,
            delta_min=float(delta.loc[ix]) if matched else None,
            status=('matched_same_type' if a.loc[ix,'shock_type']==r.shock_type else 'type_disagreement')
                if matched else 'not_in_local_Wind_IPShocks',detail_url=r.detail_url))
    return pd.DataFrame(rows)
