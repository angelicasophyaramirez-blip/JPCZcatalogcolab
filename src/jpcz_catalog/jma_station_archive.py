"""Resumable public JMA observations, independent of ERA5/WN2 event detection.

Recent Bosai JSON is a website data feed, not a promised stable public API.
Raw responses, source URLs, JST/UTC timestamps and quality codes are retained.
Historical hourly tables provide a separate backfill path where available.
"""
from datetime import datetime, timezone
import gzip
import hashlib
from html.parser import HTMLParser
from io import StringIO
import json
import math
from pathlib import Path
import re
import time
from urllib.parse import parse_qs, urlencode

import numpy as np
import pandas as pd
import requests

STATION_URL='https://www.jma.go.jp/bosai/amedas/const/amedastable.json'
LATEST_URL='https://www.jma.go.jp/bosai/amedas/data/latest_time.txt'
MAP_ROOT='https://www.jma.go.jp/bosai/amedas/data/map/'
HISTORICAL_ROOT='https://www.data.jma.go.jp/stats/etrn/'
COASTAL_CITY_NAMES=(
    'Wakkanai','Haboro','Rumoi','Ishikari','Otaru','Suttsu','Setana','Esashi','Hakodate',
    'Shiura','Ajigasawa','Goshogawara','Fukaura','Noshiro','Akita','Honjo','Sakata','Tsuruoka',
    'Murakami','Niigata','Maki','Aikawa','Ryotsu','Takada','Itoigawa','Tomari','Fushiki','Toyama',
    'Suzu','Wajima','Shika','Kanazawa','Komatsu','Mikuni','Fukui','Tsuruga','Obama',
    'Taiza','Mineyama','Miyazu','Maizuru','Toyooka','Kasumi','Hamasaka','Tottori','Yonago',
    'Matsue','Saigo','Izumo','Hamada','Masuda','Hagi','Shimonoseki')
PRIORITY_STATIONS={'57066':'Fukui city','61001':'Kyogamisaki regional context (Taiza)',
                   '61031':'Kyogamisaki regional context (Mineyama)',
                   '31186':'Shariki regional context (Shiura)',
                   '31366':'Shariki regional context (Ajigasawa)',
                   '31296':'Shariki regional context (Goshogawara)'}
VARIABLE_UNITS={'temp':'degC','humidity':'%','wind':'m s-1','windDirection':'JMA direction code',
    'pressure':'hPa','normalPressure':'hPa','snow':'cm','visibility':'m',
    'sun10m':'minutes','sun1h':'hours','weather':'JMA weather code'}
OBS_COLUMNS=['station_id','time_utc','time_jst','variable','value','raw_value','quality_code',
             'units','source_url','retrieved_utc','product']


def import_station_seed(archive,root):
    """Optional existing ZIP: fill missing files, never replace a live selection."""
    from zipfile import ZipFile
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True);count=0
    with ZipFile(archive) as bundle:
        for info in bundle.infolist():
            if info.is_dir():continue
            target=(root/info.filename).resolve()
            if root not in target.parents:raise ValueError('Seed ZIP contains a path outside the archive root.')
            if target.suffix.lower() not in ('.csv','.json','.html','.txt','.gz','.png'):raise ValueError('Unexpected seed archive file type.')
            if target.exists():continue
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(bundle.read(info));count+=1
    return count


def _jma_atomic_csv(frame,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp.csv');frame.to_csv(temp,index=False);temp.replace(path)


def _jma_atomic_json(data,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp.json');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2));temp.replace(path)


class JMAClient:
    """One bounded request at a time, finite retries, no credentials required."""
    def __init__(self,*,timeout=30,delay=.35,retries=2):
        self.session=requests.Session();self.timeout=timeout;self.delay=delay;self.retries=retries
        self.session.headers['User-Agent']='JPCZ-research-observation-archive/1.0'
    def get(self,url):
        for attempt in range(self.retries+1):
            time.sleep(self.delay)
            try:
                response=self.session.get(url,timeout=self.timeout)
                if response.status_code==429 or response.status_code>=500:
                    response.raise_for_status()
                response.raise_for_status()
                response.encoding='utf-8'
                return response
            except requests.RequestException as error:
                if getattr(getattr(error,'response',None),'status_code',None)==404 or attempt==self.retries:raise
                time.sleep(min(2**attempt,4))


def station_candidates(metadata):
    rows=[]
    for code,record in metadata.items():
        name=record.get('enName','')
        if str(code)[:2] not in {'11','13','14','16','23','31','32','35','54','55','56','57','61','63','68','69','81'}:continue
        if name not in COASTAL_CITY_NAMES and code not in PRIORITY_STATIONS:continue
        lat=record['lat'][0]+record['lat'][1]/60;lon=record['lon'][0]+record['lon'][1]/60
        rows.append(dict(station_id=str(code),name=name,name_ja=record.get('kjName',''),
            latitude=lat,longitude=lon,altitude_m=record.get('alt'),station_type=record.get('type'),
            source_elements=record.get('elems',''),special_interest=PRIORITY_STATIONS.get(code,''),
            selected=True,selection_note='Editable coastal/regional shortlist; not a site measurement.'))
    frame=pd.DataFrame(rows)
    if frame.empty:raise ValueError('JMA station schema/name inventory no longer matches the shortlist.')
    if not set(PRIORITY_STATIONS).issubset(set(frame.station_id)):
        raise ValueError('A priority station is absent from live JMA metadata; review before archiving.')
    return frame.sort_values(['latitude','longitude']).reset_index(drop=True)


def load_station_selection(root,*,client=None,refresh_metadata=True):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);client=client or JMAClient()
    raw=root/'metadata/amedastable.json'
    if refresh_metadata or not raw.is_file():
        metadata=client.get(STATION_URL).json();_jma_atomic_json(metadata,raw)
    else:metadata=json.loads(raw.read_text())
    proposed=station_candidates(metadata);_jma_atomic_csv(proposed,root/'station_candidates.csv')
    choice=root/'selected_stations.csv'
    if not choice.is_file():_jma_atomic_csv(proposed,choice)
    selected=pd.read_csv(choice,dtype={'station_id':str})
    if selected.station_id.duplicated().any():raise ValueError('Duplicate selected station IDs.')
    if not set(selected.station_id).issubset(metadata):raise ValueError('An edited station ID is absent from JMA metadata.')
    chosen=selected.selected.astype(str).str.lower().isin(['true','1','yes'])
    selected=selected.loc[chosen].copy()
    if selected.empty:raise ValueError('Select at least one station before running the archive.')
    _jma_atomic_json(dict(metadata_url=STATION_URL,retrieved_utc=datetime.now(timezone.utc).isoformat(),
        selection='Japan Sea coastal/regional city shortlist, plus Fukui and two communications-site regions',
        special_interests=PRIORITY_STATIONS,site_measurements=False),root/'metadata/selection_provenance.json')
    return selected


def normalize_map(payload,stamp,station_ids,*,source_url,retrieved_utc):
    stamp=pd.Timestamp(stamp)
    if stamp.tzinfo is None:raise ValueError('JMA map timestamps must be timezone-aware JST timestamps.')
    rows=[]
    for station in station_ids:
        record=payload.get(str(station),{})
        for variable,pair in record.items():
            if not isinstance(pair,list) or len(pair)!=2:continue
            raw,flag=pair
            value=float(raw) if isinstance(raw,(int,float)) and not isinstance(raw,bool) and math.isfinite(raw) else np.nan
            units=('mm' if variable.startswith('precipitation') else 'cm' if variable.startswith('snow')
                   else VARIABLE_UNITS.get(variable,'JMA native units; see raw field'))
            rows.append(dict(station_id=str(station),time_utc=stamp.tz_convert('UTC').isoformat(),
                time_jst=stamp.tz_convert('Asia/Tokyo').isoformat(),variable=variable,value=value,
                raw_value=json.dumps(raw),quality_code=flag,units=units,source_url=source_url,
                retrieved_utc=retrieved_utc,product='JMA Bosai provisional observations'))
    return pd.DataFrame(rows,columns=OBS_COLUMNS)


def archive_recent_stations(root,stations,*,days=2,interval_minutes=10,max_requests=400,
                            client=None,refresh_recent_hours=6,progress=print):
    """Archive all selected stations from each shared national timestamp response.

    Missing responses remain retryable. Raw gzip checkpoints allow newly selected
    stations to be recovered without requesting the same map again. Each timestamp
    commits its normalized rows, so a disconnected runtime loses no completed map.
    """
    if interval_minutes not in (10,20,30,60) or not 1<=int(days)<=7:
        raise ValueError('Use 1-7 days and a 10/20/30/60-minute interval.')
    if max_requests is not None and (isinstance(max_requests,bool) or int(max_requests)<1):raise ValueError('Request budget must be positive or None.')
    root=Path(root);client=client or JMAClient()
    latest=pd.Timestamp(client.get(LATEST_URL).text.strip())
    if latest.tzinfo is None:raise ValueError('Latest JMA timestamp lacks a timezone.')
    latest=latest.tz_convert('Asia/Tokyo');start=latest.normalize()-pd.Timedelta(days=int(days)-1)
    timeline=pd.date_range(start,latest.floor(f'{interval_minutes}min'),freq=f'{interval_minutes}min')
    statuses=[];network=0;selection_hash=hashlib.sha256('|'.join(sorted(stations.station_id.astype(str))).encode()).hexdigest()[:12]
    for stamp in timeline:
        token=stamp.strftime('%Y%m%d%H%M')+'00';url=MAP_ROOT+token+'.json'
        raw=root/'raw_bosai'/stamp.strftime('%Y%m%d')/(token+'.json.gz')
        normalized=root/'observations'/stamp.strftime('%Y%m%d')/(token+'_'+selection_hash+'.csv')
        cached=False
        try:
            # Old snapshots are immutable locally; recent snapshots can be revised.
            fresh=raw.is_file() and (pd.Timestamp.now(tz='UTC').timestamp()-raw.stat().st_mtime)<6*3600
            old=stamp<latest-pd.Timedelta(hours=refresh_recent_hours)
            if raw.is_file() and (old or fresh):
                try:
                    with gzip.open(raw,'rt',encoding='utf-8') as stream:payload=json.load(stream)
                except (OSError,ValueError):
                    raw.replace(raw.with_name(raw.name+'.corrupt_'+str(time.time_ns())))
                    raise ValueError('Corrupt raw checkpoint quarantined; rerun to retrieve this timestamp again.')
                cached=True
            else:
                if max_requests is not None and network>=max_requests:
                    statuses.append(dict(time_jst=stamp.isoformat(),source_url=url,status='pending_request_budget',error=''))
                    continue
                network+=1;response=client.get(url);payload=response.json()
                if not isinstance(payload,dict):raise ValueError('Unexpected JMA map schema.')
                raw.parent.mkdir(parents=True,exist_ok=True);temporary=raw.with_suffix('.tmp.gz')
                with gzip.open(temporary,'wt',encoding='utf-8') as stream:json.dump(payload,stream,ensure_ascii=False)
                if raw.exists():
                    previous=hashlib.sha256(raw.read_bytes()).hexdigest()[:12]
                    revision=raw.with_name(raw.stem+'_'+previous+'.previous.gz')
                    if not revision.exists():raw.replace(revision)
                temporary.replace(raw)
            if not cached or not normalized.is_file():
                frame=normalize_map(payload,stamp,stations.station_id.astype(str),source_url=url,
                                    retrieved_utc=datetime.now(timezone.utc).isoformat())
                _jma_atomic_csv(frame,normalized)
            statuses.append(dict(time_jst=stamp.isoformat(),source_url=url,status='cached' if cached else 'saved',error=''))
        except (requests.RequestException,OSError,ValueError,TypeError) as error:
            statuses.append(dict(time_jst=stamp.isoformat(),source_url=url,status='unavailable',error=str(error)))
        if len(statuses)%12==0:
            _jma_atomic_csv(pd.DataFrame(statuses),root/'latest_run_status.csv')
            progress(f'JMA archive: {len(statuses)}/{len(timeline)} timestamps; {network} requests; each completed timestamp checkpointed.')
    status=pd.DataFrame(statuses);_jma_atomic_csv(status,root/'latest_run_status.csv')
    _jma_atomic_json(dict(latest_jst=latest.isoformat(),latest_utc=latest.tz_convert('UTC').isoformat(),
        selected_stations=stations.station_id.astype(str).tolist(),interval_minutes=interval_minutes,
        note='Overlapping precipitation1h/3h/24h are not additive at 10-minute sampling. Missing is not zero. '
             'Quality codes and raw values are preserved without relabelling them as validated observations.'),root/'archive_settings.json')
    return status


class _JMAStationLinks(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='area' and a.get('alt') and 'block_no=' in a.get('href',''):
            q=parse_qs(a['href'].split('?',1)[-1],keep_blank_values=True)
            if q.get('block_no',[''])[0]:self.links.append((a['alt'],q['block_no'][0]))


def resolve_historical_station(station,*,client=None):
    """Resolve exact Japanese station name on JMA's own prefecture map."""
    client=client or JMAClient();pref=str(station['station_id'])[:2]
    url=HISTORICAL_ROOT+'select/prefecture.php?'+urlencode(dict(prec_no=pref,block_no='',year='',month='',day='',view=''))
    parser=_JMAStationLinks();parser.feed(client.get(url).text)
    names={str(station['name_ja']),str(station['name_ja']).replace('（','(').replace('）',')')}
    matches={code for name,code in parser.links if name in names}
    if len(matches)!=1:raise ValueError(f"Cannot uniquely resolve historical station {station['name_ja']}; configure its JMA block_no manually.")
    code=matches.pop()
    return dict(prec_no=pref,block_no=code,table_kind='s1' if code.startswith('47') else 'a1',lookup_url=url)


def parse_historical_hourly(html,day,station_id,source_url,*,retrieved_utc=None):
    """Keep exact column labels and quality symbols; never convert '--' to zero."""
    tables=pd.read_html(StringIO(html),attrs={'id':'tablefix1'},keep_default_na=False)
    if len(tables)!=1:raise ValueError('Expected one JMA hourly table.')
    frame=tables[0];rows=[];date=pd.Timestamp(day).normalize()
    if date.tzinfo is not None:date=date.tz_convert('Asia/Tokyo').tz_localize(None)
    for _,record in frame.iterrows():
        hour=str(record.iloc[0]).strip()
        if not re.fullmatch(r'\d{1,2}',hour) or not 1<=int(hour)<=24:continue
        stamp=(date+pd.Timedelta(hours=int(hour))).tz_localize('Asia/Tokyo')
        for column,raw in zip(frame.columns[1:],record.iloc[1:]):
            parts=list(dict.fromkeys(str(x) for x in (column if isinstance(column,tuple) else (column,))
                                     if not str(x).startswith('Unnamed:')))
            label=' / '.join(parts);text=str(raw).strip()
            numeric=re.fullmatch(r'(-?\d+(?:\.\d+)?)(?:\s*([)\]#*]+))?',text)
            value=float(numeric.group(1)) if numeric else np.nan
            rows.append(dict(station_id=str(station_id),time_utc=stamp.tz_convert('UTC').isoformat(),time_jst=stamp.isoformat(),
                variable=label,value=value,raw_value=text,quality_code=(numeric.group(2) or '') if numeric else 'non_numeric_or_missing',
                units='unit in original Japanese column label',source_url=source_url,
                retrieved_utc=retrieved_utc or datetime.now(timezone.utc).isoformat(),product='JMA historical hourly table'))
    if not rows:raise ValueError('JMA page contains no hourly observations; availability is not established.')
    return pd.DataFrame(rows,columns=OBS_COLUMNS)


def backfill_historical(root,stations,dates,*,client=None,progress=print):
    root=Path(root);client=client or JMAClient();rows=[]
    lookup=root/'metadata/historical_station_codes.json'
    codes=json.loads(lookup.read_text()) if lookup.is_file() else {}
    for station in stations.to_dict('records'):
        try:
            identity=codes.get(str(station['station_id'])) or resolve_historical_station(station,client=client)
            codes[str(station['station_id'])]=identity;_jma_atomic_json(codes,lookup)
        except (requests.RequestException,ValueError) as error:
            rows.append(dict(station_id=station['station_id'],date='',status='station_lookup_failed',error=str(error)));continue
        for day in dates:
            date=pd.Timestamp(day);token=date.strftime('%Y%m%d')
            folder=root/'historical_hourly'/station['station_id'];folder.mkdir(parents=True,exist_ok=True)
            path=folder/(token+'.csv');raw=folder/(token+'.html')
            url=HISTORICAL_ROOT+'view/hourly_'+identity['table_kind']+'.php?'+urlencode(dict(
                prec_no=identity['prec_no'],block_no=identity['block_no'],year=date.year,month=date.month,day=date.day,view=''))
            try:
                if path.is_file() and raw.is_file():status='cached'
                else:
                    html=client.get(url).text;frame=parse_historical_hourly(html,date,station['station_id'],url)
                    raw.write_text(html);_jma_atomic_csv(frame,path);status='saved'
                rows.append(dict(station_id=station['station_id'],date=str(date.date()),status=status,error='',source_url=url))
            except (requests.RequestException,ValueError,OSError) as error:
                rows.append(dict(station_id=station['station_id'],date=str(date.date()),status='unavailable',error=str(error),source_url=url))
            _jma_atomic_csv(pd.DataFrame(rows),root/'historical_backfill_status.csv')
        progress(f"Historical backfill checked: {station['name']}")
    result=pd.DataFrame(rows);_jma_atomic_csv(result,root/'historical_backfill_status.csv');return result


def match_archived_stations(root,catalog,*,padding_hours=12):
    """Re-run after Notebook 38: exact catalog windows join existing observations."""
    root=Path(root);windows=[];wanted_days=set()
    for event in catalog.to_dict('records'):
        start=pd.Timestamp(event['event_start']);end=pd.Timestamp(event['event_end'])
        start=start.tz_localize('UTC') if start.tzinfo is None else start.tz_convert('UTC')
        end=end.tz_localize('UTC') if end.tzinfo is None else end.tz_convert('UTC')
        windows.append((event,start,end,start-pd.Timedelta(hours=padding_hours),end+pd.Timedelta(hours=padding_hours)))
        # Include the prior JST day because historical hour 24 is next-day midnight.
        lo=(start-pd.Timedelta(hours=padding_hours)).tz_convert('Asia/Tokyo').normalize()-pd.Timedelta(days=1)
        hi=(end+pd.Timedelta(hours=padding_hours)).tz_convert('Asia/Tokyo').normalize()
        wanted_days.update(pd.date_range(lo,hi,freq='D').strftime('%Y%m%d'))
    paths=[]
    for day in wanted_days:
        paths.extend((root/'observations'/day).glob('*.csv'))
    for path in (root/'historical_hourly').glob('*/*.csv'):
        if path.stem in wanted_days:paths.append(path)
    # One current selection export per recent timestamp; no winter-wide dataframe.
    latest={}
    for path in paths:
        identity=('recent',path.name.split('_')[0]) if path.parent.parent.name=='observations' else ('historical',str(path))
        if identity not in latest or path.stat().st_mtime_ns>latest[identity].stat().st_mtime_ns:latest[identity]=path
    matched={};issues=[]
    for path in latest.values():
        token=path.name.split('_')[0].split('.')[0]
        if re.fullmatch(r'\d{8,14}',token):
            stamp=pd.to_datetime(token[:8],format='%Y%m%d').tz_localize('Asia/Tokyo')
            lo=stamp.tz_convert('UTC');hi=(stamp+pd.Timedelta(days=1)).tz_convert('UTC')
            if not any(lo<=window_end and hi>=window_start for _,_,_,window_start,window_end in windows):continue
        try:frame=pd.read_csv(path,dtype={'station_id':str},keep_default_na=False)
        except (pd.errors.EmptyDataError,pd.errors.ParserError,OSError) as error:
            issues.append(dict(file=str(path),error=str(error)));continue
        if frame.empty:continue
        frame['time']=pd.to_datetime(frame.time_utc,utc=True)
        for event,start,end,window_start,window_end in windows:
            chosen=frame.loc[frame.time.between(window_start,window_end)]
            event_key='|'.join(str(event.get(name,'')) for name in ('event_start','event_end','event_peak'))
            for station,block in chosen.groupby('station_id'):
                key=(event_key,station)
                if key not in matched:
                    matched[key]=dict(event_number=event['event_number'],event_start_utc=start.isoformat(),event_end_utc=end.isoformat(),
                        event_peak_utc=str(event.get('event_peak','')),station_id=station,observations=0,
                        variables=set(),archive_files=set(),source_products=set(),first_utc=None,last_utc=None,
                        status='observations_overlap_window; completeness_and_quality_not_assumed')
                record=matched[key];record['observations']+=len(block);record['variables'].update(block.variable)
                record['archive_files'].add(str(path));record['source_products'].update(block['product'])
                first=block.time.min();last=block.time.max()
                record['first_utc']=first if record['first_utc'] is None else min(record['first_utc'],first)
                record['last_utc']=last if record['last_utc'] is None else max(record['last_utc'],last)
    rows=[]
    for record in matched.values():
        record['variables']=' | '.join(sorted(record['variables']))
        record['archive_files']=json.dumps(sorted(record['archive_files']))
        record['source_products']=' | '.join(sorted(record['source_products']))
        for name in ('first_utc','last_utc'):record[name]=record[name].isoformat()
        rows.append(record)
    result=pd.DataFrame(rows,columns=['event_number','event_start_utc','event_end_utc','event_peak_utc','station_id',
        'observations','variables','archive_files','source_products','first_utc','last_utc','status'])
    _jma_atomic_csv(result,root/'event_station_matches.csv')
    _jma_atomic_csv(pd.DataFrame(issues,columns=['file','error']),root/'station_match_file_issues.csv')
    return result
