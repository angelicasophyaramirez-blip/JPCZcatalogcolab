"""Bounded, checkpointed access to operational GEFS GRIB records on NOAA S3.

No account, reforecast, precomputed ensemble mean, or network call at import.
The 0.25-degree selected product is inventoried honestly: pressure-level fields
are never silently replaced by 0.5-degree fields. Decode one record at a time.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import requests

BASE_URL = 'https://noaa-gefs-pds.s3.amazonaws.com/'
PERTURBED_MEMBERS = tuple(f'gep{i:02d}' for i in range(1, 31))
PRODUCTS = {'0p25': ('pgrb2sp25', 'pgrb2s.0p25'), '0p50': ('pgrb2ap5', 'pgrb2a.0p50')}
RECORDS = {'height_500hpa': (('HGT', '500 mb'),),
           'divergence_925hpa': (('UGRD', '925 mb'), ('VGRD', '925 mb'))}
DOMAIN = (125., 145., 33., 47.)
EARTH_RADIUS_M = 6371000.
ALGORITHM = 'gefs_regional_v1_spherical_second_order_float64'


def polygon_grid_coverage(polygons, spacings=(.5,.25), *, domain=DOMAIN):
    """Count actual centre-mask cells and fully contained boxes on anchored output grids.

    This is a spatial-support check, not a count of independent observations.
    Centre inclusion matches the existing polygon-mean calculation exactly.
    """
    from matplotlib.path import Path as PolygonPath
    west,east,south,north=domain;rows=[]
    for spacing in spacings:
        if not np.isfinite(spacing) or spacing<=0:raise ValueError('Positive grid spacing required.')
        lat=np.arange(np.ceil(south/spacing)*spacing,north+spacing/2,spacing)
        lon=np.arange(np.ceil(west/spacing)*spacing,east+spacing/2,spacing)
        xx,yy=np.meshgrid(lon,lat);points=np.column_stack((xx.ravel(),yy.ravel()))
        for region,vertices in polygons.items():
            polygon=PolygonPath(vertices);inside=polygon.contains_points(points)
            full=np.ones(len(points),dtype=bool)
            for x,y in ((-.5,-.5),(-.5,.5),(.5,-.5),(.5,.5)):
                full &= polygon.contains_points(points+spacing*np.array([x,y]))
            rows.append(dict(polygon=region,grid_degrees=spacing,centre_cells=int(inside.sum()),
                fully_contained_boxes=int(full.sum()),
                represented_area_km2=float((EARTH_RADIUS_M*np.deg2rad(spacing))**2*
                    np.cos(np.deg2rad(points[inside,1])).sum()/1e6),
                usable=bool(inside.any()),weighting='cos(latitude); grid-cell centres inside original polygon',
                note='Grid cells are spatial samples, not independent events. Boundary cells differ by resolution.'))
    return pd.DataFrame(rows)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try: json.dump(value, stream, indent=2, allow_nan=False)
        except BaseException:
            temporary.unlink(missing_ok=True); raise
    temporary.replace(path)


def atomic_frame(frame, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.'+path.name+'.tmp')
    frame.to_csv(temporary, index=False); temporary.replace(path)


def _utc(value):
    time = pd.Timestamp(value)
    if pd.isna(time): raise ValueError('Missing forecast timestamp.')
    return time.tz_localize('UTC') if time.tzinfo is None else time.tz_convert('UTC')


def object_key(init_time, lead_hours, member, product):
    init = _utc(init_time)
    if member not in (*PERTURBED_MEMBERS, 'gec00'):
        raise ValueError('Use gep01–gep30, or explicitly select the separate gec00 control; geavg is excluded.')
    if product not in PRODUCTS: raise ValueError('Choose explicit 0p25 or 0p50 archived output.')
    if init.hour not in (0, 6, 12, 18) or init.minute or init.second or init.microsecond or init.nanosecond:
        raise ValueError('Initialization must be exactly 00/06/12/18 UTC.')
    if isinstance(lead_hours, bool) or int(lead_hours) != lead_hours or not 0 <= lead_hours <= 384 or lead_hours % 6:
        raise ValueError('Use an exact supported six-hourly forecast hour.')
    folder, stem = PRODUCTS[product]
    return f'gefs.{init:%Y%m%d}/{init:%H}/atmos/{folder}/{member}.t{init:%H}z.{stem}.f{int(lead_hours):03d}'


def parse_index(text):
    """Use the next distinct offset in the WHOLE index, not the next chosen field."""
    rows = []
    for line in text.splitlines():
        if not line.strip(): continue
        parts = line.split(':')
        if len(parts) < 7 or not parts[0].isdigit() or not parts[1].isdigit() or not re.fullmatch(r'd=\d{10}', parts[2]):
            raise ValueError('Unrecognized GRIB inventory record.')
        rows.append(dict(record=int(parts[0]), start=int(parts[1]), init=parts[2][2:],
                         parameter=parts[3], level=parts[4], forecast=parts[5], description=':'.join(parts[6:])))
    if not rows or len({r['record'] for r in rows}) != len(rows): raise ValueError('Empty or duplicate GRIB inventory.')
    if [r['start'] for r in rows] != sorted(r['start'] for r in rows): raise ValueError('Inventory offsets are not ordered.')
    starts = sorted({r['start'] for r in rows})
    ends = {start: starts[i+1]-1 if i+1 < len(starts) else None for i, start in enumerate(starts)}
    return [{**row, 'end':ends[row['start']]} for row in rows]


def selected_records(index, field_id, init_time):
    if field_id not in RECORDS: raise ValueError('Unsupported field/level; add an explicit GRIB mapping first.')
    chosen = []
    for parameter, level in RECORDS[field_id]:
        found = [r for r in index if (r['parameter'], r['level']) == (parameter, level)]
        if len(found) != 1: raise LookupError(f'{parameter} at {level}: expected one inventory record, found {len(found)}.')
        record = found[0]
        if record['init'] != _utc(init_time).strftime('%Y%m%d%H'): raise ValueError('Inventory initialization mismatch.')
        chosen.append(record)
    return chosen


def http_session():
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=.5, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=('GET', 'HEAD'))
    session.mount('https://', HTTPAdapter(max_retries=retry))
    return session


def cached_inventory(key, destination, *, session=None, download_missing=True):
    root = Path(destination); root.mkdir(parents=True, exist_ok=True)
    path = root / (hashlib.sha256(key.encode()).hexdigest()+'.json')
    if path.exists():
        try:
            saved = json.loads(path.read_text())
            if saved['key']==key and hashlib.sha256(saved['text'].encode()).hexdigest()==saved['sha256']:
                return parse_index(saved['text']), True
        except (KeyError, ValueError, OSError): pass
    if not download_missing:
        raise FileNotFoundError('Inventory not yet validated; metadata pass limit reached.')
    session = session or http_session()
    with session.get(BASE_URL+key+'.idx', timeout=(15, 60)) as response:
        response.raise_for_status(); text = response.text
        index = parse_index(text)
        atomic_json(path, dict(key=key, text=text, sha256=hashlib.sha256(text.encode()).hexdigest(),
                              etag=response.headers.get('ETag'), fetched_utc=pd.Timestamp.now(tz='UTC').isoformat()))
    return index, False


def inventory_plan(schedule, *, products=('0p25','0p50'), members=PERTURBED_MEMBERS, fields=tuple(RECORDS)):
    rows = []
    for request in schedule.to_dict('records'):
        for product in products:
            for member in members:
                key = object_key(request['init_time_utc'], request['lead_hours'], member, product)
                for field in fields:
                    if field not in RECORDS: raise ValueError('Unsupported field requested.')
                    rows.append({**request, 'product':product, 'member':member, 'field_id':field, 'object_key':key})
    return pd.DataFrame(rows)


def audit_inventory(plan, destination, *, max_objects=40, session=None, progress=print):
    """Bounded metadata-only pass; resume without re-requesting validated inventories."""
    root = Path(destination); root.mkdir(parents=True, exist_ok=True)
    session = session or http_session(); attempted = 0; rows = []
    groups = plan.groupby('object_key', sort=False)
    # Check metadata filenames cheaply before reading a large cached inventory table.
    for number, (key, group) in enumerate(groups, 1):
        new_request=False
        try:
            index, reused = cached_inventory(key, root/'indexes', session=session,
                download_missing=max_objects is None or attempted<max_objects)
            if not reused: attempted += 1;new_request=True
            for row in group.to_dict('records'):
                try:
                    selected_records(index, row['field_id'], row['init_time_utc'])
                    rows.append({**row, 'status':'available', 'detail':'validated saved index' if reused else 'downloaded index'})
                except LookupError as error:
                    rows.append({**row, 'status':'field_not_in_product', 'detail':str(error)})
        except FileNotFoundError:
            rows.extend({**r, 'status':'not_checked', 'detail':'Inventory pass limit reached.'} for r in group.to_dict('records'))
        except requests.HTTPError as error:
            attempted += 1
            new_request=True
            status = 'object_unavailable' if error.response is not None and error.response.status_code==404 else 'request_failed'
            rows.extend({**r, 'status':status, 'detail':str(error)} for r in group.to_dict('records'))
        except Exception as error:
            attempted += 1
            new_request=True
            rows.extend({**r, 'status':'request_failed', 'detail':f'{type(error).__name__}: {error}'} for r in group.to_dict('records'))
        if new_request and attempted % 10==0:
            atomic_frame(pd.DataFrame(rows), root/'availability_progress.csv')
            progress(f'GEFS inventory: {number}/{len(groups)} objects examined; {attempted} requests this pass.')
    frame = pd.DataFrame(rows); atomic_frame(frame, root/'availability.csv')
    return frame


def fetch_record(key, record, *, session=None, max_bytes=24*1024**2):
    """Reject a server ignoring Range; never accidentally download a whole GRIB file."""
    session = session or http_session()
    start, end = record['start'], record['end']
    if end is not None and end-start+1 > max_bytes: raise ValueError('Selected record exceeds bounded transfer size.')
    requested = f'bytes={start}-'+('' if end is None else str(end))
    with session.get(BASE_URL+key, headers={'Range':requested, 'Accept-Encoding':'identity'},
                     timeout=(15, 90), stream=True) as response:
        response.raise_for_status()
        match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range',''))
        if response.status_code!=206 or not match:
            raise ValueError('Archive did not honor byte-range request; full-file transfer refused.')
        actual_start, actual_end, total = map(int, match.groups())
        if actual_start!=start or actual_end>=total or (end is not None and actual_end!=end):
            raise ValueError('Unexpected HTTP byte range.')
        size = actual_end-actual_start+1
        if size > max_bytes: raise ValueError('Response exceeds bounded GRIB transfer size.')
        chunks=[]; count=0
        for chunk in response.iter_content(128*1024):
            count += len(chunk)
            if count>size or count>max_bytes: raise ValueError('GRIB response exceeded declared byte range.')
            chunks.append(chunk)
        payload=b''.join(chunks)
        if len(payload)!=size or not payload.startswith(b'GRIB') or not payload.endswith(b'7777'):
            raise ValueError('Incomplete or invalid GRIB record.')
        return payload


def decode_regional_record(payload, request, record, *, domain=DOMAIN):
    """Decode one global GRIB message, validate identity, keep only a regional halo."""
    import eccodes as ec
    handle = ec.codes_new_from_message(payload)
    try:
        init = pd.to_datetime(f"{ec.codes_get(handle,'dataDate'):08d} {ec.codes_get(handle,'dataTime'):04d}", format='%Y%m%d %H%M', utc=True)
        valid = pd.to_datetime(f"{ec.codes_get(handle,'validityDate'):08d} {ec.codes_get(handle,'validityTime'):04d}", format='%Y%m%d %H%M', utc=True)
        if init!=_utc(request['init_time_utc']) or valid!=_utc(request['valid_time_utc']):
            raise ValueError('Decoded GRIB initialization/valid time mismatch.')
        if int(ec.codes_get(handle,'endStep'))!=int(request['lead_hours']) or str(ec.codes_get(handle,'stepUnits')) not in ('1','h'):
            raise ValueError('Decoded GRIB forecast hour mismatch.')
        if ec.codes_get(handle,'stepType')!='instant': raise ValueError('Expected instantaneous pressure-level field.')
        expected_number = 0 if request['member']=='gec00' else int(request['member'][3:])
        if int(ec.codes_get(handle,'perturbationNumber'))!=expected_number: raise ValueError('Decoded member mismatch.')
        if ec.codes_get(handle,'typeOfLevel')!='isobaricInhPa' or int(ec.codes_get(handle,'level'))!=int(record['level'].split()[0]):
            raise ValueError('Decoded pressure level mismatch.')
        expected_short = {'UGRD':'u','VGRD':'v','HGT':'gh'}[record['parameter']]
        if ec.codes_get(handle,'shortName')!=expected_short: raise ValueError('Decoded GRIB parameter mismatch.')
        units = ec.codes_get(handle,'units')
        if record['parameter']=='HGT' and units not in ('gpm','m'): raise ValueError('Unexpected geopotential-height units.')
        if record['parameter'] in ('UGRD','VGRD') and units not in ('m s**-1','m s-1'): raise ValueError('Unexpected wind units.')
        if ec.codes_get(handle,'gridType')!='regular_ll':
            raise ValueError('Only regular latitude/longitude earth-relative fields are supported.')
        if record['parameter'] in ('UGRD','VGRD') and int(ec.codes_get(handle,'uvRelativeToGrid'))!=0:
            raise ValueError('Grid-relative winds require an explicit rotation before divergence.')
        ni, nj = int(ec.codes_get(handle,'Ni')), int(ec.codes_get(handle,'Nj'))
        if int(ec.codes_get(handle,'jPointsAreConsecutive')) or int(ec.codes_get(handle,'alternativeRowScanning')):
            raise ValueError('Unsupported GRIB scan order.')
        lon = ec.codes_get_array(handle,'longitudes').reshape(nj,ni)[0] % 360
        lat = ec.codes_get_array(handle,'latitudes').reshape(nj,ni)[:,0]
        values = np.asarray(ec.codes_get_values(handle),dtype='float64').reshape(nj,ni)
        if int(ec.codes_get(handle,'bitmapPresent')):
            bitmap=np.asarray(ec.codes_get_array(handle,'bitmap'),dtype=bool).reshape(nj,ni)
            values[~bitmap]=np.nan
        dx,dy=abs(float(np.median(np.diff(lon)))),abs(float(np.median(np.diff(lat))))
        spacing = .5 if request['product']=='0p50' else .25
        if not np.allclose([dx,dy],spacing): raise ValueError('Decoded grid spacing differs from requested product.')
        west,east,south,north=domain
        jj=np.flatnonzero((lat>=south-2*dy)&(lat<=north+2*dy))
        ii=np.flatnonzero((lon>=west-2*dx)&(lon<=east+2*dx))
        if len(jj)<5 or len(ii)<5: raise ValueError('Regional GRIB extraction has insufficient coverage.')
        part=values[np.ix_(jj,ii)].copy(); lat=lat[jj].copy(); lon=lon[ii].copy()
        a,b=np.argsort(lat),np.argsort(lon); part=part[np.ix_(a,b)];lat=lat[a];lon=lon[b]
        if not np.isfinite(part).all() or np.any(np.abs(part)>1e15): raise ValueError('Nonfinite/missing regional GRIB values.')
        if lat[0]>south-2*dy+1e-6 or lat[-1]<north+2*dy-1e-6 or lon[0]>west-2*dx+1e-6 or lon[-1]<east+2*dx-1e-6:
            raise ValueError('Regional derivative halo is incomplete.')
        return dict(lat=lat,lon=lon,value=part)
    finally:
        ec.codes_release(handle)


def derived_field(records, field_id, *, domain=DOMAIN):
    first=next(iter(records.values()));lat,lon=first['lat'],first['lon']
    if not all(np.array_equal(r['lat'],lat) and np.array_equal(r['lon'],lon) for r in records.values()):
        raise ValueError('Wind components have different grids.')
    if field_id=='height_500hpa': value=records['HGT']['value'];units='m'
    elif field_id=='divergence_925hpa':
        phi,lam=np.deg2rad(lat),np.deg2rad(lon);cosphi=np.cos(phi)[:,None]
        u,v=records['UGRD']['value'],records['VGRD']['value']
        value=(np.gradient(u,lam,axis=-1,edge_order=2)+np.gradient(v*cosphi,phi,axis=-2,edge_order=2))/(EARTH_RADIUS_M*cosphi)*1e5
        units='10⁻⁵ s⁻¹'
    else: raise ValueError('Unsupported diagnostic.')
    west,east,south,north=domain;ii=(lon>=west)&(lon<=east);jj=(lat>=south)&(lat<=north)
    return dict(lat=lat[jj],lon=lon[ii],value=value[np.ix_(jj,ii)],units=units)


def checkpoint_paths(request, destination, polygons):
    identity={name:request[name] for name in ('object_key','product','member','field_id','init_time_utc','valid_time_utc','lead_hours')}
    identity.update(algorithm=ALGORITHM,domain=list(DOMAIN),polygons=polygons,below_ground_mask='not applied')
    root=Path(destination)/'members'/digest(identity)[:24]
    return root, json.loads(canonical(identity))


def valid_checkpoint(request, destination, polygons):
    root,identity=checkpoint_paths(request,destination,polygons)
    try:
        saved=json.loads((root/'complete.json').read_text());grid=root/'regional.npz'
        payload=grid.read_bytes()
        if saved['identity']!=identity or saved['grid_sha256']!=hashlib.sha256(payload).hexdigest():return None
        if set(saved['polygon_values'])!=set(polygons) or not np.isfinite(list(saved['polygon_values'].values())).all():return None
        # Drive file opens can be slow. Validate exactly the bytes already hashed.
        with np.load(io.BytesIO(payload),allow_pickle=False) as data:
            if data['value'].shape!=(len(data['lat']),len(data['lon'])) or not np.isfinite(data['value']).all():return None
        return saved
    except (OSError,ValueError,KeyError,TypeError):return None


def retrieve_member_field(request, destination, polygons, *, session=None, decoder=None):
    """Complete marker is written LAST, after validated grid/scalars are safely closed."""
    existing=valid_checkpoint(request,destination,polygons)
    if existing:return {**existing,'cache_hit':True}
    session=session or http_session();decoder=decoder or decode_regional_record
    root,identity=checkpoint_paths(request,destination,polygons);root.mkdir(parents=True,exist_ok=True)
    index,_=cached_inventory(request['object_key'],Path(destination)/'inventory'/'indexes',session=session)
    chosen=selected_records(index,request['field_id'],request['init_time_utc'])
    records={}
    for record in chosen:
        payload=fetch_record(request['object_key'],record,session=session)
        records[record['parameter']]=decoder(payload,request,record)
        del payload
    field=derived_field(records,request['field_id']);del records
    from matplotlib.path import Path as PolygonPath
    lon,lat=np.meshgrid(field['lon'],field['lat']);points=np.column_stack((lon.ravel(),lat.ravel()))
    means={};counts={}
    for region,vertices in polygons.items():
        mask=PolygonPath(vertices).contains_points(points).reshape(lon.shape)
        values=field['value'][mask]
        if not len(values) or not np.isfinite(values).all(): raise ValueError(f'Incomplete finite cells for {region}.')
        means[region]=float(np.average(values,weights=np.cos(np.deg2rad(lat[mask]))));counts[region]=int(mask.sum())
    temporary=root/'.regional.tmp.npz'
    np.savez_compressed(temporary,lat=field['lat'],lon=field['lon'],value=field['value'])
    temporary.replace(root/'regional.npz')
    saved=dict(identity=identity,polygon_values=means,polygon_cells=counts,units=field['units'],
        grid_file=str(root/'regional.npz'),grid_sha256=hashlib.sha256((root/'regional.npz').read_bytes()).hexdigest(),
        grid_resolution_degrees=.5 if request['product']=='0p50' else .25,
        source='operational NOAA GEFS; no reforecast or geavg',complete=True)
    atomic_json(root/'complete.json',saved)
    return {**saved,'cache_hit':False}


def run_bounded_job(request, destination, polygons, *, timeout=240):
    """A fresh Python process owns each GRIB decoder and exits before the next member."""
    payload=dict(request=request,destination=str(destination),polygons=polygons)
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    process=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--member-job'],
        input=canonical(payload),text=True,capture_output=True,timeout=timeout,env=env)
    if process.returncode: raise RuntimeError(process.stderr[-2000:] or process.stdout[-2000:])
    saved=valid_checkpoint(request,destination,polygons)
    if saved is None: raise RuntimeError('GEFS worker did not write a valid complete checkpoint.')
    return saved


def retrieve_plan(plan,destination,polygons,*,product=None,max_jobs=30,runner=None,progress=print):
    if progress is print:
        progress=lambda message:print(message,flush=True)
    if product is None:
        progress('GEFS field retrieval skipped: pressure-level resolution decision is still pending.')
        return pd.DataFrame()
    if product not in PRODUCTS:raise ValueError('Explicit product choice required.')
    runner=runner or run_bounded_job;attempted=0;rows=[]
    chosen=plan.loc[plan['product'].eq(product)].drop_duplicates(['object_key','field_id'])
    if 'matched_original_timing' in chosen:
        chosen=chosen.sort_values('matched_original_timing',ascending=False,kind='stable')
    reused=0;last_report=time.monotonic()
    progress(f'GEFS resume: checking {len(chosen)} member/field jobs against saved Drive checkpoints. Cached checks do not download weather data.')
    for number,request in enumerate(chosen.to_dict('records'),1):
        new_attempt=False
        existing=valid_checkpoint(request,destination,polygons)
        if existing:
            status,detail='saved','validated checkpoint';reused+=1
        elif max_jobs is not None and attempted>=max_jobs:status,detail='not_attempted','Pass limit reached.'
        else:
            attempted+=1
            new_attempt=True
            progress(f"GEFS downloading {number}/{len(chosen)} | event {request['event_number']} | {request['member']} | {request['field_id']} | {request['forecast_hour_file_label']} | {reused} saved checkpoints reused")
            try:
                runner(request,destination,polygons)
                if valid_checkpoint(request,destination,polygons) is None:raise ValueError('Incomplete worker checkpoint.')
                status,detail='saved','newly retrieved'
            except KeyboardInterrupt:
                atomic_frame(pd.DataFrame(rows),Path(destination)/'retrieval_status.csv');raise
            except Exception as error:status,detail='failed',f'{type(error).__name__}: {error}'
            progress(f"GEFS event {request['event_number']} | {request['member']} | {request['field_id']} | {request['forecast_hour_file_label']}: {status}")
        rows.append({**request,'status':status,'detail':detail})
        report_due=number%25==0 or time.monotonic()-last_report>=15 or number==len(chosen)
        if report_due:
            progress(f'GEFS progress: {number}/{len(chosen)} checked; {reused} saved checkpoints reused; {attempted} retrievals attempted this pass.')
            last_report=time.monotonic()
        if report_due or (new_attempt and attempted%10==0):
            atomic_json(Path(destination)/'retrieval_progress.json',dict(processed=len(rows),total=len(chosen),
                reused_this_pass=reused,updated_utc=pd.Timestamp.now(tz='UTC').isoformat(),
                attempted_this_pass=attempted,last_event=request['event_number'],last_member=request['member'],
                last_field=request['field_id'],last_status=status,
                note='Completed member/field checkpoints are durable; full status table is written at pass end.'))
    result=pd.DataFrame(rows);atomic_frame(result,Path(destination)/'retrieval_status.csv')
    return result


def collect_member_values(plan,destination,polygons,*,product,progress=print):
    if progress is print:
        progress=lambda message:print(message,flush=True)
    rows=[]
    requests=plan.loc[plan['product'].eq(product)].to_dict('records')
    progress(f'GEFS scalar export: validating {len(requests)} saved member/field checkpoints; no weather downloads in this stage.')
    for i,request in enumerate(requests,1):
        saved=valid_checkpoint(request,destination,polygons)
        if i%25==0 or i==len(requests):progress(f'Collecting validated GEFS scalar checkpoints: {i}/{len(requests)} member/fields.')
        if saved is None:continue
        for region,value in saved['polygon_values'].items():
            rows.append({**request,'polygon':region,'value':value,'units':saved['units'],
                'grid_resolution_degrees':saved['grid_resolution_degrees'],
                'polygon_cells':saved['polygon_cells'][region],'source':'GEFS'})
    frame=pd.DataFrame(rows);atomic_frame(frame,Path(destination)/'member_values.csv');return frame


if __name__=='__main__' and '--member-job' in sys.argv:
    if sys.platform.startswith('linux'):
        import resource
        _,hard=resource.getrlimit(resource.RLIMIT_AS)
        limit=4*1024**3 if hard==resource.RLIM_INFINITY else min(4*1024**3,hard)
        resource.setrlimit(resource.RLIMIT_AS,(limit,hard))
    job=json.load(sys.stdin)
    retrieve_member_field(job['request'],job['destination'],job['polygons'])
