"""Resumable, spatial ERA5 field exports for Notebook 39; no WN2 or IMERG reads."""
from dataclasses import replace
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import xarray as xr

from .weathernext_atlas import (FIELD_PRESETS, DERIVED_FIELDS, WN2_PRESSURE_LEVELS,
    POLYGONS, compact_source_load, convert_field, derive_field, diagnostic_domain,
    diagnostic_settings, pv_pressure_stencil, iso_utc, utc_naive, nearest_start_date_time)

ERA5_FIELD_STORE='gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
FIELD_EXPORT_VERSION=1
ALLOWED_FIELDS=('height','geopotential','winds','u','v','divergence','ertel_pv','temperature','mslp')
HEIGHT_RENDER_STYLE='shading_and_labelled_height_contours_v1'


def _render_style_current(record):
    return record.get('field')!='height' or record.get('render_style')==HEIGHT_RENDER_STYLE


def _grid_identity(job,spec):
    identity=dict(version=1,valid_time=job['valid_time'],field=spec.key,level_hpa=spec.level,
        variables=spec.variables,domain=job['domain'],conversion=spec.conversion,source_store=job['source_store'],
        diagnostic=diagnostic_settings(None,spec,job['domain']))
    return json.loads(json.dumps(identity,sort_keys=True))


def field_atomic_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp.json');temporary.write_text(json.dumps(value,indent=2,default=str));temporary.replace(path)


def field_atomic_csv(frame,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp.csv');frame.to_csv(temporary,index=False);temporary.replace(path)


def _field_digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,default=str).encode()).hexdigest()[:24]


def _field_file_ok(value):
    return bool(value) and Path(value).is_file() and Path(value).stat().st_size>0


def _field_spec(config):
    if config['field'] not in ALLOWED_FIELDS:raise ValueError(f'Choose fields from {ALLOWED_FIELDS}.')
    base=FIELD_PRESETS[config['field']]
    level=config.get('level',base.level)
    if level is not None and int(level) not in WN2_PRESSURE_LEVELS:raise ValueError('Choose a supported matching pressure level.')
    bounds=tuple(map(float,config.get('limits',base.limits)))
    if len(bounds)!=2 or not np.isfinite(bounds).all() or bounds[0]>=bounds[1]:raise ValueError('Choose increasing finite plot limits.')
    if config['field'] in ('height','geopotential') and level!=base.level and 'limits' not in config:
        raise ValueError('Specify plot limits for height/geopotential away from 500 hPa.')
    if config['field'] in ('u','v','divergence','ertel_pv') and not bounds[0]<0<bounds[1]:
        raise ValueError('Signed field limits must straddle zero.')
    return replace(base,level=int(level) if level is not None else None,limits=bounds,palette=config.get('palette',base.palette))


def era5_export_plan(catalog, fields, *, domain=(125.,145.,33.,47.), offsets=(-12,0,12),
                     include_verification_target=True):
    if not fields:raise ValueError('Select at least one ERA5 field.')
    if not set(offsets).issubset({-12,0,12}):raise ValueError('Peak offsets must be -12, 0 or 12 hours.')
    if len(domain)!=4 or not domain[0]<domain[1] or not domain[2]<domain[3]:raise ValueError('Invalid map domain.')
    jobs=[]
    for row in catalog.sort_values(['event_start','event_peak']).to_dict('records'):
        dates={name:iso_utc(row[name]) for name in ('event_start','event_end','event_peak')}
        event_key='|'.join(dates[name] for name in ('event_start','event_end','event_peak'))
        times=[(utc_naive(row['event_peak'])+pd.Timedelta(hours=offset),'peak_phase',offset) for offset in offsets]
        if include_verification_target:
            target=nearest_start_date_time(row['event_start'])
            times.append((target,'verification_target',int((target-utc_naive(row['event_peak']))/pd.Timedelta(hours=1))))
        for config in fields:
            spec=_field_spec(config)
            for target,role,offset in times:
                selected_domain=list(map(float,config.get('domain',domain)))
                if len(selected_domain)!=4 or not selected_domain[0]<selected_domain[1] or not selected_domain[2]<selected_domain[3]:
                    raise ValueError('Invalid field-specific domain.')
                job=dict(version=FIELD_EXPORT_VERSION,**dates,event_key=event_key,event_number=int(row['event_number']),
                    field=spec.key,level_hpa=spec.level,valid_time=iso_utc(target),time_role=role,offset_hours=offset,
                    domain=selected_domain,spec=spec.__dict__,source_store=ERA5_FIELD_STORE)
                job['job_key']=_field_digest(job)
                jobs.append(job)
    return jobs


def _probe_grid_metadata(file):
    """Read NetCDF headers directly; do not let xarray sniff every old Drive file."""
    from netCDF4 import Dataset, num2date
    file=Path(file)
    with Dataset(file) as ds:
        attrs={name:ds.getncattr(name) for name in ds.ncattrs()}
        is35=(file.parent.name=='map_cache' and 'imerg_manual_case_review' in file.parts
              and attrs.get('end_hour_utc') and int(attrs.get('mean_hours',0))==1)
        trusted='arco-era5' in str(attrs.get('source_store','')) or bool(is35)
        target=attrs.get('valid_time') or attrs.get('end_hour_utc')
        if target is None and 'time' in ds.variables and ds.variables['time'].size==1:
            variable=ds.variables['time']
            target=str(num2date(variable[:].item(),variable.units,
                calendar=getattr(variable,'calendar','standard'),only_use_cftime_datetimes=False))
        record=dict(status='unverified')
        if trusted and target is not None:
            product=attrs.get('reference_product','')
            record.update(status='compatible_candidate' if product in ('ERA5','ERA5T') else 'unverified_revision',
                valid_time=iso_utc(target),variables=list(ds.variables),notebook35=bool(is35),
                reference_product=product,revision=attrs.get('archive_revision',''))
            if record['status']=='unverified_revision':record['reason']='Original final/preliminary revision was not recorded.'
        else:record['reason']='No verified ERA5 provenance and exact one-hour timestamp; not guessed from filename.'
        return record


def _probe_grid_bounded(file,timeout):
    with tempfile.TemporaryDirectory(prefix='jpcz-grid-header-') as temporary:
        output=Path(temporary)/'header.json'
        env=dict(os.environ);env['PYTHONPATH']=str(Path(__file__).resolve().parents[1])+os.pathsep+env.get('PYTHONPATH','')
        process=subprocess.run([sys.executable,'-m',__name__,'--probe-grid',str(file),str(output)],
            env=env,capture_output=True,text=True,timeout=timeout)
        if process.returncode or not output.is_file():raise OSError((process.stderr or process.stdout)[-800:])
        return json.loads(output.read_text())


def index_era5_grid_caches(roots,destination,*,jobs=None,progress=print,
                           per_file_timeout=10,max_scan_seconds=45,probe=None):
    """Field-aware, bounded metadata inspection with a checkpoint after each file."""
    path=Path(destination);records={}
    if path.is_file():
        try:records={item['path']:item for item in json.loads(path.read_text())}
        except (OSError,ValueError,KeyError):pass
    seen=set();started=time.monotonic();checked=0
    legacy925=jobs is None or any(job['level_hpa']==925 and job['field'] in ('winds','u','v') for job in jobs)
    targets={job['valid_time'] for job in jobs} if jobs is not None else None
    for directory in roots:
        root=Path(directory)
        if root.name=='map_cache' and not legacy925:
            progress(f'Skipping Notebook 35 precipitation/925-hPa cache: not an input to the selected fields. {root}')
            continue
        if jobs is not None and root.name=='regional_cache' and root.parent.name=='era5_field_exports':
            progress('Own regional grids will be looked up directly by job identity; no bulk header scan.')
            continue
        progress(f'Checking ERA5 cache folder: {root}')
        if not root.is_dir():continue
        # The Notebook 35 cache is flat and contains many IMERG .nc subsets;
        # only its explicitly named ERA5 entries can be candidates.
        files=root.glob('era5_*.nc') if root.name=='map_cache' else root.rglob('*.nc')
        for file in files:
            remaining=max_scan_seconds-(time.monotonic()-started)
            if remaining<=0:
                progress('Cache inspection time limit reached. Remaining files are unverified, not verified absent; saved progress is retained.')
                field_atomic_json(path,list(records.values()));return list(records.values())
            key=str(file.absolute())
            if key in seen:continue
            seen.add(key);stat=file.stat();previous=records.get(key)
            if previous and previous.get('size')==stat.st_size and previous.get('modified_ns')==stat.st_mtime_ns and previous.get('status') not in ('probing','read_timeout'):
                continue
            checked+=1
            record=dict(path=key,size=stat.st_size,modified_ns=stat.st_mtime_ns,status='probing')
            records[key]=record;field_atomic_json(path,list(records.values()))
            progress(f'Cache header {checked}: {file.name} (maximum {min(per_file_timeout,remaining):.0f}s)')
            try:
                record.update((probe or _probe_grid_bounded)(file,min(per_file_timeout,remaining)))
                if targets is not None and record.get('valid_time'):
                    record['selected_time']=record['valid_time'] in targets
            except subprocess.TimeoutExpired:record.update(status='read_timeout',reason='Drive header read exceeded the time limit; not treated as a usable cache.')
            except Exception as error:record.update(status='unreadable',reason=f'{type(error).__name__}: {error}')
            records[key]=record;field_atomic_json(path,list(records.values()))
    field_atomic_json(path,list(records.values()))
    progress(f'Cache inspection finished: {checked} headers opened; {len(records)} indexed records retained.')
    return list(records.values())


def _normal_spatial(ds):
    return ds.rename({name:new for name,new in (('latitude','lat'),('longitude','lon')) if name in ds})


def read_era5_figure_manifests(roots,*,recursive=False,progress=print):
    records=[];seen=set()
    for root in roots:
        root=Path(root)
        progress(f'Checking saved ERA5 figure manifests: {root}')
        if root.is_file():paths=[root]
        elif root.is_dir():
            paths=root.rglob('figure_manifest.csv') if recursive else [root/'figure_manifest.csv',*root.glob('*/figure_manifest.csv')]
        else:continue
        for path in paths:
            if not path.is_file() or path.absolute() in seen:continue
            seen.add(path.absolute())
            progress(f'Reading figure index: {path}')
            try:
                table=pd.read_csv(path);table=table.astype(object).where(table.notna(),'')
                for row in table.to_dict('records'):
                    file=Path(str(row.get('figure','')))
                    if not file.is_absolute():file=path.parent/file
                    if row.get('source')=='ERA5':records.append({**row,'figure':str(file)})
            except (OSError,ValueError,pd.errors.EmptyDataError):continue
    return records


def _subset_source(ds,job,spec):
    selected=_normal_spatial(ds)
    if 'time' in selected.coords:
        if 'time' in selected.dims:selected=selected.sel(time=utc_naive(job['valid_time']))
        elif utc_naive(selected.time.values)!=utc_naive(job['valid_time']):raise ValueError('Cache time differs from the requested hour.')
    if 'level' in selected.coords:
        levels=pv_pressure_stencil(WN2_PRESSURE_LEVELS,spec.level)[0] if spec.key=='ertel_pv' else spec.level
        if levels is not None:
            if 'level' in selected.dims:selected=selected.sel(level=levels)
            elif spec.key=='ertel_pv' or float(selected.level.values)!=spec.level:raise ValueError('Cache level differs from the requested pressure.')
    elif spec.level is not None:
        recorded=ds.attrs.get('level_hpa')
        if recorded is None or int(recorded)!=spec.level:raise ValueError('Cache lacks the required pressure-level identity.')
    # ERA5's native grid is 0.25 degrees. A cropped cache must include the same
    # two-cell halo as a source read, rather than silently using one-sided edges.
    west,east,south,north=job['domain']
    domain=(west-.5,east+.5,south-.5,north+.5) if spec.key in DERIVED_FIELDS else job['domain']
    west,east,south,north=domain
    selected=selected.sel(lat=slice(south,north) if selected.lat[0]<selected.lat[-1] else slice(north,south),
        lon=slice(west,east) if selected.lon[0]<selected.lon[-1] else slice(east,west)).sortby('lat').sortby('lon')
    if selected.lat.size<3 or selected.lon.size<3:raise ValueError('Source grid is empty or too small.')
    actual=[float(selected.lon.min()),float(selected.lon.max()),float(selected.lat.min()),float(selected.lat.max())]
    if any(abs(a-b)>1e-5 for a,b in zip(actual,domain)):raise ValueError('Cache does not cover the requested native grid and derivative halo.')
    selected=selected[list(spec.variables)]
    used_dims=set().union(*(set(selected[name].dims) for name in spec.variables))
    for dimension in list(selected.dims):
        if dimension not in used_dims:selected=selected.drop_dims(dimension)
    selected=compact_source_load(selected).transpose(*(('level',) if spec.key=='ertel_pv' else ()), 'lat','lon')
    return derive_field(selected,spec,job['domain']) if spec.key in DERIVED_FIELDS else convert_field(selected,spec)


def _source_revision(ds,job,allow_era5t):
    target=utc_naive(job['valid_time']);stable=ds.attrs.get('valid_time_stop');preliminary=ds.attrs.get('valid_time_stop_era5t')
    if not stable:raise ValueError('ERA5 archive has no final-coverage metadata.')
    if target<=utc_naive(stable):return 'ERA5','final'
    if not allow_era5t or not preliminary or target>utc_naive(preliminary):raise ValueError('ERA5/ERA5T coverage is pending for this exact hour.')
    return 'ERA5T',str(ds.attrs.get('last_updated',''))


def _valid_derived_cache(ds,identity,product,revision):
    return (ds.attrs.get('field_identity')==json.dumps(identity,sort_keys=True,default=str)
        and ds.attrs.get('reference_product')==product
        and (product=='ERA5' or bool(revision) and ds.attrs.get('archive_revision')==revision)
        and 'value' in ds and np.isfinite(ds.value.values).all())


def _cached_field(record,job,spec,identity,product,revision):
    with xr.open_dataset(record['path']) as saved:
        if saved.attrs.get('reference_product')!=product:raise ValueError('Cached grid product differs from the inspected product.')
        if product=='ERA5T' and saved.attrs.get('archive_revision')!=revision:raise ValueError('Cached preliminary grid revision changed.')
        if _valid_derived_cache(saved,identity,product,revision):return saved.load()
        if record.get('notebook35'):
            if spec.level!=925 or spec.key not in ('winds','u','v'):
                raise ValueError('Notebook 35 has no matching raw inputs/derivation for this field.')
            saved=saved.rename({name:new for name,new in (('u','u_component_of_wind'),('v','v_component_of_wind')) if name in saved})
            saved.attrs['level_hpa']=925
        return _subset_source(saved,job,spec)


def _render_era5_field(dataset,job,pdf,png,*,features=True):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    spec=_field_spec({**job['spec'],'field':job['field']})
    figure,ax=plt.subplots(figsize=(10,7.8),subplot_kw={'projection':ccrs.PlateCarree()})
    figure.subplots_adjust(bottom=.19,top=.84)
    ax.set_extent(job['domain'],crs=ccrs.PlateCarree())
    artist=ax.pcolormesh(dataset.lon,dataset.lat,dataset.value,cmap=spec.palette,
        vmin=spec.limits[0],vmax=spec.limits[1],shading='auto',transform=ccrs.PlateCarree())
    if spec.conversion=='height':
        interval=60 if spec.level is not None and spec.level<=500 else 30
        low,high=float(dataset.value.min()),float(dataset.value.max())
        contours=np.arange(np.floor(low/interval)*interval,high+interval,interval)
        if len(contours)>1 and high>low:
            lines=ax.contour(dataset.lon,dataset.lat,dataset.value,levels=contours,
                colors='0.2',linewidths=.6,transform=ccrs.PlateCarree())
            ax.clabel(lines,fontsize=7,fmt='%.0f',inline=True)
    if features:
        ax.coastlines(resolution='50m',linewidth=.6);ax.add_feature(cfeature.BORDERS,linewidth=.4)
    for color,(name,vertices) in zip(('magenta','darkorange'),POLYGONS.items()):
        xy=np.asarray([*vertices,vertices[0]]);ax.plot(xy[:,0],xy[:,1],color=color,linewidth=1.2,transform=ccrs.PlateCarree(),label=name)
    ax.legend(loc='upper left',fontsize=8)
    grid=ax.gridlines(draw_labels=True,linewidth=.3,alpha=.4);grid.top_labels=False;grid.right_labels=False
    if spec.key=='winds' and {'u','v'}.issubset(dataset):
        step=max(1,max(dataset.value.shape)//18)
        ax.quiver(dataset.lon.values[::step],dataset.lat.values[::step],dataset.u.values[::step,::step],dataset.v.values[::step,::step],transform=ccrs.PlateCarree(),width=.002)
    figure.colorbar(artist,ax=ax,label=f'{spec.label} ({spec.units})',pad=.07,shrink=.8,extend='both')
    role='WN2-matched verification target' if job['time_role']=='verification_target' else f"Catalog peak {job['offset_hours']:+d} h"
    figure.suptitle(f"Event {job['event_number']} | ERA5 {spec.title}\n{role} | {job['valid_time']} | {dataset.attrs['reference_product']}",fontsize=13)
    figure.text(.08,.06,'ERA5 reanalysis; height = geopotential / 9.80665. Instantaneous field.\n'
        'Magenta: JPCZ polygon; orange: coastal wedge. Actual times and source status are retained.\n'
        'Pressure-level diagnostics are not terrain-masked. ERA5T is preliminary and refreshed when its archive revision changes.',fontsize=8)
    for path in (pdf,png):
        temporary=path.with_name(path.stem+'.tmp'+path.suffix)
        figure.savefig(temporary,dpi=160,bbox_inches='tight');temporary.replace(path)
    plt.close(figure)


def export_era5_field_job(job,output_root,grid_index=(),*,allow_download=True,allow_era5t=True,
                          opener=None,renderer=None):
    """One field/time per child; source chunks and plot buffers die with the process."""
    output_root=Path(output_root);folder=output_root/'figures'/f"event_{job['event_number']:04d}_{job['job_key']}"
    folder.mkdir(parents=True,exist_ok=True);pdf=folder/'field.pdf';png=folder/'field.png';marker=folder/'complete.json'
    cache=output_root/'regional_cache';cache.mkdir(exist_ok=True)
    spec=_field_spec({**job['spec'],'field':job['field']})
    # Lists/tuples must have the same serialized cache identity after a JSON round trip.
    identity=_grid_identity(job,spec);grid_path=cache/f"field_{_field_digest(identity)}.nc"
    previous=None
    if marker.is_file():
        try:previous=json.loads(marker.read_text())
        except (OSError,ValueError):pass
    if previous and _render_style_current(previous) and previous.get('job_key')==job['job_key'] and previous.get('reference_product')=='ERA5' and _field_file_ok(pdf) and _field_file_ok(png):
        return {**previous,'status':'cached_figure'}
    source=None;product=None;revision=None;field=None;cache_source=''
    # Complete final regional grids can redraw lost/changed figures without opening the archive.
    if grid_path.is_file():
        try:
            with xr.open_dataset(grid_path) as saved:
                if _valid_derived_cache(saved,identity,'ERA5','final'):
                    field=saved.load();product='ERA5';revision='final';cache_source=str(grid_path)
        except (OSError,ValueError,RuntimeError):pass
    candidates=[record for record in grid_index if record.get('status')=='compatible_candidate' and record.get('valid_time')==job['valid_time']]
    for record in candidates if field is None else []:
        if record.get('reference_product')!='ERA5':continue
        try:
            field=_cached_field(record,job,spec,identity,'ERA5','final')
            product='ERA5';revision='final';cache_source=record['path'];break
        except (OSError,ValueError,KeyError,RuntimeError):continue
    if field is None:
        # Metadata opening reads no weather field. It is required to validate preliminary revisions.
        if opener is None:opener=lambda:xr.open_zarr(job['source_store'],chunks=None,storage_options={'token':'anon'})
        source=opener();product,revision=_source_revision(source,job,allow_era5t)
        if (previous and _render_style_current(previous) and previous.get('job_key')==job['job_key'] and product=='ERA5T' and revision
            and previous.get('reference_product')==product and previous.get('archive_revision')==revision
            and _field_file_ok(pdf) and _field_file_ok(png)):
            source.close()
            return {**previous,'status':'cached_figure'}
        if grid_path.is_file():
            try:
                with xr.open_dataset(grid_path) as saved:
                    if _valid_derived_cache(saved,identity,product,revision):field=saved.load();cache_source=str(grid_path)
            except (OSError,ValueError,RuntimeError):pass
        for record in candidates if field is None else []:
            try:
                if record.get('reference_product') not in ('ERA5',product):continue
                if product=='ERA5' and record.get('reference_product')!='ERA5':continue
                if product=='ERA5T' and (not revision or record.get('revision')!=revision):continue
                field=_cached_field(record,job,spec,identity,product,revision);cache_source=record['path'];break
            except (OSError,ValueError,KeyError,RuntimeError):continue
        if field is None:
            if not allow_download:raise FileNotFoundError('No compatible saved grid/figure; weather retrieval is disabled.')
            field=_subset_source(source,job,spec);cache_source='retrieved_missing'
    if not np.isfinite(field.value.values).all():raise ValueError('ERA5 field contains missing cells; no empty grid is cached or plotted as zero.')
    field.attrs.update(field_identity=json.dumps(identity,sort_keys=True,default=str),reference_product=product,
        archive_revision=revision,source_store=job['source_store'],valid_time=job['valid_time'],level_hpa=spec.level or -1)
    temporary=grid_path.with_suffix('.tmp.nc');field.to_netcdf(temporary);temporary.replace(grid_path)
    (renderer or _render_era5_field)(field,job,pdf,png)
    result=dict(job_key=job['job_key'],event_number=job['event_number'],event_start=job['event_start'],
        event_end=job['event_end'],event_peak=job['event_peak'],event_key=job['event_key'],source='ERA5',
        field=spec.key,level_hpa=spec.level,domain=json.dumps(job['domain']),definition='instantaneous',units=spec.units,
        time_role=job['time_role'],offset_hours=job['offset_hours'],valid_time=job['valid_time'],figure=str(pdf),
        png=str(png),grid_file=str(grid_path),reference_product=product,archive_revision=revision,source_store=job['source_store'],
        cache_source=cache_source,status='cached_grid' if cache_source!='retrieved_missing' else 'computed',
        display_min=spec.limits[0],display_max=spec.limits[1],metadata_file=str(marker),
        render_style=HEIGHT_RENDER_STYLE if spec.key=='height' else 'shading_v1')
    field_atomic_json(marker,result)
    if source is not None:source.close()
    del field;gc.collect()
    return result


def make_era5_field_runner(*,timeout=1200):
    """Run isolated public-ERA5 jobs; no credentials cross the process boundary."""
    def run(payload):
        with tempfile.TemporaryDirectory(prefix='jpcz-era5-field-') as temporary:
            request=Path(temporary)/'request.json';result=Path(temporary)/'result.json'
            request.write_text(json.dumps(payload,default=str))
            env=dict(os.environ);root=str(Path(__file__).resolve().parents[1])
            env['PYTHONPATH']=root+os.pathsep+env.get('PYTHONPATH','')
            process=subprocess.run([sys.executable,'-m',__name__,str(request),str(result)],
                env=env,capture_output=True,text=True,timeout=timeout)
            if process.returncode or not result.is_file():raise RuntimeError((process.stderr or process.stdout)[-2500:])
            return json.loads(result.read_text())
    return run


def _existing_final_figure(job,figures):
    """Reuse only an explicitly identified, final ERA5 instantaneous map."""
    for row in figures:
        try:
            if not _render_style_current(row):continue
            if row.get('source')!='ERA5' or row.get('reference_product')!='ERA5':continue
            if row.get('field')!=job['field'] or int(row.get('level_hpa',-1))!=int(job['level_hpa'] or -1):continue
            if row.get('definition')!='instantaneous' or iso_utc(row['valid_time'])!=job['valid_time']:continue
            domain=row.get('domain')
            if isinstance(domain,str):domain=json.loads(domain.replace('(','[').replace(')',']'))
            if list(map(float,domain))!=job['domain'] or row.get('units')!=job['spec']['units']:continue
            if any(row.get(name,'')!='' and float(row[name])!=float(bound)
                   for name,bound in zip(('display_min','display_max'),job['spec']['limits'])):continue
            key='|'.join(iso_utc(row[name]) for name in ('event_start','event_end','event_peak'))
            if key!=job['event_key'] or not _field_file_ok(row['figure']):continue
            return {**row,**{key:job[key] for key in ('job_key','time_role','offset_hours','event_number')},
                'cache_source':'existing_drive_figure','status':'cached_figure','external_figure':True}
        except (ValueError,KeyError,TypeError):continue
    return None


def run_era5_field_exports(jobs,output_root,grid_index,*,allow_download=True,allow_era5t=True,
                            job_runner=None,max_jobs=None,existing_figures=(),progress=print):
    root=Path(output_root);root.mkdir(parents=True,exist_ok=True);manifest=root/'figure_manifest.csv'
    records={}
    if manifest.is_file():
        try:
            table=pd.read_csv(manifest);table=table.astype(object).where(table.notna(),'')
            records={row['job_key']:row for row in table.to_dict('records')}
        except (ValueError,pd.errors.EmptyDataError):pass
    results=[];attempted=0
    for job in jobs:
        previous=records.get(job['job_key'])
        existing=_existing_final_figure(job,existing_figures) if previous is None else None
        if previous and _render_style_current(previous) and previous.get('reference_product')=='ERA5' and _field_file_ok(previous['figure']) and (previous.get('external_figure') or _field_file_ok(previous.get('png',''))):
            result={**previous,'status':'cached_figure'}
        elif existing:
            result=existing;records[job['job_key']]=result
        else:
            if max_jobs is not None and attempted>=max_jobs:continue
            attempted+=1
            progress(f"ERA5 event {job['event_number']} | {job['field']} {job['level_hpa']} hPa | {job['valid_time']} | {job['time_role']}")
            payload=dict(job=job,output_root=str(root),grid_index=grid_index,allow_download=allow_download,allow_era5t=allow_era5t)
            try:
                result=job_runner(payload) if job_runner else export_era5_field_job(**payload)
                records[job['job_key']]=result
            except Exception as error:
                result={**{name:job[name] for name in ('job_key','event_number','field','level_hpa','valid_time','time_role')},
                    'status':'pending_or_failed','error':f'{type(error).__name__}: {error}'}
        results.append(result)
        field_atomic_csv(pd.DataFrame(records.values()),manifest)
        field_atomic_csv(pd.DataFrame(results),root/'field_export_status.csv')
    progress(f'{len(results)} field/time jobs checked; {attempted} isolated jobs attempted. Exports: {root}')
    return pd.DataFrame(results)


def redraw_saved_height_contours(output_root,*,progress=print,renderer=None):
    """Redraw every indexed height map from its exact saved grid; never open an archive.

    Retains the saved ERA5/ERA5T revision (no claim that preliminary grids are
    current). Missing/incompatible caches are reported without changing figures.
    Scientific grids, verification tables and reference distributions stay intact.
    """
    root=Path(output_root);manifest=root/'figure_manifest.csv'
    records=pd.read_csv(manifest).fillna('').to_dict('records');results=[]
    for row in records:
        if row.get('field')!='height':continue
        status=dict(event_number=row['event_number'],valid_time=row['valid_time'],
            time_role=row['time_role'],level_hpa=row['level_hpa'],figure=row['figure'])
        try:
            if _render_style_current(row) and _field_file_ok(row['figure']) and _field_file_ok(row.get('png')):
                status['status']='already_has_contours'
            else:
                domain=row['domain']
                if isinstance(domain,str):domain=json.loads(domain)
                spec=_field_spec(dict(field='height',level=int(row['level_hpa']),
                    limits=(float(row['display_min']),float(row['display_max']))))
                task={**row,'event_number':int(row['event_number']),
                    'offset_hours':int(row['offset_hours']),'domain':domain,'field':'height','spec':spec.__dict__}
                identity=_grid_identity(task,spec)
                grid=root/'regional_cache'/f'field_{_field_digest(identity)}.nc'
                marker=Path(row['metadata_file'])
                saved=json.loads(marker.read_text())
                if saved.get('job_key')!=row['job_key']:raise ValueError('Figure marker identity differs.')
                product=row['reference_product'];revision=row['archive_revision']
                if product not in ('ERA5','ERA5T'):raise ValueError('Saved product is unverified.')
                with xr.open_dataset(grid) as cached:
                    if not _valid_derived_cache(cached,identity,product,revision):
                        raise ValueError('Saved grid identity or revision differs.')
                    data=cached.load()
                progress(f"Redrawing event {int(row['event_number'])} | {row['valid_time']} | {row['time_role']} from saved grid")
                (renderer or _render_era5_field)(data,task,Path(row['figure']),Path(row['png']))
                del data;gc.collect()
                row.update(render_style=HEIGHT_RENDER_STYLE)
                saved.update(render_style=HEIGHT_RENDER_STYLE)
                field_atomic_json(marker,saved)
                field_atomic_csv(pd.DataFrame(records),manifest)
                status['status']='redrawn_from_saved_grid'
        except Exception as error:
            status.update(status='cache_gap_or_failed',error=f'{type(error).__name__}: {error}')
        results.append(status)
        field_atomic_csv(pd.DataFrame(results),root/'height_contour_redraw_status.csv')
    return pd.DataFrame(results)


if __name__=='__main__':
    if sys.argv[1]=='--probe-grid':field_atomic_json(Path(sys.argv[3]),_probe_grid_metadata(sys.argv[2]))
    else:
        payload=json.loads(Path(sys.argv[1]).read_text())
        field_atomic_json(Path(sys.argv[2]),export_era5_field_job(**payload))
