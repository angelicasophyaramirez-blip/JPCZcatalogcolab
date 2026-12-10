"""Current-cohort physical composites from saved regional grids only.

This module has no archive opener or downloader. Legacy cluster composites are
not relabelled as observed vortex/non-vortex composites.
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def _composite_key(value):
    return '|'.join(pd.to_datetime(x,utc=True).isoformat() for x in str(value).split('|'))


def _composite_signature(keys):
    return hashlib.sha256(json.dumps(sorted({_composite_key(k) for k in keys})).encode()).hexdigest()


def _physical_cache_record(asset,era5_root):
    """Resolve the exact producer cache, checking its timestamp and field identity."""
    import xarray as xr
    root=Path(era5_root);record=dict(asset);field=record['field'];level=int(record['level_hpa'])
    valid=pd.to_datetime(record['valid_time'],utc=True)
    if record.get('kind')=='notebook35_six_panel' and (field,level)==('divergence',925):
        match=re.search(r'_1h_([a-f0-9]{16})_',Path(record['figure']).name)
        if match:
            token=match[1]
        else:
            state=json.loads(Path(record['figure']).with_suffix('.json').read_text())
            settings=state['request']['config']['reader_settings']
            identity=dict(hour=valid.tz_localize(None).isoformat(),hours=1,domain=settings['domain'],
                imerg_product=settings['imerg_product'],version=settings['imerg_version'],
                coverage=settings['imerg_min_coverage'],schema=1)
            token=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
        path=root/'map_cache'/f'era5_{token}.nc'
        with xr.open_dataset(path) as saved:
            if pd.to_datetime(saved.attrs['end_hour_utc'],utc=True)!=valid or int(saved.attrs['mean_hours'])!=1:
                raise ValueError('Notebook 35 cache timestamp/window differs.')
            if saved.attrs.get('divergence_units') not in ('1e-5 s-1','10^-5 s^-1'):
                raise ValueError('Notebook 35 divergence units are unverified.')
            data=saved.divergence.rename({'latitude':'lat','longitude':'lon'}).load()
        definition='Notebook 35: instantaneous 925-hPa signed divergence; MetPy finite differences'
        product='ERA5/ERA5T status not retained in legacy map cache'
    else:
        marker=Path(record['figure']).with_name('complete.json')
        metadata=json.loads(marker.read_text())
        if metadata['field']!=field or int(metadata['level_hpa'])!=level or pd.to_datetime(metadata['valid_time'],utc=True)!=valid:
            raise ValueError('Field-export marker differs from manifest identity.')
        path=Path(metadata.get('grid_file',''))
        if not metadata.get('grid_file'):
            # Backward compatibility for the original height-only Notebook 41 export.
            if field!='height':raise ValueError('Older export lacks an explicit spatial-grid path; refresh Notebook 41.')
            identity=dict(version=1,valid_time=metadata['valid_time'],field='height',level_hpa=level,
                variables=['geopotential'],domain=json.loads(metadata['domain']),conversion='height',
                source_store=metadata['source_store'],diagnostic=None)
            digest=hashlib.sha256(json.dumps(identity,sort_keys=True,default=str).encode()).hexdigest()[:24]
            path=root/'era5_field_exports/regional_cache'/f'field_{digest}.nc'
        with xr.open_dataset(path) as saved:
            identity=json.loads(saved.attrs['field_identity'])
            if identity['field']!=field or int(identity['level_hpa'])!=level or pd.to_datetime(identity['valid_time'],utc=True)!=valid:
                raise ValueError('Regional grid field/level/time differs.')
            if saved.attrs.get('reference_product')!=metadata['reference_product'] or saved.attrs.get('archive_revision')!=metadata['archive_revision']:
                raise ValueError('Regional grid source revision differs.')
            data=saved.value.load()
        definition='Notebook 41: instantaneous '+field+'; '+str(identity.get('diagnostic') or identity['conversion'])
        product=metadata['reference_product']
    if data.ndim!=2 or data.dims!=('lat','lon') or not np.isfinite(data.values).all():
        raise ValueError('Composite requires a complete finite two-dimensional grid.')
    return data.sortby('lat').sortby('lon'),dict(path=str(path),mtime_ns=path.stat().st_mtime_ns,
        bytes=path.stat().st_size,definition=definition,product=product)


def build_cached_physical_composites(cohort,assets,era5_root,destination,*,fields=(('divergence',925),('height',500)),offsets=(-12,0,12),progress=print):
    """Equal-event means, with exact cohorts and no missing-event substitution.

    One triptych per field/category. Require all requested phases and events;
    missing caches create audit rows, never a misleading complete-cohort mean.
    """
    import xarray as xr
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    out=Path(destination);out.mkdir(parents=True,exist_ok=True)
    events=cohort.copy();events['canonical_key']=events.review_key.map(_composite_key)
    data=assets.copy();data['canonical_key']=data.event_key.map(_composite_key)
    manifest=[];audit=[]
    previous=pd.read_csv(out/'composite_figure_manifest.csv').fillna('').to_dict('records') if (out/'composite_figure_manifest.csv').is_file() else []
    for field,level in fields:
        field_events=events
        if 'field' in events and 'pressure_hpa' in events:
            field_events=events.loc[events.field.eq(field)&pd.to_numeric(events.pressure_hpa,errors='coerce').eq(level)].drop_duplicates('canonical_key')
        reusable=[]
        for group in ('All','Vortex','Non-vortex'):
            members=field_events if group=='All' else field_events.loc[field_events.event_group.eq(group)]
            keys=sorted(members.canonical_key.unique())
            if not keys:continue
            signature=_composite_signature(keys)
            for row in previous:
                try:
                    if row['field']!=field or int(row['level_hpa'])!=level or row['event_group']!=group or row['sample_signature']!=signature:continue
                    pdf=Path(row['figure']);state=json.loads(pdf.with_name('complete.json').read_text())
                    if state['offsets']!=list(offsets) or state['keys']!=keys or state.get('field')!=field or int(state.get('level_hpa',-1))!=level or state.get('group')!=group:continue
                    if len(state.get('sources',[]))!=len(keys)*len(offsets):continue
                    if not pdf.is_file() or not Path(row['grid_file']).is_file():continue
                    if not all(Path(source['path']).is_file() and Path(source['path']).stat().st_mtime_ns==source['mtime_ns'] and Path(source['path']).stat().st_size==source['bytes'] for source in state['sources']):continue
                    reusable.append(row);break
                except (OSError,ValueError,KeyError,TypeError):continue
        expected_groups=sum(bool(len(field_events if group=='All' else field_events.loc[field_events.event_group.eq(group)])) for group in ('All','Vortex','Non-vortex'))
        if expected_groups and len(reusable)==expected_groups:
            manifest.extend(reusable)
            for event in field_events.to_dict('records'):
                for offset in offsets:audit.append(dict(event_number=int(event['event_number']),event_key=event['canonical_key'],field=field,level_hpa=level,offset_hours=offset,status='saved_grid',error='Sealed composite reused; exact source-file stamps unchanged.'))
            progress(f'Composite {field} {level}: all current cohort exports reused; no grid reads')
            continue
        phase_grids={};provenance={}
        for event in field_events.to_dict('records'):
            key=event['canonical_key']
            for offset in offsets:
                found=data.loc[data.canonical_key.eq(key)&data.source.eq('ERA5')&data.field.eq(field)
                    &pd.to_numeric(data.level_hpa,errors='coerce').eq(level)&pd.to_numeric(data.offset_hours,errors='coerce').eq(offset)
                    &data.get('time_role',pd.Series('',index=data.index)).ne('verification_target')]
                found=found.assign(_batch=found.figure.str.contains('/batch_evolution/',regex=False)).sort_values('_batch',ascending=False)
                error='No matching phase export'
                for asset in found.to_dict('records'):
                    try:
                        grid,source=_physical_cache_record(asset,era5_root)
                        phase_grids[key,offset]=grid;provenance[key,offset]=source;break
                    except (OSError,ValueError,KeyError,TypeError) as exc:error=str(exc)
                audit.append(dict(event_number=int(event['event_number']),event_key=key,field=field,level_hpa=level,
                    offset_hours=offset,status='saved_grid' if (key,offset) in phase_grids else 'missing_or_incompatible',error='' if (key,offset) in phase_grids else error))
        for group in ('All','Vortex','Non-vortex'):
            group_events=field_events if group=='All' else field_events.loc[field_events.event_group.eq(group)]
            keys=sorted(group_events.canonical_key)
            if not keys or any((key,offset) not in phase_grids for key in keys for offset in offsets):
                progress(f'Composite {field} {level} | {group}: incomplete cached phases; see composite_grid_audit.csv');continue
            sources=[provenance[key,offset] for key in keys for offset in offsets]
            definitions={source['definition'] for source in sources}
            if len(definitions)!=1:raise ValueError('Cannot combine incompatible physical diagnostics.')
            signature=_composite_signature(keys)
            settings=dict(version=1,field=field,level_hpa=level,offsets=list(offsets),group=group,
                keys=keys,sources=sources,definition=next(iter(definitions)),operation='equal-event pointwise arithmetic mean; all events required')
            digest=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()[:24]
            folder=out/f'{field}_{level}_{group.lower()}_{digest}';folder.mkdir(exist_ok=True)
            pdf=folder/'composite.pdf';grid_file=folder/'composite.nc';state=folder/'complete.json'
            if not (pdf.is_file() and grid_file.is_file() and state.is_file()):
                means=[];counts=[];stds=[]
                try:
                    for offset in offsets:
                        aligned=xr.align(*(phase_grids[key,offset] for key in keys),join='exact')
                        stack=xr.concat(aligned,dim='event',coords='minimal',compat='equals')
                        means.append(stack.mean('event'));counts.append(stack.count('event'));stds.append(stack.std('event',ddof=0))
                except ValueError as exc:
                    progress(f'Composite {field} {level} | {group}: incompatible grids: {exc}');continue
                ds=xr.Dataset(dict(mean=xr.concat(means,dim=pd.Index(offsets,name='offset_hours')),
                    count=xr.concat(counts,dim=pd.Index(offsets,name='offset_hours')),
                    standard_deviation=xr.concat(stds,dim=pd.Index(offsets,name='offset_hours'))))
                ds.attrs.update(sample_keys=json.dumps(keys),sample_signature=signature,definition=settings['definition'],
                    operation=settings['operation'],field=field,level_hpa=level,event_group=group,events=len(keys),source_products=json.dumps(sorted({s['product'] for s in sources})))
                ds.to_netcdf(grid_file)
                fig,axes=plt.subplots(1,len(offsets),figsize=(16,6),layout='constrained',subplot_kw={'projection':ccrs.PlateCarree()})
                bounds=(-5,5) if field=='divergence' else (4800,6000) if field=='height' else (float(ds['mean'].min()),float(ds['mean'].max()))
                for ax,offset in zip(np.atleast_1d(axes),offsets):
                    value=ds['mean'].sel(offset_hours=offset)
                    image=ax.pcolormesh(value.lon,value.lat,value,cmap='RdBu_r' if field=='divergence' else 'viridis',vmin=bounds[0],vmax=bounds[1],shading='auto')
                    if field=='height':
                        contours=ax.contour(value.lon,value.lat,value,levels=np.arange(4500,6301,60),colors='k',linewidths=.7);ax.clabel(contours,fontsize=8)
                    ax.coastlines(resolution='110m',linewidth=.7)
                    for points,color in (([(129.5,41.),(136.,37.4),(134.5,35.8),(128.8,38.)],'m'), ([(133.05,35.55),(136.05,35.55),(139.55,39.),(139.55,42.55)],'darkorange')):
                        closed=points+[points[0]];ax.plot(*zip(*closed),color=color,linewidth=1.2)
                    ax.set(title=f'Peak {offset:+d} h | N={len(keys)}',xlabel='Longitude (°E)',ylabel='Latitude (°N)')
                fig.colorbar(image,ax=axes,label=found.iloc[0]['units'] if len(found) else ('10⁻⁵ s⁻¹' if field=='divergence' else 'm'),shrink=.8)
                fig.suptitle(f'{group} | ERA5 {field} {level} hPa | equal-event physical composite\nSame {len(keys)} cases at every phase; category association does not establish the forcing mechanism',fontsize=15)
                fig.savefig(pdf,bbox_inches='tight');fig.savefig(folder/'composite.png',dpi=130,bbox_inches='tight');plt.close(fig)
                state.write_text(json.dumps(settings,indent=2))
            manifest.append(dict(figure=str(pdf),event_group=group,field=field,level_hpa=level,sample_signature=signature,
                sample_keys=json.dumps(keys),cases=len(keys),definition=settings['definition'],grid_file=str(grid_file),offsets=json.dumps(list(offsets))))
            progress(f'Composite {field} {level} | {group}: {len(keys)} cases, saved/cached')
    pd.DataFrame(audit).to_csv(out/'composite_grid_audit.csv',index=False)
    result=pd.DataFrame(manifest,columns=['figure','event_group','field','level_hpa','sample_signature','sample_keys','cases','definition','grid_file','offsets'])
    temporary=out/'composite_figure_manifest.tmp.csv';result.to_csv(temporary,index=False);temporary.replace(out/'composite_figure_manifest.csv')
    return result
