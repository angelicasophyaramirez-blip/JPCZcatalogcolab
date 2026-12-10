"""Repair one saved Notebook 35 phase while retaining unavailable observations.

ERA5 may be refreshed for this exact hour. Satellite and precipitation readers
are restricted to their existing local caches; no NASA query is made.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def repair_saved_review_phase(figure,helper_source,review_root):
    """Export a corrected phase separately; preserve the original saved products."""
    import matplotlib.pyplot as plt
    original=Path(figure);root=Path(review_root)
    metadata_file=original.with_name(original.stem+'_metadata.csv')
    table=pd.read_csv(metadata_file,keep_default_na=False)
    if len(table)!=1:raise ValueError('Repair needs one exact case/phase metadata row.')
    metadata=table.iloc[0].to_dict();state=json.loads(original.with_suffix('.json').read_text())
    settings=state['request']['config']['reader_settings'];domain=tuple(settings['domain'])
    ns=dict(DOMAIN=domain,DRIVE_ROOT=root.parent,OUTPUT_DIR=root,CACHE_DIR=root/'map_cache',
        REVIEW_PATH=root/'case_review_labels.csv',ERA5_STORE=settings['era5_store'],
        IMERG_PRODUCT=settings['imerg_product'],IMERG_VERSION=settings['imerg_version'],
        MIN_PIXEL_TEMPORAL_COVERAGE=settings['imerg_min_coverage'],POLYGONS=settings['polygons'])
    exec(helper_source,ns)
    ns['urlopen']=lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('Satellite retrieval disabled during saved-phase repair.'))
    ns['require_earthdata_auth']=lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('NASA retrieval disabled during saved-phase repair.'))
    for name in ('event_start','event_end','event_peak','view_hour_utc','window_start_utc','window_end_exclusive_utc',
                 'accumulation_start_utc','accumulation_end_exclusive_utc'):
        metadata[name]=pd.to_datetime(metadata[name],utc=True).tz_localize(None)
    hour=metadata['view_hour_utc'];hours=int(metadata['hours'])
    dynamics=ns['load_era5'](hour,hours)
    if not np.isfinite(dynamics.divergence.values).all():raise ValueError('Repaired divergence still contains missing values.')
    precipitation=accumulation=None
    try:
        precipitation,_,info=ns['load_imerg'](hour,hours);metadata.update(info)
    except Exception as error:metadata.update(imerg_status='unavailable',imerg_error=str(error))
    if metadata.get('accumulation_status')!='not_started':
        try:
            _,accumulation,info=ns['load_imerg_interval'](metadata['accumulation_start_utc'],metadata['accumulation_end_exclusive_utc'])
            metadata['accumulation_status']=info['imerg_status']
        except Exception as error:metadata.update(accumulation_status='unavailable',accumulation_error=str(error))
    platform=str(metadata.get('satellite_platform','')).replace('MODIS ','')
    if platform not in ('Terra','Aqua'):platform='Terra'
    image,info=ns['load_visible_satellite'](hour,platform,int(metadata.get('satellite_day_offset',0)),'TrueColor');metadata.update(info)
    cloud,info=ns['load_visible_satellite'](hour,platform,int(metadata.get('satellite_day_offset',0)),'Bands721')
    metadata.update({'cloud_rgb_'+key:value for key,value in info.items()})
    metadata['era5_map_status']='complete';metadata['era5_repair_note']='Exact-hour ERA5 grid refreshed; NASA products reused from cache only.'
    for name,vertices in ns['POLYGONS'].items():
        metadata[name.lower().replace(' ','_')+'_divergence_1e5_s-1']=ns['polygon_mean'](dynamics.divergence,vertices)
    case=dict(row=pd.Series(metadata),dynamics=dynamics,precipitation=precipitation,precipitation_accumulation=accumulation,
        satellite_image=image,cloud_rgb_image=cloud,metadata=metadata)
    token=ns['cache_id'](hour,hours);folder=root/'era5_repaired_phases';folder.mkdir(exist_ok=True)
    stem=folder/f"event_{hour:%Y%m%dT%H%M}_{hours}h_{token}_repaired"
    fig=ns['plot_cases']([case],show=False)
    for extension in ('pdf','png'):
        path=stem.with_suffix('.'+extension);temporary=path.with_name(path.stem+'.tmp'+path.suffix)
        fig.savefig(temporary,dpi=200,bbox_inches='tight');temporary.replace(path)
    plt.close(fig)
    raw=stem.with_name(stem.name+'_metadata.csv');pd.DataFrame([metadata]).to_csv(raw,index=False)
    record={**metadata,'event_number':int(metadata['event_number']),'source':'ERA5','field':'divergence','level_hpa':925,
        'domain':json.dumps(domain),'definition':'instantaneous' if hours==1 else f'{hours}-hour mean',
        'units':'10^-5 s^-1','valid_time':hour.isoformat(),'time_role':'','figure':str(stem.with_suffix('.pdf')),'kind':'notebook35_six_panel','status':'repaired'}
    manifest=folder/'figure_manifest.csv'
    old=pd.read_csv(manifest) if manifest.is_file() else pd.DataFrame()
    records=pd.concat([old,pd.DataFrame([record])],ignore_index=True) if len(old) else pd.DataFrame([record])
    records.drop_duplicates('figure',keep='last').to_csv(manifest,index=False)
    return dict(figure=str(stem.with_suffix('.pdf')),manifest=str(manifest),grid_refreshed=True,nasa_retrieved=False)
