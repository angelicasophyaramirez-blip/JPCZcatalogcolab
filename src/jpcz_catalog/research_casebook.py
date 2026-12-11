"""Join saved physical figures, matching composites and Notebook 37 statistics.

The renderer never retrieves weather or derives a meteorological field. Event
identity is the three catalog timestamps, not a mutable event number.
"""
from io import BytesIO
import hashlib
import json
import re
from pathlib import Path

import pandas as pd


def canonical_case_key(value):
    parts = str(value).split('|')
    if len(parts) != 3: raise ValueError('Event identity needs start, end and peak timestamps.')
    return '|'.join(pd.Timestamp(part).tz_localize('UTC').isoformat() if pd.Timestamp(part).tzinfo is None
                    else pd.Timestamp(part).tz_convert('UTC').isoformat() for part in parts)


def cohort_signature(keys):
    normalized = sorted({canonical_case_key(key) for key in keys})
    return hashlib.sha256(json.dumps(normalized).encode()).hexdigest()


def _casebook_atomic_json(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp.json');temporary.write_text(json.dumps(data,indent=2,default=str));temporary.replace(path)


def _casebook_stamp(path):
    path=Path(path)
    return dict(path=str(path),exists=path.is_file(),size=path.stat().st_size if path.is_file() else 0,
                modified_ns=path.stat().st_mtime_ns if path.is_file() else 0)


def _casebook_text(title, lines):
    from pypdf import PdfReader
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Paragraph
    from reportlab.lib.styles import ParagraphStyle
    from xml.sax.saxutils import escape
    stream=BytesIO();c=canvas.Canvas(stream,pagesize=(1152,648))
    c.setFillColorRGB(.03,.47,.50);c.rect(0,636,1152,12,fill=1,stroke=0)
    c.setFillColorRGB(.08,.19,.24);c.setFont('Helvetica-Bold',24);c.drawString(44,590,title)
    style=ParagraphStyle('body',fontName='Helvetica',fontSize=15,leading=22)
    y=550
    for line in lines:
        p=Paragraph(escape(str(line)),style);_,height=p.wrap(1060,500)
        if y-height<45:
            raise ValueError('Casebook context page text is too long.')
        p.drawOn(c,44,y-height);y-=height+13
    c.showPage();c.save();stream.seek(0)
    return PdfReader(stream).pages[0]


def _append_saved_asset(writer, path, title):
    from pypdf import PdfReader
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import ImageReader
    path=Path(path)
    if not path.is_file(): raise FileNotFoundError(path)
    start=len(writer.pages)
    if path.suffix.lower()=='.pdf':
        writer.append(PdfReader(path),outline_item=title,import_outline=False)
    elif path.suffix.lower() in ('.png','.jpg','.jpeg'):
        stream=BytesIO();c=canvas.Canvas(stream,pagesize=(1152,720))
        image=ImageReader(str(path));w,h=image.getSize();scale=min(1080/w,630/h)
        c.drawImage(image,(1152-w*scale)/2,50+(630-h*scale)/2,width=w*scale,height=h*scale,mask='auto')
        c.setFont('Helvetica',12);c.drawString(36,22,title[:145]);c.showPage();c.save();stream.seek(0)
        writer.append(PdfReader(stream),outline_item=title,import_outline=False)
    else: raise ValueError(f'Unsupported saved figure: {path}')
    return len(writer.pages)-start


def build_manual_review_casebook(catalog, assets, destination, *, progress=print):
    """Full catalog in chronological order, with intact Notebook 35 phase exports.

    This product has no dependency on WN2 eligibility or Notebook 37 scalar tables.
    Pass a prepared inventory to select the desired Notebook 35 window/settings.
    """
    from pypdf import PdfReader, PdfWriter
    out=Path(destination);out.mkdir(parents=True,exist_ok=True)
    events=catalog.copy()
    events['canonical_key']=events.apply(lambda row:canonical_case_key(row.get('event_key') or
        '|'.join(str(row[name]) for name in ('event_start','event_end','event_peak'))),axis=1)
    if events.canonical_key.duplicated().any():raise ValueError('Duplicate manual-review catalog identities.')
    events=events.assign(_start=pd.to_datetime(events.event_start,utc=True),
        _peak=pd.to_datetime(events.event_peak,utc=True)).sort_values(['_start','_peak','event_number'])
    if events.empty:raise ValueError('No catalog events for the manual-review book.')
    data=assets.copy()
    if len(data):
        data['canonical_key']=data.event_key.map(canonical_case_key)
        data=data.loc[data.source.eq('ERA5') & data.kind.eq('notebook35_six_panel')].copy()
        data['_preferred']=data.figure.str.contains('/batch_evolution/',regex=False).astype(int)+2*data.figure.str.contains('/era5_repaired_phases/',regex=False).astype(int)
        data=data.sort_values('_preferred',kind='stable').drop_duplicates(['canonical_key','offset_hours'],keep='last').drop(columns='_preferred')
    index=[];audit=[]
    for event in events.to_dict('records'):
        key=event['canonical_key'];number=int(event['event_number'])
        selected=data.loc[data.canonical_key.eq(key)].copy() if len(data) else data
        records=selected.drop(columns=['imerg_status','accumulation_status','satellite_status','cloud_rgb_satellite_status','era5_map_status'],errors='ignore').astype(object).where(selected.drop(columns=['imerg_status','accumulation_status','satellite_status','cloud_rgb_satellite_status','era5_map_status'],errors='ignore').notna(),'').to_dict('records')
        signature=hashlib.sha256(json.dumps(dict(version=1,key=key,number=number,records=records,
            files=[_casebook_stamp(row['figure']) for row in records]),sort_keys=True,default=str).encode()).hexdigest()
        stem=out/'events'/f'event_{number:04d}_{hashlib.sha256(key.encode()).hexdigest()[:12]}'
        stem.parent.mkdir(exist_ok=True);pdf=stem.with_suffix('.pdf');state=stem.with_suffix('.json')
        reuse=False
        if pdf.is_file() and state.is_file():
            try:
                previous=json.loads(state.read_text())
                reuse=previous.get('signature')==signature and previous.get('pages')==len(PdfReader(pdf).pages)
            except (OSError,ValueError):pass
        writer=PdfWriter() if not reuse else None
        for offset in (-12,0,12):
            phase='Peak' if offset==0 else f'{offset:+d} h from peak'
            rows=selected.loc[pd.to_numeric(selected.offset_hours,errors='coerce').eq(offset)].drop_duplicates('figure') if len(selected) else selected
            saved=[]
            for row in rows.to_dict('records'):
                file=Path(row['figure']);exists=file.is_file()
                audit.append(dict(event_number=number,canonical_key=key,offset_hours=offset,figure=str(file),
                    status='saved' if exists else 'missing_file',source_status=row.get('status',''),
                    metadata_file=row.get('metadata_file','')))
                if exists:saved.append(row)
            if not saved:
                audit.append(dict(event_number=number,canonical_key=key,offset_hours=offset,figure='',
                    status='missing_phase',source_status='',metadata_file=''))
                if writer is not None:writer.add_page(_casebook_text(f'Event {number} | {phase} unavailable',[
                    f"Catalog start: {event['event_start']} UTC; peak: {event['event_peak']} UTC.",
                    'No matching saved Notebook 35 phase figure was found. This is not a zero precipitation or divergence value.',
                    'Refresh only missing/changed exports in Notebook 35, then rerun this collector. No weather was requested here.']))
            elif writer is not None:
                for row in saved:
                    expected=pd.to_datetime(event['event_peak'],utc=True)+pd.Timedelta(hours=offset)
                    if pd.to_datetime(row['valid_time'],utc=True)!=expected:
                        raise ValueError('Manual-review phase does not match its catalog peak offset.')
                    _append_saved_asset(writer,row['figure'],f'Event {number} | {phase} | Notebook 35 IMERG/MODIS + ERA5')
        if writer is not None:
            temporary=pdf.with_suffix('.tmp.pdf')
            with temporary.open('wb') as stream:writer.write(stream)
            temporary.replace(pdf);writer.close()
            _casebook_atomic_json(state,dict(signature=signature,pages=len(PdfReader(pdf).pages)))
        index.append(dict(event_number=number,canonical_key=key,event_start=event['event_start'],
            event_peak=event['event_peak'],pdf=str(pdf),pages=len(PdfReader(pdf).pages),status='cached' if reuse else 'built'))
        pd.DataFrame(index).to_csv(out/'manual_event_index.csv',index=False)
        progress(f'Manual review event {number}: {index[-1]["pages"]} phase pages; {index[-1]["status"]}')
    writer=PdfWriter()
    writer.add_page(_casebook_text('Full-catalog manual case review',[
        f'{len(events)} catalog events in chronological start-time order; no WN2 date or availability filter.',
        'Each event retains its saved -12 h, peak and +12 h Notebook 35 figures, intact.',
        'Observational context: IMERG precipitation rate/accumulation and MODIS satellite imagery.',
        'Reanalysis context on the same source page: ERA5 925-hPa divergence, vorticity, winds and sea-level pressure.',
        'MODIS panels may be daytime daily mosaics. Read the original panel timestamps and missing-data messages.',
        'This PDF collects saved figures only. It does not rerun the detector, download precipitation or calculate fields.',
        'Missing or failed source phases are retained and recorded in manual_figure_audit.csv.']))
    for row in index:
        row['first_page']=len(writer.pages)+1
        writer.append(PdfReader(row['pdf']),outline_item=f"Event {row['event_number']} | {row['event_start']}",import_outline=False)
    path=out/'notebook35_all_cases_manual_review.pdf';temporary=path.with_suffix('.tmp.pdf')
    with temporary.open('wb') as stream:writer.write(stream)
    temporary.replace(path);writer.close()
    pd.DataFrame(index).to_csv(out/'manual_event_index.csv',index=False)
    pd.DataFrame(audit).to_csv(out/'manual_figure_audit.csv',index=False)
    return dict(pdf=path,events=len(events),pages=1+sum(row['pages'] for row in index),weather_retrieved=False)


def build_integrated_casebook(catalog, assets, assessment, destination, *,
                              composite_manifest=None, context_placement='front',
                              required_physical_fields=(('divergence',925),('height',500)),
                              selected_event_keys=None, include_combined_union=True,
                              wn2_fields=None, required_wn2_fields=(), required_lead_days=(),
                              physical_offsets=(-12,0,12), vortex_screen_root=None, station_match_file=None, progress=print):
    """Shared summaries first, then observation/maps and case CDFs per event.

    Matching composites require event_group and either sample_keys (a JSON list)
    or sample_signature. Existing composite files with unknown samples stay in
    the audit instead of silently representing a different population.
    """
    from pypdf import PdfReader, PdfWriter
    if context_placement not in ('front','per_event','once_per_category'):
        raise ValueError('Context placement must be front, per_event or once_per_category.')
    out=Path(destination);out.mkdir(parents=True,exist_ok=True)
    summary=Path(assessment['summary_pdf']);summary_index=pd.read_csv(summary.parent/'summary_page_index.csv')
    if not include_combined_union:
        # Titles encode field | region | lead; do not remove unrelated physical panels.
        summary_index=summary_index.loc[~summary_index.title.str.split('|').map(
            lambda parts:any(part.strip().casefold()=='combined union' for part in parts))].copy()
    cdf_index=pd.read_csv(summary.parent/'event_cdf_page_index.csv') if (summary.parent/'event_cdf_page_index.csv').is_file() else pd.DataFrame()
    if cdf_index.empty: raise ValueError('Build the saved per-event CDF export in Notebook 37 first.')
    cdf_index['canonical_key']=cdf_index.review_key.map(canonical_case_key)
    events=catalog.copy()
    if 'review_key' not in events:
        events['review_key']=events.apply(lambda row:'|'.join(str(row[name]) for name in ('event_start','event_end','event_peak')),axis=1)
    events['canonical_key']=events.review_key.map(canonical_case_key)
    if events.canonical_key.duplicated().any(): raise ValueError('Duplicate catalog identities.')
    selected_keys=set(cdf_index.canonical_key)
    absent=selected_keys-set(events.canonical_key)
    if absent: raise ValueError('Saved verification events are absent from the current catalog; reconcile identities first.')
    events=events.loc[events.canonical_key.isin(selected_keys)].copy()
    groups=cdf_index[['canonical_key','event_group']].drop_duplicates()
    if groups.canonical_key.duplicated().any(): raise ValueError('Conflicting saved event categories.')
    if 'event_group' in events:
        check=events[['canonical_key','event_number','event_group']].merge(groups,on='canonical_key',suffixes=('_current','_saved'))
        stale=check.loc[check.event_group_current.isin(['Vortex','Non-vortex']) & check.event_group_current.ne(check.event_group_saved)]
        stale.to_csv(out/'stale_event_categories.csv',index=False)
        if len(stale):raise ValueError('Saved statistics use older event categories for events '+', '.join(map(str,stale.event_number))+'. Refresh Notebook 37 and section 9 before rebuilding this casebook.')
    events=events.drop(columns='event_group',errors='ignore').merge(groups,on='canonical_key',validate='one_to_one')
    cohort_events=events.copy()
    if selected_event_keys is not None:
        chosen={canonical_case_key(key) for key in selected_event_keys}
        events=events.loc[events.canonical_key.isin(chosen)].copy()
    if events.empty:raise ValueError('No selected physical cases match the saved verification cohort.')
    events=events.assign(_order=events.event_group.map({'Vortex':0,'Non-vortex':1,'Unknown':2})).sort_values(['_order','event_peak'])
    data=assets.copy()
    if len(data):
        data['canonical_key']=data.event_key.map(canonical_case_key)
        data['time_role']=data.get('time_role',pd.Series('',index=data.index)).fillna('')
    composites=pd.read_csv(composite_manifest).fillna('') if composite_manifest and Path(composite_manifest).is_file() else pd.DataFrame()
    if len(composites) and not {'figure','event_group'}.issubset(composites):
        raise ValueError('Composite manifest needs figure and event_group columns.')
    signature_rows=[]
    for group in ('All','Vortex','Non-vortex','Unknown'):
        keys=cohort_events.canonical_key if group=='All' else cohort_events.loc[cohort_events.event_group.eq(group),'canonical_key']
        signature_rows.append(dict(event_group=group,cases=len(keys),sample_signature=cohort_signature(keys)))
    signatures=pd.DataFrame(signature_rows)
    signatures.to_csv(out/'expected_composite_samples.csv',index=False)
    signature_lookup=signatures.set_index('event_group').sample_signature.to_dict()
    field_signature_lookup={};field_signature_rows=[]
    for (field,level),block in cdf_index.groupby(['field','pressure_hpa']):
        for group in ('All','Vortex','Non-vortex','Unknown'):
            subset=block if group=='All' else block.loc[block.event_group.eq(group)]
            keys=subset.canonical_key.unique();expected=cohort_signature(keys)
            field_signature_lookup[field,int(level),group]=expected
            field_signature_rows.append(dict(field=field,level_hpa=int(level),event_group=group,cases=len(keys),sample_signature=expected))
    pd.DataFrame(field_signature_rows).to_csv(out/'expected_composite_field_samples.csv',index=False)
    readiness=audit_casebook_readiness(catalog,assets,cdf_index,out,selected_event_keys=selected_event_keys,
        fields=required_wn2_fields,lead_days=required_lead_days,physical_offsets=physical_offsets)
    observations=data.loc[data.get('kind',pd.Series('',index=data.index)).eq('notebook35_six_panel')].copy()
    observation_columns=[c for c in ('catalog_event_number','event_key','offset_hours','imerg_status','accumulation_status','satellite_status','cloud_rgb_satellite_status','era5_map_status','figure') if c in observations]
    observations[observation_columns].to_csv(out/'observation_data_coverage.csv',index=False)
    audit=[];index=[];category_context=set();shared_composite_assets={}
    for event in events.to_dict('records'):
        key=event['canonical_key'];number=int(event['event_number']);group=event['event_group']
        roles=data.get('time_role',pd.Series('',index=data.index))
        physical=data.loc[data.canonical_key.eq(key)&data.source.eq('ERA5')
                          &(pd.to_numeric(data.offset_hours,errors='coerce').isin(physical_offsets)
                            |roles.eq('verification_target'))].copy() if len(data) else data
        if len(physical):
            physical=physical.drop_duplicates('figure').copy()
            physical['_overview']=~physical.get('kind',pd.Series('',index=physical.index)).eq('notebook35_six_panel')
            physical=physical.sort_values(['_overview','field','level_hpa','offset_hours']).drop(columns='_overview')
            # Prefer batch screen exports over older interactive duplicates of the same phase.
            physical['_batch']=physical.figure.str.contains('/batch_evolution/',regex=False).astype(int)+2*physical.figure.str.contains('/era5_repaired_phases/',regex=False).astype(int)
            physical=physical.sort_values('_batch').drop_duplicates(
                ['field','level_hpa','offset_hours','time_role','valid_time'],keep='last').drop(columns='_batch')
            physical=physical.sort_values(['kind','field','level_hpa','offset_hours']) if 'kind' in physical else physical
            for row in physical.to_dict('records'):
                audit.append(dict(event_number=number,section='physical',figure=row['figure'],
                                  status='saved' if Path(row['figure']).is_file() else 'missing_file'))
            physical=physical.loc[physical.figure.map(lambda path:Path(path).is_file())].copy()
        forecasts=data.loc[data.canonical_key.eq(key)&data.source.eq('WN2')].copy() if len(data) else data
        if len(forecasts) and wn2_fields is not None:
            allowed={(str(field),int(level)) for field,level in wn2_fields}
            forecasts=forecasts.loc[[(str(row.field),int(row.level_hpa)) in allowed for row in forecasts.itertuples()]].copy()
        if len(forecasts):
            forecasts=forecasts.drop_duplicates('figure').sort_values(['field','level_hpa','member','lead_hours','valid_time','init_time','figure'])
            for row in forecasts.to_dict('records'):
                audit.append(dict(event_number=number,section='wn2',figure=row['figure'],
                    status='saved' if Path(row['figure']).is_file() else 'missing_file',field=row['field'],
                    level_hpa=row['level_hpa'],member=row['member'],lead_hours=row['lead_hours'],valid_time=row['valid_time']))
            forecasts=forecasts.loc[forecasts.figure.map(lambda path:Path(path).is_file())].copy()
        cdfs=cdf_index.loc[cdf_index.canonical_key.eq(key)].sort_values(['field','pressure_hpa','polygon'])
        if not include_combined_union:
            cdfs=cdfs.loc[~cdfs.polygon.str.strip().str.casefold().eq('combined union')].copy()
        matching=[]
        for row in composites.to_dict('records'):
            if row['event_group'] not in ('All',group): continue
            if not include_combined_union and any(str(row.get(name,'')).strip().casefold()=='combined union'
                                                   for name in ('polygon','region')):
                audit.append(dict(event_number=number,section='composite',figure=row['figure'],status='excluded_union'))
                continue
            sample=row.get('sample_signature','')
            if row.get('sample_keys'): sample=cohort_signature(json.loads(row['sample_keys']))
            file=Path(row['figure'])
            if not file.is_absolute():file=Path(composite_manifest).parent/file
            expected=signature_lookup[row['event_group']]
            level=pd.to_numeric(row.get('level_hpa',row.get('pressure_hpa')),errors='coerce')
            if row.get('field') and pd.notna(level):
                expected=field_signature_lookup.get((row['field'],int(level),row['event_group']),'unverified_field_sample')
            status='saved' if sample==expected and file.is_file() else 'sample_unverified_or_missing'
            audit.append(dict(event_number=number,section='composite',figure=str(file),status=status))
            if status=='saved':
                matching.append((file,row));shared_composite_assets[str(file)]=row
        context_pages=summary_index.loc[~summary_index.title.str.startswith('Collective assessment'),'page'].astype(int).tolist()
        # Field identity comes from saved metadata; never infer units/levels from a file name.
        def field_key(record, level_name):
            field=str(record.get('field','')).strip()
            level=pd.to_numeric(record.get(level_name),errors='coerce')
            return (field,int(level)) if field and pd.notna(level) and float(level).is_integer() else None
        context_by_field={}
        for row in summary_index.to_dict('records'):
            match=re.match(r'^([a-z_]+) (\d+) hPa \|',str(row['title']))
            if match:context_by_field.setdefault((match[1],int(match[2])),[]).append(int(row['page']))
        composite_keys=[field_key(row,'pressure_hpa' if 'pressure_hpa' in row else 'level_hpa') for _,row in matching]
        field_keys={field_key(row,'level_hpa') for row in forecasts.to_dict('records')}
        field_keys.update(field_key(row,'pressure_hpa') for row in cdfs.to_dict('records'))
        field_keys.update(context_by_field)
        field_keys.update(composite_keys)
        field_keys.discard(None)
        field_keys=sorted(field_keys,key=lambda value:((0 if value==('divergence',925) else 1 if value==('height',500) else 2),value))
        include_context=context_placement=='per_event' or (context_placement=='once_per_category' and group not in category_context)
        token=hashlib.sha256(key.encode()).hexdigest()[:12]
        stem=out/'events'/f'event_{number:04d}_{token}';stem.parent.mkdir(exist_ok=True)
        pdf=stem.with_suffix('.pdf');state=stem.with_suffix('.json')
        # Preserve scalar types without pandas' deprecated object-array downcast.
        physical_records=physical.astype(object).where(physical.notna(),'').to_dict('records')
        forecast_records=forecasts.astype(object).where(forecasts.notna(),'').to_dict('records')
        signature=hashlib.sha256(json.dumps(dict(version=6,event=key,group=group,physical=physical_records,
            forecasts=forecast_records,forecast_files=[_casebook_stamp(p) for p in forecasts.get('figure',[])],
            files=[_casebook_stamp(p) for p in physical.get('figure',[])],
            composites=len(matching) if context_placement=='front' else [(_casebook_stamp(p),row) for p,row in matching],
            context=_casebook_stamp(summary) if include_context else None,
            cdfs=[_casebook_stamp(p) for p in cdfs.pdf],cdf_fields=cdfs.to_dict('records'),
            context_pages=context_pages if include_context else [],context_placement=context_placement,field_order=field_keys,
            include_combined_union=include_combined_union,required=list(required_physical_fields),
            required_wn2=list(required_wn2_fields),physical_offsets=list(physical_offsets),required_leads=list(required_lead_days),
            vortex_screen=_vortex_screen_context(event,vortex_screen_root)),sort_keys=True,default=str).encode()).hexdigest()
        reuse=False
        if pdf.is_file() and state.is_file():
            try:
                previous=json.loads(state.read_text())
                reuse=previous.get('signature')==signature and len(PdfReader(pdf).pages)==previous.get('pages',-1)
            except (OSError,ValueError):pass
        missing=[]
        missing_wn2=[]
        for field,level in required_wn2_fields:
            found=len(forecasts) and (forecasts.field.eq(field)&pd.to_numeric(forecasts.level_hpa,errors='coerce').eq(level)).any()
            if not found:missing_wn2.append(f'{field} at {level} hPa')
            elif required_lead_days:
                present=set(pd.to_numeric(forecasts.loc[forecasts.field.eq(field)&pd.to_numeric(forecasts.level_hpa,errors='coerce').eq(level),'lead_hours'],errors='coerce')/24)
                absent=sorted(set(required_lead_days)-present)
                if absent:missing_wn2.append(f'{field} {level} hPa leads {absent} d')
        for field,level in required_physical_fields:
            fields=('height','geopotential') if field=='height' else (field,)
            found=len(physical) and (physical.field.isin(fields)&pd.to_numeric(physical.level_hpa,errors='coerce').eq(level)).any()
            if not found:missing.append(f'{field} at {level} hPa')
        if not reuse:
            writer=PdfWriter()
            times=sorted(cdfs.valid_time_utc.unique()) if 'valid_time_utc' in cdfs else []
            writer.add_page(_casebook_text(f'Event {number} | {group}',[
                f"Catalog peak: {event['event_peak']} UTC. Physical pages retain their actual source timestamps.",
                'Statistical verification target: '+(' | '.join(times) if times else 'see the saved CDF source labels'),
                'Sources: Notebook 35 = IMERG/MODIS observations + ERA5 reanalysis; Notebook 36 = WN2 forecast maps.',
                ('Shared rank/CRPSS and collective assessments are at the front of the combined report. This section contains individual-event information.' if context_placement=='front'
                 else 'Order: observation/ERA5 context first; then each WN2 field with its matching composites, shared statistics and case CRPS/CDFs.'),
                _vortex_screen_context(event,vortex_screen_root),
                'Notebook 37 uses an onset-aligned verification target. Group scores are NOT recalculated per case. Peak and verification times remain distinct.',
                'Missing physical exports: '+(', '.join(missing) or 'none requested')+' | Missing WN2 fields: '+(', '.join(missing_wn2) or 'none requested'),
                'Composites: '+(str(len(matching))+' matching saved exports; shared at the front when front placement is selected.' if matching else 'No sample-verified matching composite was found. See composite_audit.csv.'),
                'Satellite panels may be daily mosaics, not observations at the exact peak hour. Use the source date/time labels.']))
            if not len(physical):writer.add_page(_casebook_text('a) Physical phase figures unavailable',['No saved phase export matches this exact catalog identity. No replacement weather was calculated.']))
            for row in physical.to_dict('records'):
                if not Path(row['figure']).is_file():continue
                peak=pd.Timestamp(event['event_peak']);valid=pd.Timestamp(row['valid_time'])
                peak=peak.tz_localize('UTC') if peak.tzinfo is None else peak.tz_convert('UTC')
                valid=valid.tz_localize('UTC') if valid.tzinfo is None else valid.tz_convert('UTC')
                matched=row.get('time_role')=='verification_target'
                if matched:
                    if times and valid not in set(pd.to_datetime(times,utc=True)):
                        raise ValueError('ERA5 matched-target map differs from its verification target.')
                elif valid!=peak+pd.Timedelta(hours=float(row['offset_hours'])):
                    raise ValueError('A physical phase asset has a different valid time. Fix its manifest.')
                label='Matched ERA5 reference' if matched else f"Physical peak {float(row['offset_hours']):+g} h"
                _append_saved_asset(writer,row['figure'],f"a) {label} | {row['field']} {row['level_hpa']} hPa | {row['valid_time']}")
            phase_gaps=readiness['table'].loc[readiness['table'].event_number.eq(number)&readiness['table'].stage.eq('physical_phase')&readiness['table'].status.ne('saved')]
            if len(phase_gaps):
                writer.add_page(_casebook_text('Missing physical phases',[
                    f"{r.field} {r.level_hpa} hPa | peak {r.offset_hours:+g} h: {r.status}. Run Notebook {r.notebook}."
                    for r in phase_gaps.itertuples()]))
            for row in forecast_records:
                valid=pd.to_datetime(row['valid_time'],utc=True);init=pd.to_datetime(row['init_time'],utc=True)
                if init+pd.Timedelta(hours=float(row['lead_hours']))!=valid:
                    raise ValueError('WN2 figure initialization plus lead does not match its valid time.')
                if times and valid not in set(pd.to_datetime(times,utc=True)):
                    raise ValueError('Saved WN2 map target differs from this case\'s verification target. Review its metadata.')
            if missing_wn2:
                writer.add_page(_casebook_text('WN2 field maps not exported yet',[
                    'Missing requested map fields: '+', '.join(missing_wn2),
                    'Export these fields for this event in Notebook 36, then rerun Notebook 39.',
                    'Notebook 36 maps retain their selected-member or explicit ensemble-mean labels.',
                    'A saved map is separate from a verification statistic: Notebook 37 must evaluate that field to add its ranks/CRPS/CRPSS.',
                    'No replacement forecast was downloaded or calculated by this collector.']))
            # Preserve verified general composites, but do not attach them to an invented field/level.
            for (file,row),identity in zip(matching,composite_keys):
                if identity is None and context_placement!='front':
                    _append_saved_asset(writer,file,f"Matching composite | {row['event_group']} | {row.get('field','saved field')}")
            context_heading_written=False
            source=PdfReader(summary) if include_context else None
            for field,level in field_keys:
                field_start=len(writer.pages)
                field_forecasts=[row for row in forecast_records if field_key(row,'level_hpa')==(field,level)]
                field_cdfs=[row for row in cdfs.to_dict('records') if field_key(row,'pressure_hpa')==(field,level)]
                for row in field_forecasts:
                    _append_saved_asset(writer,row['figure'],
                        f"WN2 forecast | {field} {level} hPa | member {row['member']} | {float(row['lead_hours'])/24:g} d | valid {row['valid_time']}")
                for (file,row),identity in zip(matching,composite_keys):
                    if identity==(field,level) and context_placement!='front':
                        _append_saved_asset(writer,file,f"Matching composite | {row['event_group']} | {field} {level} hPa")
                if include_context and context_by_field.get((field,level)):
                    if not context_heading_written:
                        writer.add_page(_casebook_text('Group-level forecast context',[
                            'Each field is followed by its matching regional statistics and case CDFs. Shared statistics describe the common sample, not one event.',
                            ('JPCZ polygon and Coastal wedge are included. Combined union is enabled when available.' if include_combined_union
                             else 'JPCZ polygon and Coastal wedge are included. Combined union is off for this report.'),
                            'Ranks and CRPSS are primary. Binary Brier/ROC entries remain exploratory. Fields without a binary threshold retain continuous scores only.']))
                        context_heading_written=True
                    for page in context_by_field[(field,level)]:writer.add_page(source.pages[page-1])
                for row in field_cdfs:
                    _append_saved_asset(writer,row['pdf'],f"Event CRPS/CDF | {field} {level} hPa | {row['polygon']}")
                if field_forecasts and not field_cdfs:
                    writer.add_page(_casebook_text(f'{field} {level} hPa | case statistics unavailable',[
                        'Saved WN2 maps exist, but no matching case CRPS/CDF was exported by Notebook 37.',
                        'Run verification and section 9 in Notebook 37 for this field, then rebuild Notebook 39 from Drive.',
                        'Single-member maps do not supply all-member scores. No statistics or replacement fields were calculated here.']))
                if len(writer.pages)>field_start:
                    writer.add_outline_item(f'{field} {level} hPa | maps and verification',field_start)
            temporary=pdf.with_suffix('.tmp.pdf')
            with temporary.open('wb') as stream:writer.write(stream)
            temporary.replace(pdf);writer.close()
            _casebook_atomic_json(state,dict(signature=signature,pages=len(PdfReader(pdf).pages)))
        category_context.add(group)
        count=len(PdfReader(pdf).pages)
        index.append(dict(event_number=number,canonical_key=key,event_group=group,pdf=str(pdf),pages=count,
                          missing_physical_fields=' | '.join(missing),missing_wn2_fields=' | '.join(missing_wn2),
                          wn2_maps=len(forecasts),status='cached' if reuse else 'built'))
        pd.DataFrame(index).to_csv(out/'casebook_event_index.csv',index=False)
        progress(f'Event {number}: {count} saved-figure pages; {index[-1]["status"]}')
    writer=PdfWriter();page_index=[];shared_page_index=[];composite_page_index=[];discussion_writer=None
    if context_placement=='front':
        counts=signatures.set_index('event_group').cases.to_dict()
        writer.add_page(_casebook_text('Shared verification summaries',[
            f"Verification cohort: {len(cohort_events)} events | Vortex: {counts.get('Vortex',0)} | Non-vortex: {counts.get('Non-vortex',0)} | Unknown: {counts.get('Unknown',0)}.",
            ('Pending catalog cases absent from saved verification: '+', '.join(map(str,readiness['pending_events'])) if readiness['pending_events'] else 'All selected catalog identities are represented in saved verification.'),
            'Start here: each field has its collective assessment, regional rank histograms and CRPSS summaries together. These aggregate pages appear once.',
            'All, Vortex and Non-vortex refer to event categories. JPCZ polygon and Coastal wedge refer to spatial regions.',
            ('Combined union is included where saved.' if include_combined_union else 'Combined union is off for this report.'),
            'CRPS is a nonnegative error score; 0 is perfect. CRPSS compares mean forecast CRPS with the saved reference for the same cases: positive is better, 0 equal, negative worse.',
            'Ranks and CRPSS are the primary summaries. Binary Brier/ROC diagnostics remain exploratory. Read the saved thresholds, counts, reference and preliminary-data notes.',
            f"Individual event review follows these summaries ({len(index)} cases shown). Use PDF bookmarks or casebook_page_index.csv to jump to a case.",
            'Individual cases retain observation/ERA5 context first, then each WN2 field with its matching maps, verified composites and case CRPS/CDF graphs. No weather or statistics were recalculated.']))
        root_outline=writer.add_outline_item('Shared verification summaries',0)
        def summary_field(title):
            match=re.search(r'(?:^|\|\s*)([a-z_]+) (\d+) hPa(?:\s*\||$)',str(title))
            return (match[1],int(match[2])) if match else ('other',0)
        summary_groups={}
        for row in summary_index.to_dict('records'):
            summary_groups.setdefault(summary_field(row['title']),[]).append(row)
        source=PdfReader(summary)
        for field,level in sorted(summary_groups,key=lambda value:(0 if value==('divergence',925) else 1 if value==('height',500) else 2,value)):
            field_outline=None
            for row in sorted(summary_groups[(field,level)],key=lambda row:(not str(row['title']).startswith('Collective assessment'),int(row['page']))):
                position=len(writer.pages)
                writer.add_page(source.pages[int(row['page'])-1])
                if field_outline is None:
                    field_outline=writer.add_outline_item(f'{field} {level} hPa | aggregate summaries',position,parent=root_outline)
                writer.add_outline_item(str(row['title']),position,parent=field_outline)
                shared_page_index.append(dict(page=position+1,title=row['title'],source_page=int(row['page'])))
        def composite_order(item):
            file,row=item;field=row.get('field','');level=pd.to_numeric(row.get('level_hpa',row.get('pressure_hpa')),errors='coerce')
            return (0 if field=='divergence' else 1 if field=='height' else 2,field,str(level),
                    {'All':0,'Vortex':1,'Non-vortex':2,'Unknown':3}.get(row['event_group'],4),file)
        for file,row in sorted(shared_composite_assets.items(),key=composite_order):
            position=len(writer.pages);title=f"{row.get('field','Physical')} {row.get('level_hpa',row.get('pressure_hpa',''))} hPa | {row['event_group']} composite"
            _append_saved_asset(writer,file,title)
            composite_page_index.append(dict(page=position+1,title=title,figure=file))
        data_notes=['Saved phase figures can contain unavailable products. A saved PDF is not proof of complete precipitation or satellite data.',
            'Read observation_data_coverage.csv for source-product status at each phase. IMERG and satellite gaps remain labelled on the original pages.',
            'Composites use exact compatible cached physical grids and equal-event means. Sample membership, definitions and source status are recorded in their manifest and NetCDF files.',
            ('Station matches are available in '+str(station_match_file)+'. Temporal overlap is not a quality or completeness check.' if station_match_file and Path(station_match_file).is_file() else 'No station-match index was supplied or found. Notebook 40 archives stations and matches their times to the catalog; those observations are separate from ERA5/WN2 verification.'),
            'Legacy Notebook 35 grids may lack ERA5-versus-ERA5T provenance. They remain explicitly unverified on that distinction; they are not promoted to final ERA5.',
            'Binary reliability, Brier and ROC remain exploratory while the physical threshold is unresolved. Continuous CRPS/CRPSS and ranks do not use that binary cutoff.']
        writer.add_page(_casebook_text('Observation and composite coverage',data_notes))
        writer.add_outline_item('Observation and composite coverage',len(writer.pages)-1)
        discussion_writer=PdfWriter()
        discussion_writer.add_page(_casebook_text('Discussion summaries and composites',[
            f"{len(cohort_events)} cases represented across the saved fields: {counts.get('Vortex',0)} Vortex, {counts.get('Non-vortex',0)} Non-vortex and {counts.get('Unknown',0)} Unknown. Each field retains its own matched sample; read its N.",
            'This is the shared overview excerpt. The complete casebook contains individual observations, ERA5 phases, labelled WN2 member/ensemble-mean maps and case CRPS/CDF pages.',
            f"Contents: {len(shared_page_index)} aggregate verification pages, {len(composite_page_index)} sample-verified physical composite exports, and data coverage notes. Use the PDF bookmarks to navigate.",
            ('Combined union is enabled where saved.' if include_combined_union else 'Combined union is off. JPCZ polygon and Coastal wedge remain separate.'),
            f"Required missing-input rows: {int(readiness['table'].status.ne('saved').sum())}. Observation-product gaps are separately retained in observation_data_coverage.csv and the original panels.",
            'CRPS is nonnegative; 0 is perfect. CRPSS compares forecast error with the saved matched reference: positive is better, 0 equal, negative worse. Binary threshold diagnostics remain exploratory.',
            'Physical composites preserve their producer definitions. Notebook 35 divergence uses MetPy finite differences; verification has its separately documented spherical diagnostic. Vortex association does not establish PV-source attribution.']))
        discussion_writer.add_outline_item('Discussion overview',0)
        for page in writer.pages[1:]:discussion_writer.add_page(page)
        for item in shared_page_index+composite_page_index:
            discussion_writer.add_outline_item(item['title'],int(item['page'])-1)
        discussion_writer.add_outline_item('Observation and composite coverage',len(discussion_writer.pages)-1)
        review_start=len(writer.pages)
        writer.add_page(_casebook_text('Individual event review',[
            f'{len(index)} cases, grouped as Vortex, Non-vortex and Unknown where available; chronological within each category.',
            'The aggregate rank histograms and CRPSS comparisons are in the opening section. They summarize many events and are not repeated within individual cases.',
            'Each case begins with saved observation/ERA5 context, followed by the WN2 fields and the matching individual CRPS/CDF graphs.',
            'A single event contributes one ERA5 rank per lead and region. Case CDFs describe that event; rank histograms describe the verification sample.',
            'Peak maps, satellite mosaics and onset-aligned verification targets keep their distinct timestamps. Missing inputs remain explicitly labelled.']))
        writer.add_outline_item('Individual event review',review_start)
    front_matter_pages=len(writer.pages)
    for row in index:
        first=len(writer.pages)+1
        writer.append(PdfReader(row['pdf']),outline_item=f'Event {row["event_number"]} | {row["event_group"]}')
        page_index.append({**row,'first_page':first})
    path=out/'notebook37_physical_and_statistics_casebook.pdf';temporary=path.with_suffix('.tmp.pdf')
    total_pages=len(writer.pages)
    with temporary.open('wb') as stream:writer.write(stream)
    temporary.replace(path);writer.close()
    discussion_path=None
    if discussion_writer is not None:
        discussion_path=out/'notebook39_shared_summaries_and_composites.pdf'
        temporary=discussion_path.with_suffix('.tmp.pdf')
        with temporary.open('wb') as stream:discussion_writer.write(stream)
        temporary.replace(discussion_path);discussion_writer.close()
    pd.DataFrame(composite_page_index,columns=['page','title','figure']).to_csv(out/'shared_composite_page_index.csv',index=False)
    pd.DataFrame(page_index).to_csv(out/'casebook_page_index.csv',index=False)
    pd.DataFrame(shared_page_index,columns=['page','title','source_page']).to_csv(out/'shared_summary_page_index.csv',index=False)
    audited=pd.DataFrame(audit).reindex(columns=['event_number','section','figure','status','field','level_hpa','member','lead_hours','valid_time'])
    audited.loc[audited.section.eq('composite')].to_csv(out/'composite_audit.csv',index=False)
    audited.loc[audited.section.eq('physical')].to_csv(out/'physical_figure_audit.csv',index=False)
    audited.loc[audited.section.eq('wn2')].to_csv(out/'wn2_figure_audit.csv',index=False)
    result=dict(pdf=path,events=len(index),verification_cohort_events=len(cohort_events),
                pages=total_pages,front_matter_pages=front_matter_pages,shared_summary_pages=len(shared_page_index),
                discussion_pdf=discussion_path,weather_retrieved=False,
                statistics_recomputed=False,context_placement=context_placement,
                include_combined_union=include_combined_union)
    _casebook_atomic_json(out/'casebook_build_summary.json',{**result,
        'required_missing_inputs':int(readiness['table'].status.ne('saved').sum()),
        'required_fields':list(required_wn2_fields),'required_lead_days':list(required_lead_days)})
    return result


def _vortex_screen_context(event,root):
    if root is None:return 'Vortex association uses the saved Notebook 35 screen; it does not establish a PV forcing mechanism.'
    try:
        root=Path(root);signature=json.loads((root/'active_screen.json').read_text())['signature']
        key='|'.join(pd.to_datetime(event[name],utc=True).tz_localize(None).isoformat() for name in ('event_start','event_end','event_peak'))
        record=json.loads((root/signature/f"event_{hashlib.sha256(key.encode()).hexdigest()[:20]}.json").read_text())
        if record['status']!='complete' or record.get('review_key')!=key or record.get('signature')!=signature:
            raise ValueError('Screen identity is stale.')
        return (f"Vortex screen: {record['checked_hours']} hourly checks, {record['start_utc']} to {record['end_utc']} UTC; "
                f"{record['detection_hours']} detection hours. First detection: {record.get('first_detection_utc') or 'none'}. "
                'Association can occur away from peak; this is not PV-source attribution.')
    except (OSError,ValueError,KeyError):
        return 'Vortex screen details are unavailable or stale. Run Notebook 35; a peak-only map cannot establish absence over the window.'


def audit_casebook_readiness(catalog,assets,cdf_index,destination,*,selected_event_keys=None,
                            fields=(),lead_days=(),physical_offsets=(-12,0,12)):
    """Expose pending catalog identities and exact missing producer slots, without weather reads."""
    selected={canonical_case_key(k) for k in selected_event_keys} if selected_event_keys is not None else None
    frame=assets.copy()
    if len(frame):frame['canonical_key']=frame.event_key.map(canonical_case_key)
    verified=set(cdf_index.review_key.map(canonical_case_key));rows=[];pending=[]
    for event in catalog.to_dict('records'):
        key=canonical_case_key(event.get('review_key') or '|'.join(str(event[n]) for n in ('event_start','event_end','event_peak')))
        if selected is not None and key not in selected:continue
        number=int(event['event_number']);data=frame.loc[frame.canonical_key.eq(key)] if len(frame) else frame
        if key not in verified:pending.append(number)
        rows.append(dict(event_number=number,event_key=key,stage='verification_cohort',status='saved' if key in verified else 'missing',notebook='37',field='',level_hpa='',offset_hours='',lead_days=''))
        for field,level in fields:
            subset=data.loc[data.field.eq(field)&pd.to_numeric(data.level_hpa,errors='coerce').eq(level)] if len(data) else data
            for offset in physical_offsets:
                found=subset.loc[subset.source.eq('ERA5')&pd.to_numeric(subset.offset_hours,errors='coerce').eq(offset)&subset.get('time_role',pd.Series('',index=subset.index)).ne('verification_target')] if len(subset) else subset
                ok=any(Path(p).is_file() for p in found.get('figure',[]))
                rows.append(dict(event_number=number,event_key=key,stage='physical_phase',field=field,level_hpa=level,offset_hours=offset,lead_days='',status='saved' if ok else 'missing',notebook='35' if (field,level)==('divergence',925) else '41'))
            for lead in lead_days:
                found=subset.loc[subset.source.eq('WN2')&pd.to_numeric(subset.lead_hours,errors='coerce').eq(24*lead)] if len(subset) else subset
                ok=any(Path(p).is_file() for p in found.get('figure',[]))
                rows.append(dict(event_number=number,event_key=key,stage='forecast_map',field=field,level_hpa=level,offset_hours='',lead_days=lead,status='saved' if ok else 'missing',notebook='36'))
            score=cdf_index.loc[cdf_index.review_key.map(canonical_case_key).eq(key)&cdf_index.field.eq(field)&pd.to_numeric(cdf_index.pressure_hpa,errors='coerce').eq(level)]
            rows.append(dict(event_number=number,event_key=key,stage='case_statistics',field=field,level_hpa=level,offset_hours='',lead_days='',status='saved' if len(score) and all(Path(p).is_file() for p in score.pdf) else 'missing',notebook='37'))
    table=pd.DataFrame(rows);out=Path(destination);out.mkdir(parents=True,exist_ok=True)
    table.to_csv(out/'casebook_readiness.csv',index=False)
    table.loc[table.status.ne('saved')].to_csv(out/'missing_casebook_inputs.csv',index=False)
    return dict(table=table,pending_events=pending)
