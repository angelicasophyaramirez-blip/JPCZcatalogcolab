"""Join saved physical figures, matching composites and Notebook 37 statistics.

The renderer never retrieves weather or derives a meteorological field. Event
identity is the three catalog timestamps, not a mutable event number.
"""
from io import BytesIO
import hashlib
import json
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
    temporary=path.with_suffix('.tmp.json');temporary.write_text(json.dumps(data,indent=2));temporary.replace(path)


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


def build_integrated_casebook(catalog, assets, assessment, destination, *,
                              composite_manifest=None, context_placement='once_per_category',
                              required_physical_fields=(('divergence',925),('height',500)),
                              selected_event_keys=None, include_combined_union=True, progress=print):
    """a) peak figures; b) matching composites; c) group context; d) case CDFs.

    Matching composites require event_group and either sample_keys (a JSON list)
    or sample_signature. Existing composite files with unknown samples stay in
    the audit instead of silently representing a different population.
    """
    from pypdf import PdfReader, PdfWriter
    if context_placement not in ('per_event','once_per_category'):
        raise ValueError('Context placement must be per_event or once_per_category.')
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
    events=events.drop(columns='event_group',errors='ignore').merge(groups,on='canonical_key',validate='one_to_one')
    cohort_events=events.copy()
    if selected_event_keys is not None:
        chosen={canonical_case_key(key) for key in selected_event_keys}
        events=events.loc[events.canonical_key.isin(chosen)].copy()
    if events.empty:raise ValueError('No selected physical cases match the saved verification cohort.')
    events=events.assign(_order=events.event_group.map({'Vortex':0,'Non-vortex':1,'Unknown':2})).sort_values(['_order','event_peak'])
    data=assets.copy()
    if len(data): data['canonical_key']=data.event_key.map(canonical_case_key)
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
    audit=[];index=[];category_context=set()
    for event in events.to_dict('records'):
        key=event['canonical_key'];number=int(event['event_number']);group=event['event_group']
        physical=data.loc[data.canonical_key.eq(key)&data.source.eq('ERA5')
                          &pd.to_numeric(data.offset_hours,errors='coerce').eq(0)].copy() if len(data) else data
        if len(physical):
            physical=physical.drop_duplicates('figure').sort_values(['field','level_hpa'])
            for row in physical.to_dict('records'):
                audit.append(dict(event_number=number,section='physical',figure=row['figure'],
                                  status='saved' if Path(row['figure']).is_file() else 'missing_file'))
            physical=physical.loc[physical.figure.map(lambda path:Path(path).is_file())].copy()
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
            status='saved' if sample==signature_lookup[row['event_group']] and file.is_file() else 'sample_unverified_or_missing'
            audit.append(dict(event_number=number,section='composite',figure=str(file),status=status))
            if status=='saved':matching.append((file,row))
        context_pages=summary_index.loc[~summary_index.title.str.startswith('Collective assessment'),'page'].astype(int).tolist()
        include_context=context_placement=='per_event' or group not in category_context
        token=hashlib.sha256(key.encode()).hexdigest()[:12]
        stem=out/'events'/f'event_{number:04d}_{token}';stem.parent.mkdir(exist_ok=True)
        pdf=stem.with_suffix('.pdf');state=stem.with_suffix('.json')
        # Preserve scalar types without pandas' deprecated object-array downcast.
        physical_records=physical.astype(object).where(physical.notna(),'').to_dict('records')
        signature=hashlib.sha256(json.dumps(dict(version=2,event=key,group=group,physical=physical_records,
            files=[_casebook_stamp(p) for p in physical.get('figure',[])],composites=[_casebook_stamp(p) for p,_ in matching],
            context=_casebook_stamp(summary) if include_context else None,
            cdfs=[_casebook_stamp(p) for p in cdfs.pdf],context_pages=context_pages if include_context else [],
            include_combined_union=include_combined_union,required=list(required_physical_fields)),sort_keys=True,default=str).encode()).hexdigest()
        reuse=False
        if pdf.is_file() and state.is_file():
            try:
                previous=json.loads(state.read_text())
                reuse=previous.get('signature')==signature and len(PdfReader(pdf).pages)==previous.get('pages',-1)
            except (OSError,ValueError):pass
        missing=[]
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
                'Order: a) saved peak physical figures; b) matching composites; c) group-level rank/CRPSS context; d) this event\'s CRPS/CDF figures.',
                'Group statistics repeat the common sample; they are NOT recalculated from this individual case.',
                'Notebook 37 uses an onset-aligned verification target. Peak maps and verification targets are not assumed simultaneous.',
                'Missing physical exports: '+(', '.join(missing) or 'none among the requested fields'),
                'Composites: '+(str(len(matching))+' matching saved exports.' if matching else 'No sample-verified matching composite was found. See expected_composite_samples.csv.'),
                'Original source figures and their observational/satellite availability messages are preserved.',
                'Satellite panels may be daily mosaics, not observations at the exact peak hour. Use the source date/time labels.']))
            if not len(physical):writer.add_page(_casebook_text('a) Peak physical figures unavailable',['No saved peak export matches this exact catalog identity. No replacement weather was calculated.']))
            for row in physical.to_dict('records'):
                if not Path(row['figure']).is_file():continue
                peak=pd.Timestamp(event['event_peak']);valid=pd.Timestamp(row['valid_time'])
                peak=peak.tz_localize('UTC') if peak.tzinfo is None else peak.tz_convert('UTC')
                valid=valid.tz_localize('UTC') if valid.tzinfo is None else valid.tz_convert('UTC')
                if valid!=peak:raise ValueError('A physical peak asset has a different valid time. Fix its manifest.')
                _append_saved_asset(writer,row['figure'],f"a) Peak physical | {row['field']} {row['level_hpa']} hPa | {row['valid_time']}")
            for file,row in matching:
                _append_saved_asset(writer,file,f"b) Matching composite | {row['event_group']} | {row.get('field','saved field')}")
            if include_context:
                writer.add_page(_casebook_text('c) Group-level forecast context',[
                    'The following regional pages describe the common set of events, including this case. They are not case-specific rank histograms.',
                    ('JPCZ polygon and Coastal wedge are included. Combined union is enabled when available.' if include_combined_union
                     else 'JPCZ polygon and Coastal wedge are included. Combined union is off for this report.'),
                    'Ranks and CRPSS are primary. Any Brier/ROC entries remain exploratory because the binary threshold has not been physically justified.']))
                source=PdfReader(summary)
                for page in context_pages:writer.add_page(source.pages[page-1])
            for row in cdfs.to_dict('records'):
                _append_saved_asset(writer,row['pdf'],f"d) Event CRPS/CDF | {row['field']} {row['pressure_hpa']} hPa | {row['polygon']}")
            temporary=pdf.with_suffix('.tmp.pdf')
            with temporary.open('wb') as stream:writer.write(stream)
            temporary.replace(pdf);writer.close()
            _casebook_atomic_json(state,dict(signature=signature,pages=len(PdfReader(pdf).pages)))
        category_context.add(group)
        count=len(PdfReader(pdf).pages)
        index.append(dict(event_number=number,canonical_key=key,event_group=group,pdf=str(pdf),pages=count,
                          missing_physical_fields=' | '.join(missing),status='cached' if reuse else 'built'))
        pd.DataFrame(index).to_csv(out/'casebook_event_index.csv',index=False)
        progress(f'Event {number}: {count} saved-figure pages; {index[-1]["status"]}')
    writer=PdfWriter();page_index=[]
    for row in index:
        first=len(writer.pages)+1
        writer.append(PdfReader(row['pdf']),outline_item=f'Event {row["event_number"]} | {row["event_group"]}')
        page_index.append({**row,'first_page':first})
    path=out/'notebook37_physical_and_statistics_casebook.pdf';temporary=path.with_suffix('.tmp.pdf')
    with temporary.open('wb') as stream:writer.write(stream)
    temporary.replace(path);writer.close()
    pd.DataFrame(page_index).to_csv(out/'casebook_page_index.csv',index=False)
    audited=pd.DataFrame(audit,columns=['event_number','section','figure','status'])
    audited.loc[audited.section.eq('composite')].to_csv(out/'composite_audit.csv',index=False)
    audited.loc[audited.section.eq('physical')].to_csv(out/'physical_figure_audit.csv',index=False)
    return dict(pdf=path,events=len(index),verification_cohort_events=len(cohort_events),
                pages=sum(row['pages'] for row in index),weather_retrieved=False,
                statistics_recomputed=False,context_placement=context_placement,
                include_combined_union=include_combined_union)
