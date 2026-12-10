"""Saved-only event assembly, cohort-safe composites and new-field refresh."""
from pathlib import Path
import sys
import warnings

import pandas as pd
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen.canvas import Canvas

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jpcz_catalog.research_casebook import build_integrated_casebook,build_manual_review_casebook,cohort_signature


def pdf(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    c=Canvas(str(path));c.drawString(40,700,text);c.save()


def test_manual_book_full_catalog_chronology_phases_missing_and_refresh(tmp_path):
    catalog=[];assets=[]
    for number,date in ((1,'2023-01-02'),(2,'2000-01-01'),(3,'2026-12-01')):
        start=date+'T00:00Z';peak=date+'T06:00Z';end=date+'T12:00Z';key='|'.join((start,end,peak))
        catalog.append(dict(event_number=number,event_start=start,event_peak=peak,event_end=end))
        for offset in (-12,0,12):
            if number==3 or (number==1 and offset==12):continue
            path=tmp_path/f'case{number}_phase{offset}.pdf';pdf(path,f'INTACT IMERG MODIS ERA5 EVENT {number} PHASE {offset}')
            assets.append(dict(event_key=key,source='ERA5',kind='notebook35_six_panel',offset_hours=offset,
                valid_time=str(pd.to_datetime(peak,utc=True)+pd.Timedelta(hours=offset)),figure=str(path)))
    catalog=pd.DataFrame(catalog);assets=pd.DataFrame(assets);destination=tmp_path/'manual'
    result=build_manual_review_casebook(catalog,assets,destination,progress=lambda _:None)
    assert result['events']==3 and result['pages']==10 and result['weather_retrieved'] is False
    index=pd.read_csv(destination/'manual_event_index.csv')
    assert index.event_number.tolist()==[2,1,3]  # Chronology, no held-out date or group filter.
    text='\n'.join(page.extract_text() for page in PdfReader(result['pdf']).pages)
    assert text.index('INTACT IMERG MODIS ERA5 EVENT 2 PHASE -12')<text.index('INTACT IMERG MODIS ERA5 EVENT 2 PHASE 0')
    assert 'Event 1 | +12 h from peak unavailable' in text
    assert 'Event 3 | Peak unavailable' in text
    assert len(pd.read_csv(destination/'manual_figure_audit.csv').query("status=='missing_phase'"))==4
    build_manual_review_casebook(catalog,assets,destination,progress=lambda _:None)
    assert pd.read_csv(destination/'manual_event_index.csv').status.eq('cached').all()
    pdf(Path(assets.iloc[0].figure),'UPDATED SAVED SOURCE')
    build_manual_review_casebook(catalog,assets,destination,progress=lambda _:None)
    statuses=pd.read_csv(destination/'manual_event_index.csv').set_index('event_number').status
    assert statuses.to_dict()=={2:'cached',1:'built',3:'cached'}


def test_integrated_adds_saved_wn2_fields_and_refreshes_without_fake_statistics(tmp_path):
    event=dict(event_number=242,event_start='2023-01-23T19:00Z',event_end='2023-01-24T08:00Z',event_peak='2023-01-24T02:00Z')
    key='|'.join(event[name] for name in ('event_start','event_end','event_peak'))
    assessment=tmp_path/'assessment';assessment.mkdir()
    summary=assessment/'collective_summary.pdf';pdf(summary,'DIVERGENCE STATISTICS ONLY')
    pd.DataFrame([dict(page=1,title='divergence 925 hPa | Coastal wedge | 1 days')]).to_csv(assessment/'summary_page_index.csv',index=False)
    cdf=assessment/'cdf.pdf';pdf(cdf,'DIVERGENCE CASE CDF')
    pd.DataFrame([dict(review_key=key,event_number=242,event_group='Vortex',field='divergence',pressure_hpa=925,
        polygon='Coastal wedge',pdf=str(cdf),valid_time_utc='2023-01-23T18:00Z')]).to_csv(assessment/'event_cdf_page_index.csv',index=False)
    assets=[]
    for field,level,lead in (('divergence',925,24),('divergence',925,72)):
        path=tmp_path/f'{field}{lead}.pdf';pdf(path,f'WN2 {field} MEMBER 7 LEAD {lead}')
        assets.append(dict(event_key=key,source='WN2',field=field,level_hpa=level,member='7',lead_hours=lead,
            valid_time='2023-01-23T18:00Z',init_time=str(pd.Timestamp('2023-01-23T18:00Z')-pd.Timedelta(hours=lead)),
            figure=str(path),offset_hours=None))
    args=(pd.DataFrame([event]),pd.DataFrame(assets),{'summary_pdf':summary},tmp_path/'report')
    kwargs=dict(required_physical_fields=(),required_wn2_fields=(('divergence',925),('height',500)),progress=lambda _:None)
    first=build_integrated_casebook(*args,**kwargs)
    text='\n'.join(page.extract_text() for page in PdfReader(first['pdf']).pages)
    assert 'WN2 divergence MEMBER 7 LEAD 24' in text and 'WN2 divergence MEMBER 7 LEAD 72' in text
    assert 'height at 500 hPa' in text
    height=tmp_path/'height.pdf';pdf(height,'ADDED WN2 HEIGHT 500 MEMBER 7')
    extra={**assets[0],'field':'height','level_hpa':500,'figure':str(height)}
    expanded=pd.DataFrame(assets+[extra])
    second=build_integrated_casebook(args[0],expanded,args[2],args[3],**kwargs)
    text='\n'.join(page.extract_text() for page in PdfReader(second['pdf']).pages)
    assert 'ADDED WN2 HEIGHT 500 MEMBER 7' in text
    assert 'DIVERGENCE STATISTICS ONLY' in text
    assert 'WN2 field maps not exported yet' not in text
    index=pd.read_csv(args[3]/'casebook_event_index.csv')
    assert index.wn2_maps.iloc[0]==3 and index.status.iloc[0]=='built'
    assert index.missing_wn2_fields.isna().all()
    assert len(pd.read_csv(args[3]/'wn2_figure_audit.csv'))==3
    matched=tmp_path/'matched_height.pdf';pdf(matched,'MATCHED ERA5 HEIGHT 500 AT WN2 TIME')
    matched_row={**extra,'source':'ERA5','offset_hours':-8,'time_role':'verification_target','figure':str(matched)}
    with_reference=pd.concat([expanded,pd.DataFrame([matched_row])],ignore_index=True)
    referenced=build_integrated_casebook(args[0],with_reference,args[2],args[3],**kwargs)
    assert 'MATCHED ERA5 HEIGHT 500 AT WN2 TIME' in '\n'.join(page.extract_text() for page in PdfReader(referenced['pdf']).pages)
    build_integrated_casebook(args[0],expanded,args[2],args[3],**kwargs)
    assert pd.read_csv(args[3]/'casebook_event_index.csv').status.eq('built').all()
    build_integrated_casebook(args[0],expanded,args[2],args[3],**kwargs)
    assert pd.read_csv(args[3]/'casebook_event_index.csv').status.eq('cached').all()
    filtered=build_integrated_casebook(args[0],expanded,args[2],args[3],wn2_fields=[('divergence',925)],**kwargs)
    assert 'ADDED WN2 HEIGHT' not in '\n'.join(page.extract_text() for page in PdfReader(filtered['pdf']).pages)


def test_short_default_retains_cases_and_replaces_repeated_cached_context(tmp_path):
    assessment=tmp_path/'assessment';assessment.mkdir()
    summary=assessment/'collective_summary.pdf';pdf(summary,'SHARED STATISTICS')
    pd.DataFrame([dict(page=1,title='divergence 925 hPa | Coastal wedge | 5 days')]).to_csv(
        assessment/'summary_page_index.csv',index=False)
    catalog=[];assets=[];cdfs=[]
    for number,group in ((1,'Vortex'),(2,'Vortex'),(3,'Non-vortex')):
        start=f'2023-01-{number:02}T00:00Z';peak=f'2023-01-{number:02}T06:00Z';end=f'2023-01-{number:02}T12:00Z'
        key='|'.join((start,end,peak))
        catalog.append(dict(event_number=number,event_start=start,event_end=end,event_peak=peak))
        physical=tmp_path/f'physical{number}.pdf';pdf(physical,f'PHYSICAL EVENT {number}')
        assets.append(dict(event_key=key,source='ERA5',offset_hours=0,field='divergence',level_hpa=925,
            valid_time=peak,figure=str(physical),available=True))
        cdf=assessment/f'case{number}.pdf';pdf(cdf,f'CDF EVENT {number}')
        cdfs.append(dict(review_key=key,event_number=number,event_group=group,field='divergence',
            pressure_hpa=925,polygon='Coastal wedge',pdf=str(cdf)))
    pd.DataFrame(cdfs).to_csv(assessment/'event_cdf_page_index.csv',index=False)
    catalog=pd.DataFrame(catalog);assets=pd.DataFrame(assets)
    assets['available']=assets.available.astype(object)  # Previously caused pandas' fillna downcast warning.
    destination=tmp_path/'casebook'
    kwargs=dict(include_combined_union=False,progress=lambda _:None)
    repeated=build_integrated_casebook(catalog,assets,{'summary_pdf':summary},destination,
        context_placement='per_event',**kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter('error',FutureWarning)
        compact=build_integrated_casebook(catalog,assets,{'summary_pdf':summary},destination,context_placement='once_per_category',**kwargs)
    text='\n'.join(page.extract_text() for page in PdfReader(compact['pdf']).pages)
    assert compact['events']==3 and compact['context_placement']=='once_per_category'
    assert compact['pages']==repeated['pages']-2
    assert text.count('SHARED STATISTICS')==2
    for number in (1,2,3):
        assert f'PHYSICAL EVENT {number}' in text and f'CDF EVENT {number}' in text
    index=pd.read_csv(destination/'casebook_event_index.csv').set_index('event_number')
    assert index.loc[2,'status']=='built'  # Old repeated page was removed, not reused.
    build_integrated_casebook(catalog,assets,{'summary_pdf':summary},destination,context_placement='once_per_category',**kwargs)
    assert pd.read_csv(destination/'casebook_event_index.csv').status.eq('cached').all()


def test_observations_lead_then_each_field_maps_statistics_and_case_cdfs(tmp_path):
    event=dict(event_number=242,event_start='2023-01-23T19:00Z',event_end='2023-01-24T08:00Z',
               event_peak='2023-01-24T02:00Z')
    key='|'.join(event[name] for name in ('event_start','event_end','event_peak'))
    assessment=tmp_path/'assessment';assessment.mkdir()
    writer=PdfWriter();summary_rows=[];cdfs=[];assets=[]
    for page,(field,level) in enumerate((('divergence',925),('height',500)),1):
        overview=assessment/f'{field}_overview.pdf';pdf(overview,f'COLLECTIVE OVERVIEW {field}')
        summary_rows.append(dict(page=len(writer.pages)+1,title=f'Collective assessment | {field} {level} hPa'))
        writer.append(PdfReader(overview))
        stats=assessment/f'{field}_stats.pdf';pdf(stats,f'GROUP STATISTICS {field}')
        summary_rows.append(dict(page=len(writer.pages)+1,title=f'{field} {level} hPa | Coastal wedge | 5 days'))
        writer.append(PdfReader(stats))
        cdf=assessment/f'{field}_cdf.pdf';pdf(cdf,f'CASE CDF {field}')
        cdfs.append(dict(review_key=key,event_group='Vortex',field=field,pressure_hpa=level,
                         polygon='Coastal wedge',pdf=str(cdf),valid_time_utc='2023-01-23T18:00Z'))
        forecast=tmp_path/f'{field}_map.pdf';pdf(forecast,f'WN2 MAP {field}')
        assets.append(dict(event_key=key,source='WN2',field=field,level_hpa=level,member='0',lead_hours=24,
            valid_time='2023-01-23T18:00Z',init_time='2023-01-22T18:00Z',figure=str(forecast),offset_hours=None))
    summary=assessment/'collective_summary.pdf';writer.write(summary);writer.close()
    pd.DataFrame(summary_rows).to_csv(assessment/'summary_page_index.csv',index=False)
    pd.DataFrame(cdfs).to_csv(assessment/'event_cdf_page_index.csv',index=False)
    for field,kind,label in (('height','standalone','ERA5 HEIGHT REFERENCE'),
                             ('divergence','notebook35_six_panel','OBSERVATION IMERG SATELLITE ERA5')):
        reference=tmp_path/f'{kind}.pdf';pdf(reference,label)
        assets.append(dict(event_key=key,source='ERA5',field=field,level_hpa=500 if field=='height' else 925,
            kind=kind,offset_hours=0,valid_time=event['event_peak'],figure=str(reference)))
    result=build_integrated_casebook(pd.DataFrame([event]),pd.DataFrame(assets),{'summary_pdf':summary},
        tmp_path/'report',context_placement='once_per_category',include_combined_union=False,progress=lambda _:None)
    pages=[p.extract_text() for p in PdfReader(result['pdf']).pages]
    tokens=['OBSERVATION IMERG SATELLITE ERA5','ERA5 HEIGHT REFERENCE','WN2 MAP divergence',
            'GROUP STATISTICS divergence','CASE CDF divergence','WN2 MAP height',
            'GROUP STATISTICS height','CASE CDF height']
    positions=[next(i for i,page in enumerate(pages) if token in page) for token in tokens]
    assert positions==sorted(positions) and len(set(positions))==len(positions)
    assert result['weather_retrieved'] is False and result['statistics_recomputed'] is False
    # New default: each collective overview and group plot occurs exactly once,
    # before any physical event, while case maps/CDFs stay together afterward.
    front=build_integrated_casebook(pd.DataFrame([event]),pd.DataFrame(assets),{'summary_pdf':summary},
        tmp_path/'report',include_combined_union=False,progress=lambda _:None)
    reader=PdfReader(front['pdf']);front_pages=[p.extract_text() for p in reader.pages]
    order=['Shared verification summaries','COLLECTIVE OVERVIEW divergence','GROUP STATISTICS divergence',
        'COLLECTIVE OVERVIEW height','GROUP STATISTICS height','Individual event review',
        'OBSERVATION IMERG SATELLITE ERA5','WN2 MAP divergence','CASE CDF divergence','WN2 MAP height','CASE CDF height']
    positions=[next(i for i,page in enumerate(front_pages) if page.startswith(token)) for token in order]
    assert positions==sorted(positions)
    for token in ('COLLECTIVE OVERVIEW divergence','GROUP STATISTICS divergence','COLLECTIVE OVERVIEW height','GROUP STATISTICS height'):
        assert sum(token in page for page in front_pages)==1
    assert front['shared_summary_pages']==4 and front['front_matter_pages']==7
    discussion=PdfReader(front['discussion_pdf'])
    assert len(discussion.pages)==front['front_matter_pages']-1
    assert discussion.pages[0].extract_text().startswith('Discussion summaries and composites')
    assert 'Individual event review' not in '\n'.join(p.extract_text() for p in discussion.pages)
    import json
    build_summary=json.loads((tmp_path/'report/casebook_build_summary.json').read_text())
    assert build_summary['discussion_pdf']==str(front['discussion_pdf'])
    def bookmark_pages(items):
        for item in items:
            if isinstance(item,list):yield from bookmark_pages(item)
            else:yield reader.get_destination_page_number(item)
    assert all(page is not None and page>=0 for page in bookmark_pages(reader.outline))
    index=pd.read_csv(tmp_path/'report/casebook_page_index.csv')
    assert index.first_page.iloc[0]==front['front_matter_pages']+1 and front['pages']==len(reader.pages)
    case_text='\n'.join(p.extract_text() for p in PdfReader(index.pdf.iloc[0]).pages)
    assert 'GROUP STATISTICS' not in case_text and 'CASE CDF height' in case_text
    again=build_integrated_casebook(pd.DataFrame([event]),pd.DataFrame(assets),{'summary_pdf':summary},
        tmp_path/'report',include_combined_union=False,progress=lambda _:None)
    assert pd.read_csv(tmp_path/'report/casebook_event_index.csv').status.eq('cached').all()


def test_union_switch_filters_context_cdfs_composites_and_invalidates_cache(tmp_path):
    catalog=pd.DataFrame([dict(event_number=242,event_start='2023-01-23T19:00Z',
        event_end='2023-01-24T08:00Z',event_peak='2023-01-24T02:00Z')])
    key='2023-01-23T19:00:00|2023-01-24T08:00:00|2023-01-24T02:00:00'
    assessment=tmp_path/'assessment';assessment.mkdir()
    summary=assessment/'collective_summary.pdf'
    context=[];cdfs=[]
    writer=PdfWriter()
    for page,region in enumerate(('JPCZ polygon','Coastal wedge','Combined union'),1):
        asset=assessment/f'context{page}.pdf';pdf(asset,f'{region} CONTEXT')
        writer.append(PdfReader(asset))
        context.append(dict(page=page,title=f'divergence 925 hPa | {region} | 5 days'))
        case=assessment/f'cdf{page}.pdf';pdf(case,f'{region} CASE CDF')
        cdfs.append(dict(review_key=key,event_number=242,event_group='Vortex',field='divergence',
            pressure_hpa=925,polygon=region,pdf=str(case)))
    writer.write(summary);writer.close()
    pd.DataFrame(context).to_csv(assessment/'summary_page_index.csv',index=False)
    pd.DataFrame(cdfs).to_csv(assessment/'event_cdf_page_index.csv',index=False)
    composite=tmp_path/'composite.pdf';pdf(composite,'UNION COMPOSITE')
    manifest=tmp_path/'composites.csv'
    pd.DataFrame([dict(figure=str(composite),event_group='Vortex',polygon='Combined union',
        sample_signature=cohort_signature([key]))]).to_csv(manifest,index=False)
    kwargs=dict(composite_manifest=manifest,progress=lambda _:None)
    out=tmp_path/'report'
    full=build_integrated_casebook(catalog,pd.DataFrame(),{'summary_pdf':summary},out,**kwargs)
    assert 'Combined union CASE CDF' in '\n'.join(p.extract_text() for p in PdfReader(full['pdf']).pages)
    filtered=build_integrated_casebook(catalog,pd.DataFrame(),{'summary_pdf':summary},out,
        include_combined_union=False,**kwargs)
    text='\n'.join(p.extract_text() for p in PdfReader(filtered['pdf']).pages)
    for region in ('JPCZ polygon','Coastal wedge'):
        assert f'{region} CONTEXT' in text and f'{region} CASE CDF' in text
    assert 'Combined union CONTEXT' not in text
    assert 'Combined union CASE CDF' not in text and 'UNION COMPOSITE' not in text
    assert 'Combined union is off' in text
    assert full['pages']==filtered['pages']+3
    assert pd.read_csv(out/'casebook_event_index.csv').status.eq('built').all()
    assert pd.read_csv(out/'composite_audit.csv').status.eq('excluded_union').all()
    again=build_integrated_casebook(catalog,pd.DataFrame(),{'summary_pdf':summary},out,
        include_combined_union=False,**kwargs)
    assert again['include_combined_union'] is False
    assert pd.read_csv(out/'casebook_event_index.csv').status.eq('cached').all()


def test_casebook_keeps_peak_timing_and_group_context_distinct_and_refreshes(tmp_path):
    catalog=pd.DataFrame([dict(event_number=242,event_start='2023-01-23T19:00Z',
        event_end='2023-01-24T08:00Z',event_peak='2023-01-24T02:00Z')])
    key='2023-01-23T19:00:00|2023-01-24T08:00:00|2023-01-24T02:00:00'
    assessment=tmp_path/'assessment';assessment.mkdir()
    pdf(assessment/'collective_summary.pdf','Synthetic group context - not an individual-case statistic')
    pd.DataFrame([dict(page=1,title='divergence 925 hPa | Coastal wedge | 5 days')]).to_csv(assessment/'summary_page_index.csv',index=False)
    pdf(assessment/'case.pdf','Synthetic individual CDF at onset-aligned target')
    pd.DataFrame([dict(review_key=key,event_number=242,event_group='Vortex',field='divergence',
        pressure_hpa=925,polygon='Coastal wedge',pdf=str(assessment/'case.pdf'))]).to_csv(assessment/'event_cdf_page_index.csv',index=False)
    peak=tmp_path/'peak.pdf';pdf(peak,'Physical cloud precipitation and divergence - catalog peak')
    assets=pd.DataFrame([dict(event_key=key,source='ERA5',offset_hours=0,field='divergence',level_hpa=925,
        valid_time='2023-01-24T02:00Z',figure=str(peak))])
    composite=tmp_path/'composite.pdf';pdf(composite,'Synthetic matching composite')
    manifest=tmp_path/'composites.csv'
    pd.DataFrame([dict(figure=str(composite),event_group='Vortex',sample_signature=cohort_signature([key]),field='height')]).to_csv(manifest,index=False)
    out=tmp_path/'report'
    result=build_integrated_casebook(catalog,assets,{'summary_pdf':assessment/'collective_summary.pdf'},out,
        composite_manifest=manifest,progress=lambda _:None)
    text='\n'.join(p.extract_text() for p in PdfReader(result['pdf']).pages)
    assert 'Physical cloud precipitation' in text and 'Synthetic matching composite' in text
    assert 'NOT recalculated' in text and 'onset-aligned' in text
    pdf(composite,'Updated matching composite at the front')
    refreshed=build_integrated_casebook(catalog,assets,{'summary_pdf':assessment/'collective_summary.pdf'},out,composite_manifest=manifest,progress=lambda _:None)
    assert pd.read_csv(out/'casebook_event_index.csv').status.eq('cached').all()
    assert 'Updated matching composite at the front' in '\n'.join(p.extract_text() for p in PdfReader(refreshed['pdf']).pages)
    assert 'height at 500 hPa' in text
    first_pages=result['pages']
    build_integrated_casebook(catalog,assets,{'summary_pdf':assessment/'collective_summary.pdf'},out,
        composite_manifest=manifest,progress=lambda _:None)
    assert pd.read_csv(out/'casebook_event_index.csv').status.eq('cached').all()
    height=tmp_path/'height.pdf';pdf(height,'Added saved 500 hPa height')
    extra=assets.iloc[0].copy();extra['field']='height';extra['level_hpa']=500;extra['figure']=str(height)
    changed=build_integrated_casebook(catalog,pd.concat([assets,pd.DataFrame([extra])]),
        {'summary_pdf':assessment/'collective_summary.pdf'},out,composite_manifest=manifest,progress=lambda _:None)
    assert changed['pages']==first_pages+1
    assert pd.read_csv(out/'casebook_event_index.csv').missing_physical_fields.fillna('').eq('').all()
    pd.DataFrame([dict(figure=str(composite),event_group='Vortex',sample_signature='wrong population')]).to_csv(manifest,index=False)
    build_integrated_casebook(catalog,assets,{'summary_pdf':assessment/'collective_summary.pdf'},out,
        composite_manifest=manifest,progress=lambda _:None)
    assert pd.read_csv(out/'composite_audit.csv').status.eq('sample_unverified_or_missing').all()
    second=dict(event_number=243,event_start='2023-01-25T19:00Z',event_end='2023-01-26T08:00Z',event_peak='2023-01-26T02:00Z')
    key2='2023-01-25T19:00:00|2023-01-26T08:00:00|2023-01-26T02:00:00'
    cdf_index=pd.read_csv(assessment/'event_cdf_page_index.csv')
    extra=cdf_index.iloc[0].copy();extra['review_key']=key2;extra['event_number']=243;extra['event_group']='Non-vortex'
    pd.concat([cdf_index,pd.DataFrame([extra])]).to_csv(assessment/'event_cdf_page_index.csv',index=False)
    limited=build_integrated_casebook(pd.concat([catalog,pd.DataFrame([second])]),assets,
        {'summary_pdf':assessment/'collective_summary.pdf'},out,selected_event_keys=[key],progress=lambda _:None)
    assert limited['events']==1 and limited['verification_cohort_events']==2
    expected=pd.read_csv(out/'expected_composite_samples.csv')
    assert expected.loc[expected.event_group.eq('All'),'cases'].iloc[0]==2


def test_composite_matches_field_sample_instead_of_union_of_all_field_cases(tmp_path):
    events=[];cdfs=[]
    assessment=tmp_path/'assessment';assessment.mkdir()
    pdf(assessment/'collective_summary.pdf','FIELD-SPECIFIC SUMMARIES')
    pd.DataFrame([dict(page=1,title='height 500 hPa | Coastal wedge | 1 days')]).to_csv(assessment/'summary_page_index.csv',index=False)
    for number,field,level in ((1,'height',500),(2,'divergence',925)):
        event=dict(event_number=number,event_start=f'2023-01-0{number}T00:00Z',event_end=f'2023-01-0{number}T12:00Z',event_peak=f'2023-01-0{number}T06:00Z')
        key='|'.join(event[name] for name in ('event_start','event_end','event_peak'));event['review_key']=key;events.append(event)
        cdf=assessment/f'case{number}.pdf';pdf(cdf,f'CASE {number}')
        cdfs.append(dict(review_key=key,event_number=number,event_group='Vortex',field=field,pressure_hpa=level,polygon='Coastal wedge',pdf=str(cdf)))
    pd.DataFrame(cdfs).to_csv(assessment/'event_cdf_page_index.csv',index=False)
    good=tmp_path/'good.pdf';pdf(good,'HEIGHT ONE-CASE COMPOSITE')
    wrong=tmp_path/'wrong.pdf';pdf(wrong,'WRONG TWO-CASE HEIGHT COMPOSITE')
    manifest=tmp_path/'composites.csv'
    pd.DataFrame([dict(figure=str(good),event_group='All',field='height',level_hpa=500,sample_signature=cohort_signature([events[0]['review_key']])),
        dict(figure=str(wrong),event_group='All',field='height',level_hpa=500,sample_signature=cohort_signature([e['review_key'] for e in events]))]).to_csv(manifest,index=False)
    assets=pd.DataFrame(columns=['event_key','source','field','level_hpa','offset_hours','figure'])
    result=build_integrated_casebook(pd.DataFrame(events),assets,{'summary_pdf':assessment/'collective_summary.pdf'},tmp_path/'report',composite_manifest=manifest,required_physical_fields=(),progress=lambda _:None)
    text='\n'.join(p.extract_text() for p in PdfReader(result['pdf']).pages)
    assert text.count('HEIGHT ONE-CASE COMPOSITE')==1 and 'WRONG TWO-CASE HEIGHT COMPOSITE' not in text
    samples=pd.read_csv(tmp_path/'report/expected_composite_field_samples.csv')
    assert samples.loc[samples.field.eq('height')&samples.event_group.eq('All'),'cases'].tolist()==[1]
