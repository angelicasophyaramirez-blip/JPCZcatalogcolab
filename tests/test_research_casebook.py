"""Saved-only event assembly, cohort-safe composites and new-field refresh."""
from pathlib import Path
import sys
import warnings

import pandas as pd
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen.canvas import Canvas

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jpcz_catalog.research_casebook import build_integrated_casebook,cohort_signature


def pdf(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    c=Canvas(str(path));c.drawString(40,700,text);c.save()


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
        compact=build_integrated_casebook(catalog,assets,{'summary_pdf':summary},destination,**kwargs)
    text='\n'.join(page.extract_text() for page in PdfReader(compact['pdf']).pages)
    assert compact['events']==3 and compact['context_placement']=='once_per_category'
    assert compact['pages']==repeated['pages']-2
    assert text.count('SHARED STATISTICS')==2
    for number in (1,2,3):
        assert f'PHYSICAL EVENT {number}' in text and f'CDF EVENT {number}' in text
    index=pd.read_csv(destination/'casebook_event_index.csv').set_index('event_number')
    assert index.loc[2,'status']=='built'  # Old repeated page was removed, not reused.
    build_integrated_casebook(catalog,assets,{'summary_pdf':summary},destination,**kwargs)
    assert pd.read_csv(destination/'casebook_event_index.csv').status.eq('cached').all()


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
