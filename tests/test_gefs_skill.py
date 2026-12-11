"""Paired native-grid scoring must retain exact cases, times, units and references."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from pypdf import PdfReader

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jpcz_catalog import gefs_skill as s
from jpcz_catalog import forecast_comparison as c
from jpcz_catalog import gefs_archive as g


def fixture(tmp_path):
    cases=pd.DataFrame([dict(event_number=i+1,review_key=f'case-{i}',event_start_utc=f'2023-11-{16+i:02d}T12:00:00Z',
        event_end_utc=f'2023-11-{16+i:02d}T23:00:00Z',event_peak_utc=f'2023-11-{16+i:02d}T18:00:00Z',
        valid_time_utc=f'2023-11-{16+i:02d}T12:00:00Z',vortex_classification=category)
        for i,category in enumerate(('Vortex','Non-vortex'))])
    schedule=c.comparison_schedule(cases,days=(1,6),all_cycles=True)
    sources={};gefs=[]
    for field_id,field,level,units,y in [('divergence_925hpa','divergence',925,'10⁻⁵ s⁻¹',-3.),('height_500hpa','height',500,'m',5500.)]:
        root=tmp_path/field_id;(root/'crpss').mkdir(parents=True);sources[field_id]=root
        members=[];refs=[]
        for request in schedule.to_dict('records'):
            for region in s.REGIONS:
                shared={**request,'polygon':region,'field':field,'pressure_hpa':level,'units':units,'field_id':field_id}
                gefs.extend({**shared,'member':f'gep{i:02d}','value':y+2,'grid_resolution_degrees':.5} for i in range(1,31))
                if request['matched_original_timing']:
                    members.extend({**shared,'member':str(i),'value':y+1} for i in range(64))
                    refs.append({**shared,'era5_value':y,'reference_crps':4.,'reference_targets':229,'reference_kind':'Historical JPCZ cases'})
        pd.DataFrame(members).to_csv(root/'member_values.csv',index=False)
        pd.DataFrame(refs).to_csv(root/'crpss/crpss_cases.csv',index=False)
    return schedule,pd.DataFrame(gefs),sources


def test_raw_and_fair_crps_match_direct_pairwise_definitions():
    rng=np.random.default_rng(3)
    for size in (30,64):
        x=rng.normal(size=size);y=.3
        raw,fair=s.crps_scores(x,y)
        pairs=np.abs(x[:,None]-x[None,:]).sum()
        assert raw==pytest.approx(np.abs(x-y).mean()-pairs/(2*size**2))
        assert fair==pytest.approx(np.abs(x-y).mean()-pairs/(2*size*(size-1)))


def test_rank_percentile_groups_have_exact_uniform_reference_for_both_sizes():
    for size in (30,64):
        total=np.zeros(5)
        for rank in range(1,size+2):
            actual,weights=s.percentile_rank_weights(np.arange(size),rank-1.5,'key')
            assert actual==rank and weights.sum()==pytest.approx(1.)
            total+=weights
        np.testing.assert_allclose(total/(size+1),.2,atol=1e-14)


def test_paired_common_cohort_uses_both_models_all_leads_and_same_reference(tmp_path):
    schedule,gefs,sources=fixture(tmp_path)
    scores,audit=s.build_paired_scores(schedule,gefs,sources)
    primary=scores.loc[scores.in_primary_common_sample]
    assert primary.review_key.nunique()==2
    assert not scores.loc[~scores.matched_original_timing,'in_primary_common_sample'].any()
    assert set(primary.member_count)=={30,64}
    summary,ranks=s.summarize_paired(scores)
    assert set(summary.cases)=={1,2}
    np.testing.assert_allclose(summary.loc[summary.model.eq('WN2'),'crpss_percent'],75.)
    np.testing.assert_allclose(summary.loc[summary.model.eq('GEFS'),'crpss_percent'],50.)
    assert audit.status.eq('pending').any()  # Extra WN2 cycles are not fabricated.
    for _,part in ranks.groupby(['field_id','polygon','lead_days','model','event_group']):
        assert part.percent.sum()==pytest.approx(100.)
    # One missing GEFS member at one lead/region excludes that case from ALL primary curves for this field.
    drop=(gefs.field_id.eq('divergence_925hpa')&gefs.review_key.eq('case-0')&gefs.lead_hours.eq(144)&
          gefs.matched_original_timing&gefs.polygon.eq('Coastal wedge')&gefs.member.eq('gep30'))
    partial,_=s.build_paired_scores(schedule,gefs.loc[~drop],sources)
    assert partial.loc[partial.field_id.eq('divergence_925hpa')&partial.in_primary_common_sample,'review_key'].nunique()==1
    assert partial.loc[partial.field_id.eq('height_500hpa')&partial.in_primary_common_sample,'review_key'].nunique()==2


def test_comparison_pdf_and_overview_reject_stale_inputs(tmp_path):
    schedule,gefs,sources=fixture(tmp_path)
    scores,audit=s.build_paired_scores(schedule,gefs,sources)
    # Keep one field in this layout test; real notebook processes both fields.
    scores=scores.loc[scores.field_id.eq('divergence_925hpa')]
    audit=audit.loc[audit.field_id.eq('divergence_925hpa')]
    from jpcz_catalog.weathernext_atlas import POLYGONS
    status=s.export_paired_report(scores,audit,tmp_path/'report',grid_coverage=g.polygon_grid_coverage(POLYGONS))
    reader=PdfReader(status['pdf'])
    assert status['primary_complete'] and len(reader.pages)==7
    assert 'GEFS' in reader.pages[0].extract_text() and reader.outline
    source=Path(sources['divergence_925hpa'])/'member_values.csv'
    status['input_snapshots']=[dict(path=str(source),size=source.stat().st_size,mtime_ns=source.stat().st_mtime_ns)]
    (tmp_path/'report/report_status.json').write_text(json.dumps(status))
    combined=s.combine_discussion_overview(status['pdf'],tmp_path/'report',tmp_path/'combined.pdf',schedule.review_key.unique())
    assert combined['included'] and len(PdfReader(combined['pdf']).pages)==14
    assert not s.combine_discussion_overview(status['pdf'],tmp_path/'report',tmp_path/'wrong.pdf',['other-case'])['included']
    source.write_text('changed')
    assert not s.combine_discussion_overview(status['pdf'],tmp_path/'report',tmp_path/'stale.pdf',schedule.review_key.unique())['included']
    assert not (tmp_path/'stale.pdf').exists()
