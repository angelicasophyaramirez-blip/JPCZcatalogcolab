"""New lead sets reuse physical checkpoints and reject incomplete common samples."""
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import pytest
from pypdf import PdfReader

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jpcz_catalog import ensemble_verification as v
from jpcz_catalog import verification_assessment as a
from jpcz_catalog.verification_leads import configure_verification_leads
from jpcz_catalog.verification_workflow import load_saved_verification
from jpcz_catalog.weathernext_atlas import forecast_requests
from test_forecast_batch_workflow import synthetic_inputs
from test_spatial_union import three_region_tables


@pytest.fixture
def seven_leads():
    configure_verification_leads((1,3,5,7,8,9,10))
    yield
    configure_verification_leads((1,5,10))


def test_notebook_union_off_even_when_original_batch_can_retrieve():
    notebook=json.loads((Path(__file__).resolve().parents[1]/'notebooks/37_weathernext2_ensemble_verification.ipynb').read_text())
    union_cells=[''.join(cell['source']) for cell in notebook['cells']
                 if cell['cell_type']=='code' and any('@title '+title in ''.join(cell['source']) for title in ('8a','8b'))]
    assert len(union_cells)==2
    namespace={'LOAD_SAVED_RESULTS_ONLY':False,'__name__':'__main__'}
    for source in union_cells:
        # Any weather, union report, or schedule call would fail: no helpers are supplied.
        exec(source,namespace)
    assert namespace['RUN_COMBINED_UNION'] is False
    assert namespace['BUILD_COMBINED_UNION'] is False
    assert namespace['RUN_COMBINED_CRPSS'] is False
    assert namespace['BUILD_COMBINED_REFERENCE'] is False
    assert namespace['union_field_runs']==[]


def test_new_leads_reuse_completed_reference_and_forecasts(tmp_path):
    catalog,archive,_=synthetic_inputs();catalog=catalog.head(1)
    calls=[]
    def worker(kind,payload):
        calls.append((kind,payload.get('request',{}).get('lead_hours')))
        if kind=='reference':return dict(values={region:-1. for region in v.POLYGONS},
            polygon_cells={region:10 for region in v.POLYGONS},source_store='synthetic',reference_product='ERA5')
        return dict(values={region:list(np.linspace(-2,0,64)) for region in v.POLYGONS},
            members=[str(i) for i in range(64)],polygon_cells={region:10 for region in v.POLYGONS},source_store='synthetic')
    try:
        configure_verification_leads((1,5,10))
        old,_=v.run_ensemble_verification(catalog,archive,tmp_path,job_runner=worker,progress=lambda _:None)
        assert len(calls)==4
        calls.clear();configure_verification_leads((1,3,5,7,8,9,10))
        updated,_=v.run_ensemble_verification(catalog,archive,tmp_path,job_runner=worker,progress=lambda _:None)
        assert calls==[('forecast',72),('forecast',168),('forecast',192),('forecast',216)]
        assert len(updated['case_ranks'])==14 and updated['case_ranks'].in_common_sample.all()
        assert set(forecast_requests(catalog.iloc[0]).lead_hours)=={24,120,240}  # Notebook 36 unchanged.
        pd.testing.assert_frame_equal(old['member_values'],updated['member_values'].loc[
            updated['member_values'].lead_hours.isin([24,120,240])].reset_index(drop=True))
    finally:configure_verification_leads((1,5,10))


def test_saved_three_leads_are_not_mislabelled_as_seven_complete(tmp_path,seven_leads):
    tables=three_region_tables()
    for name in ('member_values','case_ranks'):
        tables[name]=tables[name].loc[tables[name].lead_hours.isin([24,120,240])].copy()
        tables[name].to_csv(tmp_path/(name+'.csv'),index=False)
    reference=tables['case_ranks'].drop_duplicates(['review_key','polygon'])
    reference.to_csv(tmp_path/'era5_reference.csv',index=False)
    pd.DataFrame().to_csv(tmp_path/'batch_status.csv',index=False)
    (tmp_path/'calculation_settings.json').write_text('{}')
    loaded,settings=load_saved_verification(tmp_path)
    assert not loaded['case_ranks'].in_common_sample.any()
    assert settings['lead_hours']==[24,72,120,168,192,216,240]


def test_primary_seven_lead_figures_and_cdf_layout(tmp_path,seven_leads):
    import matplotlib.pyplot as plt
    tables=three_region_tables();expanded={}
    for name,frame in tables.items():
        one=frame.loc[frame.lead_hours.eq(24)]
        blocks=[]
        for lead in v.LEAD_HOURS:
            copied=one.copy();copied['lead_hours']=lead;copied['lead_days']=lead//24
            copied['init_time_utc']=(pd.to_datetime(copied.valid_time_utc,utc=True)-pd.Timedelta(hours=lead)).astype(str)
            blocks.append(copied)
        expanded[name]=pd.concat(blocks,ignore_index=True)
    expanded['member_values']['value']=expanded['member_values'][v.DIVERGENCE_COLUMN]
    scores=v.continuous_ranked_scores(expanded)
    scores['event_group']=a._assessment_group(scores)
    scores['reference_crps']=scores.crps+1;scores['reference_targets']=229;scores['reference_kind']='Synthetic fixture'
    blocks=[]
    for region in v.verification_regions(scores):
        blocks.append(dict(key=('divergence',925,'10⁻⁵ s⁻¹',region),scores=scores.loc[scores.polygon.eq(region)],
            members=expanded['member_values'].loc[expanded['member_values'].polygon.eq(region)],
            ranks=expanded['case_ranks'].loc[expanded['case_ranks'].polygon.eq(region)],probabilities=pd.DataFrame()))
    metrics=a.assessment_metrics(blocks)
    fig=a.plot_assessment_detail(blocks[0],metrics,192,prioritize_continuous=True)
    fig.savefig(tmp_path/'seven_lead_primary.pdf');plt.close(fig)
    text=PdfReader(tmp_path/'seven_lead_primary.pdf').pages[0].extract_text()
    assert '8-day lead' in text and 'CRPSS against historical reference' in text
    fig,segments=a.plot_case_crps_cdf(blocks[0],'event-1')
    assert set(segments.lead_days)=={1,3,5,7,8,9,10}
    fig.savefig(tmp_path/'seven_lead_cdf.pdf');plt.close(fig)
    text=PdfReader(tmp_path/'seven_lead_cdf.pdf').pages[0].extract_text()
    for day in (1,3,5,7,8,9,10):assert f'{day}-day lead' in text
