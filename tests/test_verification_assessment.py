"""Saved-only collective assessment, proper ROC ties and exact CDF loss pages."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
from pypdf import PdfReader
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from jpcz_catalog import verification_assessment as a
from jpcz_catalog.verification_collection import collect_saved_verification
from jpcz_catalog.ensemble_verification import empirical_ensemble_crps, continuous_ranked_scores, reliability_probabilities
from test_spatial_union import three_region_tables


def test_exact_squared_cdf_integral_with_negative_values_and_ties():
    for values,y in [([-4,-4,-2,0],-3),([1,1],1),([-1,0,1],3),([3,4],-2)]:
        segments, score=a.crps_cdf_segments(values,y)
        assert score == pytest.approx(empirical_ensemble_crps(values,y),abs=1e-12)
        assert segments.squared_cdf_gap.between(0,1).all()
    with pytest.raises(ValueError): a.crps_cdf_segments([np.nan],0)


def test_roc_ties_and_missing_outcome_class():
    assert a.saved_roc([0,1],[0,1])[2] == 1
    assert a.saved_roc([1,0],[0,1])[2] == 0
    assert a.saved_roc([.5,.5],[0,1])[2] == .5
    assert np.isnan(a.saved_roc([.1,.9],[1,1])[2])
    with pytest.raises(ValueError): a.saved_roc([1.1],[0])


def saved_fixtures(root):
    tables=three_region_tables()
    for folder,regions in [(root,['JPCZ polygon','Coastal wedge']), (root/'with_combined_union',['Combined union'])]:
        folder.mkdir(parents=True,exist_ok=True)
        subset={name:frame.loc[frame.polygon.isin(regions)].copy() for name,frame in tables.items()}
        scores=continuous_ranked_scores(subset)
        scores.to_csv(folder/'crps_cases.csv',index=False)
        subset['member_values'].to_csv(folder/'member_values.csv',index=False)
        subset['case_ranks'].to_csv(folder/'case_ranks.csv',index=False)
        p=reliability_probabilities(subset['member_values'],subset['case_ranks'],
            {region:-1 for region in ['JPCZ polygon','Coastal wedge',*(['Combined union'] if 'Combined union' in regions else [])]})
        dest=folder/'event_conditioned/all';dest.mkdir(parents=True)
        p.to_csv(dest/'reliability_probabilities.csv',index=False)
        skill=folder/'crpss';skill.mkdir()
        status=dict(status='reference_incomplete',completed_targets=0,expected_targets=2)
        if folder==root:
            pairs=scores.assign(reference_crps=scores.crps+1,reference_kind='Synthetic reference',reference_targets=2)
            pairs.to_csv(skill/'crpss_cases.csv',index=False)
            status=dict(status='complete')
        (skill/'crpss_status.json').write_text(json.dumps(status))
    return tables


def test_saved_assessment_deduplicates_regions_and_preserves_pending_reference(tmp_path):
    root=tmp_path/'catalog';saved_fixtures(root)
    blocks=a.load_saved_assessment(root)
    assert len(blocks)==3
    metrics=a.assessment_metrics(blocks)
    all_cases=metrics.loc[metrics.event_group.eq('All')]
    assert len(all_cases)==9 and all_cases.cases.eq(3).all()
    assert all_cases.loc[all_cases.polygon.eq('Combined union'),'crpss_percent'].isna().all()
    assert all_cases.loc[all_cases.polygon.ne('Combined union'),'crpss_percent'].gt(0).all()
    assert metrics.loc[metrics.event_group.eq('Unknown'),'cases'].eq(1).all()
    changed=a.load_saved_assessment(root)
    changed[0]['probabilities'].loc[0,'observed']=1-changed[0]['probabilities'].loc[0,'observed']
    with pytest.raises(ValueError,match='outcomes'): a.assessment_metrics(changed)
    # Reopening a saved reference with a different quantity must never supply skill.
    path=root/'crpss/crpss_cases.csv';bad=pd.read_csv(path);bad['units']='wrong';bad.to_csv(path,index=False)
    with pytest.raises(ValueError,match='units'): a.load_saved_assessment(root)


def test_pdf_pages_include_overview_roc_and_exact_case_cdfs_and_reuse(tmp_path):
    root=tmp_path/'catalog';saved_fixtures(root)
    out=tmp_path/'collection'
    result=a.export_saved_assessment(root,out/'assessment',case_limit=1)
    assert len(PdfReader(result['summary_pdf']).pages)==10
    assert len(PdfReader(result['summary_pdf']).outline)==10
    assert 'Collective forecast assessment' in PdfReader(result['summary_pdf']).pages[0].extract_text()
    assert 'ROC' in PdfReader(result['summary_pdf']).pages[1].extract_text()
    cases=PdfReader(result['case_pdf']);assert len(cases.pages)==3
    assert 'squared' in cases.pages[0].extract_text().lower()
    figs=list((out/'assessment/case_cdfs').rglob('*.pdf'));before={p:p.stat().st_mtime_ns for p in figs}
    a.export_saved_assessment(root,out/'assessment',case_limit=1)
    assert all(p.stat().st_mtime_ns==mtime for p,mtime in before.items())
    (out/'assessment/old_unselected_report.pdf').write_bytes(b'old output not in current manifest')
    merged=collect_saved_verification(root,out,assessment=result)
    assert merged['pdf_pages']==13 and not merged['weather_retrieved']
    assert 'Collective forecast assessment' in PdfReader(merged['pdf']).pages[0].extract_text()
    with ZipFile(merged['zip']) as z:
        assert 'assessment/collective_statistics.csv' in z.namelist()
        assert any(name.startswith('assessment/case_cdfs/') and name.endswith('.csv') for name in z.namelist())
        assert 'assessment/old_unselected_report.pdf' not in z.namelist()


def test_notebook_collection_cell_runs_without_weather_setup(tmp_path):
    import nbformat
    root=tmp_path/'catalog';saved_fixtures(root)
    notebook=nbformat.read(ROOT/'notebooks/37_weathernext2_ensemble_verification.ipynb',as_version=4)
    code=next(cell.source for cell in notebook.cells if cell.cell_type=='code' and cell.source.startswith('# @title 9'))
    code=code.replace("Path('/content/drive/MyDrive/JPCZcatalog_outputs/weathernext2_ensemble_verification/catalog')",f'Path({str(root)!r})')
    code=code.replace('DOWNLOAD_ZIP = True','DOWNLOAD_ZIP = False')
    namespace={'__name__':'__main__','base_result_directory':root}
    exec(compile(code,'standalone_saved_assessment','exec'),namespace)
    assert namespace['collection']['pdf_pages']==10  # Main report contains the collective pages only.
    assert namespace['collection']['additional_pages']==9  # Case CDFs are preserved separately.
    assert namespace['collection']['weather_retrieved'] is False
    assert 'archive' not in namespace and 'credentials' not in namespace
