"""One-time recovery driver for the connected, authorized Colab session.

Normal future runs use Notebooks 35/41/36/37/39 in order. This driver repairs the
identified Event 280 phase, resumes missing selected-member maps, and rebuilds
both saved casebooks without rerunning verification or climatology.
"""
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

BASE='https://raw.githubusercontent.com/angelicasophyaramirez-blip/JPCZcatalogcolab/e59ad110bedb9d6a930951debc0d86214d72709a/'
def recovery_book(name):
    return json.load(urllib.request.urlopen(BASE+'notebooks/'+name))
def recovery_cells(book,names):
    for cell in book['cells']:
        if cell.get('id') in names:exec(''.join(cell['source']),globals())

subprocess.check_call([sys.executable,'-m','pip','install','-q','metpy>=1.6','earthaccess','h5py'])
_book35=recovery_book('35_imerg_manual_case_review.ipynb')
_helper35=next(''.join(c['source']) for c in _book35['cells'] if 'def get_case(' in ''.join(c['source']))
_repair_api={}
exec(urllib.request.urlopen(BASE+'src/jpcz_catalog/case_review_repair.py').read().decode(),_repair_api)
_bad=selected_figures.loc[selected_figures.catalog_event_number.eq(280)&selected_figures.kind.eq('notebook35_six_panel')&selected_figures.offset_hours.eq(12)].iloc[-1]
_repair_result=_repair_api['repair_saved_review_phase'](_bad.figure,_helper35,ERA5_FIGURE_ROOT)
# Backward-compatible timing for the initial repair helper revision.
_repair_manifest=pd.read_csv(_repair_result['manifest'])
_repair_manifest['valid_time']=(pd.to_datetime(_repair_manifest.event_peak,utc=True)+pd.to_timedelta(_repair_manifest.offset_hours,unit='h')).map(lambda stamp:stamp.isoformat())
_repair_manifest['time_role']=''
_repair_manifest.to_csv(_repair_result['manifest'],index=False)
print('REPAIRED:',_repair_result,flush=True)
_book36=recovery_book('36_weathernext2_jpcz_forecast_atlas.ipynb')
recovery_cells(_book36,{'wn2-08','wn2-13'})
_map_status=export_catalog_map_leads(catalog,archive,OUTPUT_DIR,member=0,
    job_runner=make_forecast_job_runner(archive),jobs_per_worker=4)
print('MAP STATUS:',_map_status.status.value_counts().to_dict(),flush=True)
if _map_status.status.eq('failed').any():
    print(_map_status.loc[_map_status.status.eq('failed')].to_string(index=False))
    raise RuntimeError('Some map jobs need a retry; completed maps remain saved.')
_book39=recovery_book('39_saved_event_figure_report.ipynb')
recovery_cells(_book39,{'report-helpers'})
# Restore the complete catalog after Notebook 36's held-out selection.
catalog=load_report_catalog(CATALOG_PATH,ERA5_FIGURE_ROOT,refresh_labels=refresh_vortex_labels)
assets,scan_issues=scan_saved_figures(ERA5_FIGURE_ROOT,WN2_FIGURE_ROOT,EXTRA_MANIFESTS)
events,selected_figures=prepare_report_inventory(catalog,assets,start='2023-01-01',era5_hours=1,order_by_group=True)
REPORT_DIR.mkdir(parents=True,exist_ok=True)
_atomic_csv(selected_figures,REPORT_DIR/'selected_figure_inventory.csv')
_atomic_csv(scan_issues,REPORT_DIR/'scan_issues.csv')
CONTEXT_PLACEMENT='front';INCLUDE_COMBINED_UNION=False
BUILD_WN2_CASEBOOK=True;BUILD_CACHED_COMPOSITES=True
REQUIRED_WN2_MAP_FIELDS=[('divergence',925),('height',500)]
REQUIRED_LEAD_DAYS=[1,3,5,7,8,9,10];WN2_MAP_FIELDS=None
COMPOSITE_MANIFEST=DRIVE_ROOT/'composites/current_verification_cohort/composite_figure_manifest.csv'
recovery_cells(_book39,{'integrated-build'})
_manual_events,_manual_assets=prepare_report_inventory(catalog,assets.loc[assets.kind.eq('notebook35_six_panel')],era5_hours=1,order_by_group=False)
manual_review=build_manual_review_casebook(_manual_events,_manual_assets,REPORT_DIR/'manual_review')
print('FINISHED:',integrated,manual_review,flush=True)
# Small review packet first; the large chronological manual book stays in Drive.
import zipfile
_audit_zip=REPORT_DIR/'notebook39_completion_audit.zip'
with zipfile.ZipFile(_audit_zip,'w',zipfile.ZIP_DEFLATED) as bundle:
    for directory in (REPORT_DIR/'physical_and_statistics',COMPOSITE_MANIFEST.parent):
        for path in directory.glob('*.csv'):bundle.write(path,arcname=directory.name+'/'+path.name)
    bundle.write(Path(_repair_result['figure']),arcname='event280_repaired_plus12.pdf')
    for row in pd.read_csv(COMPOSITE_MANIFEST).itertuples():
        bundle.write(row.figure,arcname=f'composites/{row.field}_{row.level_hpa}_{row.event_group}.pdf')
    sample=pd.read_csv(REPORT_DIR/'physical_and_statistics/casebook_event_index.csv').iloc[0]
    bundle.write(sample.pdf,arcname=f'event_{sample.event_number}_review.pdf')
from google.colab import files
files.download(str(_audit_zip))
files.download(str(integrated['pdf']))
