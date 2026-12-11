"""Build the cache-only height contour repair and WN2 PDF refresh notebook."""
import ast
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]


def cell(kind,text,name):
    source=textwrap.dedent(text).strip()+'\n'
    result=dict(cell_type=kind,id=name,metadata={},source=source.splitlines(keepends=True))
    if kind=='code':compile(source,name,'exec');result.update(execution_count=None,outputs=[])
    return result


def saved_cell(notebook,name):
    data=json.loads((ROOT/'notebooks'/notebook).read_text())
    return ''.join(next(c for c in data['cells'] if c['id']==name)['source'])


helpers=saved_cell('41_era5_event_field_exports.ipynb','era5-fields-helpers')
report_helpers=saved_cell('39_saved_event_figure_report.ipynb','report-helpers')
cells=[cell('markdown','''
# Notebook 42 - Add height contours from saved grids

Run all cells on CPU. This repairs **all indexed ERA5 height maps** missing
labelled contours, including peak -12/0/+12 h and the WN2-matched time.
It keeps the color shading and uses 60 m contours at 500 hPa, matching Notebook 36.

**No weather downloads or statistical calculations.** Exact saved regional grids
are required. Missing/incompatible caches are reported; original figures remain.
Saved ERA5T revisions are retained and remain labelled preliminary, not refreshed
or promoted to final. Plotting dependencies and map boundaries may be installed.
The repair checkpoints each figure and skips maps already repaired.

The final cell refreshes only the WN2 casebook and downloads it once. It does not
rebuild the large full-catalog manual-review PDF. Notebook 37 is not rerun.
''','height-contours-intro'),cell('code','''
import subprocess,sys
subprocess.run([sys.executable,'-m','pip','install','-q',
    'numpy>=1.26,<2.4','pandas>=2.2,<3','xarray>=2026.4,<2027',
    'matplotlib>=3.9,<3.11','cartopy>=0.24,<0.26','netCDF4>=1.7,<2',
    'reportlab>=4.4,<5','pypdf>=6.1,<7','pdfplumber>=0.11,<1',
    'Pillow>=10,<13','pypdfium2>=4.30,<6'],check=True)
''','height-contours-install'),cell('code','''
from pathlib import Path
from google.colab import drive
from IPython.display import display
if not Path('/content/drive/MyDrive').is_dir():drive.mount('/content/drive')
DRIVE_ROOT=Path('/content/drive/MyDrive/JPCZcatalog_outputs')
OUTPUT_ROOT=DRIVE_ROOT/'imerg_manual_case_review/era5_field_exports'
ERA5_FIGURE_ROOT=DRIVE_ROOT/'imerg_manual_case_review'
WN2_FIGURE_ROOT=DRIVE_ROOT/'weathernext2_atlas'
CATALOG_PATH=DRIVE_ROOT/'jpcz_catalog_ndjf_merged_12h.csv'
REPORT_DIR=DRIVE_ROOT/'event_figure_reports/saved_map_comparison'
VERIFICATION_RESULTS=DRIVE_ROOT/'weathernext2_ensemble_verification/lead_sets/days_1_3_5_6_7_8_9_10/catalog'
COMPOSITE_MANIFEST=DRIVE_ROOT/'composites/current_verification_cohort/composite_figure_manifest.csv'
''','height-contours-config'),cell('code',helpers,'height-contours-helpers'),
cell('code',report_helpers,'height-contours-report-helpers'),cell('code','''
# Redraw saved spatial data only. No archive opener is called by this function.
contour_status=redraw_saved_height_contours(OUTPUT_ROOT,
    progress=lambda message:print(message,flush=True))
display(contour_status)
if len(contour_status):display(contour_status.groupby('status').size().rename('maps').reset_index())
print('Audit:',OUTPUT_ROOT/'height_contour_redraw_status.csv')
print('Weather downloads: 0. Ensemble/reference/statistics calculations: 0.')
''','height-contours-redraw'),cell('code','''
# Refresh the WN2 PDF only; reuse a live Notebook 39 inventory when available.
import pandas as pd
assessment_dir=VERIFICATION_RESULTS.parent/'review_downloads/assessment'
if not all((assessment_dir/name).is_file() for name in ('collective_summary.pdf','event_cdf_page_index.csv')):
    raise FileNotFoundError('Saved Notebook 37 assessment is missing; no verification was started.')
if 'catalog' not in globals() or 'selected_figures' not in globals():
    catalog=load_report_catalog(CATALOG_PATH,ERA5_FIGURE_ROOT,refresh_labels=refresh_vortex_labels)
    print('Reading saved figure metadata. This can take a few minutes on Drive.',flush=True)
    assets,scan_issues=scan_saved_figures(ERA5_FIGURE_ROOT,WN2_FIGURE_ROOT,[])
    events,selected_figures=prepare_report_inventory(catalog,assets,start='2023-01-01',
        era5_hours=1,event_groups=['Vortex','Non-vortex','Unknown'],order_by_group=True)
integrated=build_integrated_casebook(catalog,selected_figures,
    {'summary_pdf':assessment_dir/'collective_summary.pdf'},REPORT_DIR/'physical_and_statistics',
    composite_manifest=COMPOSITE_MANIFEST,include_combined_union=False,
    required_wn2_fields=(('divergence',925),('height',500)),context_placement='front',
    required_physical_fields=(('divergence',925),('height',500)),required_lead_days=(1,3,5,6,7,8,9,10),
    vortex_screen_root=ERA5_FIGURE_ROOT/'vortex_screen',
    station_match_file=DRIVE_ROOT/'jma_coastal_station_archive/event_station_matches.csv',progress=lambda message:print(message,flush=True))
print('Updated WN2 casebook:',integrated['pdf'])
print(integrated['events'],'events;',integrated['pages'],'pages. Manual-review PDF untouched.')
from google.colab import files
files.download(str(integrated['pdf']))
''','height-contours-casebook')]
notebook=dict(cells=cells,metadata=dict(colab=dict(name='42_redraw_saved_height_contours.ipynb'),
    kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python')),
    nbformat=4,nbformat_minor=5)
target=ROOT/'notebooks/42_redraw_saved_height_contours.ipynb'
target.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n')
print(target)
