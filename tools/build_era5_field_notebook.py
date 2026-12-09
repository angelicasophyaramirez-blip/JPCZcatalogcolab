"""Build the self-contained, public-ERA5 map-export notebook."""
import ast
import hashlib
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=ROOT/'src/jpcz_catalog'


def cell(kind,source,name):
    source=textwrap.dedent(source).strip()+'\n'
    result=dict(cell_type=kind,id=name,metadata={},source=source.splitlines(keepends=True))
    if kind=='code':ast.parse(source);result.update(execution_count=None,outputs=[])
    return result


runtime={'__init__.py':'',
    'weathernext_atlas.py':(PACKAGE/'weathernext_atlas.py').read_text().split('# --- Interactive browser ---')[0],
    'era5_field_exports.py':(PACKAGE/'era5_field_exports.py').read_text()}
signature=hashlib.sha256(json.dumps(runtime,sort_keys=True).encode()).hexdigest()[:16]
bootstrap='''
import importlib, json, sys, tempfile
from pathlib import Path
runtime_sources = SOURCES
runtime_root = Path(tempfile.gettempdir())/'jpcz_era5_fields_SIGNATURE'
runtime_package = runtime_root/'jpcz_era5_runtime'
runtime_package.mkdir(parents=True,exist_ok=True)
for name,source in runtime_sources.items():
    (runtime_package/name).write_text(source)
sys.path.insert(0,str(runtime_root))
for name in list(sys.modules):
    if name=='jpcz_era5_runtime' or name.startswith('jpcz_era5_runtime.'):
        del sys.modules[name]
importlib.invalidate_caches()
from jpcz_era5_runtime.era5_field_exports import (
    era5_export_plan,index_era5_grid_caches,read_era5_figure_manifests,
    run_era5_field_exports,make_era5_field_runner,redraw_saved_height_contours)
print('Embedded ERA5 exporter ready. No Git clone or remote worker bundle is needed.')
'''.replace('SOURCES',repr(runtime)).replace('SIGNATURE',signature)

cells=[
cell('markdown','''
# Notebook 41 - Missing ERA5 field maps for the WN2 casebook

This fills the additional **reanalysis map** step between Notebook 35's fixed
IMERG/satellite/925-hPa overview and Notebook 39's WN2 casebook. ERA5 is the
reanalysis; this notebook does not retrieve WN2 forecasts, IMERG or satellite imagery.

**Default:** 500-hPa geopotential height for the current 2023-onward catalog,
at peak-12 h, peak, peak+12 h and the exact onset-aligned WN2 verification target.
The latter is a separate, explicitly labelled map, not relabelled as the peak.
Height maps retain color shading and labelled 60 m contours at 500 hPa, matching
Notebook 36. For an existing export, Notebook 42 redraws missing contours from
saved grids and refreshes only the WN2 PDF without weather downloads or statistics.
Changing the editable field list adds winds, components, geopotential, divergence
or dry hydrostatic Ertel PV at supported levels. No automatic union calculation.

Before retrieving fields it checks final saved figures, its own regional grid
caches, and indexed compatible ERA5 caches on Drive. Unknown grids, anomalies,
climatological averages, forecast grids and regional scalar means are not treated
as interchangeable with an instantaneous spatial ERA5 field. Audit files expose
which candidates could not be verified. ERA5T remains preliminary; its archive
revision is checked before reuse. Changing revisions refreshes affected fields.

Only missing fields are read. Each field/time job runs in a fresh process, reading
source variables serially after regional/pressure selection, saving a compact
NetCDF, PDF, PNG and metadata, then exiting. Actual source chunks still determine
the peak memory and retrieval time. Progress persists to Drive after every job;
rerun with the same settings after a disconnect. Nonfinite/pending inputs stay
pending, not zero. No full season or multi-event gridded dataset is held in RAM.

The default export location is inside Notebook 39's existing ERA5 search root,
so it discovers these figures on its next run. No detector or old figure is overwritten.
''','era5-fields-intro'),
cell('code','''
# 1 - Install public-ERA5 and plotting dependencies
import subprocess,sys
subprocess.run([sys.executable,'-m','pip','install','-q',
    'numpy>=1.26,<2.4','pandas>=2.2,<3','xarray>=2026.4,<2027',
    'zarr>=3.1,<4','gcsfs>=2025.3,<2027','dask[array]>=2025.1,<2027',
    'matplotlib>=3.9,<3.11','cartopy>=0.24,<0.26','netCDF4>=1.7,<2'],check=True)
''','era5-fields-install'),
cell('code','''
# 2 - Mount Drive and select the current study/fields
from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import pandas as pd
from IPython.display import display
DRIVE_ROOT=Path('/content/drive/MyDrive/JPCZcatalog_outputs')
CATALOG_PATH=DRIVE_ROOT/'jpcz_catalog_ndjf_merged_12h.csv'
OUTPUT_ROOT=DRIVE_ROOT/'imerg_manual_case_review/era5_field_exports'
STUDY_START_UTC='2023-01-01'  # None includes older catalog events too.
STUDY_END_UTC=None
EVENT_NUMBERS=None  # Optional list for specific cases; labels alone do not match caches.
EVENT_LIMIT=None  # Use 2 for a small pilot or None for all selected events.
FIELDS=[{'field':'height','level':500}]
# Example additions: {'field':'winds','level':925}, {'field':'ertel_pv','level':500}
# Divergence here uses the same spherical diagnostic as WN2 verification;
# Notebook 35's existing overview remains intact and is not relabelled as this calculation.
DOMAIN=(125.,145.,33.,47.)
PEAK_OFFSETS=[-12,0,12]
INCLUDE_WN2_MATCHED_TIME=True
ALLOW_DOWNLOAD_MISSING=True  # False reports gaps and uses compatible saved grids/figures only.
ALLOW_ERA5T=True
MAX_JOBS_PER_RUN=None
CACHE_SCAN_SECONDS=45  # Bounded inspection of optional older caches; own grids are checked directly per job.
CACHE_HEADER_TIMEOUT_SECONDS=10
ERA5_CACHE_ROOTS=[
    DRIVE_ROOT/'imerg_manual_case_review/map_cache',
    OUTPUT_ROOT/'regional_cache',
    DRIVE_ROOT/'era5_cache', DRIVE_ROOT/'era5_snapshots',
]
# Add other known ERA5 NetCDF cache folders here; provenance/time/units must match.
EXTRA_FIGURE_ROOTS=[]  # Exact existing figure_manifest.csv files/folders outside the standard roots; no deep Drive scan.
''','era5-fields-config'),
cell('code',bootstrap,'era5-fields-helpers'),
cell('code','''
# 4 - Plan jobs and inspect saved Drive caches before retrieval
print('Reading the catalog and planning selected field/time jobs...',flush=True)
catalog=pd.read_csv(CATALOG_PATH)
peaks=pd.to_datetime(catalog.event_peak,utc=True)
if STUDY_START_UTC:catalog=catalog.loc[peaks>=pd.to_datetime(STUDY_START_UTC,utc=True)].copy()
if STUDY_END_UTC:catalog=catalog.loc[pd.to_datetime(catalog.event_peak,utc=True)<pd.to_datetime(STUDY_END_UTC,utc=True)].copy()
if EVENT_NUMBERS is not None:catalog=catalog.loc[catalog.event_number.isin(EVENT_NUMBERS)].copy()
catalog=catalog.sort_values(['event_start','event_peak'])
if EVENT_LIMIT is not None:catalog=catalog.head(EVENT_LIMIT).copy()
OUTPUT_ROOT.mkdir(parents=True,exist_ok=True)
jobs=era5_export_plan(catalog,FIELDS,domain=DOMAIN,offsets=PEAK_OFFSETS,
    include_verification_target=INCLUDE_WN2_MATCHED_TIME)
print('Catalog events:',len(catalog),'| field/time jobs:',len(jobs),flush=True)
print('Reading known saved-figure indexes (no recursive precipitation-cache scan)...',flush=True)
existing_figures=read_era5_figure_manifests([OUTPUT_ROOT,DRIVE_ROOT/'imerg_manual_case_review',*EXTRA_FIGURE_ROOTS],
    progress=lambda message:print(message,flush=True))
grid_index=index_era5_grid_caches(ERA5_CACHE_ROOTS,OUTPUT_ROOT/'drive_grid_cache_index.json',jobs=jobs,
    max_scan_seconds=globals().get('CACHE_SCAN_SECONDS',45),
    per_file_timeout=globals().get('CACHE_HEADER_TIMEOUT_SECONDS',10),
    progress=lambda message:print(message,flush=True))
print('Grid cache entries:',len(grid_index),'| existing ERA5 figure records:',len(existing_figures))
display(pd.DataFrame(grid_index).head(30))
display(pd.DataFrame(jobs)[['event_number','field','level_hpa','valid_time','time_role','offset_hours']])
print('No weather fields have been retrieved by this planning cell.')
''','era5-fields-plan'),
cell('code','''
# 5 - Resume missing field exports, one isolated field/time job at a time
status=run_era5_field_exports(jobs,OUTPUT_ROOT,grid_index,
    allow_download=ALLOW_DOWNLOAD_MISSING,allow_era5t=ALLOW_ERA5T,
    job_runner=make_era5_field_runner(timeout=1200),max_jobs=MAX_JOBS_PER_RUN,
    existing_figures=existing_figures)
display(status)
if len(status):display(status.groupby('status').size().rename('jobs').reset_index())
print('Figure manifest:',OUTPUT_ROOT/'figure_manifest.csv')
print('Pending/failed jobs remain in:',OUTPUT_ROOT/'field_export_status.csv')
print('Next: Notebook 36 for WN2 maps, Notebook 37 for refreshed statistics, then Notebook 39 for the two PDFs.')
print('IMERG/satellite figures remain the separate Notebook 35 outputs; they are not replaced here.')
''','era5-fields-run'),
]
notebook=dict(cells=cells,metadata=dict(colab=dict(name='41_era5_event_field_exports.ipynb'),
    kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python')),
    nbformat=4,nbformat_minor=5)
target=ROOT/'notebooks/41_era5_event_field_exports.ipynb'
target.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n')
print(target)
