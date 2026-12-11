"""Build Notebook 43: freeze reviewed cases, exact-time GEFS inventory and resumable inputs."""
import ast
import hashlib
import json
from pathlib import Path
import textwrap

from build_forecast_worker import worker_bootstrap_source

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=ROOT/'src/jpcz_catalog'
TARGET=ROOT/'notebooks/43_gefs_matched_case_comparison.ipynb'


def cell(kind,source,name):
    source=textwrap.dedent(source).strip()+'\n'
    item=dict(cell_type=kind,id=name,metadata={},source=source.splitlines(keepends=True))
    if kind=='code':
        compile(source,str(TARGET)+':'+name,'exec')
        item.update(execution_count=None,outputs=[])
    return item


def module_loader(module,alias):
    source=(PACKAGE/f'{module}.py').read_text()
    digest=hashlib.sha256(source.encode()).hexdigest()
    return (f"_source = {source!r}\n"
        f"assert hashlib.sha256(_source.encode()).hexdigest() == {digest!r}\n"
        f"_path = _runtime / {module+'.py'!r}\n_path.write_text(_source)\n"
        f"_spec = importlib.util.spec_from_file_location({module!r}, _path)\n"
        f"{alias} = importlib.util.module_from_spec(_spec)\n_spec.loader.exec_module({alias})\n")


atlas=(PACKAGE/'weathernext_atlas.py').read_text().split('# --- Interactive browser ---',1)[0]
cells=[
cell('markdown','''
# Notebook 43 · Operational GEFS and WN2: the same reviewed cases

**Start here before extending Notebook 37 to day 6.** Run all cells with the defaults:
this freezes the saved case cohort, writes an exact timing plan for both models,
checks existing WN2/ERA5 tables, and reads a bounded number of small GEFS inventories.
**Defaults do not download GEFS weather fields or additional WN2 forecasts.**

The current saved study contains **43 cases**, 925-hPa divergence and 500-hPa
geopotential height, JPCZ polygon and coastal wedge, Vortex/Non-vortex/All. The count
is read from saved complete tables, not assumed. Union stays off. A changed cohort
requires a new comparison folder; this notebook never overwrites the original results.

## What is the reference?

It is **historical JPCZ-event climatology**: the range of ERA5 values from **229 events
in 2000–2021**, one onset-aligned snapshot per event and region, pooled across NDJF.
It is not just their mean and not all winter weather. WN2 and the historical-value
distribution are separately scored against the same newer case's ERA5 value.
CRPSS = 100 × (1 − mean model CRPS / mean climatology CRPS). New grid definitions
need matching ERA5/reference calculations; native-grid values cannot silently substitute.

## Timing

**Initialization + forecast hour = valid time.** We retain each case's exact saved
Notebook 37 target. Existing statistics are onset-aligned, while the physical
−12/peak/+12 figures describe the separate event evolution. No peak-time substitution.
Days **1,3,5,6,7,8,9,10** use f024,f072,f120,f144,f168,f192,f216,f240 for the matched runs.

The requested **00/06/12/18Z extension** keeps that valid time fixed. It consequently
has different exact forecast hours for different initialization cycles. Those extra
runs are labelled separately, never averaged into a 120-member GEFS ensemble and
never counted as extra independent events.

## Operational GEFS, not reforecast

Use `s3://noaa-gefs-pds`, `atmos`, **gep01–gep30**; **gec00** is a separate control.
`geavg` and `gespr` are not member inputs. The 0.25° selected-field product checked
in this archive lacks our 925-hPa winds and 500-hPa height. The 0.5° pressure-level
product contains them. **GEFS_PRODUCT remains pending until the resolution choice
with Scott is settled.** No interpolation is labelled native 0.25°.

Sources: [NOAA product inventory](https://www.nco.ncep.noaa.gov/pmb/products/gens/),
[operational bucket](https://noaa-gefs-pds.s3.amazonaws.com/index.html),
[NOAA partial GRIB downloads](https://www.cpc.ncep.noaa.gov/products/wesley/fast_downloading_grib.html).
''','intro'),
cell('code','''
# @title 1 · Install CPU tools
import subprocess, sys
subprocess.run([sys.executable,'-m','pip','install','-q','numpy>=1.26,<2.4',
    'pandas>=2.2,<3','requests>=2.31,<3','matplotlib>=3.8,<3.11','eccodes>=2.38,<3'],check=True)
''','install'),
cell('code','''
# @title 2 · Mount Drive and load versioned local helpers
from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import hashlib, importlib.util, json, tempfile
from IPython.display import display
_runtime=Path(tempfile.gettempdir())/'jpcz_gefs_comparison_runtime'
_runtime.mkdir(parents=True,exist_ok=True)
'''+module_loader('forecast_comparison','comparison')+module_loader('gefs_archive','gefs'), 'helpers'),
cell('code','''
# @title 3 · Freeze the existing reviewed cohort and save exact timing
DRIVE_ROOT=Path('/content/drive/MyDrive/JPCZcatalog_outputs')
COMPARISON_DIR=DRIVE_ROOT/'forecast_model_comparison'
SAVED_COHORT_RESULTS=DRIVE_ROOT/'weathernext2_ensemble_verification/lead_sets/days_1_3_5_7_8_9_10/catalog'
UPDATED_RESULTS=DRIVE_ROOT/'weathernext2_ensemble_verification/lead_sets/days_1_3_5_6_7_8_9_10/catalog'
cases=comparison.freeze_comparison_cases([
    SAVED_COHORT_RESULTS,SAVED_COHORT_RESULTS/'fields/height_500hpa'],COMPARISON_DIR)
LEAD_DAYS=[1,3,5,6,7,8,9,10]
INCLUDE_ALL_INITIALIZATION_CYCLES=True
schedule=comparison.comparison_schedule(cases,LEAD_DAYS,all_cycles=INCLUDE_ALL_INITIALIZATION_CYCLES)
comparison.atomic_csv(schedule,COMPARISON_DIR/'timing_plan.csv')
comparison.atomic_csv(schedule.loc[schedule.matched_original_timing],COMPARISON_DIR/'matched_timing_plan.csv')
comparison.atomic_csv(schedule.loc[~schedule.matched_original_timing],COMPARISON_DIR/'additional_cycles_plan.csv')
print(f'{len(cases)} frozen cases; {len(schedule)} forecast requests per model before expanding members/fields.')
print('Timing is frozen from the saved verification results; peak physical figures remain separate.')
display(cases)
display(schedule.head(16)[['event_number','nominal_lead_days','init_time_utc','forecast_hour_file_label',
    'lead_hours','valid_time_utc','matched_original_timing']])
''','freeze'),
cell('code','''
# @title 4 · Identify missing WN2 members and exact-time ERA5 inputs
WN2_RESULTS=UPDATED_RESULTS if (UPDATED_RESULTS/'member_values.csv').is_file() else SAVED_COHORT_RESULTS
field_sources={'divergence_925hpa':WN2_RESULTS,'height_500hpa':WN2_RESULTS/'fields/height_500hpa'}
coverage=comparison.saved_input_coverage(schedule,field_sources,
    supplemental_members=COMPARISON_DIR/'wn2_extension/member_values.csv')
comparison.atomic_csv(coverage,COMPARISON_DIR/'wn2_era5_input_coverage.csv')
comparison.atomic_csv(coverage.loc[coverage.wn2_status.ne('saved')],COMPARISON_DIR/'missing_wn2_requests.csv')
print('Matched rows should be filled by Notebook 37 (including the new day 6). Extra cycles are a separate optional pass below.')
display(coverage.groupby(['field_id','matched_original_timing','wn2_status','era5_status']).size().rename('requests').reset_index())
''','wn2-audit'),
cell('code','''
# @title 5 · Bounded GEFS availability check (small index files only)
CHECK_GEFS_AVAILABILITY=True
INVENTORY_OBJECTS_PER_RUN=40  # None checks all remaining metadata; completed indexes are reused.
# Representative members include the ends of the perturbation range and separate control.
# This is a metadata sample, not a claim that all 30 members exist. Retrieval validates every requested member.
audit_plan=gefs.inventory_plan(schedule,members=('gep01','gep30','gec00'))
if CHECK_GEFS_AVAILABILITY:
    availability=gefs.audit_inventory(audit_plan,COMPARISON_DIR/'gefs/inventory',
        max_objects=INVENTORY_OBJECTS_PER_RUN)
    display(availability.groupby(['product','field_id','status']).size().rename('requests').reset_index())
else:
    print('Online metadata check skipped; saved timing/coverage tables are ready.')
''','gefs-audit'),
cell('markdown','''
## 6 · GEFS weather retrieval — only after choosing the pressure-level output

Leave the defaults below while awaiting Scott. Once settled, select the verified
archived product explicitly. A pass handles a bounded number of **member × field**
jobs; `None` resumes all remaining work. The global file is never downloaded whole:
each required GRIB record is fetched by validated byte range, decoded in a fresh
process, cropped to the study region with a derivative halo, and released.

Each member/field writes its regional grid, polygon values, provenance and checksum
to Drive; **complete.json is written last**. Failed/interrupted items remain pending.
Only validated complete checkpoints are skipped. The optional control is never
silently added to the 30-member perturbation ensemble. All four cycles remain distinct.

These inputs do not yet establish a common-grid comparison or matching climatology.
That scientific processing choice remains explicit until Scott's response.
''','retrieval-help'),
cell('code','''
# @title 6 · Optional resumable GEFS field retrieval
GEFS_PRODUCT='pending'  # @param ["pending", "0p50"]
RUN_GEFS_RETRIEVAL=False
INCLUDE_CONTROL=False
MEMBER_FIELDS_PER_RUN=60  # 30 perturbed members × two fields for one forecast; None = all missing.
if RUN_GEFS_RETRIEVAL and GEFS_PRODUCT!='pending':
    members=(*gefs.PERTURBED_MEMBERS,'gec00') if INCLUDE_CONTROL else gefs.PERTURBED_MEMBERS
    retrieval_plan=gefs.inventory_plan(schedule,products=(GEFS_PRODUCT,),members=members)
    POLYGONS=None
    # Exact existing vertices are injected by the builder below; do not redraw the polygons.
    status=gefs.retrieve_plan(retrieval_plan,COMPARISON_DIR/'gefs',POLYGONS,
        product=GEFS_PRODUCT,max_jobs=MEMBER_FIELDS_PER_RUN)
    values=gefs.collect_member_values(retrieval_plan,COMPARISON_DIR/'gefs',POLYGONS,product=GEFS_PRODUCT)
    display(status.groupby(['field_id','status']).size().rename('member_fields').reset_index())
else:
    print('GEFS weather retrieval skipped. Resolution choice pending or retrieval switch off; existing data retained.')
''','gefs-retrieve'),
cell('markdown','''
## 7 · Optional WN2 extra cycles

First run the updated **Notebook 37** for the frozen cases and eight exact integer-day
leads. Rerun cell 4 here to recognize those saved values. This optional stage then
requests only still-missing runs, including your 00/06/12/18Z extension, at the exact
forecast hours in the timing table. It authenticates to your existing approved WN2
account, reuses four-member source checkpoints, and keeps extension exports separate
from the original study. It never substitutes another initialization or valid time.
ERA5 is already at the same fixed valid time; missing verifying values are filled by 37.
''','wn2-extension-help'),
cell('code','''
# @title 7 · Optional WN2 extra-cycle retrieval (off for the first inventory pass)
RUN_WN2_CYCLE_EXTENSION=False
WN2_REQUESTS_PER_RUN=2  # Each request uses 64 members; None resumes all missing.
PROJECT_ID=''
if RUN_WN2_CYCLE_EXTENSION:
    subprocess.run([sys.executable,'-m','pip','install','-q','xarray>=2026.4,<2027',
        'zarr>=3.1,<4','gcsfs>=2025.3,<2027','dask[array]>=2025.1,<2027'],check=True)
    from google.colab import auth
    auth.authenticate_user()
    import google.auth
    credentials,detected_project=google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform'])
'''+textwrap.indent(atlas.replace('from __future__ import annotations\n',''),'    ')+ '\n'+
textwrap.indent(worker_bootstrap_source(),'    ')+'''
    archive=GoogleCloudArchive(credentials,PROJECT_ID or detected_project or '',lazy_indexing=True,
                              input_cache_dir=DRIVE_ROOT/'wn2_shared_inputs')
    status=comparison.resume_wn2_extension(coverage,archive,COMPARISON_DIR/'wn2_extension',
        {'divergence_925hpa':FIELD_PRESETS['divergence'],'height_500hpa':FIELD_PRESETS['height']},
        make_forecast_job_runner(archive),max_requests=WN2_REQUESTS_PER_RUN)
    display(status.groupby(['field_id','status']).size().rename('requests').reset_index())
    coverage=comparison.saved_input_coverage(schedule,field_sources,
        supplemental_members=COMPARISON_DIR/'wn2_extension/member_values.csv')
    comparison.atomic_csv(coverage,COMPARISON_DIR/'wn2_era5_input_coverage.csv')
    comparison.atomic_csv(coverage.loc[coverage.wn2_status.ne('saved')],COMPARISON_DIR/'missing_wn2_requests.csv')
else:
    print('WN2 extra-cycle retrieval skipped. Proceed to Notebook 37 for day 6 first.')
''','wn2-extension'),
cell('code','''
# @title 8 · Save the next-step summary and a small metadata ZIP
from zipfile import ZipFile,ZIP_DEFLATED
summary={'frozen_cases':len(cases),'lead_days':LEAD_DAYS,
    'all_initialization_cycles_requested':INCLUDE_ALL_INITIALIZATION_CYCLES,
    'resolution_decision':GEFS_PRODUCT,'gefs_weather_retrieval_enabled':RUN_GEFS_RETRIEVAL,
    'original_results_modified':False,'combined_union':False,
    'next':'37 for day 6; 36 batch for eight lead maps and mean panels; 39 for updated PDFs',
    'gefs_comparison_status':'awaiting resolution/spatial-processing decision; inventory is not a completed model comparison',
    'reference':'229 historical JPCZ-event ERA5 targets, 2000–2021; current native-grid reference retained'}
gefs.atomic_json(COMPARISON_DIR/'workflow_status.json',summary)
bundle=COMPARISON_DIR/'comparison_inventory.zip'
files=[COMPARISON_DIR/name for name in ('frozen_cases.csv','cohort_definition.json','timing_plan.csv',
    'matched_timing_plan.csv','additional_cycles_plan.csv','wn2_era5_input_coverage.csv',
    'missing_wn2_requests.csv','workflow_status.json','gefs/inventory/availability.csv')]
with ZipFile(bundle,'w',ZIP_DEFLATED) as archive_zip:
    for path in files:
        if path.is_file():archive_zip.write(path,str(path.relative_to(COMPARISON_DIR)))
print(json.dumps(summary,indent=2))
print('Saved metadata ZIP:',bundle)
from IPython.display import HTML
display(HTML('<p>Use the Files sidebar to download comparison_inventory.zip, or run the line below.</p>'))
# from google.colab import files; files.download(str(bundle))
''','finish'),
]

# Use the exact established polygon vertices, never an approximation in a new model.
tree=ast.parse((PACKAGE/'weathernext_atlas.py').read_text())
polygons=next(ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign)
              and any(isinstance(t,ast.Name) and t.id=='POLYGONS' for t in node.targets))
item=next(c for c in cells if c['id']=='gefs-retrieve')
source=''.join(item['source'])
start=source.index('    POLYGONS=');stop=source.index('    status=gefs.retrieve_plan',start)
source=source[:start]+f'    POLYGONS={polygons!r}\n'+source[stop:]
compile(source,'gefs-retrieve','exec');item['source']=source.splitlines(keepends=True)
notebook=dict(nbformat=4,nbformat_minor=5,metadata={'colab':{'name':TARGET.name,'provenance':[]},
    'kernelspec':{'name':'python3','display_name':'Python 3'},'language_info':{'name':'python','version':'3.12'}},cells=cells)
TARGET.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n')
print(TARGET)
