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

**Start here before extending Notebook 37 to day 6.** Scott approved the published
**0.5° GEFS pressure-level output**. Run all cells to freeze cases, verify region
coverage, retrieve GEFS and the requested extra WN2 cycles, and save progress to Drive.
**This is now a long retrieval notebook.** Every member/field is checkpointed, and
rerunning reuses validated saved data. Set the retrieval switches off for an audit only.
After a disconnect, run setup cells 1–4, then resume retrieval cell 6 or 7;
the online inventory preview in cell 5 is optional on a restart.

The current saved study contains **43 cases**, 925-hPa divergence and 500-hPa
geopotential height, JPCZ polygon and coastal wedge, Vortex/Non-vortex/All. The count
is read from saved complete tables, not assumed. Union stays off. A changed cohort
requires a new comparison folder; this notebook never overwrites the original results.

## What is the reference?

It is **historical JPCZ-event climatology**: the range of ERA5 values from **229 events
in 2000–2021**, one onset-aligned snapshot per event and region, pooled across NDJF.
It is not just their mean and not all winter weather. WN2 and the historical-value
distribution are separately scored against the same newer case's ERA5 value.
CRPSS = 100 × (1 − mean model CRPS / mean climatology CRPS). ERA5's verifying
quantity and its historical reference stay unchanged. GEFS is evaluated as published
at 0.5°, WN2 as previously verified. A future common-grid sensitivity experiment
would require recomputing ERA5 and its matching reference; this run does not do that.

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
product contains them. **GEFS_PRODUCT='0p50' is approved.** No interpolation is
labelled native 0.25°. Divergence is derived from each member's native 0.5° winds
with a two-cell halo. Resolution affects the comparison, especially low-level
convergence; it does not isolate model differences at identical spatial resolution.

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
POLYGONS=None  # Exact original vertices injected by the builder.
grid_coverage=gefs.polygon_grid_coverage(POLYGONS)
comparison.atomic_csv(grid_coverage,COMPARISON_DIR/'polygon_grid_coverage.csv')
gefs_coverage=grid_coverage.loc[grid_coverage.grid_degrees.eq(.5)]
if not gefs_coverage.usable.all() or gefs_coverage.fully_contained_boxes.lt(1).any():
    raise ValueError('A region cannot contain a complete 0.5-degree box. Review geometry before retrieval.')
gefs.atomic_json(COMPARISON_DIR/'comparison_policy.json',{
    'approval':'Scott: use published 0.5-degree GEFS pressure-level output',
    'gefs_output_grid_degrees':0.5,'spatial_policy':'native model grids; same original polygons and exact valid times',
    'era5_truth':'unchanged saved native-grid ERA5 polygon means',
    'climatology':'unchanged 229 historical JPCZ-event ERA5 values; same verifying quantity',
    'wn2':'existing native-grid calculation retained; missing exact runs retrieved',
    'limitation':'925-hPa derivatives and polygon boundary sampling depend on grid spacing',
    'common_grid_regridding':False,'combined_union':False})
display(grid_coverage[['polygon','grid_degrees','centre_cells','fully_contained_boxes','represented_area_km2']])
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
audit_plan=gefs.inventory_plan(schedule,products=('0p50',),members=('gep01','gep30','gec00'))
if CHECK_GEFS_AVAILABILITY:
    availability=gefs.audit_inventory(audit_plan,COMPARISON_DIR/'gefs/inventory',
        max_objects=INVENTORY_OBJECTS_PER_RUN)
    display(availability.groupby(['product','field_id','status']).size().rename('requests').reset_index())
else:
    print('Online metadata check skipped; saved timing/coverage tables are ready.')
''','gefs-audit'),
cell('markdown','''
## 6 · Approved GEFS 0.5° pressure-level retrieval

Scott approved native-grid analysis using the published 0.5° fields. The existing
polygons are checked above before retrieval. A pass handles **member × field**
jobs; `None` resumes all remaining work in memory-bounded workers. The global file is never downloaded whole:
each required GRIB record is fetched by validated byte range, decoded in a fresh
process, cropped to the study region with a derivative halo, and released.

Each member/field writes its regional grid, polygon values, provenance and checksum
to Drive; **complete.json is written last**. Failed/interrupted items remain pending.
Only validated complete checkpoints are skipped. The optional control is never
silently added to the 30-member perturbation ensemble. All four cycles remain distinct.

This is a native-grid comparison: GEFS 0.5° versus the existing WN2/ERA5 calculations.
All models use the same event identities, valid times, fields, units and polygons.
Notebook 44 scores the saved members against the unchanged ERA5 truth and reference,
keeping resolution differences visible rather than inventing finer GEFS information.
''','retrieval-help'),
cell('code','''
# @title 6 · Resumable GEFS field retrieval
GEFS_PRODUCT='0p50'
RUN_GEFS_RETRIEVAL=True  # Now approved. False = audit/report-only pass.
INCLUDE_CONTROL=False
MEMBER_FIELDS_PER_RUN=None  # All missing jobs; set 60 for a bounded pilot pass.
if RUN_GEFS_RETRIEVAL and GEFS_PRODUCT!='pending':
    members=(*gefs.PERTURBED_MEMBERS,'gec00') if INCLUDE_CONTROL else gefs.PERTURBED_MEMBERS
    print('Building the GEFS member/field plan; saved checkpoints will be checked before downloads.',flush=True)
    retrieval_plan=gefs.inventory_plan(schedule,products=(GEFS_PRODUCT,),members=members)
    status=gefs.retrieve_plan(retrieval_plan,COMPARISON_DIR/'gefs',POLYGONS,
        product=GEFS_PRODUCT,max_jobs=MEMBER_FIELDS_PER_RUN)
    values=gefs.collect_member_values(retrieval_plan,COMPARISON_DIR/'gefs',POLYGONS,product=GEFS_PRODUCT)
    display(status.groupby(['field_id','status']).size().rename('member_fields').reset_index())
else:
    print('GEFS weather retrieval switched off; approved 0.5-degree settings and saved data retained.')
''','gefs-retrieve'),
cell('markdown','''
## 7 · Matching WN2 extra cycles

The updated **Notebook 37** fills the original matched runs, including day 6.
This stage requests only missing **additional cycles** from the 00/06/12/18Z extension, at the exact
forecast hours in the timing table. It authenticates to your existing approved WN2
account, reuses four-member source checkpoints, and keeps extension exports separate
from the original study. It never substitutes another initialization or valid time.
ERA5 is already at the same fixed valid time; missing verifying values are filled by 37.
''','wn2-extension-help'),
cell('code','''
# @title 7 · Resumable WN2 extra-cycle retrieval
RUN_WN2_CYCLE_EXTENSION=True  # Requested additional cycles; False = skip this long stage.
WN2_REQUESTS_PER_RUN=None  # Each request uses 64 members; set 2 for a bounded pilot.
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
    status=comparison.resume_wn2_extension(coverage.loc[~coverage.matched_original_timing],archive,COMPARISON_DIR/'wn2_extension',
        {'divergence_925hpa':FIELD_PRESETS['divergence'],'height_500hpa':FIELD_PRESETS['height']},
        make_forecast_job_runner(archive),max_requests=WN2_REQUESTS_PER_RUN)
    display(status.groupby(['field_id','status']).size().rename('requests').reset_index())
    coverage=comparison.saved_input_coverage(schedule,field_sources,
        supplemental_members=COMPARISON_DIR/'wn2_extension/member_values.csv')
    comparison.atomic_csv(coverage,COMPARISON_DIR/'wn2_era5_input_coverage.csv')
    comparison.atomic_csv(coverage.loc[coverage.wn2_status.ne('saved')],COMPARISON_DIR/'missing_wn2_requests.csv')
else:
    print('WN2 extra-cycle retrieval switched off. Original matched runs/day 6 are handled by Notebook 37.')
''','wn2-extension'),
cell('code','''
# @title 8 · Save the next-step summary and a small metadata ZIP
from zipfile import ZipFile,ZIP_DEFLATED
summary={'frozen_cases':len(cases),'lead_days':LEAD_DAYS,
    'all_initialization_cycles_requested':INCLUDE_ALL_INITIALIZATION_CYCLES,
    'resolution_decision':GEFS_PRODUCT,'gefs_weather_retrieval_enabled':RUN_GEFS_RETRIEVAL,
    'original_results_modified':False,'combined_union':False,
    'next':'37 for day 6; 36 for maps; 44 for GEFS/WN2 scores; 39 for updated PDFs',
    'gefs_comparison_status':'0.5-degree native-grid policy approved; score saved paired inputs in Notebook 44',
    'reference':'229 historical JPCZ-event ERA5 targets, 2000–2021; current native-grid reference retained'}
gefs.atomic_json(COMPARISON_DIR/'workflow_status.json',summary)
bundle=COMPARISON_DIR/'comparison_inventory.zip'
files=[COMPARISON_DIR/name for name in ('frozen_cases.csv','cohort_definition.json','timing_plan.csv',
    'matched_timing_plan.csv','additional_cycles_plan.csv','wn2_era5_input_coverage.csv',
    'missing_wn2_requests.csv','workflow_status.json','comparison_policy.json','polygon_grid_coverage.csv',
    'gefs/inventory/availability.csv')]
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
item=next(c for c in cells if c['id']=='freeze')
source=''.join(item['source'])
source=source.replace('POLYGONS=None  # Exact original vertices injected by the builder.',f'POLYGONS={polygons!r}')
compile(source,'gefs-retrieve','exec');item['source']=source.splitlines(keepends=True)
notebook=dict(nbformat=4,nbformat_minor=5,metadata={'colab':{'name':TARGET.name,'provenance':[]},
    'kernelspec':{'name':'python3','display_name':'Python 3'},'language_info':{'name':'python','version':'3.12'}},cells=cells)
TARGET.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n')
print(TARGET)
