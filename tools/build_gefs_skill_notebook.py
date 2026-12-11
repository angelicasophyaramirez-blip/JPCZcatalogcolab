"""Build the saved-input native-grid GEFS/WN2 comparison notebook."""
import hashlib
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT/'notebooks/44_gefs_wn2_native_grid_skill.ipynb'


def cell(kind,source,name):
    source=textwrap.dedent(source).strip()+'\n'
    item=dict(cell_type=kind,id=name,metadata={},source=source.splitlines(keepends=True))
    if kind=='code':compile(source,name,'exec');item.update(execution_count=None,outputs=[])
    return item


module=(ROOT/'src/jpcz_catalog/gefs_skill.py').read_text()
cells=[cell('markdown','''
# Notebook 44 · GEFS/WN2 skill on the approved native grids

Run **43 → 37 → 36 → 44 → 39**. Notebook 43 retrieves GEFS 0.5° pressure-level
fields and missing WN2 extra cycles; 37 adds actual day-6 matched forecasts and
the same historical-reference scores; 36 supplies the review maps and 64-member means.
This notebook reads saved scalar tables only: **no weather downloads or archive login**.

Scott approved the first GEFS analysis at its published 0.5° output resolution.
WN2, ERA5 truth and the historical JPCZ-event climatology remain as previously
verified. Same cases, polygons, valid times, initialization and exact forecast
hours; different output grids. Wind derivatives and polygon-boundary sampling
depend on resolution, especially at 925 hPa. Do not interpret this as a test
isolating model differences at identical effective resolution.

The reference is the range of ERA5 values from **229 historical JPCZ events in
2000–2021**, evaluated against the same new ERA5 values as each model. Keeping
ERA5 truth unchanged permits reuse of that saved reference. A later experiment
that regrids the ERA5 verifying quantity must also recompute its reference.

Primary summaries use cases complete for **both models, both regions and every
matched lead**, separately per field. All, Vortex and Non-vortex remain distinct.
Four-cycle matched scores stay in CSV with their exact forecast hours; extra
cycles are not counted as independent cases or pooled into a larger ensemble.

GEFS has 30 perturbed members (control excluded), WN2 64. The original empirical
CRPS/CRPSS are retained, and **fair CRPS** is saved as a finite-ensemble-size
sensitivity diagnostic. Five rank-percentile groups use fractional allocation
where a GEFS rank crosses a 20% boundary, so the nominal expectation is comparable.
These diagnostics do not remove small-sample uncertainty or validate traffic-light guidance.

Fair-CRPS method: [Ferro (2014), Fair scores for ensemble forecasts](https://doi.org/10.1002/qj.2270).
''','intro'),
cell('code','''
# @title 1 · Install report tools and mount Drive
import subprocess,sys
subprocess.run([sys.executable,'-m','pip','install','-q','numpy>=1.26,<2.4',
    'pandas>=2.2,<3','matplotlib>=3.8,<3.11','pypdf>=6.1,<7'],check=True)
from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import json,hashlib,importlib.util,tempfile
from IPython.display import display
''','install'),
cell('code',f'''
# @title 2 · Load the versioned saved-data scoring helper
_source={module!r}
assert hashlib.sha256(_source.encode()).hexdigest()=={hashlib.sha256(module.encode()).hexdigest()!r}
_path=Path(tempfile.gettempdir())/'jpcz_gefs_skill_runtime.py'
_path.write_text(_source)
_spec=importlib.util.spec_from_file_location('gefs_skill',_path)
skill=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(skill)
''','helpers'),
cell('code','''
# @title 3 · Load the frozen timing plan and exact saved model inputs
DRIVE_ROOT=Path('/content/drive/MyDrive/JPCZcatalog_outputs')
COMPARISON_DIR=DRIVE_ROOT/'forecast_model_comparison'
RESULTS=DRIVE_ROOT/'weathernext2_ensemble_verification/lead_sets/days_1_3_5_6_7_8_9_10/catalog'
OUTPUT_DIR=COMPARISON_DIR/'native_grid_skill'
schedule=skill.read_table(COMPARISON_DIR/'timing_plan.csv')
if schedule.empty:raise FileNotFoundError('Run Notebook 43 first to freeze cases and save timing_plan.csv.')
policy=json.loads((COMPARISON_DIR/'comparison_policy.json').read_text())
if policy.get('gefs_output_grid_degrees')!=.5 or policy.get('common_grid_regridding') is not False:
    raise ValueError('This notebook requires the approved native-grid GEFS 0.5-degree comparison policy.')
gefs_values=skill.read_table(COMPARISON_DIR/'gefs/member_values.csv')
field_sources={'divergence_925hpa':RESULTS,'height_500hpa':RESULTS/'fields/height_500hpa'}
scores,audit=skill.build_paired_scores(schedule,gefs_values,field_sources,
    wn2_extension=COMPARISON_DIR/'wn2_extension/member_values.csv')
display(audit.groupby(['field_id','matched_original_timing','status']).size().rename('regional_requests').reset_index())
''','score'),
cell('code','''
# @title 4 · Export the paired comparison PDF and tables
grid_coverage=skill.read_table(COMPARISON_DIR/'polygon_grid_coverage.csv')
status=skill.export_paired_report(scores,audit,OUTPUT_DIR,grid_coverage=grid_coverage)
status['input_snapshots']=[{'path':str(path),'size':path.stat().st_size,'mtime_ns':path.stat().st_mtime_ns}
    for root in field_sources.values() for path in [root/'member_values.csv',root/'crpss/crpss_cases.csv'] if path.is_file()]
(OUTPUT_DIR/'report_status.json').write_text(json.dumps(status,indent=2))
summary=skill.read_table(OUTPUT_DIR/'paired_summary.csv')
print(json.dumps(status,indent=2))
if len(summary):display(summary.loc[summary.event_group.eq('All')])
if not status['primary_complete']:
    print('Some frozen cases are not yet complete for all primary leads. Read input_audit.csv; resume 43 or finish 37/5d, then rerun here.')
print('Original verification results retained. No weather was retrieved.')
''','report'),
cell('code','''
# @title 5 · Download the saved comparison report and compact supporting tables
from zipfile import ZipFile,ZIP_DEFLATED
bundle=OUTPUT_DIR/'gefs_wn2_comparison_tables.zip'
with ZipFile(bundle,'w',ZIP_DEFLATED) as archive:
    for path in sorted(OUTPUT_DIR.iterdir()):
        if path.suffix in ('.csv','.json'):archive.write(path,path.name)
from google.colab import files
files.download(status['pdf'])
print('Supporting tables:',bundle)
print('Run Notebook 39 next; it adds an available, matching GEFS comparison to the compact discussion overview.')
''','download')]
notebook=dict(nbformat=4,nbformat_minor=5,metadata={'colab':{'name':TARGET.name,'provenance':[]},
    'kernelspec':{'name':'python3','display_name':'Python 3'},'language_info':{'name':'python','version':'3.12'}},cells=cells)
TARGET.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n');print(TARGET)
