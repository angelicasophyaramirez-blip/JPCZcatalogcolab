"""Build the standalone Colab notebook for JPCZ ensemble verification."""

import ast
import json
from pathlib import Path
import textwrap
from build_forecast_worker import worker_bootstrap_source

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/jpcz_catalog"
TARGET = ROOT / "notebooks/37_weathernext2_ensemble_verification.ipynb"


def cell(kind, source):
    source = textwrap.dedent(source).strip() + "\n"
    if kind == 'code': source = source.replace('from __future__ import annotations\n', '')
    result = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        ast.parse(source)
        result.update(execution_count=None, outputs=[])
        if source.startswith("# @title"):
            result["metadata"]["cellView"] = "form"
    return result


atlas = (PACKAGE / "weathernext_atlas.py").read_text().split("# --- Interactive browser ---", 1)[0]
verification = (PACKAGE / "ensemble_verification.py").read_text()
# Notebook 37 loads these functions in its preceding cell.
imports = next(node for node in ast.parse(verification).body
               if isinstance(node, ast.ImportFrom) and node.module == "weathernext_atlas")
verification = verification.replace(ast.get_source_segment(verification, imports), "", 1)
corp = (PACKAGE/'corp_reliability.py').read_text()
corp_imports=[ast.get_source_segment(corp,node) for node in ast.parse(corp).body
              if isinstance(node,ast.ImportFrom) and node.level]
for source in corp_imports:corp=corp.replace(source,'',1)
verification += '\n\n'+corp
for module in ('continuous_skill', 'climatology_reference'):
    embedded = (PACKAGE/f'{module}.py').read_text()
    for source in [ast.get_source_segment(embedded, node) for node in ast.parse(embedded).body
                   if isinstance(node, ast.ImportFrom) and node.level]:
        embedded = embedded.replace(source, '', 1)
    verification += '\n\n'+embedded
workflow = (PACKAGE/'verification_workflow.py').read_text()
relative_imports=[ast.get_source_segment(workflow,node) for node in ast.parse(workflow).body
                  if isinstance(node,ast.ImportFrom) and node.level]
for source in relative_imports:workflow=workflow.replace(source,'',1)
verification += '\n\n'+(PACKAGE/'verification_leads.py').read_text()
verification += '\n\n'+(PACKAGE/'forecast_comparison.py').read_text()
verification += '\n\n'+workflow
comparison = (PACKAGE/'event_group_reports.py').read_text()
for source in [ast.get_source_segment(comparison, node) for node in ast.parse(comparison).body
               if isinstance(node, ast.ImportFrom) and node.level]:
    comparison = comparison.replace(source, '', 1)
verification += '\n\n'+comparison
union = (PACKAGE/'spatial_union.py').read_text()
for source in [ast.get_source_segment(union, node) for node in ast.parse(union).body
               if isinstance(node, ast.ImportFrom) and node.level]:
    union = union.replace(source, '', 1)
verification += '\n\n'+union

cells = [
    cell("markdown", """
    # Notebook 37 · WeatherNext 2 JPCZ ensemble verification

    Compare **vortex-associated versus non-vortex-associated JPCZ events**, using **all 64
    WN2 members** and ERA5 at **1, 3, 5, 6, 7, 8, 9, and 10 days**, for **925-hPa signed horizontal
    divergence** and **500-hPa geopotential height (metres)**. Negative divergence indicates
    convergence. The observed event categories come
    from Notebook 35's existing completed vortex screen; unchecked cases remain **Unknown**.

    The **JPCZ polygon and coastal wedge are spatial averaging regions, not event types**.
    Each region is evaluated independently for each event category. Neither the detection
    shapes nor the existing scalar caches change. Combining overlapping polygon means
    cannot produce a valid union-area mean without returning to gridded fields.
    **Section 8** adds an optional true **Combined union** alongside both original
    regions. Its new checkpoints and reports live in `with_combined_union/`; the
    existing two-region files are retained.

    **Day-6 extension:** run all cells in order. The default
    `LOAD_SAVED_RESULTS_ONLY=False` resumes missing source values; it does not
    discard completed seven-lead checkpoints. New result tables are written under
    `lead_sets/days_1_3_5_6_7_8_9_10/`, preserving the old three- and seven-lead report folders.
    Union remains off. Section 5c resumes the matching historical-event ERA5 reference
    for each field, checking compatible saved targets before retrieving missing ones.
    Height needs its own reference; divergence values cannot supply height climatology.
    Day 6 is a real 144-hour forecast, never interpolated between days 5 and 7.
    Notebook 43 freezes the saved comparison cohort before this extension; section 3a
    can select that frozen case list while retaining exact saved verification times.
    The independent all-winter schedule remains off.

    **After retrieval:** set `LOAD_SAVED_RESULTS_ONLY=True` to redraw only saved
    tables. Section 5c also stays saved-only in that mode. To refresh original-region
    CRPSS after a restart, run setup through 3d, load the saved fields in 4–5, then 5c–5d.
    Section 9 can run independently after mounting Drive. It writes a compact
    primary PDF with ranks and CRPSS first; case CDF pages and other diagnostic
    visualizations are preserved separately. Notebook 39 joins saved physical
    peak figures, matching composites, group statistics and per-event CDFs.

    PV-source attribution (upper, interior, surface) remains in the separate piecewise-PV
    analysis described in the proposal. A vortex flag does not assign an upper-level
    forcing category. Existing physical composites and case figures can be reused; this
    update does not require a new composite or a new dynamical classifier.

    **Catalog** mode processes all selected events. **Pilot** mode processes one event and
    reports one ERA5 rank per region and configured lead. Each event contributes one rank per polygon and lead. Synced Drive
    checkpoints allow each completed ERA5 target and forecast lead to be reused after a
    runtime disconnect.

    The default batch verifies divergence and height separately. Height has no binary
    threshold: it gets ranks, CRPS, CRPSS and case CDFs, without reliability/Brier/ROC.
    Section 3a's `VERIFY_FIELDS` also accepts native
    **u/v components**, wind speed derived from them, geopotential, and geopotential height
    and **Ertel PV** at a chosen pressure level. Each selection keeps its own units, ranks and diagrams.
    Set `LOAD_SAVED_RESULTS_ONLY = True` after retrieval to rebuild reports from Drive
    tables. Section 5 collects the saved values into one Excel sheet without weather-field
    retrieval or recalculation.

    Run sections 1–5 in this notebook. Its archive reader and rank calculation are included
    below. Each helper cell prints a confirmation when it finishes.

    **CRPS** scores the full 64-member distribution of each polygon's continuous value
    against ERA5 at the same target. Lower is better; its units match the selected field.
    Section 5 exports case scores, lead-time summaries and plots from the saved values.
    **CRPSS** needs the independent climatological reference specified in the study plan;
    this notebook does not substitute the test events as their own climatology.

    The catalog is the same CSV Notebook 35 reads. Notebook 36 supplies the archive reader and
    onset timing rule. You can run this notebook directly using that CSV and your approved
    WeatherNext account. The plotting batches in Notebooks 35 and 36 are optional.

    **New winter events:** start with [Notebook 38 · update and search the catalog](https://colab.research.google.com/github/angelicasophyaramirez-blip/JPCZcatalogcolab/blob/codex/notebook36-weathernext2/notebooks/38_update_winter_catalog.ipynb).
    It extends the established Notebook 04/06 detector using frozen thresholds, then writes
    the same Drive CSV used here. Reload the catalog and rerun this notebook to update
    the ranks and reliability plots. Counts always come from that file; no 275-event limit.

    [WeatherNext 2 data and attribution](https://developers.google.com/earth-engine/datasets/catalog/projects_gcp-public-data-weathernext_assets_weathernext_2_0_0)
    · [Rank histogram method, Gneiting et al. (2007)](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jrssb.pdf)
    · [Interpretation and case selection, Hamill (2001)](https://doi.org/10.1175/1520-0493%282001%29129%3C0550%3AIORHFV%3E2.0.CO%3B2)
    """),
    cell("code", """
    # @title 1 · Install dependencies in a fresh CPU runtime
    import subprocess
    import sys

    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                    'numpy>=1.26,<2.4', 'pandas>=2.2,<3', 'xarray>=2026.4,<2027',
                    'zarr>=3.1,<4', 'gcsfs>=2025.3,<2027', 'dask[array]>=2025.1,<2027',
                    'matplotlib>=3.9,<3.11', 'xlsxwriter>=3.2,<4', 'pypdf>=5,<7'], check=True)
    """),
    cell("code", """
    # @title 2 · Connect Google Drive and authenticate for WeatherNext
    from google.colab import auth, drive

    drive.mount('/content/drive')
    auth.authenticate_user()
    import google.auth
    credentials, detected_project = google.auth.default(
        scopes=['https://www.googleapis.com/auth/cloud-platform'])
    print('Drive mounted and credentials acquired. Use the approved account for WN2.')
    """),
    cell("markdown", """
    ## 3 · Choose the cases

    The study dates match Notebook 36’s provisional 2023-onward window by default. The
    operational model’s training cutoff has not been verified. Pilot event **0** selects the
    first event in the study window. You can enter an event number that worked in Notebook 36
    instead. The inventory displayed below includes the numbers and timing offsets.

    The target is the nearest 00, 06, 12, or 18 UTC on the original onset’s UTC date, with
    ties going earlier. ERA5 is evaluated at that exact time. The catalog’s peak D12 is kept
    as context. If required by your Cloud account, enter your existing project ID.
    """),
    cell("code", """
    # @title 3a · Settings
    from pathlib import Path

    RUN_MODE = 'Catalog'  # @param ["Pilot", "Catalog"]
    PILOT_EVENT_NUMBER = 0  # @param {type:"integer"}
    PROJECT_ID = ''  # @param {type:"string"}
    DRIVE_ROOT = Path('/content/drive/MyDrive/JPCZcatalog_outputs')
    CATALOG_PATH = DRIVE_ROOT / 'jpcz_catalog_ndjf_merged_12h.csv'
    NOTEBOOK35_DIR = DRIVE_ROOT / 'imerg_manual_case_review'
    OUTPUT_DIR = DRIVE_ROOT / 'weathernext2_ensemble_verification'
    STUDY_START_UTC = '2023-01-01'  # @param {type:"date"}
    STUDY_END_UTC = ''  # @param {type:"string"} # Optional exclusive UTC date.
    ALLOW_ERA5T = True  # Use and label preliminary references; refresh them on every rerun.
    VERIFY_LEAD_DAYS = [1, 3, 5, 6, 7, 8, 9, 10]
    USE_FROZEN_COMPARISON = True  # Notebook 43 first: retain the reviewed cases, timing and categories.
    FROZEN_CASES_CSV = DRIVE_ROOT / 'forecast_model_comparison' / 'frozen_cases.csv'
    LOAD_SAVED_RESULTS_ONLY = False  # Resume missing inputs for either field. True = saved tables only.
    VERIFY_FIELDS = [
        {'field':'divergence', 'level':925, 'threshold':-2.0, 'direction':'less'},
        {'field':'height', 'level':500, 'threshold':None, 'direction':'less'},  # All 64 members; continuous scores in metres.
        # {'field':'ertel_pv', 'level':500, 'threshold':None, 'direction':'greater'},
    ]
    # Other supported fields: 'u', 'v', 'winds' (speed derived from u/v), 'geopotential', 'height', 'ertel_pv'.
    # PV uses temperature/u/v at three matching WN2 pressure levels; units PVU.
    # Choose a PV reliability threshold from the separate scientific analysis; None avoids inventing one.
    DISPLAY_EVENT_GROUPS = ['Vortex', 'Non-vortex']  # Optional: add 'All' or 'Unknown'. Both are always saved.
    # Each gets separate ranks, units, checkpoints, and plots. Add a threshold in that field's
    # displayed units before using reliability diagrams; None keeps continuous scores/ranks/CDFs only.
    RUN_OVERRIDES = {}
    """),
    cell("code", "# @title 3b · Load WeatherNext archive helpers (in this notebook)\n" + atlas
         + "\nprint('Archive helpers loaded. Continue to section 3c.')\n"),
    cell("code", "# @title 3c · Load rank and Excel helpers (in this notebook)\n" + verification
         + "\nprint('Verification helpers loaded. Continue to section 3d.')\n"),
    cell('code','# @title 3c2 · Load bounded forecast batch runtime\n'+worker_bootstrap_source()),
    cell("code", """
    # @title 3d · Preview the selected catalog
    from IPython.display import display

    if not callable(globals().get('read_catalog')) or not callable(globals().get('run_ensemble_verification')):
        raise RuntimeError(
            'Run sections 3b and 3c in this Notebook 37 runtime, then rerun section 3d. '
            'Each helper cell prints a confirmation when it finishes.')
    catalog, selection_report = read_catalog(
        CATALOG_PATH, NOTEBOOK35_DIR, STUDY_START_UTC, STUDY_END_UTC or None)
    if USE_FROZEN_COMPARISON:
        if not FROZEN_CASES_CSV.is_file():
            raise RuntimeError('Run Notebook 43 through its saved-cohort/timing cell first. '
                               'For a separate full current-catalog study, set USE_FROZEN_COMPARISON=False.')
        catalog = select_frozen_catalog(catalog, FROZEN_CASES_CSV)
    if catalog.empty:
        raise ValueError('The current catalog has no events in the configured study window.')
    if RUN_MODE not in ('Pilot', 'Catalog'):
        raise ValueError('Choose Pilot or Catalog.')
    if RUN_MODE == 'Pilot':
        selected = catalog.head(1) if PILOT_EVENT_NUMBER == 0 else catalog.loc[
            catalog.event_number.eq(PILOT_EVENT_NUMBER)]
        if selected.empty:
            raise ValueError('Pilot event not found in this study window. Pick a listed event number.')
        result_directory = OUTPUT_DIR / f'pilot_event_{int(selected.event_number.iloc[0]):04d}'
    else:
        selected = catalog
        result_directory = OUTPUT_DIR / 'catalog'
    LEAD_HOURS = configure_verification_leads(VERIFY_LEAD_DAYS, namespace=globals())
    legacy_result_directory = result_directory
    lead_set_name = 'days_' + '_'.join(map(str, VERIFY_LEAD_DAYS))
    result_directory = OUTPUT_DIR/'lead_sets'/lead_set_name/result_directory.name
    base_result_directory = result_directory
    print('Lead days:', VERIFY_LEAD_DAYS, '| original reports preserved at:', legacy_result_directory)
    archive = GoogleCloudArchive(credentials, PROJECT_ID or detected_project or '',
                                 overrides=RUN_OVERRIDES, lazy_indexing=True,
                                 input_cache_dir=DRIVE_ROOT / 'wn2_shared_inputs')
    print(f'{len(catalog)} events in the study window. {RUN_MODE} will process {len(selected)}.')
    print('Selected merged events by onset year:', catalog.groupby(catalog.event_start.dt.year).size().to_dict())
    print('Year counts are disjoint; a count after 2024 is already included in the count after 2022.')
    if RUN_MODE == 'Pilot':
        print('Pilot contributes ONE ERA5 rank to each histogram. Choose Catalog to aggregate all selected events.')
    print('Result folder:', result_directory)
    print('Observed event categories (not offshore/coastal categories):')
    display(catalog.assign(event_group=catalog.apply(event_verification_group, axis=1)).groupby('event_group').size().rename('selected_events').reset_index())
    display(catalog[['event_number', 'event_start', 'event_peak', 'target_valid_time',
                     'onset_offset_hours', 'vortex_plot_label']])
    """),
    cell("markdown", """
    ## 4 · Run the verification

    Both inputs use the same spherical divergence calculation with a two-grid-cell halo,
    and the same cosine-latitude weighting and polygon boundaries on their native grids.
    The fixed 925-hPa fields include any below-ground pressure-level values supplied by the
    datasets. The coastal wedge results should be interpreted with that in mind. The notebook
    reads WN2 members in source chunk groups and saves two means per member and lead.
    Optional Ertel PV uses the same dry hydrostatic diagnostic already available in
    Notebook 36, with matching three-pressure stencils for ERA5 and WN2. Four members
    are calculated at a time. This diagnostic is not piecewise PV inversion.
    Archive arrays use lazy indexing. The notebook selects the exact time, pressure level,
    and region before reading one wind component at a time, with limited read concurrency.

    Spatial averages use every finite grid cell inside each polygon with area weights.
    Negative divergence represents convergence. Positive and negative values retain their
    signs when averaged and ranked, so the resulting value measures the net convergence
    or divergence of the whole polygon.

    Each ERA5 rank is one plus the number of member values below ERA5, with seeded random
    tie-breaking. Rank 1 means ERA5 was at the most convergent end and rank 65 at the least
    convergent end. The exact out-of-range flags are recorded separately from the rank.

    The batch status records missing or failed inputs. Rerunning retries those inputs and
    reuses completed checkpoints. Cases with ERA5 and all configured forecast leads contribute
    to the matched histograms so that the lead comparison uses the same events.

    After a runtime restart, run sections 1–3 again before section 4. Wait for the
    confirmations from both helper cells, 3b and 3c, and the catalog preview in 3d.
    Completed checkpoints are stored in Drive.
    """),
    cell("code", """
    # @title 4 · Read the selected forecasts and calculate ranks
    missing_setup = []
    if not callable(globals().get('read_catalog')):
        missing_setup.append('3b · Load WeatherNext archive helpers')
    if not callable(globals().get('run_ensemble_verification')):
        missing_setup.append('3c · Load rank and Excel helpers')
    if any(name not in globals() for name in ('selected', 'archive', 'OUTPUT_DIR')):
        missing_setup.append('3d · Preview the selected catalog')
    if missing_setup:
        raise RuntimeError(
            'Notebook 37 setup is incomplete in this runtime. Run these cells in order, '
            'wait for each to finish, then rerun section 4.\\n' + '\\n'.join(missing_setup)
            + '\\nIf the runtime restarted, first rerun sections 1, 2, and 3a. '
            'Completed Drive checkpoints will be reused.')
    # Clear stale archive metadata/listings when retrying a newly published date.
    open_verification_era5.cache_clear()
    archive.clear()
    field_runs = run_verification_fields(selected, archive, OUTPUT_DIR, base_result_directory, VERIFY_FIELDS,
        saved_only=LOAD_SAVED_RESULTS_ONLY, job_runner=make_forecast_job_runner(archive), allow_era5t=ALLOW_ERA5T)
    for _run in field_runs:
        _run['settings'] = {**_run['settings'], 'catalog':str(CATALOG_PATH),
            'study_start_utc':STUDY_START_UTC, 'study_end_utc_exclusive':STUDY_END_UTC or None,
            'run_mode':RUN_MODE, 'selected_events':len(selected), 'lead_hours':list(LEAD_HOURS),
            'tie_seed':37, 'allow_era5t':ALLOW_ERA5T,
            'training_cutoff_status':'operational archive training cutoff unverified'}
    tables, calculation_settings = field_runs[0]['tables'], field_runs[0]['settings']
    result_directory = field_runs[0]['directory']
    display(tables['batch_status'][['event_number', 'lead_days', 'era5_status', 'wn2_status',
                                    'era5_error', 'wn2_error']])
    ranks = tables['case_ranks']
    complete_events = 0 if ranks.empty else ranks.loc[ranks.in_common_sample, 'review_key'].nunique()
    print(f'{len(selected)} selected events; {complete_events} complete events contribute to EACH histogram.')
    print(f'{len(selected) - complete_events} events lack at least one required input. Details appear in Batch status.')
    if not ranks.empty:
        columns = ['event_number', 'field', 'pressure_hpa', 'units', 'valid_time_utc',
                   'polygon', 'lead_days', 'member_count', 'era5_value', 'era5_rank', 'in_common_sample']
        display(ranks[[column for column in columns if column in ranks]])
    """),
    cell("markdown", """
    ## 5 · Save and inspect results

    The Excel workbook opens in Excel or Google Sheets. The same tables are available as
    CSVs. The plots save as PNG and PDF. Pilots and the catalog have separate result folders.

    **Case ranks** lists ERA5's value, exact rank, bin number, and ensemble minimum, mean,
    and maximum for each event, polygon, and lead. **Member values** retains each forecast
    value and native member ID. **ERA5 reference** retains the verifying values.
    **Ordered values** is a flat table with all 65 entries per verifiable case, sorted from
    lowest to highest selected-field value. **Ordered bins** presents the same
    numbers in five columns of 13 entries, with ERA5 explicitly labeled and highlighted.
    **Bin counts** gives each polygon/lead's event count in each numbered bin.
    The default values are signed divergence in 10⁻⁵ s⁻¹; other fields retain their labeled
    units. Exact rankings use full numerical precision.
    Ties retain the same reproducibly chosen ERA5 position as the graphs.

    **CRPS cases** and **CRPS summary** score the same complete all-lead cases, using all
    64 signed polygon-mean values. Scores retain the field's units; lower is better.
    The CRPS figure includes a table of sample size, mean, median, interquartile range
    and preliminary ERA5T count beneath the lead comparison. **Event accounting** lists
    every selected event, usable leads, inclusion status and complete retrieval errors.

    Both plot versions are exported. **65 ranks** shows all possible positions of ERA5
    within the ensemble. **5 groups** combines 13 consecutive ranks per bar for readability
    with a small event sample. Both use the same calculated ranks and the same set of
    complete events. The dashed line shows the expected counts for a uniform rank
    distribution. The counts in every panel sum to its displayed N.

    A single pilot event populates just one bar per panel. Catalog histograms describe
    cases selected around ERA5-detected JPCZ events.
    """),
    cell("code", """
    # @title 5 · Save field reports and collect all saved values into one Excel sheet
    from IPython.display import Image, display
    RANK_DISPLAY = '5 groups'  # @param ["65 ranks", "5 groups"]
    export_field_reports(field_runs, selection_report)
    combined_values, comparison_workbook = consolidate_saved_verification(
        saved_verification_sources(base_result_directory),
        OUTPUT_DIR / 'comparison' if RUN_MODE == 'Catalog' else base_result_directory / 'comparison')
    print('One-sheet comparison:', comparison_workbook)
    print('Rows collected from saved ordered/member/reference CSVs; no weather fields recalculated.')
    comparison_folders = export_event_group_comparisons(field_runs, selected, n_bins=5)
    for _folder in comparison_folders:
        print('Observed-category comparison:', _folder)
        display(pd.read_csv(_folder/'event_category_counts.csv'))
        for _stem in ('rank_comparison_5groups', 'crps_comparison'):
            if (_folder/(_stem+'.png')).is_file(): display_saved_verification_image(_folder/(_stem+'.png'), max_width=1200)
    if RANK_DISPLAY == '65 ranks':
        preview = result_directory / 'rank_histograms_65ranks.png'
        if preview.is_file(): display_saved_verification_image(preview)
    """),
    cell("markdown", """
    ## 5b · Every event's CRPS, from saved scores

    CRPS is calculated **per event, polygon and lead**, using all 64 members. One event
    contributes one score per polygon and configured lead (16 for two regions and eight leads). Section 5's boxes summarize all
    event scores; the orange line is their median, and the teal line is their mean.
    Those boxes are neither ensemble spread nor confidence intervals on the mean.

    This cell reads `crps_cases.csv`, labels every event in an overview, and saves a
    separate PNG/PDF/CSV for each event plus **one combined PDF with one event per page**.
    `one_row_per_event.csv` and `all_event_scores.xlsx` put the configured lead/region CRPS values on one row.
    A single-event figure uses its saved scores, without an across-event boxplot.
    No weather fields or member-level CRPS are recalculated. Repeated runs reuse each
    unchanged event figure. All exports stay in each field's `case_scores/` folder.
    """),
    cell("code", """
    # @title 5b · Display and export CRPS for every saved event
    EVENT_CRPS_DISPLAY = 'All events'  # @param ["All events", "Overview only", "One event"]
    CRPS_EVENT_NUMBER = 0  # @param {type:"integer"} # 0 = first saved event.
    for _run in field_runs:
        _score_path = Path(_run['directory'])/'crps_cases.csv'
        if not _score_path.is_file(): raise FileNotFoundError('Run section 5 to save CRPS first: '+str(_score_path))
        _event_scores = pd.read_csv(_score_path, float_precision='round_trip')
        _case_dir = Path(_run['directory'])/'case_scores'
        _case_index, _case_wide = export_event_crps_reports(_event_scores, _case_dir)
        print(_run['id'], ':', len(_case_index), 'events;', len(_event_scores), 'saved CRPS values')
        print('Combined PDF:', _case_dir/'all_events_crps.pdf')
        print('One Excel row per event:', _case_dir/'all_event_scores.xlsx')
        display_saved_verification_image(_case_dir/'all_events_crps_overview.png', max_width=1100)
        display(_case_wide.drop(columns='review_key'))
        _show = _case_index if EVENT_CRPS_DISPLAY == 'All events' else _case_index.iloc[:0]
        if EVENT_CRPS_DISPLAY == 'One event':
            _show = _case_index.head(1) if CRPS_EVENT_NUMBER == 0 else _case_index.loc[_case_index.event_number.eq(CRPS_EVENT_NUMBER)]
            if _show.empty: print('That event is not in this saved common sample.')
        for _case in _show.itertuples(): display_saved_verification_image(Path(_case.event_png), max_width=1000)
    """),
    cell("markdown", """
    ## 5c · Independent ERA5 climatology for CRPSS

    **What does reference mean?** It is a forecast based on past JPCZ conditions:
    "Without knowing this new case, predict the range seen in historical JPCZ events."
    The current reference contains **229 events in 2000–2021**, one onset-aligned ERA5
    value per event and region. These equally weighted values form a distribution;
    they are not reduced to a single mean, and are not matched separately by month
    or vortex category. WN2 and this climatological forecast are each scored against
    the **same new case's ERA5 value**. CRPSS measures the reduction in their mean
    CRPS errors. This is historical-event climatology, not all winter weather.

    Freeze the reference definition before evaluating skill. **Historical JPCZ cases**
    uses one exact onset-aligned ERA5 target per historical merged event in 2000–2021;
    this compares performance within an event-selected sample. **All winter conditions**
    uses every 6-hourly NDJF target and answers a broader climatological comparison.
    Both use a pooled empirical distribution, equal target weights, and the identical
    field, pressure level, polygons, units and divergence calculation as verification.
    The reference period must finish before the earliest evaluated forecast initialization.
    This does not establish independence of WN2's own training data; checkpoint provenance
    remains a separate requirement.

    With `LOAD_SAVED_RESULTS_ONLY=False`, this resumes each field's missing historical
    reference targets. Compatible saved reference folders and exact target checkpoints
    are checked first. Set `BUILD_MISSING_REFERENCE=False` for a preview without retrieval.
    This retrieves **ERA5 only**, one target in a bounded worker, and saves each
    completed result immediately. WN2 inputs, event scores and forecast checkpoints stay
    unchanged. Completed targets are skipped on restart; failures are listed explicitly.
    `REFERENCE_CASES_PER_RUN = None` processes all remaining targets. All-winter sampling
    has substantially more targets than the historical-event reference.
    """),
    cell("code", """
    # @title 5c · Preview or resume the independent ERA5 reference
    CLIMATOLOGY_KIND = 'Historical JPCZ cases'  # @param ["Historical JPCZ cases", "All winter conditions"]
    REFERENCE_START_UTC = '2000-01-01'  # @param {type:"date"}
    REFERENCE_END_UTC = '2022-01-01'  # @param {type:"date"} # Exclusive: covers through 2021.
    BUILD_MISSING_REFERENCE = not LOAD_SAVED_RESULTS_ONLY  # False = cache check only; True = resume missing ERA5 targets.
    REFERENCE_CASES_PER_RUN = None  # All remaining targets; use 25 to pause after a smaller resumable batch.
    _reference_schedule = climatology_schedule(CATALOG_PATH, kind=CLIMATOLOGY_KIND,
        start=REFERENCE_START_UTC, end=REFERENCE_END_UTC)
    climatology_folders = {}
    for _run in field_runs:
        _definition, _signature = climatology_definition(_reference_schedule, _run['settings'],
            kind=CLIMATOLOGY_KIND, start=REFERENCE_START_UTC, end=REFERENCE_END_UTC)
        _scores = pd.read_csv(Path(_run['directory'])/'crps_cases.csv', float_precision='round_trip')
        if pd.Timestamp(_definition['end_utc_exclusive']) > pd.to_datetime(_scores.init_time_utc, utc=True).min():
            raise ValueError('Reference period overlaps evaluated forecast initializations. Choose an earlier reference end.')
        _folder = OUTPUT_DIR/'climatology'/(_run['id']+'_'+_signature)
        climatology_folders[_run['id']] = _folder
        _reusable, _reuse_audit = compatible_reference_folders(OUTPUT_DIR, _definition)
        _folder.mkdir(parents=True, exist_ok=True)
        _reuse_audit.to_csv(_folder/'drive_reference_reuse_audit.csv', index=False)
        _shared_signature = hashlib.sha256(json.dumps(_run['settings'], sort_keys=True).encode()).hexdigest()[:16]
        print(_run['id'], ':', len(_reference_schedule), 'frozen reference targets;', _folder)
        _reference_status = build_saved_climatology(_reference_schedule, _folder, _definition, _run['spec'],
            job_runner=make_forecast_job_runner(archive) if BUILD_MISSING_REFERENCE else None,
            download_missing=BUILD_MISSING_REFERENCE, limit=REFERENCE_CASES_PER_RUN,
            shared_reference_cache=OUTPUT_DIR/'checkpoints'/_shared_signature,
            reusable_reference_folders=_reusable)
        print('Status:', _reference_status['completed_targets'], '/', _reference_status['expected_targets'])
    """),
    cell("markdown", """
    ## 5d · CRPSS from paired saved model/reference scores

    **CRPSS (%) = 100 × [1 − mean(model CRPS) / mean(reference CRPS)].** The same
    complete events enter both means, separately for each polygon and lead. Positive
    means improvement over this reference; zero means equal scores; negative means worse.
    Do not average individual-event skill ratios. Per-event CSVs retain both CRPS values
    and their difference (reference minus model; positive means improvement).

    Until the complete frozen climatology is saved, status is **reference not prepared**
    or **incomplete**, and no numerical CRPSS is reported. A zero mean reference CRPS
    makes skill undefined, not zero. This cell does no weather retrieval.
    [ECMWF's CRPSS definition](https://www.ecmwf.int/en/newsletter/153/meteorology/25-years-ensemble-forecasting-ecmwf)
    """),
    cell("code", """
    # @title 5d · Calculate CRPSS from the completed saved reference
    if 'climatology_folders' not in globals(): raise RuntimeError('Run the section 5c preview to select the reference folder first.')
    for _run in field_runs:
        _scores = pd.read_csv(Path(_run['directory'])/'crps_cases.csv', float_precision='round_trip')
        for _group in ('All', 'Vortex', 'Non-vortex', 'Unknown'):
            _skill_dir = Path(_run['directory'])/'crpss'
            if _group != 'All': _skill_dir = _skill_dir/_group.lower().replace('-', '_')
            _skill_status, _paired_scores, _skill_summary = export_crpss_report(_scores,
                climatology_folders[_run['id']], _skill_dir, _run['settings'], group=_group)
            print(_run['id'], _group, ':', _skill_status)
            if _skill_summary is not None:
                display(_skill_summary)
                if _group in globals().get('DISPLAY_EVENT_GROUPS', ['Vortex', 'Non-vortex']):
                    display_saved_verification_image(_skill_dir/'crpss_summary.png', max_width=1100)
                _paired_index, _ = export_event_crps_reports(_paired_scores, _skill_dir/'case_scores')
            print('CRPSS outputs:', _skill_dir)
    """),
    cell("markdown", """
    ## 6 · Reliability diagrams and vortex strata

    For each polygon and lead, forecast probability is the fraction of the **64 members**
    whose instantaneous polygon-mean value meets the field's configured strict `less` or
    `greater` criterion. The default is **925-hPa divergence below −2 × 10⁻⁵ s⁻¹**.
    ERA5 supplies a binary crossing/non-crossing at the same valid time. Section 3a sets
    each field's threshold in its displayed units; `None` skips its reliability plots.
    This is an **editable exploratory snapshot criterion**.
    Choose it before evaluating the forecast sample. It is **not** the catalog's hourly
    trailing-D12 threshold, and these probabilities are not probabilities of the complete
    JPCZ detector event or vortex occurrence. Testing a six-hourly approximation to D12
    remains a separate scientific step.

    These first diagrams use the **ERA5-event-conditioned sample**, the same complete
    all-lead cases as the rank histograms. They describe convergence calibration among
    selected events, not winter-wide occurrence calibration. Section 7 supplies the
    independent winter schedule including non-events for broader assessment.

    **Default: five fixed probability bins**, displayed separately for Vortex and Non-vortex.
    The side-by-side comparisons in `event_group_comparison/` include the counts underlying
    each point. Binning does not increase the number of independent events. All and Unknown
    remain separate saved outputs. Change `DISPLAY_EVENT_GROUPS` to preview other groups.

    **Optional CORP reliability.** Following [Dimitriadis, Gneiting and Jordan (2021)](https://www.pnas.org/doi/10.1073/pnas.2016191118),
    weighted isotonic regression/PAV pools adjacent forecast values automatically while
    constraining estimated crossing frequency to be nondecreasing. The x-axis retains
    original WN2 probabilities; the y-axis is the fitted conditional ERA5 frequency.
    With 64 members, probabilities are discrete multiples of 1/64. Plot dots at the
    observed probability values and connect them as in the paper's discrete setting.

    CORP saves under each stratum's `corp/` subfolder. Fixed-bin diagrams remain alongside
    it for comparison; choose **CORP** below to display it. A repeated fitted frequency
    can result from PAV pooling; it is not necessarily the raw frequency at each original
    probability value. Original forecasts,
    original Brier scores, CRPS and rank histograms are unchanged. CORP's fitted values
    are an **in-sample diagnostic**, not validated replacement forecasts.

    The table reports case count, distinct probabilities/PAV pools, observed frequency,
    original Brier score, **MCB** (miscalibration), **DSC** (discrimination), and **UNC**
    (uncertainty), with the identity **BS = MCB − DSC + UNC**. MCB smaller and DSC larger
    are favorable; UNC describes the selected outcomes, not model quality.

    Bands default off. Optional **90% pointwise consistency bands** use calibration-null
    resampling and require explicitly assuming independent/exchangeable cases. They are
    not confidence bands or simultaneous coverage. The paper cautions about dependent
    cases and cites rank-histogram work under serial dependence (reference 41).

    Fixed probability bins include 0 and 1; empty bins remain in the saved tables but
    are not plotted as zero occurrence. Each diagram has percent axes and a statistics
    table underneath: usable events, observed crossings/frequency, mean forecast probability,
    Brier score and populated bins. Forecast counts save in a separate companion figure.
    Wilson 95% intervals remain in the CSVs; the default curve hides them for clarity.
    They are pointwise descriptive intervals and do not model serial dependence.

    **Read the curve:** the diagonal is perfect reliability. Above it, estimated crossings
    were more frequent than forecast; below it, less frequent. CORP uses a fitted frequency
    at each distinct probability; the companion view uses fixed probability bins.
    [ECMWF's reliability-diagram explanation](https://confluence.ecmwf.int/spaces/FUG/pages/673551875/Section%2B12.B%2BStatistical%2BConcepts%2B-%2BProbabilistic%2BData)

    Separate All / Vortex / Non-vortex / Unknown outputs use Notebook 35's completed
    screen status. Unchecked or failed screens never enter the Non-vortex stratum.
    Changed review labels update the strata without redownloading the forecasts.
    """),
    cell("code", """
    # @title 6 · Refresh reliability and group ranks from saved scalar values
    SNAPSHOT_THRESHOLD_1E5 = -2.0  # Legacy single-field fallback; VERIFY_FIELDS sets each current field's threshold.
    PROBABILITY_BINS = 5  # Fixed 20-percentage-point bins; use 10 for a finer, sparser diagram.
    RELIABILITY_METHOD = 'Fixed bins'  # @param ["Fixed bins", "CORP"]
    CORP_CONSISTENCY_BANDS = False  # Requires the independent/exchangeable-case assumption below.
    ASSUME_EXCHANGEABLE_CASES = False  # Keep False for the current clustered winter sample.
    SHOW_FORECAST_COUNTS = False  # Always saved separately; True also displays the count figure.
    _report_runs = globals().get('field_runs', [dict(tables=tables, directory=result_directory,
        config=dict(threshold=SNAPSHOT_THRESHOLD_1E5, direction='less'), id='divergence_925hpa')])
    reliability_folders = export_field_reliability(_report_runs, n_bins=PROBABILITY_BINS, method=RELIABILITY_METHOD,
        consistency_bands=CORP_CONSISTENCY_BANDS, assume_exchangeable=ASSUME_EXCHANGEABLE_CASES)
    from IPython.display import Image, display
    for _folder in reliability_folders:
        _group_slug = _folder.parent.name if _folder.name == 'corp' else _folder.name
        _display_slugs = [g.lower().replace('-', '_') for g in globals().get('DISPLAY_EVENT_GROUPS', ['Vortex', 'Non-vortex'])]
        if _group_slug in _display_slugs:
            for _polygon in ('jpcz_polygon','coastal_wedge'):
                for _lead in LEAD_HOURS:
                    _prefix = 'corp' if _folder.name == 'corp' else 'reliability'
                    _image = _folder / f'{_prefix}_{_polygon}_lead{_lead//24:02d}d.png'
                    if _image.is_file(): display_saved_verification_image(_image, max_width=1000)
            _summary = _folder / ('corp_summary.csv' if _folder.name == 'corp' else 'reliability_summary.csv')
            if _summary.is_file():
                _statistics = pd.read_csv(_summary)
                _columns = ['polygon','lead_days','cases','brier_score','miscalibration_mcb','discrimination_dsc','uncertainty_unc']
                display(_statistics[[c for c in _columns if c in _statistics]].rename(columns={
                    'polygon':'Region','lead_days':'Lead (days)','cases':'Events','brier_score':'Brier score',
                    'miscalibration_mcb':'MCB','discrimination_dsc':'DSC','uncertainty_unc':'UNC'}))
            _counts = _folder / ('corp_forecast_counts.png' if _folder.name == 'corp' else 'forecast_probability_counts.png')
            if SHOW_FORECAST_COUNTS and _counts.is_file(): display_saved_verification_image(_counts)
    print('Side-by-side category figures and bin counts:')
    for _run in _report_runs:
        _comparison = Path(_run['directory'])/'event_group_comparison'
        print(_comparison)
        for _polygon in ('jpcz_polygon', 'coastal_wedge'):
            _image = _comparison/f'reliability_comparison_{_polygon}_lead01d.png'
            if _image.is_file(): display_saved_verification_image(_image, max_width=1200)
    """),
    cell("markdown", """
    ## 7 · Scheduled winter reliability, including non-events

    This optional retrieval uses a regular UTC schedule fixed independently of observed
    events. Both threshold crossings and non-crossings are retained; missing reference or
    forecast inputs are marked failed/pending rather than coded as zero. Set the **exclusive**
    end to extend the winter sample. By default there is one target per day at 00 UTC in
    November–February; choose 6 or 12 hours for a denser schedule. Do not select only dates
    with catalog events or select dates according to forecast probabilities.

    This can require substantial WN2 reads: every target uses all members at all configured leads.
    The preview is free of field downloads; set RUN_SCHEDULED_RELIABILITY to True to retrieve.
    It shares compact wind-derived checkpoints with the catalog run, but saves its own
    probabilities, counts, settings, and status table. Its sample contains no event-derived
    vortex strata. Training overlap and missing-case selection still limit interpretation.

    To extend, rerun this cell with the same start and later end. Failed dates retry;
    completed WN2 targets/leads reuse their checkpoints. ERA5T targets refresh until final.
    A November 19 target requests initializations on November 18, 14, and 9 at the same UTC
    hour for every configured lead. Exact WN2 availability is checked on each request;
    the workflow never substitutes a later run or another model.
    """),
    cell("code", """
    # @title 7 · Preview or run the outcome-independent winter schedule
    RUN_SCHEDULED_RELIABILITY = False  # @param {type:"boolean"}
    SCHEDULE_START_UTC = '2026-11-01'  # @param {type:"date"}
    SCHEDULE_END_UTC = '2027-03-01'  # @param {type:"date"} # Exclusive; future times stay pending.
    SCHEDULE_INTERVAL_HOURS = 24  # @param [6, 12, 24] {type:"raw"}
    # The independent schedule uses the first configured field and its own threshold.
    _schedule_field = verification_field_configs(VERIFY_FIELDS)[0]
    _schedule_threshold = _schedule_field['config'].get('threshold')
    scheduled = scheduled_verification_catalog(
        SCHEDULE_START_UTC, SCHEDULE_END_UTC, interval_hours=SCHEDULE_INTERVAL_HOURS)
    print(f'{len(scheduled)} winter targets; {len(scheduled)*len(LEAD_HOURS)} forecast requests.')
    display(scheduled[['event_number', 'target_valid_time']])
    if RUN_SCHEDULED_RELIABILITY:
        if _schedule_threshold is None:
            raise ValueError('Choose a reliability threshold for the scheduled field before retrieving data.')
        # Future schedule entries remain visible in the preview, but are not downloaded.
        due = scheduled.loc[scheduled.target_valid_time.le(pd.Timestamp.now(tz='UTC').tz_localize(None))]
        if due.empty:
            raise ValueError('No schedule targets are due yet.')
        open_verification_era5.cache_clear()
        archive.clear()
        scheduled_tables, scheduled_settings = run_ensemble_verification(
            due, archive, OUTPUT_DIR, allow_era5t=ALLOW_ERA5T, spec=_schedule_field['spec'],
            job_runner=make_forecast_job_runner(archive))
        schedule_dir = OUTPUT_DIR / 'scheduled_winter' / _schedule_field['id']
        schedule_dir.mkdir(parents=True, exist_ok=True)
        for name, frame in scheduled_tables.items():
            frame.to_csv(schedule_dir / f'{name}.csv', index=False)
        schedule_settings = {**scheduled_settings, 'start': SCHEDULE_START_UTC,
            'end_exclusive': SCHEDULE_END_UTC, 'interval_hours': SCHEDULE_INTERVAL_HOURS,
            'due_targets': len(due), 'future_targets': len(scheduled)-len(due), 'allow_era5t': ALLOW_ERA5T}
        atomic_json_file(schedule_dir / 'schedule_settings.json', schedule_settings)
        scheduled_probabilities, scheduled_bins = export_reliability(
            scheduled_tables, schedule_dir, {region:float(_schedule_threshold) for region in POLYGONS},
            sample='scheduled_winter', n_bins=PROBABILITY_BINS,
            direction=_schedule_field['config'].get('direction','less'))
        display(scheduled_tables['batch_status'])
        verified = scheduled_probabilities.review_key.nunique() if not scheduled_probabilities.empty else 0
        print(f'{verified}/{len(due)} due targets verified at all leads; {len(scheduled)-len(due)} future targets.')
        if not scheduled_probabilities.empty:
            figure = plot_reliability_diagrams(scheduled_probabilities, n_bins=PROBABILITY_BINS)
            display(figure)
            plt.close(figure)
    """),
    cell('markdown', '''
    ## 8 · Optional third view: combined union of the two original regions

    Keep the JPCZ polygon and coastal wedge and add their **spatial union**. Each
    native-grid cell contributes once, including cells in the overlap. This is
    not the whole map rectangle and not the average of two overlapping means.
    ERA5 and every WN2 member use the same union mask and cosine-latitude weights.

    The union is another spatial view of the **same events**; it does not increase
    the independent sample size. All / Vortex / Non-vortex / Unknown comparisons
    are retained. Larger-area averaging can cancel opposing signs and hide a
    displacement within the union. A smaller CRPS is not automatically a better
    coastal forecast; compare it alongside both original regions.

    **Union is off by default**, independently of `LOAD_SAVED_RESULTS_ONLY`.
    `RUN_COMBINED_UNION=False` skips this stage entirely, including union calculations
    and spatial-data retrieval. To resume later, explicitly set it True; also set
    `BUILD_COMBINED_UNION=True` only when calculating missing union means is intended.
    Existing union outputs and checkpoints stay saved. Neither switch is enabled
    by running the original two-region batch.

    The original two-region scalar means cannot reconstruct the union. This stage
    reuses matching regional WN2 input caches; only missing source inputs are read.
    ERA5 target snapshots may need retrieval because the earlier reference cache
    contains scalar means, not their gridded fields. The bounded workers and
    per-member-group checkpoints remain active. No old result folder is overwritten.

    Reliability uses the same prespecified exploratory field threshold as
    `VERIFY_FIELDS` (default divergence < −2 × 10⁻⁵ s⁻¹), applied separately to the
    new union. It is not tuned to these results or a validated full-JPCZ detector.
    CRPSS requires the separate matching three-region reference in 8b below.
    '''),
    cell('code', '''
    # @title 8a · Preview, calculate, or reopen the combined-area comparison
    import matplotlib.pyplot as plt
    RUN_COMBINED_UNION = False  # Off: no union calculations, exports, or spatial-data retrieval.
    BUILD_COMBINED_UNION = False  # Explicit opt-in to calculate missing union means when RUN is True.
    COMBINED_EVENT_LIMIT = None  # All selected events; completed checkpoints resume. Use 2 for a small trial.
    COMBINED_PROBABILITY_BINS = 5
    if not RUN_COMBINED_UNION:
        union_field_runs = []
        print('Combined union is off. No union calculations or spatial-data retrieval. Continue to section 9 after original-region CRPSS.')
    else:
        if any(name not in globals() for name in ('selected', 'archive', 'VERIFY_FIELDS', 'base_result_directory')):
            raise RuntimeError('Run sections 1–3 of this updated notebook first. The original batch need not be rerun.')
        _footprint, _geometry = plot_union_footprint()
        display(_footprint)
        plt.close(_footprint)
        print('Geometry preview:', _geometry)
        union_field_runs, union_selected, union_trial = run_union_comparison(
            selected, archive, OUTPUT_DIR, base_result_directory, VERIFY_FIELDS,
            build_missing=BUILD_COMBINED_UNION, limit=COMBINED_EVENT_LIMIT,
            job_runner=make_forecast_job_runner(archive) if BUILD_COMBINED_UNION else None,
            allow_era5t=ALLOW_ERA5T)
        union_report_folders = export_union_comparison(union_field_runs, union_selected,
            n_bins=COMBINED_PROBABILITY_BINS, method='Fixed bins')
        for _run, _folder in zip(union_field_runs, union_report_folders):
            print('NEW three-region reports:', _run['directory'])
            display(pd.read_csv(_folder/'event_category_counts.csv'))
            for _stem in ('rank_comparison_5groups', 'crps_comparison'):
                if (_folder/(_stem+'.png')).is_file():
                    display_saved_verification_image(_folder/(_stem+'.png'), max_width=1250)
            for _lead in LEAD_HOURS:
                _image = _folder/f'reliability_comparison_combined_union_lead{_lead//24:02d}d.png'
                if _image.is_file(): display_saved_verification_image(_image, max_width=1100)
            print('Original two-region reports remain at:', base_result_directory)
        if not union_field_runs:
            print('Preview only. Set BUILD_COMBINED_UNION=True above to calculate the combined-area batch.')
    '''),
    cell('markdown', '''
    ### 8b · Saved union climatology and CRPSS (run directly after setup)

    Old reference polygon means cannot supply a union reference. This cell keeps
    the same frozen reference dates but uses a **new three-region reference folder**.
    This cell is **off by default** (`RUN_COMBINED_CRPSS=False`). When explicitly
    enabled, it defaults to **saved results only**. It checks existing compatible
    reference folders and target checkpoints, assembles their saved values, and
    calculates CRPSS if the frozen reference is complete. If it is incomplete, it
    lists the pending dates and stops at a readiness report. **No ERA5/WN2 downloads
    or weather jobs run with the default settings.**
    After a runtime restart, run setup **1–3 through 3d**, then this cell directly.
    It automatically reopens the union scalar tables, so 4–7 and 8a can be skipped.
    Only set `BUILD_COMBINED_REFERENCE = True` when intentionally retrieving missing
    historical ERA5 targets. Set `RUN_COMBINED_CRPSS = False` to skip the section.
    A missing union reference is expected until it is built; it does not mean the
    original reference was lost. The earlier two-region scalar means cannot recover
    the overlap correction; missing union targets require historical ERA5 grids.
    No WN2 fields are
    retrieved here. After the reference is complete, CRPSS is reported for all three
    regions and each observed category, using a ratio of mean paired case scores.
    Until then, reference readiness is shown explicitly; no substitute skill value
    is calculated from the old two-region reference or from the test events.
    '''),
    cell('code', '''
    # @title 8b · Saved-only union reference and CRPSS
    RUN_COMBINED_CRPSS = False  # Off: skip union reference work and CRPSS; original regions remain in 5c-5d.
    BUILD_COMBINED_REFERENCE = False  # Saved-only default. True explicitly retrieves missing historical ERA5 targets.
    COMBINED_REFERENCE_CASES_PER_RUN = None  # Used only when the build switch is explicitly True.
    UNION_CLIMATOLOGY_KIND = globals().get('CLIMATOLOGY_KIND', 'Historical JPCZ cases')
    UNION_REFERENCE_START_UTC = globals().get('REFERENCE_START_UTC', '2000-01-01')
    UNION_REFERENCE_END_UTC = globals().get('REFERENCE_END_UTC', '2022-01-01')
    if not RUN_COMBINED_CRPSS:
        print('Optional union CRPSS skipped. The combined-area results are in 8a. '
              'Your original climatology and CRPSS remain in sections 5c–5d. '
              'Enable RUN_COMBINED_CRPSS only when ready for the separate union reference.')
    else:
        if not globals().get('union_field_runs'):
            if any(name not in globals() for name in ('selected', 'archive', 'VERIFY_FIELDS', 'base_result_directory')):
                raise RuntimeError('After a runtime restart, run setup sections 1–3, then this cell. Sections 4–7 and 8a are not required.')
            union_field_runs, union_selected, union_trial = run_union_comparison(
                selected, archive, OUTPUT_DIR, base_result_directory, VERIFY_FIELDS,
                build_missing=False, limit=None)
            if not union_field_runs:
                raise RuntimeError('No saved union tables found. Run 8a first to calculate the missing combined-area results.')
        _union_schedule = climatology_schedule(CATALOG_PATH, kind=UNION_CLIMATOLOGY_KIND,
            start=UNION_REFERENCE_START_UTC, end=UNION_REFERENCE_END_UTC)
        for _run in union_field_runs:
            _scores = pd.read_csv(Path(_run['directory'])/'crps_cases.csv', float_precision='round_trip')
            if _scores.empty:
                print(_run['id'], ': no complete union cases yet.'); continue
            _definition, _signature = climatology_definition(_union_schedule, _run['settings'],
                kind=UNION_CLIMATOLOGY_KIND, start=UNION_REFERENCE_START_UTC, end=UNION_REFERENCE_END_UTC)
            if pd.Timestamp(_definition['end_utc_exclusive']) > pd.to_datetime(_scores.init_time_utc, utc=True).min():
                raise ValueError('Union reference overlaps forecast initializations; choose an earlier end.')
            _reference_dir = OUTPUT_DIR/'climatology'/(_run['id']+'_with_union_'+_signature)
            _reusable, _reuse_audit = compatible_reference_folders(OUTPUT_DIR, _definition)
            print('Existing Drive reference folders checked before retrieval:')
            display(_reuse_audit)
            _reference_dir.mkdir(parents=True, exist_ok=True)
            _reuse_audit.to_csv(_reference_dir/'drive_reference_reuse_audit.csv', index=False)
            _union_identity = checkpoint_identity(archive, _run['spec'], include_union=True)
            _union_cache_signature = hashlib.sha256(json.dumps(_union_identity, sort_keys=True).encode()).hexdigest()[:16]
            _status = build_saved_climatology(_union_schedule, _reference_dir, _definition, _run['spec'],
                job_runner=make_forecast_job_runner(archive) if BUILD_COMBINED_REFERENCE else None,
                download_missing=BUILD_COMBINED_REFERENCE, limit=COMBINED_REFERENCE_CASES_PER_RUN,
                shared_reference_cache=OUTPUT_DIR/'checkpoints'/_union_cache_signature,
                reusable_reference_folders=_reusable)
            print('Union reference:', _status['completed_targets'], '/', _status['expected_targets'], _reference_dir)
            if not _status['complete']:
                print('Matching union reference is incomplete. CRPSS is unavailable until the frozen reference is complete.')
                print('Saved-only mode: no missing weather data were requested.' if not BUILD_COMBINED_REFERENCE
                      else 'Rerun this cell to retry missing or failed reference targets.')
                _pending = pd.read_csv(_reference_dir/'reference_status.csv')
                display(_pending.loc[~_pending.status.isin(['cached', 'computed']),
                    ['valid_time_utc', 'status', 'error']])
            for _group in ('All', 'Vortex', 'Non-vortex', 'Unknown'):
                _skill_dir = Path(_run['directory'])/'crpss'
                if _group != 'All': _skill_dir = _skill_dir/_group.lower().replace('-', '_')
                _skill_status, _pairs, _summary = export_crpss_report(_scores, _reference_dir,
                    _skill_dir, _run['settings'], group=_group)
                print(_group, ':', _skill_status['status'])
                if _summary is not None:
                    display(_summary)
                    if _group in globals().get('DISPLAY_EVENT_GROUPS', ['Vortex', 'Non-vortex']):
                        display_saved_verification_image(_skill_dir/'crpss_summary.png', max_width=1250)
    '''),
    cell('markdown', '''
    ## 9 · Collective assessment, event CRPS CDFs and saved-figure collection

    The **first page** combines vortex/non-vortex results across regions and leads.
    Detail pages put ranks, fixed-bin reliability, empirical ROC/AUC, Brier score,
    CRPS and available CRPSS together. Counts and leave-one-winter-out sensitivity
    ranges are shown; the ranges are **not confidence intervals** or significance tests.
    AUC is unavailable when only one outcome class is present. Reliability and ROC
    describe the saved divergence-threshold crossings among selected JPCZ cases.

    A separate event/region PDF shows the configured lead times, wrapping them into rows: the **64-member
    empirical CDF**, **ERA5 step CDF**, and the **squared CDF-gap integral** equal to
    CRPS. Ordinary CDF-gap area is not labelled CRPS. Saved reference case scores
    are shown where available. Unchanged event pages are reused on later runs.

    This uses saved scalar CSVs only. It derives summary statistics/CDF illustrations,
    and collects existing original/union plots, including any saved CORP views.
    It makes a **primary bookmarked PDF**, a separate **additional diagnostics PDF**,
    a separate event CDF PDF, and a **ZIP of PNG/PDF/CSV/Excel/settings**
    and page indexes. **No ERA5/WN2 data are retrieved or weather fields recalculated.**
    If 8b has not finished, its missing figures are simply absent; rerun this cell
    after 8b finishes to update the collection. The index records unreadable PDFs.

    After a disconnect, this cell needs only Drive to be mounted. The default source
    is the Catalog result folder. Individual event-score pages are excluded by
    default to avoid duplicating the older per-event score-line plots. The new CRPS
    CDF illustrations are included by default; their own index identifies each page.
    Use the download buttons below the output. Section **9a** downloads an existing
    report directly after a reconnect without rebuilding the collection.
    '''),
    cell('code', '# @title 9 · Collective assessment and saved results download\n'
         + "import importlib.util, subprocess, sys\n"
         + "if importlib.util.find_spec('pypdf') is None:\n"
         + "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pypdf>=5,<7'], check=True)\n"
         + (PACKAGE/'verification_assessment.py').read_text() + '\n'
         + (PACKAGE/'verification_collection.py').read_text() + '\n' + textwrap.dedent('''
    from IPython.display import display
    import ipywidgets as widgets
    SAVED_RESULTS = globals().get('base_result_directory', Path('/content/drive/MyDrive/JPCZcatalog_outputs/weathernext2_ensemble_verification/lead_sets/days_1_3_5_6_7_8_9_10/catalog'))
    COLLECTION_DIR = SAVED_RESULTS.parent/'review_downloads'
    INCLUDE_EVENT_SCORE_PAGES = False
    BUILD_COLLECTIVE_ASSESSMENT = True
    INCLUDE_EVENT_CDF_PAGES = True  # Separate CDF PDF; eight leads wrap into readable rows.
    DOWNLOAD_ZIP = True  # Download the collection; False keeps the files in Drive only.
    if not SAVED_RESULTS.is_dir():
        from google.colab import drive
        drive.mount('/content/drive')
    assessment = None
    if BUILD_COLLECTIVE_ASSESSMENT:
        assessment = export_saved_assessment(SAVED_RESULTS, COLLECTION_DIR/'assessment',
            include_case_cdfs=INCLUDE_EVENT_CDF_PAGES, prioritize_continuous=True)
        print('Collective summary pages:', assessment['metadata']['summary_pages'],
              '| case CDF pages:', assessment['metadata']['case_cdf_pages'])
        print('Summary first page:', assessment['summary_pdf'])
    collection = collect_saved_verification(SAVED_RESULTS, COLLECTION_DIR,
        include_event_pages=INCLUDE_EVENT_SCORE_PAGES, assessment=assessment, separate_extras=True)
    print('Saved files:', collection['saved_files'], '| combined PDF pages:', collection['pdf_pages'],
          '| unreadable PDFs:', collection['pdf_errors'])
    print('Drive folder:', COLLECTION_DIR)
    print('No weather retrieval. New diagnostics and CDF illustrations use saved scalar values only.')
    for key in ('pdf', 'additional_pdf', 'zip', 'index'):
        if collection[key] is not None:
            print(key.upper()+':', collection[key])
    download_output = widgets.Output()
    def download_saved_report(path):
        from google.colab import files
        with download_output:
            print('Downloading existing file:', Path(path).name)
            files.download(str(path))
    download_buttons = []
    for label, path in [('Download primary PDF', collection['pdf']),
                        ('Download extra diagnostics', collection['additional_pdf']),
                        ('Download event CRPS/CDF', COLLECTION_DIR/'assessment/event_crps_cdfs.pdf'),
                        ('Download summary PDF', COLLECTION_DIR/'assessment/collective_summary.pdf'),
                        ('Download all files (ZIP)', collection['zip'])]:
        if path is not None and Path(path).is_file():
            button = widgets.Button(description=label, layout=widgets.Layout(width='220px'))
            button.on_click(lambda _, saved_path=path: download_saved_report(saved_path))
            download_buttons.append(button)
    display(widgets.VBox(download_buttons), download_output)
    print('Use a download button above, or download the file from the Colab Files sidebar.')
    if DOWNLOAD_ZIP:
        from google.colab import files
        files.download(str(collection['zip']))
    ''')),
    cell('code', '''
    # @title 9a · Download an existing report only (no rebuilding)
    from pathlib import Path
    from google.colab import drive, files
    REPORT = 'Primary PDF' # @param ['Primary PDF', 'Additional diagnostics', 'Event CRPS/CDF PDF', 'Summary PDF', 'All files ZIP']
    report_folder = Path('/content/drive/MyDrive/JPCZcatalog_outputs/weathernext2_ensemble_verification/lead_sets/days_1_3_5_6_7_8_9_10/review_downloads')
    if not Path('/content/drive/MyDrive').is_dir():
        drive.mount('/content/drive')
    report_names = {'Primary PDF': 'notebook37_saved_figures.pdf',
                    'Additional diagnostics': 'notebook37_additional_diagnostics.pdf',
                    'Event CRPS/CDF PDF': 'assessment/event_crps_cdfs.pdf',
                    'Summary PDF': 'assessment/collective_summary.pdf',
                    'All files ZIP': 'notebook37_saved_figures_and_tables.zip'}
    report = report_folder/report_names[REPORT]
    if not report.is_file():
        raise FileNotFoundError(f'Saved report not found: {report}. Run section 9 once to generate it.')
    print(f'Downloading existing {report.name} ({report.stat().st_size/1e6:.1f} MB). No recalculation.')
    files.download(str(report))
    '''),
]

for i, item in enumerate(cells):
    item["id"] = f"wn2-verify-{i:02d}"
notebook = {
    "nbformat": 4, "nbformat_minor": 5,
    "metadata": {"colab": {"name": TARGET.name, "provenance": []},
                 "kernelspec": {"name": "python3", "display_name": "Python 3"},
                 "language_info": {"name": "python", "version": "3.12"}},
    "cells": cells,
}
TARGET.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
print(TARGET)
