# Day-6 extension and prior seven-lead workflow

The current profile adds day **6**. Start with [the GEFS comparison guide](gefs-matched-comparison.md): run 43 to freeze the reviewed cohort, 37 for the eight-lead extension, 36 with RUN_BATCH=True for member and ensemble-mean maps, then 39. The older seven-lead workflow below documents preserved inputs and outputs; it is not the current default lead set.


## Read shared results before individual cases

Notebook 39 now defaults to `CONTEXT_PLACEMENT='front'`. The WN2 PDF opens with
one shared-summary section grouped by field (925-hPa divergence, then 500-hPa
height, then other fields). Each field includes its collective assessment and
all saved regional rank/CRPSS summaries once. The individual event review follows,
grouped by event category with observations/ERA5 first and each field's WN2 maps
and case CRPS/CDFs together. Shared summaries are not buried within selected cases.

PDF bookmarks separate the shared summaries from individual cases; the updated
`shared_summary_page_index.csv` and `casebook_page_index.csv` record the actual
combined-PDF page numbers. The rebuild uses saved figures only and preserves the
height-contour repair. Notebook 42's optional PDF refresh uses the same layout.

## Repair missing height contours without repeating retrieval

Notebook **42_redraw_saved_height_contours.ipynb** repairs every indexed ERA5
height map from Notebook 41's exact saved regional grid. It retains the shading
and adds labelled 60 m contours at 500 hPa, matching Notebook 36. Each figure is
checkpointed; repeats skip repaired maps. Missing or incompatible caches are
reported in `height_contour_redraw_status.csv` without opening a weather archive
or replacing the existing map. Saved preliminary ERA5T revisions remain preliminary.
Neither gridded inputs nor Notebook 37 statistics/reference values are modified.

Run all cells in Notebook 42 on CPU. It refreshes and downloads the WN2 casebook
only, reusing unchanged event PDFs. The full-catalog manual-review PDF is not
rebuilt. A live Notebook 39 inventory can be reused; a fresh runtime reads saved
metadata indexes. Plotting dependencies/map boundaries may be installed, but no
weather fields are downloaded. Notebook 41 now draws these contours for future maps.

Notebook 37 now selects days **1, 3, 5, 7, 8, 9 and 10**. The JPCZ polygon,
Coastal wedge and true Combined union remain separate spatial regions. Vortex,
Non-vortex and All remain event-category summaries. Five rank groups and five
fixed probability bins are retained. The exploratory binary cutoff is unchanged.

## Run Notebook 37

Run setup and calculation cells in order. `LOAD_SAVED_RESULTS_ONLY=False` resumes
missing inputs; existing per-target, per-lead and four-member-group checkpoints
are reused. The newly requested leads are 72, 168, 192 and 216 hours. No score is
interpolated from the existing 24/120/240-hour forecasts. An event enters the
common sample only when all requested leads and regions have complete values.

The seven-lead CSV/figure exports live under
`weathernext2_ensemble_verification/lead_sets/days_1_3_5_7_8_9_10/catalog/`.
The original `.../catalog/` three-lead files are retained. Physical checkpoint
identities do not depend on the set of requested leads, allowing exact reuse.
Notebook 36 adds missing maps for all seven leads, retaining matching older maps.

The default fields are signed 925-hPa divergence and 500-hPa geopotential height
in metres, each using all 64 members. Height has no binary threshold: rank
histograms, case/mean CRPS, matched-reference CRPSS and CDFs are produced without
height reliability, Brier or ROC diagrams. Each field keeps its own common-event
sample, units and results; compare event counts before comparing field summaries.
Height results live under `catalog/fields/height_500hpa/`.

After retrieval, set `LOAD_SAVED_RESULTS_ONLY=True` for report-only work. With it
False, section 5c now resumes the historical-event ERA5 reference for both fields,
checking compatible saved reference folders and target checkpoints first. The
default is all remaining targets, one bounded worker at a time; set
`REFERENCE_CASES_PER_RUN=25` to stop after a smaller batch. Set
`BUILD_MISSING_REFERENCE=False` for a cache-only preview. Height needs its own
matching reference, not divergence scalar values. An incomplete reference stays
unavailable in CRPSS. The independent winter schedule and union remain off.
The old polygon means cannot reconstruct
a union mean, but previously completed union checkpoints remain reusable.

Section 9 retains the regional, per-lead slide layout and statistics table, with
rank groups, CRPSS curves and forecast/reference CRPS emphasized. Original binary
diagnostics remain exploratory. It creates:

- `notebook37_saved_figures.pdf`: compact primary overview and regional slides.
- `notebook37_additional_diagnostics.pdf`: extra saved visualizations and case pages.
- `assessment/event_crps_cdfs.pdf`: event/region CDF pages; seven leads wrap into rows.
- The figure/table ZIP and page indexes for provenance.

No weather is retrieved by section 9. The seven-lead figures require the actual
new lead values to have been retrieved first. A missing lead is not zero skill.

## Run Notebook 39

Notebook 39 now builds two independent PDFs from Drive:

- `manual_review/notebook35_all_cases_manual_review.pdf`: all catalog events in
  chronological start-time order, retaining each intact Notebook 35 phase page
  at -12 h, peak and +12 h. IMERG/MODIS observations and ERA5 reanalysis remain
  together, with source distinctions explained on the opening page. This product
  has no WN2 date filter or dependency on Notebook 37. Missing phases are recorded
  in `manual_figure_audit.csv` and stay visible in the PDF.
- `physical_and_statistics/notebook37_physical_and_statistics_casebook.pdf`:
  the saved verification cohort, with -12/peak/+12 Notebook 35 context, saved Notebook 36
  forecast maps, matching composites and Notebook 37 statistics/CDFs. Fields are
  discovered automatically; the requested map checks are divergence at 925 hPa and
  geopotential height at 500 hPa. Missing fields are listed without retrieving them.

The manual book has its own `MANUAL_START_UTC`, `MANUAL_END_UTC` and pilot limit;
the WN2 book retains the verification study window and category organization.
`WN2_MAP_FIELDS=None` includes all saved fields/levels; set a list to narrow them.
New or changed saved source figures invalidate only the affected event pages.
Member labels and actual forecast times are preserved. A single-member map does
not become an ensemble mean or a new verification statistic by being collected.

Combined union is optional and off by default. In Notebook 37,
`RUN_COMBINED_UNION=False` skips section 8a entirely and
`RUN_COMBINED_CRPSS=False` skips section 8b; the build/download switches also stay
False independently of `LOAD_SAVED_RESULTS_ONLY`. Original-region batches remain
available. In Notebook 39, `INCLUDE_COMBINED_UNION=False` excludes saved union
context, CDF pages and composites explicitly labelled with that region. Intact
physical source figures remain intact. Existing union files are never deleted.
To resume union work later, explicitly enable the corresponding run/build switches.
Notebook 39 always reads saved files only, even when union pages are enabled.

The WN2 product joins exactly the events in Notebook 37's CDF index:

1. Saved physical figures at catalog peak-12 h, peak and peak+12 h, keeping Notebook 35's full cloud,
   precipitation and circulation overview intact.
2. Each field's saved Notebook 36 maps, matching field/level composites,
   group-level regional statistics and individual event CRPS/CDF pages together.
   Divergence at 925 hPa precedes height at 500 hPa, then other saved fields.
   Source pages keep their readable full size and are bookmarked by field.
   A map with no corresponding case-score export gets an explicit missing-statistics
   page. Height statistics never get attached to divergence maps or vice versa.

Peak physical maps are not relabelled as simultaneous with Notebook 37's
onset-aligned verification target. Group histograms are not recalculated from a
single event. `CONTEXT_PLACEMENT='front'` is the default: aggregate statistics and matched physical composites appear once before all individual cases. The older placements remain optional.
The final Notebook 39 cell automatically starts downloading both saved PDFs and
offers separate retry buttons. It can run on its own after a reconnect, mounting
Drive and reopening existing reports without rebuilding them.

### Add new winter cases and height maps

1. Run Notebook 38 to extend the existing detector catalog. Keep the frozen
   thresholds; the availability preview and pending-data table govern the end of
   usable coverage. This replaces a full historical rerun of Notebooks 04/06.
2. In Notebook 35 refresh the catalog, screen new/revised events for vortex
   association and export the missing phases. Keep `BATCH_RETRY_INCOMPLETE=False`
   for the initial extension. A later explicit pass with it True retries old gaps;
   archive coverage is not assumed to have improved until the source succeeds.
3. Run Notebook 41 for additional ERA5 spatial maps, defaulting to 500-hPa
   geopotential height for the current 2023-onward catalog. It checks final saved
   figures and verified regional grids before retrieving missing fields. It also
   exports an explicitly labelled ERA5 map at the WN2 verification target; this
   does not replace the separate peak map. Each field/time runs in a fresh process,
   persists its compact grid/figures/metadata and exits. The manifest is inside
   Notebook 39's standard ERA5 root. Unknown/anomaly/scalar caches are not guessed
   into spatial reference fields. ERA5T revisions are checked before cache reuse.
   Its planner skips the unrelated Notebook 35 precipitation/925-hPa cache for
   500-hPa height, reads known figure indexes without a deep folder walk, and
   checks its own regional grids by exact job identity. Optional older-cache
   header probes run in isolated processes with per-file timeouts, a scan budget,
   visible progress and incremental index checkpoints. Deferred files remain
   explicitly unverified; they are not reported as absent.
4. Notebook 36's batch now selects divergence at 925 hPa and **height** at 500 hPa
   in metres (not native geopotential in m2/s2). Validate a pilot member before
   enabling its batch. BATCH_MEMBER explicitly selects the member. Seven map leads are exported independently; completed matching maps are reused before archive access. These are selected-member maps, not 64-member means.
5. Refresh Notebook 37 in Catalog mode with an open study end and
   `LOAD_SAVED_RESULTS_ONLY=False` to resume missing inputs for new events.
   Union stages remain off; then regenerate section 9. The sample count can change.
   Height verification is enabled alongside divergence (`threshold=None`). Missing
   all-member height forecasts and exact-time ERA5 pairs are retrieved; Notebook
   36's single-member map exports do not replace those inputs. Section 5c resumes
   the matching historical height reference for CRPSS. Saved-only mode performs
   no missing-field or reference retrieval.
6. Run Notebook 39 to collect the refreshed saved outputs into the two books.

`figure_manifest.csv` adds existing height, geopotential, PV or wind figures when
they are exported. This collector does not derive absent fields. A missing
500-hPa height/geopotential export is recorded on the case's opening page.

Composites use `composite_figure_manifest.csv` with `figure`, `event_group` and
`sample_keys` (JSON list of start|end|peak identities) or `sample_signature`.
Expected sample signatures are exported for comparison. Only assign a signature
after verifying the actual composite membership; an older full-catalog composite
is not assumed to be the current verification cohort. Unknown samples remain in
the composite audit. All per-event report replacements are atomic and resumable.

## Station context

Notebook 40 archives observations independently of event occurrence. Notebook 38's
date-search cell refreshes links to already saved station observations without
requesting JMA data or changing catalog detection. See `jma-coastal-stations.md`.

## Reusable report completion checks

Notebook 39 saves selected_figure_inventory.csv and writes casebook_readiness.csv
and missing_casebook_inputs.csv with a producer notebook for every missing phase,
map lead, case-score field or newly catalogued verification identity. A catalog
extension absent from the saved CDF cohort is explicitly listed on the opening
page; it is not silently considered verified.

With BUILD_CACHED_COMPOSITES=True, current-cohort All/Vortex/Non-vortex triptychs
are made from compatible saved regional grids only. All requested events and
phases are required. Means retain signed divergence and zero values; grid counts,
standard deviations, exact sample keys, source products and definitions are saved.
Notebook 35 divergence uses its saved MetPy diagnostic; Notebook 37's spherical
diagnostic is separate. These physical composites are not forecast verification.
Legacy cluster composites are never relabelled as the current event categories.
Missing/incompatible grids stay in composite_grid_audit.csv; run the listed
producer notebook to supply them, then regenerate Notebook 39. Managed composites
live in composites/current_verification_cohort/ and preserve older exports.

The case header includes the saved full vortex-screen window and detection hours,
so an off-peak association is visible even if no low appears on the peak map.
Threshold choice for binary reliability/Brier/ROC remains an advisor decision.
IMERG and station coverage must be read from their source metadata; saved figure
existence alone does not establish precipitation or station availability.

Notebook 36 can run four small maps serially per bounded worker, closing each
figure before the next and recycling the interpreter after the group. Every map
still saves independently, so interruption resumes from the last complete map.
Notebook 35 now rejects nonfinite cached map grids and retries only that hour;
a still-incomplete source cannot replace the previous cache.

The integrated PDF includes an observation/composite coverage page and exports
observation_data_coverage.csv. Its presence does not claim that IMERG or JMA was
available. A current catalog/category change conflicting with saved statistics
stops the report and identifies Notebook 37 as the required refresh.

Additional fields already verified by Notebook 37 are automatically added to
Notebook 39's requested coverage checks and cached-composite list. Each composite
matches that field's own exact CDF cohort; it does not borrow the union of all
field samples. A sealed composite is reused without reading its grids again when
its cohort and every source-file stamp are unchanged. Changed or unavailable
inputs invalidate that reuse and remain explicit audit entries.

Notebook 39 also regenerates a compact shared-summary/composite PDF automatically,
with an explicit excerpt cover, grouped composite bookmarks and coverage notes.
The full-catalog manual book and complete WN2 casebook remain the two main
products. The final cell downloads the compact overview first and provides
separate buttons. casebook_build_summary.json records the current output paths,
required field/lead checks and missing-input count; reconnect downloads use that
record so a stale optional overview is not offered after a different build mode.
Refreshing shared composites at the front no longer rebuilds unchanged individual
case PDFs. Notebook 42 uses the same managed composite manifest and full coverage
checks when it refreshes a repaired report.
