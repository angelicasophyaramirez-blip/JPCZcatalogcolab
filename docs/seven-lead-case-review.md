# Seven-lead verification and saved physical case review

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
Notebook 36 retains its existing map defaults.

After retrieval, set `LOAD_SAVED_RESULTS_ONLY=True` for report-only work. Historical
climatology retrieval and the independent winter schedule remain off; compatible
saved reference targets are reopened. The old polygon means cannot reconstruct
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

Combined union is optional and off by default. In Notebook 37,
`RUN_COMBINED_UNION=False` skips section 8a entirely and
`RUN_COMBINED_CRPSS=False` skips section 8b; the build/download switches also stay
False independently of `LOAD_SAVED_RESULTS_ONLY`. Original-region batches remain
available. In Notebook 39, `INCLUDE_COMBINED_UNION=False` excludes saved union
context, CDF pages and composites explicitly labelled with that region. Intact
physical source figures remain intact. Existing union files are never deleted.
To resume union work later, explicitly enable the corresponding run/build switches.
Notebook 39 always reads saved files only, even when union pages are enabled.

The default product now joins exactly the events in Notebook 37's CDF index:

1. Saved physical figures at the catalog peak, keeping Notebook 35's full cloud,
   precipitation and circulation overview intact.
2. Matching saved composites with documented sample membership.
3. The group-level regional statistics, explicitly labelled as group context.
4. The individual event's CRPS/CDF pages for each saved field and region.

Peak physical maps are not relabelled as simultaneous with Notebook 37's
onset-aligned verification target. Group histograms are not recalculated from a
single event. `CONTEXT_PLACEMENT='once_per_category'` is the default: it avoids
repeated group pages while retaining every event's physical figures, matching
composites and CDFs. `per_event` optionally repeats the statistical context.
The final Notebook 39 cell automatically starts downloading the saved PDF and
offers a retry button. It can run on its own after a reconnect, mounting Drive
and reopening the existing report without rebuilding it.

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
