# Optional third spatial view in Notebook 37

Section 8 retains the JPCZ polygon and coastal wedge and adds **Combined union**.
The native-grid inclusion mask is the logical OR of the two original masks.
Overlapping grid cells contribute once, with the same cosine-latitude weighting
as the original means. It is not an average of scalar polygon means, a convex
hull, or the whole rectangular map domain. The geometry preview reads no weather
data; on its nominal 0.25-degree grid it shows 277 polygon cells, 273 wedge cells,
33 shared cells and 517 union cells. Actual source-grid counts are saved with the
verification values.

This is an additional spatial summary of each event, independent of the observed
Vortex / Non-vortex / Unknown classification. One event still contributes one
case per region and lead. With all 39 previous cases complete, the rank table
would have 351 rows (39 x 3 regions x 3 leads), still 39 independent events.

## Run the combined-area batch

1. Open the updated Notebook 37 and use **Runtime → Run all** with the defaults.
   Sections 4-6 read the saved original analysis, section 7 leaves winter retrieval
   off, section 8a resumes the combined-area batch, and 8b then builds the matching
   historical ERA5 reference and calculates CRPSS when it is complete.
   Alternatively, run setup sections 1-3 and then 8a directly.
2. In 8a, the defaults are `BUILD_COMBINED_UNION = True` and `COMBINED_EVENT_LIMIT = None`.
   This processes every selected event; the count comes from the current Drive
   catalog rather than being hard-coded. Use `2` for a small trial instead. The base
   `LOAD_SAVED_RESULTS_ONLY` switch can stay True for the original analysis; the
   separate union build flag explicitly controls this new calculation.
3. Review the new three-region rank/CRPS comparisons, union reliability diagrams,
   category counts, coverage/status tables and original-versus-union values.
4. Rerun 8a after a disconnect to resume remaining selected events.
   Completed union checkpoints, including the earlier two-event trial, and shared
   WN2 input caches are reused.
5. To refresh figures later, set `BUILD_COMBINED_UNION = False`; this uses only
   saved three-region scalar tables. Leave the limit None for the full saved sample.

If 8a finished before a runtime disconnect, run setup sections 1-3 and then 8b
directly. It automatically reopens the saved union scalar tables; it does not
repeat the event batch or regenerate its figures. If only the browser disconnected
and the same runtime remains alive, the existing variables may still be available.

## Collect the saved results

Section 9 needs only mounted Drive and reads the Catalog result folder directly.
It creates `review_downloads/notebook37_saved_figures.pdf` with bookmarks, plus
`notebook37_saved_figures_and_tables.zip` containing the saved original and union
summary PNGs/PDFs, supporting CSV/Excel/settings and a file/page index. All saved
reliability methods and categories are included, including figures not displayed
in the notebook. No weather fields or scores are recalculated. Individual
`case_scores/` exports are optional to keep the default summary collection compact.
Unreadable PDFs are recorded in the index and retained in the ZIP. Repeating the
cell refreshes the collection from the current files; it leaves the source exports
unchanged. `DOWNLOAD_ZIP = True` starts a browser download by default. Otherwise open the files
from Drive or the printed paths.

Original CSVs, figures and two-region reference files are not overwritten.
The additional analysis is written below the current catalog/pilot result root:

`with_combined_union/`

This folder has its own raw tables, calculation settings, ranks/CRPS workbook,
category audit, probability bins, figures and `three_area_event_accounting.csv`.
Each variable/level remains separate. Raw checkpoint identities include the union
operation, so two-region means cannot be mistaken for three-region inputs.

## Data access and resumption

Union means require the gridded inputs. Existing two-region scalar CSVs do not
contain enough information to recover the overlap correction. Matching regional
WN2 u/v/temperature/etc. input caches are reused from `wn2_shared_inputs`; missing
inputs are read only after explicit build activation. ERA5 target snapshots may
need retrieval because its earlier reference checkpoints contain only scalars.
The original bounded workers, four-member source groups, sixteen-member worker
lifetimes and per-target/per-lead checkpoints remain in use. Preliminary ERA5T
references continue to refresh when calculations are explicitly rerun. The old
two-region reports remain intact even if a newer source revises a preliminary
reference in this separate analysis.

## Reliability and skill

The trial applies the same prespecified exploratory field threshold as the base
run (by default signed divergence < -2 x 10^-5 s^-1), separately to all three
regions. This is not a new detector definition and is not tuned for a favorable
union reliability curve. The union's crossing frequency can differ because its
spatial mean has a different distribution. Keep event selection, forecast leads,
member count, variable and units fixed when comparing these views.

CRPSS needs a matching union climatology. Section 8b defaults to
`RUN_COMBINED_CRPSS = True`, `BUILD_COMBINED_REFERENCE = True`, and
`COMBINED_REFERENCE_CASES_PER_RUN = None`. Run all continues automatically from
the event batch through all remaining historical ERA5 reference targets and
CRPSS. Each successful target is saved immediately; rerunning 8b reuses completed
targets and retries missing or failed ones. Set the build flag False for saved-only
reports, or the run flag False to skip this section. This does not request WN2 data.
The reference uses the same
frozen historical dates but saves all three regional means in a new folder.
Before retrieval, it checks its own target files, matching ensemble ERA5 checkpoints,
and other saved climatology folders with identical field/source/grid/diagnostic/region
definitions. Compatible exact-time final ERA5 targets are copied, even across different
reference schedules. `drive_reference_reuse_audit.csv` records compatible and rejected
folders; the output reports the reused and remaining target counts before downloads.
Notebook 35 map-derived divergence uses a different diagnostic and its cached winds
lack Notebook 37's full derivative halo; those are not substituted into this reference.
Two-region references are rejected for union scoring. No substitute CRPSS is
reported while that reference is incomplete. Once complete, All / Vortex /
Non-vortex / Unknown skill summaries use the ratio of mean paired case scores.

Larger-area averaging can cancel offshore convergence with coastal divergence
and can hide displacement within the union. A smaller raw CRPS is not by itself
evidence of improved local/coastal prediction. Retain the two component views.

## Validation

`tests/test_spatial_union.py` checks native-grid overlap counting, weighted means,
the failure of a naive mean-of-means, unchanged old CSV hashes and values, input
cache reuse without forecast source decoding, saved-only operation, all three
regions in the diagnostics, and independent/matching reference requirements.
