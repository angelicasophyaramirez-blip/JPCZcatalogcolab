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

## Fast saved-only 8b after a disconnect

1. Run setup sections 1-3, through 3d, then jump directly to **8b**.
2. Leave `RUN_COMBINED_CRPSS = True` and `BUILD_COMBINED_REFERENCE = False`.
3. It reopens the saved union scores and checks compatible saved references. If
   the frozen reference is complete, it calculates CRPSS. Otherwise it displays
   missing dates without requesting weather inputs or creating a weather worker.
4. Skip sections 4-7 and 8a for this shortcut. Run all also regenerates saved
   figures and takes longer. The defaults still leave weather retrieval off.

To build genuinely missing event inputs later, explicitly enable
`BUILD_COMBINED_UNION = True` in 8a. To build missing historical union reference
targets, explicitly enable `BUILD_COMBINED_REFERENCE = True` in 8b. These switches
default False. Completed checkpoints are reused; None selects all remaining
events/reference dates only when the corresponding build switch is enabled.

## Collect the saved results

Section 9 needs only mounted Drive and reads the Catalog result folder directly.
It now puts the collective assessment first, followed by per-event CRPS CDF
illustrations and then the original saved plots. See the
[collective-report guide](collective-verification-report.md) for the methods and page order.
It creates `review_downloads/notebook37_saved_figures.pdf` with bookmarks, plus
`notebook37_saved_figures_and_tables.zip` containing the saved original and union
summary PNGs/PDFs, supporting CSV/Excel/settings and a file/page index. All saved
reliability methods and categories are included, including figures not displayed
in the notebook. New diagnostics and CDF illustrations use saved scalar values;
no weather fields are retrieved or recalculated. Individual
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
`RUN_COMBINED_CRPSS = True`, `BUILD_COMBINED_REFERENCE = False`, and
`COMBINED_REFERENCE_CASES_PER_RUN = None`. Saved-only mode assembles compatible
existing targets and reports reference readiness before CRPSS. It never retrieves
missing targets. With an explicitly enabled build switch, each successful target
is saved immediately and reruns retry missing or failed ones. Set the run flag
False to skip the section. This does not request WN2 data.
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
