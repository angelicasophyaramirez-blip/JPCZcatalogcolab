# Operational GEFS comparison and day 6

The December 2026 discussion selected operational GEFS, not the historical
reforecast. The starting cohort is the 43 complete WN2 cases already reviewed,
with 18 vortex and 25 non-vortex cases. Counts are always read from the saved
tables. The main comparison keeps the exact saved initialization, valid time,
forecast hour, field and region. Original results and PDFs are retained.

## Approved native-grid workflow

1. Run **43_gefs_matched_case_comparison.ipynb** with its current defaults.
   This is now a **long retrieval notebook**, not just the earlier metadata pass.
   It freezes the saved divergence/height cohort, saves exact timing, verifies
   that both regions contain complete 0.5-degree boxes, then retrieves the
   approved GEFS 0.5-degree fields and additional WN2 cycles. All four cycles
   remain separate. `RUN_GEFS_RETRIEVAL=True`, `RUN_WN2_CYCLE_EXTENSION=True`,
   and both pass limits default to `None` (all remaining jobs, bounded workers).
   For a small pilot, set `MEMBER_FIELDS_PER_RUN=60` and
   `WN2_REQUESTS_PER_RUN=2`; for metadata only, turn both retrieval switches off.
   Completed member/field checkpoints survive interruption; original matched
   GEFS requests are processed before the extra cycles. Representative online
   metadata checks remain limited to 40 objects, but actual retrieval validates
   every requested member and field. `not_checked` is distinct from unavailable.
2. Run updated **Notebook 37**. Its defaults use the frozen comparison cases and
   days **1,3,5,6,7,8,9,10**. With `LOAD_SAVED_RESULTS_ONLY=False`, compatible
   completed checkpoints for the seven older leads and both climatologies are
   reused. Only missing inputs, notably the actual 144-hour forecast, are read.
   New report tables live in `lead_sets/days_1_3_5_6_7_8_9_10/catalog`; the older
   seven-lead folder is the immutable starting cohort, not an output destination.
3. Run **Notebook 36** with `RUN_BATCH=True`. It fills missing selected-member
   maps for all eight leads, then creates explicitly labelled **64-member means
   at days 1,3,5**. Four-member source inputs are shared with 37; spatial sums
   checkpoint every four members and each process handles no more than 16.
   Mean and population spread grids are saved alongside their maps. A selected
   member remains a selected member, not an ensemble mean.
4. Run **44_gefs_wn2_native_grid_skill.ipynb** to score the saved exact paired
   inputs against the same ERA5 truth and historical-event reference. No weather
   is retrieved. It exports raw/fair CRPS, CRPSS, signed mean error, comparable
   rank-percentile diagnostics, paired counts and a missing-input audit. Primary
   curves use cases complete for both models, both regions and every matched
   lead, separately per field. Extra cycles remain in a separate exact-time CSV.
5. Run **Notebook 39** to collect the updated eight-lead summaries, member and
   mean maps, case CDFs and existing physical context. A same-cohort, current
   Notebook 44 comparison is placed first in the compact discussion overview;
   its cohort and source-file stamps are checked to reject stale inputs. The manual-review book
   still covers the full catalog. Union remains off. Observation gaps are not
   filled by forecast retrieval.

Current 43-case comparisons must retain their frozen identity/timing. For a
separate new-case study, deliberately select `USE_FROZEN_COMPARISON=False` in
36 and 37, reconcile changed classifications, and create a new GEFS comparison
folder. Do not silently replace the reviewed cohort with a growing catalog.

## Reference in plain language

The current reference is **historical JPCZ-event climatology**. It predicts the
range of conditions observed during 229 events in **2000–2021**: one exact
onset-aligned final ERA5 snapshot per event, equal event weights, pooled across
November–February, without month or vortex-category matching. Each field and
region has its own historical values. This is neither a single historical mean
nor an all-winter/no-event climatology.

For each new case, the model distribution and the historical distribution are
separately scored against the same exact-time ERA5 verifying value. CRPSS is
`100 * (1 - mean(model CRPS) / mean(climatology CRPS))`, a ratio of mean paired
scores, not a mean of per-case percentages. Positive means less CRPS error than
climatology. A changed spatial calculation requires a matching historical
reference; an old native-grid scalar cache cannot validate a new common grid.

## Four cycles and forecast hours

For a case valid at 16 November 12Z, initialization on 15 November at
00/06/12/18Z gives f036/f030/f024/f018 respectively. Only the 12Z run is an exact
24-hour forecast. Notebook 43 retains the fixed saved valid time and lists the
four actual leads, with `matched_original_timing` marking the direct comparison.
Additional cycles do not create new independent events and are not pooled into
one larger member ensemble. A new four-valid-times-per-event experiment is a
different schedule and must not be substituted for this fixed-valid-time plan.

## Scott approved published 0.5-degree pressure-level output

The operational source is `s3://noaa-gefs-pds`, under `gefs.YYYYMMDD/CC/atmos/`.
`gep01`–`gep30` are the perturbation members; `gec00` is a separately identified
control. `geavg` and `gespr` are excluded from member retrieval.

Use `pgrb2ap5` at **0.5 degrees** for 925-hPa winds and 500-hPa geopotential height.
The selected-field `pgrb2sp25` product does not contain those pressure-level fields.
Scott's instruction is to proceed with the published 0.5-degree upper-air output,
provided the regions are large enough, and examine the results. Preserve WN2's
existing calculation and the unchanged ERA5 verifying quantity. This first
comparison includes resolution-dependent derivative and boundary-sampling effects;
it is not an experiment isolating model differences at common effective resolution.

The original masks contain **71 offshore and 70 coastal grid-cell centres** on
an anchored 0.5-degree grid, with **47 and 45 complete boxes** respectively.
The matching 0.25-degree centre counts are 277 and 273. These are spatial samples,
not independent verifying events. The notebook saves all counts and represented
cell areas in `polygon_grid_coverage.csv`, and stops if a region cannot contain
one full coarse box. Each actual member checkpoint also retains its polygon counts.

Because the ERA5 truth and its polygon-mean definition remain unchanged, the
same 229-case ERA5 climatology is retained for both forecasts. **Changing GEFS's
output resolution alone does not require downloading a second ERA5 climatology.**
A later common-grid experiment that changes the ERA5 verifying quantity would
need a matching recomputation of its historical reference.

Retrieval downloads selected GRIB messages by HTTP Range, refuses a server that
returns the full file, validates member, pressure, units, initialization, exact
forecast hour, valid time and grid spacing, and saves regional grids and weighted
means. Each member/field has a checksum and an atomic completion marker written
last. The global decoded message is released when its single-job process exits.
The control is optional and excluded from the 30-member ensemble scores.

## Additional WN2 cycles

Rerun 43's saved-input audit after day 6. Its extra-cycle stage uses the
existing Google authentication/worker and retrieves exact missing 64-member
runs in bounded workers, with the original matched runs left to Notebook 37. Group checkpoints survive a disconnect. Extensions
live under `forecast_model_comparison/wn2_extension`, preserving 37's original
integer-day results. Different initializations or nearest forecast times never
fill gaps. ERA5 uses the same fixed valid times already verified in 37.

## Traffic-light guidance

Scott tentatively suggested a simple green/yellow/red forecast around a
three-day horizon. He did not specify the colors' outcome, probability cutoffs,
or validate an operational system. First review the case maps and matched model
statistics. Define whether a color means occurrence/impact likelihood or forecast
confidence; justify the binary outcome independently. The existing fixed
divergence cutoff remains exploratory and is not used in CRPS/CRPSS/ranks.

## Comparing different ensemble sizes

GEFS has 30 perturbation members and WN2 64. Raw CRPS and the existing CRPSS
definition are retained for continuity. Fair CRPS is also saved as a sensitivity
diagnostic for finite ensemble size (Ferro 2014, https://doi.org/10.1002/qj.2270);
its sampling assumptions are not evidence of calibration or member independence.
For histograms, a verifying rank occupies a 1/(M+1) interval. Overlap with five
20-percent rank-percentile groups is allocated fractionally. The nominal
expectation is therefore exactly 20% for both 31 and 65 ranks. A single case
can contribute fractions to adjacent bins, but its total weight is always one.
These normalized comparison plots are labelled separately from the original
WN2 integer-rank histograms, which remain in Notebook 37.
