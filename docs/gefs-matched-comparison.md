# Operational GEFS comparison and day 6

The December 2026 discussion selected operational GEFS, not the historical
reforecast. The starting cohort is the 43 complete WN2 cases already reviewed,
with 18 vortex and 25 non-vortex cases. Counts are always read from the saved
tables. The main comparison keeps the exact saved initialization, valid time,
forecast hour, field and region. Original results and PDFs are retained.

## Start now, before the resolution decision

1. Run **43_gefs_matched_case_comparison.ipynb** with its default settings. It
   freezes the intersection of the complete saved divergence/height cohorts,
   writes `forecast_model_comparison/frozen_cases.csv`, inventories exact times
   and missing WN2/ERA5 rows, and checks up to 40 small GEFS index files.
   `not_checked` is distinct from unavailable. GEFS weather retrieval and WN2
   cycle-extension retrieval are off. Representative members are labelled as a
   metadata sample, not evidence that all 30 exist.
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
4. Run **Notebook 39** to collect the updated eight-lead summaries, member and
   mean maps, case CDFs and existing physical context. The manual-review book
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

## GEFS resolution decision still pending

The operational source is `s3://noaa-gefs-pds`, under `gefs.YYYYMMDD/CC/atmos/`.
`gep01`–`gep30` are the perturbation members; `gec00` is a separately identified
control. `geavg` and `gespr` are excluded from member retrieval.

The checked `pgrb2sp25` 0.25-degree inventories contain selected surface fields,
not our 925-hPa winds or 500-hPa height. `pgrb2ap5` 0.5-degree pressure-level files
contain those fields. Ask Scott whether to use those outputs with a common
spatial calculation or locate another verified source at 0.25 degrees. Finer
interpolation cannot restore missing native information. **Notebook 43 does not
silently resolve that decision:** `GEFS_PRODUCT='pending'` by default.

When the archived product choice is settled, the prepared retrieval stage can
be enabled explicitly. It downloads only selected GRIB messages by HTTP Range,
refuses a server that returns the complete file instead, validates member,
level, units, initialization, exact forecast hour, valid time and grid spacing,
then retains a regional grid and weighted polygon means. Each member/field has
a checksum and an atomic completion marker written last. The global decoded
message is released when its single-job process exits. No AWS login is needed.
Matching spatial processing and GEFS skill reporting remain the next stage
after the resolution choice; input collection is not reported as finished skill
verification.

## Additional WN2 cycles

Rerun 43's saved-input audit after day 6. Its optional extra-cycle stage uses the
existing Google authentication/worker and retrieves exact missing 64-member
runs in bounded passes. Group checkpoints survive a disconnect. Extensions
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
