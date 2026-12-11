# JPCZ Event Catalog

This repository is for a cloud-native catalog of Japan Sea polar airmass convergence zone (JPCZ) events using ERA5 in Google Colab.

The project starts by reproducing the Shinoda et al. December event-detection method as closely as possible, but with ERA5 accessed directly in the cloud rather than bulk-downloaded to a local machine. The workflow is considered healthy when two verification checks are both reasonable: the December 2000-2018 run finds a similar number of major events to Shinoda, around 35 before any subtype labels are applied, and the known 2-7 February 2018 case shows a peak convergence signal on 3 February 2018. After those checks are stable, the same workflow will be extended to November, December, January, and February.

## Current scope

- Reproduce the Shinoda December detector with ERA5
- Classify events using clearer labels:
  - `Type 1 strong-monsoon`
  - `Type 2 weak-monsoon`
  - `Type 1A lower-vorticity`
  - `Type 1B higher-vorticity`
- Validate against:
  - December 2000-2018 benchmark behavior, including a total event count around Shinoda's 35 major December events over 19 years before subtyping
  - 2-7 February 2018 baseline event, with peak convergence on 3 February 2018

## Working principles

- Use cloud-hosted ERA5 access only
- Do not download the full dataset locally
- Keep units explicit in every derived field and plot
- Treat convergence as negative divergence
- Separate science logic in Python modules from notebook orchestration

## Repository map

- `docs/detector-spec.md`: event-definition and threshold rules
- `docs/historical-catalog-extension.md`: separate full-record historical catalog, checkpointing, and comparison method
- `docs/colab-workflow.md`: Colab-first architecture and cloud data workflow
- `docs/validation-plan.md`: benchmark and validation plan
- `docs/objective-subtype-design.md`: objective subtype and clustering design notes
- `notebooks/README.md`: planned notebook sequence
- `outputs/verification/README.md`: expected verification artifacts from notebooks
- `src/jpcz_catalog/era5.py`: cloud ERA5 access helpers
- `src/jpcz_catalog/masks.py`: polygon and land/ocean mask helpers
- `src/jpcz_catalog/detect.py`: divergence, rolling-mean, threshold, and event detection logic
- `src/jpcz_catalog/classify.py`: Shinoda-style monsoon and vorticity classification helpers
- `src/jpcz_catalog/subtypes.py`: objective subtype feature engineering, PCA, and clustering helpers
- `src/jpcz_catalog/plotting.py`: reusable plotting helpers for maps and QA time series
- `src/jpcz_catalog/verification.py`: summary-writing helpers for notebook outputs

## Current implementation focus

The repository now includes the core module structure needed to reproduce the first-pass Colab workflow more stably. The next implementation pass should:

1. keep refining Notebook 02 and Notebook 03 outputs
2. reduce rerun fragility by persisting intermediate benchmark products when helpful
3. test finer vorticity-box geometry changes
4. decide whether the catalog target is strict Shinoda reproduction or an ERA5-adapted operational catalog

For new winter events, start with [Notebook 38](notebooks/38_update_winter_catalog.ipynb),
then refresh Notebooks 35–36 and rerun Notebook 37's rank and reliability stages.
See [the detector version and seasonal update guide](docs/winter-catalog-updates.md).

Notebook 37's current verification profile uses days **1, 3, 5, 6, 7, 8, 9 and 10**,
preserving the original three-lead exports and reusing their physical checkpoints.
[Notebook 43](notebooks/43_gefs_matched_case_comparison.ipynb) freezes the reviewed
cohort and prepares exact-time operational GEFS/WN2 inventories before this day-6
extension. Scott approved its published **0.5-degree pressure-level output**;
its default run now retrieves missing GEFS and extra-cycle WN2 inputs with
per-member checkpoints. [Notebook 44](notebooks/44_gefs_wn2_native_grid_skill.ipynb)
scores the saved native-grid comparison before Notebook 39 rebuilds the overview. See the
[GEFS comparison and run order](docs/gefs-matched-comparison.md).
[Notebook 39](notebooks/39_saved_event_figure_report.ipynb) joins saved peak physical
figures, matching composites, group statistics and individual CRPS/CDF pages.
[Notebook 40](notebooks/40_jma_coastal_station_archive.ipynb) archives JMA coastal
station observations; Notebook 38 matches saved observations to catalog updates.
See [seven-lead case review](docs/seven-lead-case-review.md) and
[station archive details](docs/jma-coastal-stations.md).
