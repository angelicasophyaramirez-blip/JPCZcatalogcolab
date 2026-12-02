# Planned Notebooks

This directory will hold the Colab notebooks for the JPCZ catalog workflow.

Planned order:

1. `01_data_access_and_masks.ipynb`
2. `02_december_benchmark_detector.ipynb`
3. `03_classification_and_qa.ipynb`
4. `04_ndjf_catalog.ipynb`
5. `05_manual_verification_and_position.ipynb`
6. `06_gap_merge_catalog.ipynb`
7. `07_event_diagnostic_atlas.ipynb`
8. `08_objective_subtype_features.ipynb`
9. `09_cluster_validation_and_significance.ipynb`
10. `10_cluster_composites_and_examples.ipynb`
11. `11_temperature_gradient_sensitivity.ipynb`
12. `12_masked_t850_sensitivity.ipynb`
13. `13_geographic_t850_exclusion_sensitivity.ipynb`
14. `14_elevation_masked_t850_sensitivity.ipynb`
15. `15_cleaned_low_level_clustering_decision.ipynb`
16. `16_cleaned_cluster_composites_and_examples.ipynb`
17. `17_spatial_eof_analysis.ipynb`
18. `18_cleaned_cluster_quartile_analysis.ipynb`
19. `19_cleaned_cluster_date_pairing_and_sequence.ipynb`
20. `20_eastern_siberian_high_association.ipynb`
21. `21_*.ipynb` (reserved)
22. `22_objective_coastal_box_metrics_and_labels.ipynb`
23. `23_objective_regime_timing_and_impact.ipynb`
24. `24_objective_regime_manual_verification_atlas.ipynb`
25. `25_continuous_spell_evolution_and_onset_timing.ipynb`
26. `26_timing_group_manual_verification_atlas.ipynb`
27. `27_eawm_aware_timing_group_review_dashboard.ipynb`
28. `28_single_event_3d_case_study.ipynb`
29. `29_clearer_yamazaki_blocking_process.ipynb`
30. `30_imerg_precipitation_convergence_association.ipynb` — catalog plan and Earthdata login
31. `31_imerg_event_collection.ipynb` — resumable IMERG event collection
32. `32_imerg_association_statistics.ipynb` — final statistics and figures
33. `33_ndjf_climatological_context_concept.ipynb` — resumable NDJF pressure, wind, SST, temperature, and terrain context figures
34. `34_historical_ndjf_catalog_1940_2026.ipynb` — separate, resumable full-record historical detector and comparison with the established merged catalog
35. `35_imerg_manual_case_review.ipynb` — current merged-catalog browser and observational case-review references
36. `36_weathernext2_jpcz_forecast_atlas.ipynb` — single-member WeatherNext 2 event browser; 500-hPa height and 925-hPa winds at 1-, 5-, and 10-day leads
39. `39_saved_event_figure_report.ipynb` — Drive-only event PDF assembler: ERA5 -12/peak/+12, then matching saved WN2 maps, grouped by field and pressure level; resumable, with missing-figure audit and future field manifests. See [the run guide](../docs/saved-event-figure-report.md).

Notebooks 35–37 and 39 now use observed Vortex / Non-vortex / Unknown categories
independently of the offshore/coastal averaging regions. See the
[event-group verification update](../docs/event-group-verification.md) for saved-only
replotting, five-bin displays, optional ensemble PV verification and category PDFs.

Notebook 37 section 8 optionally adds the **Combined union** as a third spatial
view, with overlap counted once and a separate cache/report/reference profile.
See [the combined-area trial guide](../docs/combined-union-verification.md).

Notebook 37 section 9 also builds a collective assessment and exact per-event
CRPS CDF illustrations from saved values. The collected PDF starts with the
overview and integrated diagnostic pages; see the
[collective-report guide](../docs/collective-verification-report.md).

Design rule:

- notebooks should orchestrate the workflow
- reusable science logic should live in Python modules instead of being duplicated across notebooks
- validation notebooks should save short human-readable summaries in `outputs/verification/`
- the setup notebook should be runnable directly from Colab after replacing the placeholder repository URL
- Notebook 02 and Notebook 03 now call reusable code in `src/jpcz_catalog/` instead of rebuilding the full workflow from scratch cell by cell
- Notebook 02 persists the December `D` series to `outputs/verification/december_D_timeseries.nc` so Notebook 03 can restart cleanly in a fresh Colab session
- Notebook 02 and Notebook 03 can also mirror their key outputs to Google Drive at `/content/drive/MyDrive/JPCZcatalog_outputs` so a Colab disconnect does not wipe out the saved benchmark artifacts
- Notebook 02 now writes one Drive checkpoint per December year in `JPCZcatalog_outputs/december_yearly/`, so interrupted benchmark runs can resume from the remaining years instead of starting from 2000 again
- Notebook 04 reuses completed December checkpoints, writes one checkpoint per NDJF month in `JPCZcatalog_outputs/ndjf_monthly/`, and produces the first-pass master catalog at `jpcz_catalog_ndjf.csv`
- Notebook 05 augments the NDJF catalog with peak-position diagnostics, candidate intensity metrics, a manual-review scaffold, and batch quicklook plots for visual event verification
- Notebook 06 merges nearby NDJF threshold fragments into broader synoptic episodes using configurable small-gap rules such as 6 h, 12 h, and 24 h
- Notebook 07 provides an event-by-event diagnostic atlas for convergence, satellite, OLR, and synoptic interpretation
- Notebook 08 builds the first objective subtype feature table and runs first-pass 2D, 3D, PCA, and hierarchical-clustering experiments
- Notebook 09 validates the `k = 2, 3, 4` subtype solutions using permutation-null silhouettes, resampling stability, and external-variable significance tests
- Notebook 10 turns the validated `k = 3` working subtype framework into representative-event tables and peak-time physical composite maps
- Notebooks 11-15 progressively test terrain sensitivity, frontality sensitivity, and the cleaned low-level feature framework that led to the later `k = 2` interpretation
- Notebook 16 summarizes the cleaned-cluster composites and representative cases, including the supplementary broad upper-level context plots
- Notebook 17 stores the cleaned event-field stacks and exploratory EOF products
- Notebook 18 ranks the broad cleaned `Cluster 1` family by polygon-centered moisture-flux strength
- Notebook 19 tests whether the older cleaned-cluster labels behave like a before/after timing sequence
- Notebook 20 checks the eastern Siberian high / blocking-side context
- Notebook 22 resets the classification around a simpler objective coastal-wedge versus JPCZ-polygon framework using only moisture-flux and divergence means
- Notebook 23 keeps the peak-event timing baseline, transition counts, and the future merge point for a coastal snow / precipitation impact table
- Notebook 24 is the manual-review atlas for the new workflow, tying objective labels and spell timing to moisture, divergence, quicklook, OLR, and satellite context
- Notebook 25 builds broader catalog spells first, checkpoints reusable continuous spell means, and then applies the candidate threshold profiles through time so offshore/coastal evolution can be tracked beyond event peaks
- Notebook 26 is the timing-group manual-review atlas, including synoptic funnel diagnostics and cross-section setup / rendering
- Notebook 27 is the EAWM-aware timing-group review dashboard, extending Notebook 26 with dedicated EAWM labeling controls and anomaly-based review panels
- Notebook 28 preserves the earlier single-event 3-D case-study prototype that links terrain, jet structure, low-level convergence, moisture proxy layers, and one diagnostic slice
- Notebook 29 is the clearer Yamazaki-style blocking-process notebook, separating the upper ridge, jet circulation, cold-air flux, SLP anomalies, H/L centers, and 850 hPa thermal response for the February 2018 case study
- Notebook 30 creates the expanded-catalog IMERG request inventory in Drive and provides an explicit Earthdata-login stage; it does not recalculate ERA5 divergence.
- Notebook 31 performs the only external retrieval: it reduces IMERG Final V07 granules to compact Shinoda-polygon and coastal-wedge regional rate series, checkpoints after each event, and records attempts and completion status in Drive.
- Notebook 32 reads only the backed-up Drive tables, requires a complete event inventory by default, and creates the four precipitation–convergence panels plus the correlation/regression table.
- Notebook 33 creates seasonal-background (not event-composite) figures: a broad NDJF MSLP/925-hPa wind map with objectively located Siberian High and Aleutian Low centers, and a wider regional terrain/SST/2-m-temperature/925-hPa-wind map. It saves one Drive checkpoint for each NDJF calendar month so interrupted runs resume safely.
- Notebook 34 preserves the 2000–2025 catalog, reuses its compatible monthly `D12` files read-only, calculates only missing monthly ERA5 divergence checkpoints for complete NDJF seasons 1940/41–2025/26, recomputes the full-record month-specific thresholds, and writes a temporal-overlap comparison of the two final merged catalogs.
- Notebook 36 is standalone in Colab: it embeds the reusable `weathernext_atlas.py` helpers, authenticates the approved Google account, reads the same current Drive catalog as Notebook 35, discovers exact WN2 forecast stores, and renders six panels for one selected member. It retains the nearest six-hour target on the original UTC start date (ties earlier), checks exact member/lead/level/units, and saves regional caches and exports in `JPCZcatalog_outputs/weathernext2_atlas`. Its 2023-onward study window is provisional until the operational model's training cutoff is verified. See [the Notebook 36 run guide](../docs/weathernext2-atlas.md).

37. `37_weathernext2_ensemble_verification.ipynb` — all 64 members against ERA5;
    common-case 65-rank/five-group histograms, event-conditioned reliability,
    optional regular winter reliability including non-events, and vortex strata.
38. `38_update_winter_catalog.ipynb` — standalone rolling extension of the
    established Notebook 04 detector and Notebook 06 merge, frozen monthly
    thresholds, actual Drive inventory inspection, pending-data reporting, and
    a date search for new events. Writes the shared catalog used by 35–37.

For the correct detector version, first-run inspection, November 19 example,
and the refresh sequence, see [winter catalog updates](../docs/winter-catalog-updates.md).

Notebook 35's final batch now defaults to all remaining current events at
−12 h, peak, and +12 h, with the browser's Auto Terra-to-Aqua satellite fallback.
Each event gets a three-page PDF plus per-phase PNG/PDF/CSV files in one resumable
Drive atlas. See [the batch export guide](../docs/notebook35-batch.md).
