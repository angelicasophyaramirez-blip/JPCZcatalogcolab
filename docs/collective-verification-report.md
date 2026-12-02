# Collective assessment and per-event CDF pages

Notebook 37 section 9 now starts the collected PDF with a collective assessment.
It needs only the saved scalar results in Drive, plus the notebook plotting/PDF
dependencies. It does not need an ERA5/WN2 reader, Cloud credentials, the event
batch, or a completed union climatology. The optional dependency check installs
only pypdf when absent. Weather-retrieval defaults remain off.

For the current divergence results the order is:

1. Page 1: both event categories, all three regions and all three leads, with
   mean CRPS, reference CRPS, CRPSS, Brier error and empirical ROC AUC together.
2. Pages 2-10: one region/lead per page, with grouped ranks, fixed-bin reliability,
   empirical ROC and a shared table of counts and scores. One threshold crossing
   and non-crossing count is reported per case, not per member.
3. The event CDF appendix: one page per event and region, with all three leads.
   For 39 events and three regions this is 117 pages, grouped by region and
   observed category. Bookmarks and `event_cdf_page_index.csv` identify each page.
4. Existing saved plots follow, including any saved CORP views. Their methods and
   sampling are retained rather than silently replaced by the new overview.

For additional fields, the collective/detail pages repeat independently by field
and pressure level. Missing probability pairs or one outcome class yield missing
probability diagnostics or undefined AUC, not artificial zero values. Original
region results use their own saved paired reference scores. Union-reference
scores are never filled using the two original scalar climatologies.

## CDF illustrations and CRPS

Each event/region page shows the empirical CDF of the 64 equally weighted WN2
members and the ERA5 observation's step CDF. The lower strip shows the **squared**
CDF difference. The sum of its interval width times height equals empirical CRPS.
The integral is checked against the saved CRPS before writing the page. Merely
shading the ordinary gap between the CDF curves would not illustrate this score.
Reference case CRPS and reference-minus-model improvement appear when matching
saved paired scores exist. Per-case skill ratios are not averaged.

Each page has PDF, PNG, interval-audit CSV and a content-signature marker. Later
runs reuse unchanged event pages. The collective tables are rebuilt from current
saved data. The original CSVs, figures and checkpoints are not modified.

## Statistical interpretation

- CRPS is a nonnegative loss in the field's units; zero is perfect. CRPSS is the
  ratio-of-means skill score in percent; positive is better than the specified
  reference and negative is worse. Missing reference results display `--`.
- Brier is a binary probability error. No independent Brier skill score is
  invented when its reference probabilities were not saved.
- ROC uses every distinct saved probability threshold, groups ties, and integrates
  the empirical curve by the trapezoid rule. It is not the binormal ROC fit in
  Ebert's rare-event slide. Counts expose sparse outcome classes.
- Five rank groups and five fixed probability bins preserve the advisor-requested
  display. They do not add independent events. The fixed-bin curve is distinct
  from a saved CORP/PAV curve, which remains in the appendix.
- Leaving each winter group out in turn gives a sensitivity range for mean CRPS.
  This is **not** a confidence interval or significance test. Winter labels use
  ending year (November/December belong to the following January/February winter).
- All conclusions are conditional on ERA5-selected JPCZ cases and the configured
  instantaneous regional-mean threshold, not winter-wide JPCZ occurrence.

`assessment/collective_statistics.csv`, settings JSON and page indexes accompany
the figures in the download ZIP. The collection includes only the current
generated-output manifest, avoiding stale unselected assessment pages. To omit
the case appendix for a quick refresh, set `INCLUDE_EVENT_CDF_PAGES = False`.

Section 9 uses Colab download buttons rather than localhost file links. Section
9a can download the already-generated full PDF, summary PDF or ZIP independently
after mounting Drive, without rebuilding figures or rerunning the assessment.

Methods: [Ebert (2007)](https://www.ecmwf.int/sites/default/files/elibrary/2007/15489-verification-probability-forecasts.pdf),
[ECMWF CRPSS guidance](https://www.ecmwf.int/en/newsletter/153/meteorology/25-years-ensemble-forecasting-ecmwf).
