# Vortex versus non-vortex verification update

The observed event categories already exist in Notebook 35. Notebooks 36 and 37
read that saved screen by exact event start/end/peak identity. An event with a
completed positive result is Vortex; a completed negative is Non-vortex. Missing,
failed, ambiguous or unchecked results remain Unknown. The label update fixes
figures that previously displayed an unchecked event as Non-vortex-associated.
It does not change the screen, detector, catalog event numbers or weather values.

The proposal treats upper/interior/surface PV-source attribution as a separate
piecewise-inversion analysis. This update does not create an upper-level-driven
classifier or require new physical composites. Existing composites and saved
case maps remain useful; their group definitions should be read from their own
metadata rather than inferred from a filename or an older cluster label.
Per-event PV-source results can later be joined to verification using the exact
event identity (`review_key`); they are not inferred from the vortex flag here.

## Event category versus spatial averaging region

Vortex and Non-vortex are event categories. The JPCZ polygon and coastal wedge
are spatial regions, each evaluated within both categories. Both existing shapes
and their overlap are retained. A union would be a new spatial statistic, would
need new grid-level reduction and reference values, and cannot be reconstructed
by averaging the two overlapping saved polygon means. It is not needed to make
the event-category comparison. Optional section 8 now adds a separate true-union
trial alongside both regions; see [the union run guide](combined-union-verification.md).

## Updated notebooks

- **35:** an explicit Category filter, current observed labels, and Unknown on
  unchecked cases. Existing map/batch settings, detector and vortex screen stay
  compatible. The browser filter does not narrow the separate full-catalog batch.
  Do not rerun the full weather batch just to update verification plots.
- **36:** a Category browser filter; `BATCH_EVENT_GROUP` is a separate explicit
  batch selection. Default All preserves the previous batch inventory. Existing
  completed maps are reused. Native member labels remain visible. The existing
  Ertel-PV map diagnostic is retained.
- **37:** five rank groups, five fixed probability bins, and vortex/non-vortex
  comparisons are the primary views. All and Unknown outputs are retained. CORP
  remains an optional companion and is not altered by the fixed-bin display.
  `DISPLAY_EVENT_GROUPS` controls the per-category previews. Case counts, five-bin
  counts, ranks and mean case CRPS are saved in `event_group_comparison/` under
  each field result folder. Each category uses its complete common sample at all
  three leads. The event audit includes selected cases lacking forecast inputs.
- **39:** reads the same current saved screen without rescanning. It can filter
  and order the event PDFs by category and exports category-specific combined
  PDFs when under the size limit. Existing per-event source figures are read-only.
- **38:** no detector/catalog-update change is needed.

## Run existing verification without weather retrieval

In updated Notebook 37, `LOAD_SAVED_RESULTS_ONLY = True` is the default. Use the
same fields and study dates as the saved run. Run setup and the saved-table stage,
then section 5 for category counts, rank comparison and CRPS comparison. Section
6 exports reliability plots and counts. This reuses saved member/reference/rank
CSVs. New observations or forecast fields are not downloaded in saved-only mode.

Section 5d uses the completed frozen ERA5 reference for All, Vortex, Non-vortex
and Unknown CRPSS separately. Each category uses the same reference distribution
and the same paired case subset in both means. Skill remains
`100 * (1 - mean(model case CRPS) / mean(reference case CRPS))`; individual-case
skill ratios are not averaged. A missing reference or an empty category is
reported explicitly. Follow the reference-preview stage first, without enabling
historical retrieval when that reference is already complete.

## Optional PV verification

Notebook 37 now accepts, for example:

```python
VERIFY_FIELDS = [
    {'field': 'divergence', 'level': 925, 'threshold': -2.0, 'direction': 'less'},
    {'field': 'ertel_pv', 'level': 500, 'threshold': None, 'direction': 'greater'},
]
```

Leave divergence as the only entry to replot the existing work. Adding PV needs
the PV inputs unless already saved; set `LOAD_SAVED_RESULTS_ONLY = False` for
that explicit retrieval. Four members are processed at a time, with existing
per-group checkpoints and bounded workers. WN2 and ERA5 use the same three
pressure levels: e.g. 400/500/600 for 500 hPa, 850/925/1000 for 925 hPa. ERA5's
denser native levels do not silently change the derivative. The dry hydrostatic
Ertel-PV formula retains horizontal-theta/vertical-shear and absolute-vorticity
terms, and reports PVU. This is a field diagnostic, not PV inversion or attribution.

`threshold=None` produces PV ranks and CRPS without inventing a binary PV event.
Choose a reliability threshold from the scientific analysis before evaluating it.
Pressure-level below-ground values are still unmasked, as in the existing atlas.
The full formula is documented in the [MetPy reference](https://unidata.github.io/MetPy/latest/api/generated/metpy.calc.potential_vorticity_baroclinic.html).

The reliability target remains an instantaneous polygon-mean threshold crossing
within ERA5-selected cases. It is not the full trailing-D12 JPCZ detector event,
and neither 64 members nor five probability bins adds independent observed cases.
Scheduled winter verification, including non-events, remains a separate optional
stage. ERA5-selected rank distributions need not be uniform under conditioning.
