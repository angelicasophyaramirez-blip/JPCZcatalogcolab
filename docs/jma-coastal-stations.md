# Daily JMA station archive

Notebook 40 runs independently of the detector. Run it once each day, even when
no event has been detected. A Colab notebook is not a background scheduling
service; it must be running to collect. Successful timestamp responses and
station-days are checkpointed individually in Drive.

The editable proposal covers Japan Sea coastal/regional cities. It explicitly
retains Fukui, Taiza/Mineyama for Kyogamisaki-region context, and
Shiura/Ajigasawa/Goshogawara for Shariki-region context. These are nearby/regional
JMA observations, not measurements at the communications sites. The official
location list places Kyogamisaki in Kyotango, Kyoto, and Shariki in Tsugaru,
Aomori. Fukui is a separate focus. Edit `selected_stations.csv` to refine coverage;
the notebook preserves edits on later runs.

## Products and provenance

- Recent provisional observations: JMA Bosai national JSON maps, default every
  ten minutes over the current and previous JST day. Each timestamp is requested
  once for all selected stations. Gzipped raw national responses allow later
  station additions without repeating the same request. A finite per-run request
  budget and bounded retries prevent unbounded retrieval.
- Historical backfill: exact station names resolve through JMA's prefecture map;
  daily hourly HTML and normalized CSV are saved separately. Existing successful
  station-days are reused. Failed/missing pages remain retryable.
- Both UTC and JST are saved. JMA hourly hour 24 is next-day midnight JST.
- All available numeric/code fields, original values, quality flags/symbols,
  source URL, retrieval time and product identity remain available. Recent quality
  codes are not confused with historical symbols. No quality screening is claimed.
- Missing or nonnumeric precipitation is not replaced with zero. Overlapping
  precipitation1h/3h/24h cannot be summed at ten-minute sampling.

Default historical dates are 19-21 November 2026 JST, covering UTC November
19-20. This is an availability check for a suspected event, not confirmation of
event occurrence. A local starting archive recovered 150 station-days for 50
stations on 2026-12-03, retaining the original HTML and 47,664 long-format rows.
If `jma_station_archive_initial.zip` is placed in the Drive output root, Notebook
40 imports missing files from it without overwriting an existing archive.

## Detector matching

After Notebook 38 updates the catalog, its date-search cell joins catalog windows
(plus/minus twelve hours) to saved station observations and writes
`jma_coastal_station_archive/event_station_matches.csv`. The match lists original
archive files and variables; it establishes temporal overlap, not completeness,
independent sample counts or JPCZ causation. It scans bounded observation chunks
rather than loading an entire winter into RAM. Notebook 40 can refresh the same
links whenever new observations arrive.

Sources: [JMA recent stations](https://www.jma.go.jp/bosai/amedas/const/amedastable.json),
[historical observations](https://www.data.jma.go.jp/stats/etrn/index.php),
[historical-download FAQ](https://www.data.jma.go.jp/risk/obsdl/top/faq.html),
[official public site locations](https://www.mod.go.jp/en/presiding/law/usfj.html).
The Bosai website feed is not a guaranteed stable public API; schema/availability
errors are reported rather than replaced by a different data product.
