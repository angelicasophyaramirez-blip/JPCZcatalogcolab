"""Build the standalone, manually run daily JMA archive notebook."""
import ast
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]
cells=[]
def cell(kind,name,source):
    source=textwrap.dedent(source).strip()+'\n'
    if kind=='code':ast.parse(source)
    entry=dict(cell_type=kind,id=name,metadata={},source=source.splitlines(keepends=True))
    if kind=='code':entry.update(execution_count=None,outputs=[])
    cells.append(entry)

cell('markdown','jma-intro','''
# Notebook 40 - JMA coastal-station archive and event matching

Run once each day to preserve public JMA observations in Google Drive, even when
no JPCZ event has been detected. This notebook is independent of Notebooks 35-38;
after Notebook 38 adds an event, rerun the matching cell to join its dates with
the observations already archived. It does not change the catalog or WN2 results.

The editable shortlist covers Japan Sea coastal/regional cities, with **Fukui**,
the **Kyogamisaki region** (Taiza/Mineyama), and the **Shariki region**
(Shiura/Ajigasawa/Goshogawara) marked as special interests. These are JMA stations,
not instruments at either communications site. Kyogamisaki is in Kyotango, Kyoto;
Shariki is in Tsugaru, Aomori. Fukui is retained as a separate interest area.

All available fields are preserved: precipitation, wind/direction, temperature,
humidity, snow, pressure, visibility and other fields when the station supplies
them. Availability differs by station. Raw quality flags and missing values are
retained. Missing precipitation is never replaced by zero. Overlapping 1-/3-/24-hour
precipitation values must not be summed at 10-minute sampling.

The recent **Bosai website feed** is provisional and its URLs/schema may change.
JMA also provides historical data; a separate hourly backfill is included for
**19-21 November 2026 JST** (covering the UTC 19-20 November period). The suspected
event date has not been confirmed. Backfill checks availability; it does not
assume a JPCZ occurred. Recent and historical products retain separate provenance.

This is an on-demand daily notebook, not a background scheduler. A closed or
disconnected Colab runtime does not keep collecting. A rolling two-day lookback
helps recover a missed daily run where JMA still provides those recent files.
''')
cell('code','jma-install','''
import subprocess,sys
subprocess.check_call([sys.executable,'-m','pip','install','-q','pandas>=2.2,<3','requests>=2.31,<3','lxml>=5,<7'])
''')
cell('code','jma-config','''
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')
DRIVE_ROOT=Path('/content/drive/MyDrive/JPCZcatalog_outputs')
STATION_ROOT=DRIVE_ROOT/'jma_coastal_station_archive'
SEED_ARCHIVE=DRIVE_ROOT/'jma_station_archive_initial.zip'  # Optional recovered November data; existing files are preserved.
CATALOG_PATH=DRIVE_ROOT/'jpcz_catalog_ndjf_merged_12h.csv'
RECENT_DAYS=2
INTERVAL_MINUTES=10  # 10 = fullest available cadence; 60 = smaller hourly archive.
MAX_REQUESTS_PER_RUN=400  # Completed raw responses and CSVs checkpoint individually.
RUN_RECENT_ARCHIVE=True
RUN_HISTORICAL_BACKFILL=True  # Existing completed station/dates are reused.
BACKFILL_DATES=['2026-11-19','2026-11-20','2026-11-21']  # JST calendar dates.
EVENT_PADDING_HOURS=12
''')
cell('code','jma-helpers',(ROOT/'src/jpcz_catalog/jma_station_archive.py').read_text())
cell('markdown','jma-station-title','''
## Select and review the stations

On the first run, the coastal/regional shortlist is saved to `selected_stations.csv`.
Set its `selected` column to False to exclude a station. Edits persist on Drive and
are not overwritten by later metadata refreshes. `station_candidates.csv` is a
fresh proposal each run. A station absent from the live metadata triggers a review
instead of silently substituting another location.
''')
cell('code','jma-selection','''
from IPython.display import display
if SEED_ARCHIVE.is_file():
    print('Imported existing archive files:',import_station_seed(SEED_ARCHIVE,STATION_ROOT))
stations=load_station_selection(STATION_ROOT)
print('Selected stations:',len(stations))
display(stations[['station_id','name','name_ja','latitude','longitude','altitude_m','special_interest']])
print('Editable selection:',STATION_ROOT/'selected_stations.csv')
display(stations.loc[stations.special_interest.fillna('').ne('')])
''')
cell('code','jma-daily','''
if RUN_RECENT_ARCHIVE:
    recent_status=archive_recent_stations(STATION_ROOT,stations,days=RECENT_DAYS,
        interval_minutes=INTERVAL_MINUTES,max_requests=MAX_REQUESTS_PER_RUN)
    display(recent_status.groupby('status').size().rename('timestamps').reset_index())
else:
    print('Recent retrieval is off; saved data and event matching remain available.')
''')
cell('code','jma-backfill','''
if RUN_HISTORICAL_BACKFILL and BACKFILL_DATES:
    backfill_status=backfill_historical(STATION_ROOT,stations,BACKFILL_DATES)
    display(backfill_status.groupby('status').size().rename('station-days').reset_index())
    display(backfill_status.loc[~backfill_status.status.isin(['saved','cached'])])
else:
    print('Historical backfill is off.')
''')
cell('code','jma-match-events','''
if CATALOG_PATH.is_file():
    catalog=pd.read_csv(CATALOG_PATH)
    station_matches=match_archived_stations(STATION_ROOT,catalog,padding_hours=EVENT_PADDING_HOURS)
    display(station_matches)
    print('Event/station links:',STATION_ROOT/'event_station_matches.csv')
else:
    print('Catalog not found yet. Observations are saved; rerun this cell after Notebook 38 writes the catalog.')
print('Archive folder:',STATION_ROOT)
print('Each timestamp/station-day is resumable. No ERA5 or WN2 calculations were performed.')
''')
cell('markdown','jma-sources','''
## Source and interpretation

- [JMA station metadata](https://www.jma.go.jp/bosai/amedas/const/amedastable.json)
- [JMA recent observations](https://www.jma.go.jp/bosai/map.html#contents=amedas)
- [JMA historical observations](https://www.data.jma.go.jp/stats/etrn/index.php)
- [JMA historical download FAQ](https://www.data.jma.go.jp/risk/obsdl/top/faq.html)
- [Japan MOD public location list](https://www.mod.go.jp/en/presiding/law/usfj.html)

Recent quality codes and historical quality symbols are different encodings.
They are preserved without claiming that every numeric value passed a research
quality screen. Historical column names retain their Japanese labels and units.
Hourly time 24 means midnight at the start of the following JST day; UTC is saved
alongside JST. Event matching shows temporal overlap, not proof of JPCZ causation
or complete station coverage. Raw observations can be revised by JMA.

New stations can be selected later; saved national raw-map snapshots allow their
recent observations to be recovered without downloading the same timestamp again.
''')
target=ROOT/'notebooks/40_jma_coastal_station_archive.ipynb'
target.write_text(json.dumps(dict(nbformat=4,nbformat_minor=5,metadata=dict(
    colab=dict(name=target.name,provenance=[]),kernelspec=dict(name='python3',display_name='Python 3'),
    language_info=dict(name='python',version='3.12')),cells=cells),indent=1,ensure_ascii=False)+'\n')
print(target)
