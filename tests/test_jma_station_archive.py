"""Timezone, provenance, missingness, retry and saved-data event matching."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import pandas as pd
import pytest
import requests

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jpcz_catalog import jma_station_archive as j


def test_recent_data_preserves_missing_zero_quality_and_jst_to_utc():
    data={'57066':{'temp':[None,6],'precipitation10m':[0.0,0],'wind':[4.4,0]}}
    result=j.normalize_map(data,pd.Timestamp('2026-11-19T00:10+09:00'),['57066'],
                           source_url='https://www.jma.go.jp/example',retrieved_utc='2026-11-19T01:00Z')
    assert result.time_utc.eq('2026-11-18T15:10:00+00:00').all()
    assert pd.isna(result.loc[result.variable.eq('temp'),'value'].iloc[0])
    assert result.loc[result.variable.eq('temp'),'quality_code'].iloc[0]==6
    assert result.loc[result.variable.eq('precipitation10m'),'value'].iloc[0]==0
    assert result.source_url.eq('https://www.jma.go.jp/example').all()


def test_archive_checkpoints_resume_and_failures_stay_retryable(tmp_path):
    class Response:
        text='2026-11-19T01:00:00+09:00'
        def json(self):return {'57066':{'wind':[3.0,0]}}
    class Client:
        def __init__(self):self.urls=[];self.fail=True
        def get(self,url):
            self.urls.append(url)
            if self.fail and url.endswith('20261119000000.json'):raise requests.HTTPError('404')
            return Response()
    client=Client();stations=pd.DataFrame({'station_id':['57066']})
    first=j.archive_recent_stations(tmp_path,stations,days=1,interval_minutes=60,client=client,progress=lambda _:None)
    assert first.status.tolist()==['unavailable','saved']
    client.fail=False;client.urls.clear()
    second=j.archive_recent_stations(tmp_path,stations,days=1,interval_minutes=60,client=client,progress=lambda _:None)
    assert second.status.tolist()==['saved','cached']
    assert sum('/map/' in url for url in client.urls)==1
    catalog=pd.DataFrame([dict(event_number=280,event_start='2026-11-18T16:00Z',event_end='2026-11-18T16:00Z',event_peak='2026-11-18T16:00Z')])
    matches=j.match_archived_stations(tmp_path,catalog,padding_hours=0)
    assert matches.station_id.tolist()==['57066'] and matches.observations.tolist()==[1]


def test_historical_hour_24_and_quality_symbols_are_not_zero_imputed():
    html='''<table id="tablefix1"><tr><th>時</th><th>気温(℃)</th><th>降水量(mm)</th></tr>
    <tr><td>1</td><td>-2.3 )</td><td>0.0</td></tr>
    <tr><td>24</td><td>///</td><td>--</td></tr></table>'''
    frame=j.parse_historical_hourly(html,'2026-11-19','57066','https://www.data.jma.go.jp/example')
    assert frame.time_jst.iloc[-1]=='2026-11-20T00:00:00+09:00'
    assert frame.time_utc.iloc[-1]=='2026-11-19T15:00:00+00:00'
    assert frame.value.iloc[0]==-2.3 and frame.quality_code.iloc[0]==')'
    assert pd.isna(frame.value.iloc[-1]) and frame.raw_value.iloc[-1]=='--'


def test_station_lookup_uses_exact_official_name_not_nearby_substitute():
    class Response:text='<map><area alt="福井" href="index.php?prec_no=57&amp;block_no=47616"></map>'
    class Client:
        def get(self,url):return Response()
    result=j.resolve_historical_station(dict(station_id='57066',name_ja='福井'),client=Client())
    assert result['block_no']=='47616' and result['table_kind']=='s1'
    with pytest.raises(ValueError):j.resolve_historical_station(dict(station_id='57066',name_ja='別の地点'),client=Client())


def test_seed_import_preserves_existing_selection_and_rejects_parent_paths(tmp_path):
    archive=tmp_path/'seed.zip';root=tmp_path/'archive';root.mkdir()
    (root/'selected_stations.csv').write_text('my existing selection')
    with ZipFile(archive,'w') as z:
        z.writestr('selected_stations.csv','a different selection')
        z.writestr('historical_hourly/57066/20261119.csv','saved observations')
    assert j.import_station_seed(archive,root)==1
    assert (root/'selected_stations.csv').read_text()=='my existing selection'
    with ZipFile(archive,'w') as z:z.writestr('../outside.csv','bad path')
    with pytest.raises(ValueError):j.import_station_seed(archive,root)
