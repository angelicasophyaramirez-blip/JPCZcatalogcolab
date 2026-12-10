"""Missing-phase and current-cohort composite safety for repeatable casebooks."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jpcz_catalog import cached_composites as composites
from jpcz_catalog.research_casebook import audit_casebook_readiness


def test_composite_retains_signed_zero_values_and_exact_cohort(tmp_path,monkeypatch):
    from cartopy.mpl.geoaxes import GeoAxes
    monkeypatch.setattr(GeoAxes,'coastlines',lambda *a,**kw:None)  # Do not fetch map boundaries in a numerical test.
    events=[];assets=[]
    for number,group,value in ((1,'Vortex',0.),(2,'Non-vortex',-4.)):
        start=f'2023-01-0{number}T00:00Z';peak=f'2023-01-0{number}T06:00Z';end=f'2023-01-0{number}T12:00Z'
        key='|'.join((start,end,peak));events.append(dict(event_number=number,event_group=group,review_key=key))
        for offset in (-12,0,12):
            assets.append(dict(event_key=key,source='ERA5',field='divergence',level_hpa=925,offset_hours=offset,
                figure=f'phase{number}_{offset}',units='10⁻⁵ s⁻¹',value=value))
    def source(asset,root):
        data=xr.DataArray(np.full((3,3),asset['value']),dims=('lat','lon'),coords={'lat':[35,36,37],'lon':[130,131,132]})
        return data,dict(path=asset['figure'],mtime_ns=1,bytes=1,definition='same diagnostic',product='ERA5')
    monkeypatch.setattr(composites,'_physical_cache_record',source)
    manifest=composites.build_cached_physical_composites(pd.DataFrame(events),pd.DataFrame(assets),tmp_path,tmp_path/'out',fields=[('divergence',925)],progress=lambda _:None)
    assert manifest.cases.tolist()==[2,1,1]
    with xr.open_dataset(manifest.iloc[0].grid_file) as saved:
        np.testing.assert_array_equal(saved['mean'],-2.)
        np.testing.assert_array_equal(saved['count'],2)
        assert len(json.loads(saved.attrs['sample_keys']))==2
    before=Path(manifest.iloc[0].figure).stat().st_mtime_ns
    composites.build_cached_physical_composites(pd.DataFrame(events),pd.DataFrame(assets),tmp_path,tmp_path/'out',fields=[('divergence',925)],progress=lambda _:None)
    assert Path(manifest.iloc[0].figure).stat().st_mtime_ns==before
    incomplete=pd.DataFrame(assets).iloc[:-1]
    next_manifest=composites.build_cached_physical_composites(pd.DataFrame(events),incomplete,tmp_path,tmp_path/'out',fields=[('divergence',925)],progress=lambda _:None)
    assert next_manifest.event_group.tolist()==['Vortex']  # Do not relabel a partial sample as All.


def test_readiness_finds_new_case_and_missing_lead(tmp_path):
    catalog=[];assets=[];cdfs=[]
    for number in (1,2):
        event=dict(event_number=number,event_start=f'2023-01-0{number}T00:00Z',event_end=f'2023-01-0{number}T12:00Z',event_peak=f'2023-01-0{number}T06:00Z')
        key='|'.join(event[n] for n in ('event_start','event_end','event_peak'));event['review_key']=key;catalog.append(event)
        if number==1:
            file=tmp_path/'saved.pdf';file.write_bytes(b'existing')
            assets.append(dict(event_key=key,source='WN2',field='height',level_hpa=500,lead_hours=24,offset_hours=None,figure=str(file)))
            cdfs.append(dict(review_key=key,field='height',pressure_hpa=500,pdf=str(file)))
    result=audit_casebook_readiness(pd.DataFrame(catalog),pd.DataFrame(assets),pd.DataFrame(cdfs),tmp_path/'out',fields=[('height',500)],lead_days=[1,3])
    assert result['pending_events']==[2]
    missing=pd.read_csv(tmp_path/'out/missing_casebook_inputs.csv')
    assert len(missing.query("event_number==1 and stage=='forecast_map'"))==1
    assert set(missing.query("stage=='physical_phase'").notebook)=={41}
