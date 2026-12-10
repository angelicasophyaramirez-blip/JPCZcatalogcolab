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
    for asset in assets:(tmp_path/asset['figure']).write_bytes(b'unchanged source cache')
    def source(asset,root):
        data=xr.DataArray(np.full((3,3),asset['value']),dims=('lat','lon'),coords={'lat':[35,36,37],'lon':[130,131,132]})
        path=tmp_path/asset['figure']
        if not path.is_file():raise FileNotFoundError(path)
        return data,dict(path=str(path),mtime_ns=path.stat().st_mtime_ns,bytes=path.stat().st_size,definition='same diagnostic',product='ERA5')
    monkeypatch.setattr(composites,'_physical_cache_record',source)
    manifest=composites.build_cached_physical_composites(pd.DataFrame(events),pd.DataFrame(assets),tmp_path,tmp_path/'out',fields=[('divergence',925)],progress=lambda _:None)
    assert manifest.cases.tolist()==[2,1,1]
    with xr.open_dataset(manifest.iloc[0].grid_file) as saved:
        np.testing.assert_array_equal(saved['mean'],-2.)
        np.testing.assert_array_equal(saved['count'],2)
        assert len(json.loads(saved.attrs['sample_keys']))==2
    before=Path(manifest.iloc[0].figure).stat().st_mtime_ns
    monkeypatch.setattr(composites,'_physical_cache_record',lambda *a:(_ for _ in ()).throw(AssertionError('Sealed current composite should avoid all grid reads')))
    composites.build_cached_physical_composites(pd.DataFrame(events),pd.DataFrame(assets),tmp_path,tmp_path/'out',fields=[('divergence',925)],progress=lambda _:None)
    monkeypatch.setattr(composites,'_physical_cache_record',source)
    assert Path(manifest.iloc[0].figure).stat().st_mtime_ns==before
    (tmp_path/assets[-1]['figure']).unlink()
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


def test_new_field_uses_its_own_verified_cohort_for_cached_composite(tmp_path,monkeypatch):
    key1='2023-01-01T00:00Z|2023-01-01T12:00Z|2023-01-01T06:00Z'
    key2='2023-01-02T00:00Z|2023-01-02T12:00Z|2023-01-02T06:00Z'
    cohort=pd.DataFrame([dict(review_key=key1,event_number=1,event_group='Vortex',field='height',pressure_hpa=500),
        dict(review_key=key2,event_number=2,event_group='Non-vortex',field='divergence',pressure_hpa=925)])
    cache=tmp_path/'source.nc';cache.write_bytes(b'verified source')
    source=dict(path=str(cache),mtime_ns=cache.stat().st_mtime_ns,bytes=cache.stat().st_size)
    normalized=composites._composite_key(key1);rows=[]
    for group in ('All','Vortex'):
        folder=tmp_path/group;folder.mkdir();pdf=folder/'composite.pdf';pdf.write_bytes(b'cached PDF');grid=folder/'composite.nc';grid.write_bytes(b'cached grid')
        (folder/'complete.json').write_text(json.dumps(dict(field='height',level_hpa=500,group=group,
            offsets=[-12,0,12],keys=[normalized],sources=[source]*3)))
        rows.append(dict(figure=str(pdf),grid_file=str(grid),event_group=group,field='height',level_hpa=500,
            sample_signature=composites._composite_signature([key1]),cases=1))
    pd.DataFrame(rows).to_csv(tmp_path/'composite_figure_manifest.csv',index=False)
    monkeypatch.setattr(composites,'_physical_cache_record',lambda *a:(_ for _ in ()).throw(AssertionError('No field read expected')))
    assets=pd.DataFrame(columns=['event_key','field','source','level_hpa','offset_hours','figure'])
    result=composites.build_cached_physical_composites(cohort,assets,tmp_path,tmp_path,fields=[('height',500)],progress=lambda _:None)
    assert result.cases.tolist()==[1,1] and result.event_group.tolist()==['All','Vortex']
