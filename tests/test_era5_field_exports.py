"""Spatial ERA5 export reuse, revision safety, and Notebook 39 interoperability."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from PIL import Image
from reportlab.pdfgen.canvas import Canvas

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from jpcz_catalog.era5_field_exports import (
    era5_export_plan,export_era5_field_job,index_era5_grid_caches,
    run_era5_field_exports,make_era5_field_runner,read_era5_figure_manifests,
    redraw_saved_height_contours,HEIGHT_RENDER_STYLE,
)
from jpcz_catalog.figure_report import scan_saved_figures,prepare_report_inventory


def catalog(date='2023-01-23'):
    return pd.DataFrame([dict(event_number=242,event_start=date+'T19:00Z',
        event_end=date+'T23:00Z',event_peak=date+'T21:00Z')])


def job(date='2023-01-23',field='height',level=500):
    return era5_export_plan(catalog(date),[dict(field=field,level=level)],domain=(125.,126.,33.,34.),offsets=[0],include_verification_target=False)[0]


def source(job,*,revision='v1',final='2025-12-31',height=5000.):
    lat=np.arange(32.5,34.51,.25);lon=np.arange(124.5,126.51,.25)
    shape=(1,4,len(lat),len(lon))
    ds=xr.Dataset({
        'geopotential':(('time','level','latitude','longitude'),np.full(shape,height*9.80665),{'units':'m2 s-2'}),
        'u_component_of_wind':(('time','level','latitude','longitude'),np.full(shape,3.),{'units':'m s-1'}),
        'v_component_of_wind':(('time','level','latitude','longitude'),np.full(shape,4.),{'units':'m s-1'}),
        'temperature':(('time','level','latitude','longitude'),np.full(shape,270.),{'units':'K'}),
    },coords={'time':[pd.to_datetime(job['valid_time'],utc=True).tz_localize(None)],
        'level':[500,850,925,1000],'latitude':lat,'longitude':lon})
    ds.attrs=dict(valid_time_stop=final,valid_time_stop_era5t='2027-01-01',last_updated=revision)
    return ds


def render(ds,job,pdf,png):
    c=Canvas(str(pdf));c.drawString(30,700,f"Synthetic ERA5 {job['field']} {float(ds.value.mean())}");c.save()
    Image.new('RGB',(20,20),'teal').save(png)


def forbidden():raise AssertionError('Archive must not be opened for compatible final saved products.')


def test_height_planning_skips_unrelated_35_cache_and_direct_job_cache(tmp_path):
    legacy=tmp_path/'imerg_manual_case_review/map_cache';legacy.mkdir(parents=True)
    (legacy/'imerg_subset.nc').write_bytes(b'not relevant')
    (legacy/'era5_old_925.nc').write_bytes(b'not a 500 hPa source')
    own=tmp_path/'era5_field_exports/regional_cache';own.mkdir(parents=True)
    (own/'field.nc').write_bytes(b'checked by exact field identity in its worker')
    messages=[]
    result=index_era5_grid_caches([legacy,own],tmp_path/'index.json',jobs=[job()],
        probe=lambda *_:forbidden(),progress=messages.append)
    assert result==[] and any('Skipping Notebook 35' in message for message in messages)
    assert any('looked up directly' in message for message in messages)


def test_header_timeout_is_checkpointed_and_other_files_continue(tmp_path):
    import subprocess
    root=tmp_path/'old';root.mkdir()
    for name in ('a.nc','b.nc'):(root/name).write_bytes(b'fixture')
    index_path=tmp_path/'index.json';called=[]
    def probe(path,timeout):
        called.append((path.name,timeout))
        current=json.loads(index_path.read_text())
        assert any(row['path']==str(path.absolute()) and row['status']=='probing' for row in current)
        if path.name=='a.nc':raise subprocess.TimeoutExpired('header',timeout)
        return dict(status='compatible_candidate',reference_product='ERA5',valid_time=job()['valid_time'])
    result=index_era5_grid_caches([root],index_path,probe=probe,progress=lambda _:None,per_file_timeout=2)
    assert len(called)==2 and all(timeout<=2 for _,timeout in called)
    assert {row['status'] for row in result}=={'read_timeout','compatible_candidate'}
    assert json.loads(index_path.read_text())==result


def test_figure_lookup_does_not_walk_every_cache_subdirectory(tmp_path,monkeypatch):
    root=tmp_path/'root';folder=root/'era5_field_exports';folder.mkdir(parents=True)
    pd.DataFrame([dict(source='ERA5',figure='map.pdf')]).to_csv(folder/'figure_manifest.csv',index=False)
    monkeypatch.setattr(Path,'rglob',lambda *_args,**_kwargs:forbidden())
    result=read_era5_figure_manifests([root],progress=lambda _:None)
    assert len(result)==1 and result[0]['figure']==str(folder/'map.pdf')


def test_final_export_and_redraw_reuse_without_archive(tmp_path):
    task=job();calls=[]
    def opener():calls.append(1);return source(task)
    first=export_era5_field_job(task,tmp_path,opener=opener,renderer=render)
    assert first['status']=='computed' and len(calls)==1
    assert first['units']=='m' and first['reference_product']=='ERA5'
    with xr.open_dataset(next((tmp_path/'regional_cache').glob('*.nc'))) as cached:
        np.testing.assert_allclose(cached.value,5000.)
    second=export_era5_field_job(task,tmp_path,opener=forbidden,renderer=render)
    assert second['status']=='cached_figure'
    Path(second['figure']).unlink()
    third=export_era5_field_job(task,tmp_path,opener=forbidden,allow_download=False,renderer=render)
    assert third['status']=='cached_grid' and Path(third['figure']).is_file()
    # The real isolated launcher also reuses the completed file without cloud access.
    isolated=make_era5_field_runner(timeout=30)(dict(job=task,output_root=str(tmp_path),allow_download=False))
    assert isolated['status']=='cached_figure'


def test_existing_spatial_grid_reused_but_scalars_and_anomalies_are_not(tmp_path):
    task=job();root=tmp_path/'old_era5';root.mkdir()
    ds=source(task)
    ds.attrs.update(source_store=task['source_store'],reference_product='ERA5')
    ds.to_netcdf(root/'saved_native.nc')
    unknown=xr.Dataset({'regional_mean':xr.DataArray(2.)})
    unknown.to_netcdf(root/'scalar.nc')
    index=index_era5_grid_caches([root],tmp_path/'index.json')
    assert {row['status'] for row in index}=={'compatible_candidate','unverified'}
    result=export_era5_field_job(task,tmp_path/'export',index,allow_download=False,opener=forbidden,renderer=render)
    assert result['status']=='cached_grid' and result['cache_source'].endswith('saved_native.nc')
    # A field called z500 without exact conversion/provenance is not a substitute.
    anomaly=xr.Dataset({'z500':(('lat','lon'),np.zeros((3,3)))},coords={'lat':[33,33.5,34],'lon':[125,125.5,126]})
    anomaly.to_netcdf(root/'anomaly.nc')
    revised=index_era5_grid_caches([root],tmp_path/'index.json')
    assert next(row for row in revised if row['path'].endswith('anomaly.nc'))['status']=='unverified'


def test_preliminary_revision_refresh_and_no_zero_cache(tmp_path):
    task=job('2026-11-18');calls=[];revision=['v1'];height=[5000.]
    def opener():calls.append(1);return source(task,revision=revision[0],final='2026-08-31',height=height[0])
    first=export_era5_field_job(task,tmp_path,opener=opener,renderer=render)
    assert first['reference_product']=='ERA5T'
    second=export_era5_field_job(task,tmp_path,opener=opener,renderer=render)
    assert second['status']=='cached_figure' and len(calls)==2  # Metadata revision still checked.
    revision[0]='v2';height[0]=5100.
    changed=export_era5_field_job(task,tmp_path,opener=opener,renderer=render)
    assert changed['status']=='computed' and changed['archive_revision']=='v2'
    with xr.open_dataset(next((tmp_path/'regional_cache').glob('*.nc'))) as saved:np.testing.assert_allclose(saved.value,5100.)
    bad=source(task);bad['geopotential'][:]=np.nan
    with pytest.raises(ValueError,match='missing cells'):
        export_era5_field_job(task,tmp_path/'missing',opener=lambda:bad,renderer=render)
    assert not list((tmp_path/'missing/regional_cache').glob('*.nc'))


def test_cache_only_contour_redraw_preserves_grids_and_preliminary_revision(tmp_path,monkeypatch):
    task=job('2026-11-18')
    first=export_era5_field_job(task,tmp_path,
        opener=lambda:source(task,revision='saved-v1',final='2026-08-31'),renderer=render)
    first.pop('render_style')  # Legacy shading-only figure.
    Path(first['metadata_file']).write_text(json.dumps(first))
    pd.DataFrame([first]).to_csv(tmp_path/'figure_manifest.csv',index=False)
    grid=next((tmp_path/'regional_cache').glob('*.nc'));before=grid.read_bytes()
    monkeypatch.setattr(xr,'open_zarr',lambda *_args,**_kwargs:forbidden())
    called=[]
    def redraw(ds,task,pdf,png):
        called.append(1);assert ds.attrs['archive_revision']=='saved-v1'
        render(ds,task,pdf,png)
    result=redraw_saved_height_contours(tmp_path,renderer=redraw,progress=lambda _:None)
    assert result.status.tolist()==['redrawn_from_saved_grid'] and len(called)==1
    assert grid.read_bytes()==before
    saved=json.loads(Path(first['metadata_file']).read_text())
    assert saved['render_style']==HEIGHT_RENDER_STYLE and saved['archive_revision']=='saved-v1'
    repeat=redraw_saved_height_contours(tmp_path,renderer=lambda *_args:forbidden())
    assert repeat.status.tolist()==['already_has_contours']


def test_cache_only_contour_gap_leaves_original_figure_intact(tmp_path,monkeypatch):
    first=export_era5_field_job(job(),tmp_path,opener=lambda:source(job()),renderer=render)
    first.pop('render_style');pd.DataFrame([first]).to_csv(tmp_path/'figure_manifest.csv',index=False)
    next((tmp_path/'regional_cache').glob('*.nc')).unlink()
    before=Path(first['figure']).read_bytes()
    monkeypatch.setattr(xr,'open_zarr',lambda *_args,**_kwargs:forbidden())
    result=redraw_saved_height_contours(tmp_path,renderer=lambda *_args:forbidden())
    assert result.status.tolist()==['cache_gap_or_failed']
    assert Path(first['figure']).read_bytes()==before


def test_plan_manifest_cache_and_exact_matched_time_enter_notebook39(tmp_path):
    events=catalog();tasks=era5_export_plan(events,[dict(field='height',level=500)],
        domain=(125.,126.,33.,34.),offsets=[0],include_verification_target=True)
    assert [task['valid_time'] for task in tasks]==['2023-01-23T21:00:00Z','2023-01-23T18:00:00Z']
    assert tasks[1]['offset_hours']==-3 and tasks[1]['time_role']=='verification_target'
    root=tmp_path/'imerg_manual_case_review';output=root/'era5_field_exports'
    def runner(payload):return export_era5_field_job(**payload,opener=lambda:source(payload['job']),renderer=render)
    status=run_era5_field_exports(tasks,output,[],job_runner=runner,progress=lambda _:None)
    assert status.status.eq('computed').all()
    repeated=run_era5_field_exports(tasks,output,[],job_runner=lambda _:forbidden(),progress=lambda _:None)
    assert repeated.status.eq('cached_figure').all()
    assets,issues=scan_saved_figures(root,tmp_path/'wn2')
    assert issues.empty and len(assets)==2
    _,selected=prepare_report_inventory(events,assets)
    assert set(selected.time_role)=={'peak_phase','verification_target'}
    # Reuse externally saved final figures before any isolated worker is launched.
    external=read_era5_figure_manifests([root])
    reused=run_era5_field_exports(tasks,tmp_path/'new_export',[],existing_figures=external,
        job_runner=lambda _:forbidden(),progress=lambda _:None)
    assert reused.cache_source.eq('existing_drive_figure').all()
    bad=assets.copy();bad.loc[bad.time_role.eq('verification_target'),'valid_time']='2023-01-23T12:00Z'
    with pytest.raises(ValueError,match='onset target'):prepare_report_inventory(events,bad)


def test_notebook_is_embedded_and_uses_isolated_jobs():
    notebook=json.loads((ROOT/'notebooks/41_era5_event_field_exports.ipynb').read_text())
    source_text='\n'.join(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type']=='code')
    import ast
    ast.parse(source_text)
    assert "FIELDS=[{'field':'height','level':500}]" in source_text
    assert 'INCLUDE_WN2_MATCHED_TIME=True' in source_text
    assert 'ALLOW_DOWNLOAD_MISSING=True' in source_text
    assert 'job_runner=make_era5_field_runner' in source_text
    assert 'earthaccess' not in source_text and 'auth.authenticate_user' not in source_text
