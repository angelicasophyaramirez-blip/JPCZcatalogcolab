"""Mean panels use every native member once and resume saved four-member sums."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jpcz_catalog import weathernext_atlas as a


def test_mean_and_spread_use_all_64_members_and_reuse_completed_groups(tmp_path,monkeypatch):
    lat=np.arange(33.,47.1,.5);lon=np.arange(125.,145.1,.5)
    source=xr.Dataset(coords={'sample':np.arange(64),'lat':lat,'lon':lon,'level':[500]})
    class Archive:
        overrides={}
        root=a.ARCHIVE_ROOT
        def run(self,time):return 'synthetic/store',source
    archive=Archive();calls=[]
    def block(archive,store,source,request,spec,domain,start,stop,**kwargs):
        calls.append((start,stop))
        values=np.broadcast_to((np.arange(start,stop)+1)[:,None,None]*9.80665,(stop-start,len(lat),len(lon))).copy()
        return xr.Dataset({'geopotential':(('sample','lat','lon'),values,{'units':'m2 s-2'})},
                          coords={'sample':np.arange(start,stop),'lat':lat,'lon':lon})
    monkeypatch.setattr(a,'forecast_input_group',block)
    row=pd.Series(dict(event_number=247,review_key='fixture-247',event_start=pd.Timestamp('2023-11-16T12'),
        event_peak=pd.Timestamp('2023-11-16T18'),event_end=pd.Timestamp('2023-11-17'),
        vortex_scan_status='complete',vortex_detected=True))
    request=a.forecast_requests(row,lead_hours=(72,)).iloc[0].to_dict()
    spec=a.FIELD_PRESETS['height'];domain=(125.,145.,33.,47.)
    a.ensemble_mean_part(archive,row,request,spec,domain,tmp_path,0,16)
    assert calls==[(0,4),(4,8),(8,12),(12,16)]
    calls.clear();a.ensemble_mean_part(archive,row,request,spec,domain,tmp_path,0,16)
    assert calls==[]
    for start in (16,32,48):a.ensemble_mean_part(archive,row,request,spec,domain,tmp_path,start,start+16)
    result=a.export_ensemble_mean_map(row,request,spec,domain,tmp_path,features=False)
    with xr.open_dataset(Path(result['output_dir'])/'ensemble_mean.nc') as saved:
        np.testing.assert_allclose(saved.value,32.5)
        np.testing.assert_allclose(saved.ensemble_std,np.std(np.arange(1,65)))
        assert saved.attrs['member_count']==64
    assert Path(result['figure']).is_file()
    # Repeating the catalog mean export must not invoke any weather worker.
    # output_dir owns a figures/ subfolder in the catalog API.
    identity=a.ensemble_mean_identity(row,request,spec,domain,{})
    import shutil
    source_folder=a.ensemble_mean_folder(tmp_path,identity)
    final_folder=a.ensemble_mean_folder(tmp_path/'catalog/figures',identity)
    final_folder.parent.mkdir(parents=True,exist_ok=True);shutil.copytree(source_folder,final_folder)
    def forbidden(*args):pytest.fail('A complete mean must not retrieve members again.')
    status=a.export_catalog_ensemble_means(pd.DataFrame([row]),archive,tmp_path/'catalog',
        fields=[{'field':'height','level':500,'domain':domain}],lead_days=(3,),job_runner=forbidden,progress=lambda _:None)
    assert status.status.eq('saved').all() and 'reused' in status.detail.iloc[0]
