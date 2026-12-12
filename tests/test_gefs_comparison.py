"""Exact-time plans, honest archive products, bounded downloads, and durable restarts."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jpcz_catalog import forecast_comparison as c
from jpcz_catalog import gefs_archive as g


def test_original_regions_fit_the_approved_half_degree_grid():
    from jpcz_catalog.weathernext_atlas import POLYGONS
    coverage=g.polygon_grid_coverage(POLYGONS)
    half=coverage.loc[coverage.grid_degrees.eq(.5)].set_index('polygon')
    assert half.loc['JPCZ polygon','centre_cells']==71
    assert half.loc['Coastal wedge','centre_cells']==70
    assert half.fully_contained_boxes.gt(1).all()
    assert coverage.usable.all()


def cases():
    return pd.DataFrame([dict(event_number=247,review_key='case-247',event_start_utc='2023-11-16T14:00:00Z',
        event_end_utc='2023-11-17T00:00:00Z',event_peak_utc='2023-11-16T18:00:00Z',
        valid_time_utc='2023-11-16T12:00:00Z',vortex_classification='Vortex')])


def test_four_cycles_keep_valid_time_and_label_actual_forecast_hours():
    schedule=c.comparison_schedule(cases(),days=(1,3,5,6),all_cycles=True)
    one=schedule.loc[schedule.nominal_lead_days.eq(1)]
    assert one.lead_hours.tolist()==[36,30,24,18]
    assert one.forecast_hour_file_label.tolist()==['f036','f030','f024','f018']
    assert one.matched_original_timing.tolist()==[False,False,True,False]
    assert schedule.valid_time_utc.nunique()==1 and schedule.review_key.nunique()==1
    six=schedule.loc[schedule.nominal_lead_days.eq(6)&schedule.matched_original_timing].iloc[0]
    assert six.forecast_hour_file_label=='f144'
    with pytest.raises(ValueError,match='exact'):
        c.comparison_schedule(cases().assign(valid_time_utc='2023-11-16T14:00:00Z'))


def test_frozen_intersection_is_immutable_and_fields_must_agree(tmp_path):
    sources=[]
    for field in ('divergence','height'):
        path=tmp_path/field;path.mkdir();sources.append(path)
        cases().assign(in_common_sample=True,member_count=64).to_csv(path/'case_ranks.csv',index=False)
    frozen=c.freeze_comparison_cases(sources,tmp_path/'frozen')
    assert len(frozen)==1
    pd.testing.assert_frame_equal(frozen,c.freeze_comparison_cases(sources,tmp_path/'frozen'))
    frame=pd.read_csv(sources[1]/'case_ranks.csv');frame['valid_time_utc']='2023-11-16T18:00:00Z'
    frame.to_csv(sources[1]/'case_ranks.csv',index=False)
    with pytest.raises(ValueError,match='disagree'):c.freeze_comparison_cases(sources,tmp_path/'frozen')
    assert pd.read_csv(tmp_path/'frozen/frozen_cases.csv').valid_time_utc.iloc[0]=='2023-11-16T12:00:00Z'


def test_saved_wn2_requires_exact_initialization_and_complete_members(tmp_path):
    schedule=c.comparison_schedule(cases(),days=(1,),all_cycles=True)
    request=schedule.loc[schedule.matched_original_timing].iloc[0].to_dict()
    values=[]
    for region in ('JPCZ polygon','Coastal wedge'):
        values.extend({**request,'polygon':region,'member':str(i),'value':float(i)} for i in range(64))
    pd.DataFrame(values).to_csv(tmp_path/'member_values.csv',index=False)
    pd.DataFrame([{**request,'polygon':r,'value':0.} for r in ('JPCZ polygon','Coastal wedge')]).to_csv(tmp_path/'era5_reference.csv',index=False)
    coverage=c.saved_input_coverage(schedule,{'height_500hpa':tmp_path})
    assert coverage.wn2_status.eq('saved').sum()==1
    assert coverage.era5_status.eq('saved').sum()==4
    assert coverage.loc[coverage.wn2_status.eq('saved'),'lead_hours'].iloc[0]==24
    # A duplicate cannot replace a missing member.
    values[-1]['member']='62';pd.DataFrame(values).to_csv(tmp_path/'member_values.csv',index=False)
    assert not c.saved_input_coverage(schedule,{'height_500hpa':tmp_path}).wn2_status.eq('saved').any()


def test_operational_member_paths_and_120_hours():
    key=g.object_key('2023-11-11T12Z',120,'gep30','0p50')
    assert key=='gefs.20231111/12/atmos/pgrb2ap5/gep30.t12z.pgrb2a.0p50.f120'
    for member in ('geavg','gespr','gep31'):
        with pytest.raises(ValueError):g.object_key('2023-11-11T12Z',120,member,'0p50')


INDEX='''1:0:d=2023111512:TMP:500 mb:24 hour fcst:ENS=+1
2:20:d=2023111512:HGT:500 mb:24 hour fcst:ENS=+1
3:40:d=2023111512:TMP:925 mb:24 hour fcst:ENS=+1
4:60:d=2023111512:UGRD:925 mb:24 hour fcst:ENS=+1
5:80:d=2023111512:VGRD:925 mb:24 hour fcst:ENS=+1
6:100:d=2023111512:PRMSL:mean sea level:24 hour fcst:ENS=+1
'''


def test_inventory_uses_next_record_not_next_selected_field():
    records=g.parse_index(INDEX)
    height=g.selected_records(records,'height_500hpa','2023-11-15T12Z')[0]
    assert height['start']==20 and height['end']==39
    assert records[-1]['end'] is None
    with pytest.raises(LookupError):g.selected_records(g.parse_index(INDEX.splitlines()[-1]),'height_500hpa','2023-11-15T12Z')
    with pytest.raises(ValueError,match='initialization'):g.selected_records(records,'height_500hpa','2023-11-16T12Z')


class Response:
    def __init__(self,status=206,payload=b'GRIBabcdefghijkl7777',headers=None,text=''):
        self.status_code=status;self.payload=payload;self.headers=headers or {'Content-Range':'bytes 20-39/120'};self.text=text
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def raise_for_status(self):pass
    def iter_content(self,*args):yield self.payload


class Session:
    def __init__(self,response):self.response=response;self.calls=[]
    def get(self,*args,**kwargs):self.calls.append((args,kwargs));return self.response


def test_byte_range_cannot_silently_become_whole_file_download():
    record={'start':20,'end':39}
    session=Session(Response())
    assert g.fetch_record('sample',record,session=session).startswith(b'GRIB')
    assert session.calls[0][1]['headers']['Range']=='bytes=20-39'
    with pytest.raises(ValueError,match='full-file'):
        g.fetch_record('sample',record,session=Session(Response(status=200)))
    with pytest.raises(ValueError,match='Incomplete'):
        g.fetch_record('sample',record,session=Session(Response(payload=b'GRIBshort7777')))
    with pytest.raises(ValueError,match='Unexpected'):
        g.fetch_record('sample',record,session=Session(Response(headers={'Content-Range':'bytes 0-19/120'})))


def test_inventory_saved_without_refetch_and_missing_fields_remain_missing(tmp_path):
    session=Session(Response(text=INDEX))
    records,reused=g.cached_inventory('a-key',tmp_path,session=session)
    assert not reused and len(records)==6
    records,reused=g.cached_inventory('a-key',tmp_path,session=session)
    assert reused and len(session.calls)==1
    path=next(tmp_path.glob('*.json'));data=json.loads(path.read_text());data['text']='corrupted'
    path.write_text(json.dumps(data));g.cached_inventory('a-key',tmp_path,session=session)
    assert len(session.calls)==2


def test_member_checkpoint_survives_restart_and_detects_corruption(tmp_path,monkeypatch):
    request=c.comparison_schedule(cases(),days=(1,),all_cycles=False).iloc[0].to_dict()
    request.update(member='gep01',product='0p50',field_id='height_500hpa',object_key='fixture')
    monkeypatch.setattr(g,'cached_inventory',lambda *a,**k:(g.parse_index(INDEX),True))
    calls=[]
    def fetch(*args,**kwargs):calls.append(1);return b'GRIBtest7777'
    monkeypatch.setattr(g,'fetch_record',fetch)
    def decode(*args):return dict(lat=np.arange(32,49,.5),lon=np.arange(124,147,.5),value=np.full((34,46),5500.))
    polygons={'region':[(129,35),(139,35),(139,44),(129,44)]}
    first=g.retrieve_member_field(request,tmp_path,polygons,decoder=decode)
    assert first['complete'] and first['polygon_values']['region']==pytest.approx(5500)
    second=g.retrieve_member_field(request,tmp_path,polygons,decoder=decode)
    assert second['cache_hit'] and len(calls)==1
    Path(first['grid_file']).write_bytes(b'partial write')
    assert g.valid_checkpoint(request,tmp_path,polygons) is None
    g.retrieve_member_field(request,tmp_path,polygons,decoder=decode)
    assert len(calls)==2


def test_spherical_divergence_has_correct_signed_units():
    lat=np.arange(32,49,.5);lon=np.arange(124,147,.5)
    lam=np.deg2rad(lon);u=np.broadcast_to(-2*lam,(len(lat),len(lon))).copy()
    block={'lat':lat,'lon':lon,'value':u}
    field=g.derived_field({'UGRD':block,'VGRD':{**block,'value':np.zeros_like(u)}},'divergence_925hpa')
    exact=-2/(g.EARTH_RADIUS_M*np.cos(np.deg2rad(field['lat'])))[:,None]*1e5
    np.testing.assert_allclose(field['value'],np.broadcast_to(exact,field['value'].shape),rtol=1e-10)
    assert field['units']=='10⁻⁵ s⁻¹' and (field['value']<0).all()


def test_resolution_pending_never_calls_retrieval(tmp_path):
    def forbidden(*a,**k):pytest.fail('No weather retrieval while product decision pending.')
    assert g.retrieve_plan(pd.DataFrame(),tmp_path,{},product=None,runner=forbidden,progress=lambda _:None).empty


def test_cached_resume_reports_progress_and_never_downloads(tmp_path,monkeypatch):
    schedule=c.comparison_schedule(cases(),days=(1,),all_cycles=False)
    plan=g.inventory_plan(schedule,products=('0p50',),members=g.PERTURBED_MEMBERS[:13])
    monkeypatch.setattr(g,'valid_checkpoint',lambda *args:{'complete':True})
    def forbidden(*args):pytest.fail('Validated saved members must not be downloaded again.')
    messages=[]
    status=g.retrieve_plan(plan,tmp_path,{},product='0p50',runner=forbidden,progress=messages.append)
    assert len(status)==26 and status.status.eq('saved').all()
    assert messages[0].startswith('GEFS resume: checking 26')
    assert any('25/26 checked; 25 saved checkpoints reused; 0 retrievals' in m for m in messages)
    progress=json.loads((tmp_path/'retrieval_progress.json').read_text())
    assert progress['processed']==26 and progress['reused_this_pass']==26
    assert progress['attempted_this_pass']==0 and progress['updated_utc']
    # Export progress must also remain visible when no valid grids are found.
    monkeypatch.setattr(g,'valid_checkpoint',lambda *args:None)
    messages.clear()
    assert g.collect_member_values(plan,tmp_path,{},product='0p50',progress=messages.append).empty
    assert any('26/26' in m for m in messages)


def test_metadata_limit_is_enforced_even_with_corrupt_cached_indexes(tmp_path):
    schedule=c.comparison_schedule(cases(),days=(1,),all_cycles=False)
    plan=g.inventory_plan(schedule,products=('0p50',),members=('gep01','gep02'))
    root=tmp_path/'indexes';root.mkdir()
    import hashlib
    for key in plan.object_key.unique():
        (root/(hashlib.sha256(key.encode()).hexdigest()+'.json')).write_text('broken cache')
    session=Session(Response(text=INDEX))
    result=g.audit_inventory(plan,tmp_path,max_objects=1,session=session,progress=lambda _:None)
    assert len(session.calls)==1
    assert set(result.status)=={'available','not_checked'}


def test_wn2_cycle_extension_preserves_exported_values_on_resume(tmp_path):
    from types import SimpleNamespace
    schedule=c.comparison_schedule(cases(),days=(1,),all_cycles=True)
    coverage=c.saved_input_coverage(schedule,{'height_500hpa':tmp_path/'original'})
    archive=SimpleNamespace(root='test-archive',overrides={})
    spec=SimpleNamespace(key='height',level=500,units='m')
    calls=[]
    def worker(kind,payload):
        request=payload['request'];calls.append(request['lead_hours'])
        return dict(init_time=request['init_time'],valid_time=request['valid_time'],lead_hours=request['lead_hours'],
            members=[str(i) for i in range(64)],values={r:list(np.arange(64,dtype=float)) for r in ('JPCZ polygon','Coastal wedge')})
    destination=tmp_path/'extension'
    c.resume_wn2_extension(coverage,archive,destination,{'height_500hpa':spec},worker,max_requests=1,progress=lambda _:None)
    assert calls==[36]
    refreshed=c.saved_input_coverage(schedule,{'height_500hpa':tmp_path/'original'},
                                   supplemental_members=destination/'member_values.csv')
    assert refreshed.wn2_status.eq('saved').sum()==1
    calls.clear()
    c.resume_wn2_extension(refreshed,archive,destination,{'height_500hpa':spec},worker,max_requests=1,progress=lambda _:None)
    assert calls==[30]
    exported=pd.read_csv(destination/'member_values.csv')
    assert len(exported)==256 and set(exported.lead_hours)=={30,36}
