"""The new 144-hour forecast is retrieved once; all older physical values are reused."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jpcz_catalog import ensemble_verification as v
from jpcz_catalog.verification_leads import configure_verification_leads,DEFAULT_VERIFICATION_DAYS
from test_forecast_batch_workflow import synthetic_inputs


def test_only_day6_is_new_when_seven_leads_are_complete(tmp_path):
    catalog,archive,_=synthetic_inputs();catalog=catalog.head(1);calls=[]
    def worker(kind,payload):
        calls.append((kind,payload.get('request',{}).get('lead_hours')))
        if kind=='reference':return dict(values={r:-1. for r in v.POLYGONS},polygon_cells={r:10 for r in v.POLYGONS},
                                        source_store='synthetic',reference_product='ERA5')
        return dict(values={r:list(np.linspace(-2,0,64)) for r in v.POLYGONS},members=[str(i) for i in range(64)],
                    polygon_cells={r:10 for r in v.POLYGONS},source_store='synthetic')
    try:
        configure_verification_leads((1,3,5,7,8,9,10))
        old,_=v.run_ensemble_verification(catalog,archive,tmp_path,job_runner=worker,progress=lambda _:None)
        calls.clear();configure_verification_leads(DEFAULT_VERIFICATION_DAYS)
        assert 6 in DEFAULT_VERIFICATION_DAYS
        updated,_=v.run_ensemble_verification(catalog,archive,tmp_path,job_runner=worker,progress=lambda _:None)
        assert calls==[('forecast',144)]
        assert len(updated['case_ranks'])==16 and updated['case_ranks'].in_common_sample.all()
        pd.testing.assert_frame_equal(old['member_values'],updated['member_values'].loc[
            updated['member_values'].lead_hours.ne(144)].reset_index(drop=True))
    finally:configure_verification_leads((1,5,10))
