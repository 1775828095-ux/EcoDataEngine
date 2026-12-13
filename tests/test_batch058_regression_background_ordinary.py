"""The original elevation, raw station-file roles and forecast are automatically distinct."""
from contextlib import ExitStack
import inspect
import numpy as np
import pytest

from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.station_rf_pchip_background import REGRESSION_NAME,RESOURCE
from ecodata.desktop.workflow_inputs import bind_workflow_inputs
from test_batch058_station_rf_role_positive import R,RB,regression,KP as V
import test_batch053_independent_idw_background_rf as desk

def fixtures():
    namespace={**desk.__dict__,"A":R,"B":RB,"V":V,"IDW_NAME":REGRESSION_NAME}
    a=inspect.getsource(desk.proposal)
    before="    c,base,a,b=input_tables()"
    after="""    c,base,a,b=regression()
    (terrain,)=c.auxiliaries
    terrain=terrain.assign_attrs(ecodata_resource_role='auxiliary',ecodata_resource_for=base.attrs['source_id'],
        ecodata_resource_variable=V,ecodata_resource_provenance='surveyed_geometry',split='train')
    terrain.to_netcdf(folder/'d-original-static-elevation.nc')"""
    assert before in a
    exec(a.replace(before,after),{**namespace,"regression":regression},namespace)
    exec(inspect.getsource(desk.product).replace("actual_distinct_IDW_station_cohorts","actual_distinct_regression_station_cohorts"),namespace)
    return namespace["proposal"],namespace["product"]

def test_ordinary_scanner_two_actual_station_sources_and_static_elevation_verified(tmp_path):
    proposal,product=fixtures()
    s,o,base=proposal(tmp_path/"first")
    pairs={(q["node"],q["role"]) for q in o["automatic_connections"]}
    assert pairs=={("A","observations"),("A","auxiliary"),("B",RESOURCE)}
    v,report=product(s,o,base)
    d,*_=product(*proposal(tmp_path/"a",edit="A"))
    e,*_=product(*proposal(tmp_path/"b",edit="B"))
    assert np.max(abs(d-v))>.14 and np.max(abs(e-v))>.17
    assert o["sample_plan"]["status"]=="native_trial_only" and "formal_acceptance" not in report
    with ExitStack() as stack,pytest.raises(ValueError,match="冻结验收分区"):
        bind_workflow_inputs(s,o["field_bindings"],o["graph"],stack,resources=o["resource_bindings"],
          registry=platform_registry(),sample_phase="acceptance",variable=V)
