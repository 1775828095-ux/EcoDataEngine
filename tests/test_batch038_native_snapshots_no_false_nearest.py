from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_areal_support_boundaries import operation,run
from test_workflow_spatial_gap49 import FINE,TIME,ctx,grid,time_stamp
from test_batch034_native_pm_projection_and_linear_gaps import fixture as pm_fixture
from test_raster_pchip_scoped_interval import pipe


def test_actual_bounded_projection_skips_nearest_only_at_original_interval():
    d,c,a,_=pm_fixture()
    v=c.variable
    d[v].values[0,2,2]=3.2
    t=d.time.values[0]
    c=replace(c,parameters={"raster_target_times":[str(t)]})
    b=dict(id="B",algorithm="temporal.raster_nearest",parents=["A"],parameters={})
    p=pipe();g=dict(nodes=[a,b],output="B")
    with pytest.raises(DAGError) as e:
        p.run_graph(c,g,auto_bridge=False,allow_method_replanning=False)
    assert e.value.details["no_operation"]["preserved_original_interval"]
    assert e.value.details["no_operation"]["executed"] is False
    wrong=replace(c,parameters={"raster_target_times":[str(t+np.timedelta64(1,"h"))]})
    with pytest.raises(DAGError,match="Timed rectilinear raster"):
        p.run_graph(wrong,g,auto_bridge=False,allow_method_replanning=False)


def test_idw_verified_snapshot_no_false_time_from_foreign_station_or_export():
    raw=time_stamp(grid(FINE,shift=4))
    observations=pd.DataFrame(dict(latitude=[.35,.46,1.52,1.43],longitude=[.37,1.43,.46,1.38],
        value=[6.3,8.1,7.5,9.7],unit="1",split="train",qc_flag="VALID",time=pd.Timestamp(TIME)))
    observations.attrs.update(source_role="measured",source_id="independent-same-UTC-observations",
        time_basis="UTC",temporal_semantics="instantaneous")
    c=ctx(raw,observations=observations,parameters={"observation_crs":"EPSG:4326","raster_target_times":[str(TIME)]})
    a=operation("A","fusion.idw",["source:0"])
    b=operation("B","temporal.raster_nearest",["A"])
    out=run(c,a)
    with pytest.raises(DAGError) as e:
        run(c,a,b)
    assert e.value.details["no_operation"]["reason_code"]=="RASTER_NEAREST_ALREADY_AT_VERIFIED_SINGLE_UTC"
    assert not e.value.details["no_operation"]["preserved_original_interval"]
    with pytest.raises(DAGError,match="Timed rectilinear raster"):
        run(replace(c,sources=(EcoDataBundle(out),)),dict(b,parents=["source:0"]))
