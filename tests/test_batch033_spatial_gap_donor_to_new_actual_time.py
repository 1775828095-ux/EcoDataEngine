"""A recovery can supply a genuine separate new time, without inventing raw data."""
from dataclasses import replace

import numpy as np
import pytest

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import VAR,ctx,hour,pipe


@pytest.mark.parametrize("spatial,temporal",[("nearest","nearest"),("cubic","ffill"),("cubic","nearest"),("nearest","ffill"),("nearest","linear"), ("cubic","linear"), ("linear","ffill"), ("linear","linear")])
def test_new_following_utc_request_uses_recovered_spatial_donor(spatial,temporal):
    d=hour(6).drop_vars("time_bounds")
    d.time.attrs.pop("bounds")
    d[VAR].attrs.update(temporal_semantics="instantaneous",spatial_semantics="cell_mean")
    for axis in ("lat","lon"):
        v=d[axis].values
        d[axis+"_bounds"]=((axis,"edges"),v[:,None]+(v[1]-v[0])*np.array([-.5,.5]))
        d[axis].attrs["bounds"]=axis+"_bounds"
    d[VAR].values[2,2,2]=np.nan
    t=d.time.values
    q=t[2]+np.timedelta64(15,"m")
    a=dict(id="A",algorithm=f"reconstruction.grid_gap_{spatial}",parents=["source:0"],parameters={"grid_gap_recovery":True})
    b=dict(id="B",algorithm=f"baseline.temporal_{temporal}",parents=["A"],
           parameters={"raster_successor_target_timestamps":[str(q)]})
    p=pipe();c=ctx(d)
    def run(c,*g):
        return p.run_graph(c,dict(nodes=list(g),output=g[-1]["id"]),auto_bridge=False,allow_method_replanning=False).data.dataset
    result=run(c,a,b)
    raw=run(c,a)
    expected=.75*raw[VAR].values[2]+.25*raw[VAR].values[3] if temporal=="linear" else raw[VAR].values[2]
    np.testing.assert_allclose(result[VAR].values[0],expected,atol=1.e-12)
    assert result.post_spatial_recovered_anchor_contribution[0,2,2].item()
    assert result.spatial_recovery_original_anchor_cells.dims==("spatial_recovery_anchor_time","lat","lon")
    assert result[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
    altered=d.copy(deep=True)
    for j,k in ((1,2),(2,1),(2,3),(3,2)):
        altered[VAR].values[2,j,k]+=2.1
    got=run(replace(c,sources=(EcoDataBundle(altered),)),a,b)
    assert abs(float((got[VAR]-result[VAR]).values[0,2,2]))>1.5
    repeated=dict(b,parameters={"raster_successor_target_timestamps":list(map(str,t))})
    with pytest.raises(DAGError) as same:
        run(c,a,repeated)
    assert same.value.details["kind"]=="no_new_information" and not same.value.details["no_operation"]["executed"]
    unphysical=dict(b,parameters={"raster_successor_target_timestamps":[str(t[0]-np.timedelta64(10,"m"))]})
    with pytest.raises(DAGError,match="bracketed"):
        run(c,a,unphysical)


@pytest.mark.parametrize("spatial,temporal",[("cubic","linear"),("linear","ffill"),("linear","linear")])
def test_new_successors_refuse_boundary_extension_as_an_anchor(spatial,temporal):
    d=hour(6).drop_vars("time_bounds")
    d.time.attrs.pop("bounds")
    d[VAR].attrs.update(temporal_semantics="instantaneous",spatial_semantics="cell_mean")
    for axis in ("lat","lon"):
        v=d[axis].values
        d[axis+"_bounds"]=((axis,"edges"),v[:,None]+(v[1]-v[0])*np.array([-.5,.5]))
        d[axis].attrs["bounds"]=axis+"_bounds"
    d[VAR].values[2,0,0]=np.nan
    a=dict(id="A",algorithm=f"reconstruction.grid_gap_{spatial}",parents=["source:0"],parameters={"grid_gap_recovery":True})
    b=dict(id="B",algorithm=f"baseline.temporal_{temporal}",parents=["A"],
           parameters={"raster_successor_target_timestamps":[str(d.time.values[2]+np.timedelta64(15,"m"))]})
    p=pipe()
    with pytest.raises(DAGError, match="strictly inside the actual support"):
        p.run_graph(ctx(d),dict(nodes=[a,b],output="B"),auto_bridge=False,allow_method_replanning=False)
