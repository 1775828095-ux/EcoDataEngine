"""Projection only on the original actual PM2.5 grid before real interior repair."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from test_raster_pchip_scoped_interval import VAR,ctx,hour,pipe


def fixture():
    data=hour(1)
    data.attrs.update(source_role="simulation")
    data[VAR].attrs.update(units="ug m-3", physical_variable="mass_concentration_of_pm2p5_ambient_aerosol_in_air",
                           spatial_semantics="cell_mean", temporal_semantics="interval_mean")
    for axis in ("lat","lon"):
        xy=data[axis].values
        data[axis+"_bounds"]=((axis,"edges"),xy[:,None]+(xy[1]-xy[0])*np.array([-.5,.5]))
        data[axis].attrs["bounds"]=axis+"_bounds"
    data[VAR].values[0,1,2]=-.25
    data[VAR].values[0,2,2]=np.nan
    c=replace(ctx(data),target_lat=tuple(data.lat.values),target_lon=tuple(data.lon.values),model_constraints={"unit":"ug m-3","nonnegative":True})
    a=dict(id="A",algorithm="raster_task.nonnegative",parents=["source:0"],parameters={})
    b=dict(id="B",algorithm="reconstruction.grid_gap_linear",parents=["A"],
           parameters=dict(grid_gap_recovery=True,grid_gap_interior_only=True))
    return data,c,a,b


def run(c,*nodes):
    return pipe().run_graph(c,dict(nodes=list(nodes),output=nodes[-1]["id"]),
        auto_bridge=False,allow_method_replanning=False).data.dataset


@pytest.mark.parametrize("successor",["linear","cubic"])
def test_direct_pm_projection_then_spatial_gap_consumes_changed_donor(successor):
    original,c,a,b=fixture()
    b=dict(b,algorithm=f"reconstruction.grid_gap_{successor}")
    out=run(c,a,b)
    assert out[VAR].values[0,1,2]==0
    assert out.grid_gap_recovered[0,2,2].item() and int(out.grid_gap_recovered.sum())==1
    assert out[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
    moved=original.copy(deep=True)
    moved[VAR].values[0,1,2]=1.8
    newer=run(replace(c,sources=(EcoDataBundle(moved),)),a,b)
    assert abs(float((newer[VAR]-out[VAR]).values[0,2,2]))>1.e-4
    blob,_,_=export_dataset_as(out,"true-original-pm2-5","NetCDF",VAR)
    with xr.open_dataset(BytesIO(blob)) as restored:
        np.testing.assert_array_equal(restored[VAR],out[VAR])
        np.testing.assert_array_equal(restored.time_bounds,original.time_bounds)


@pytest.mark.parametrize("successor",["linear","cubic"])
@pytest.mark.parametrize("kind,reason",[
    ("unapproved","explicitly nonnegative"), ("fake-clock","declared UTC"),
    ("measured","original model PM2.5"), ("edge-hole","isolated actual holes"),
    ("stale-sigma","unreviewed ancillary"), ("standalone","Finite 2D"),
])
def test_no_projection_morphing(kind,reason,successor):
    data,c,a,b=fixture()
    b=dict(b,algorithm=f"reconstruction.grid_gap_{successor}")
    if kind=="unapproved":
        c=replace(c,model_constraints={"unit":"ug m-3"})
    elif kind=="fake-clock":
        data.attrs["time_basis"]="EST"
    elif kind=="measured":
        data.attrs["source_role"]="measured"
    elif kind=="edge-hole":
        data[VAR].values[0,0,0]=np.nan
    elif kind=="stale-sigma":
        data["source_sigma"]=xr.full_like(data[VAR],.14)
    with pytest.raises(DAGError,match=reason):
        run(c,a,b) if kind!="standalone" else run(c,a)
