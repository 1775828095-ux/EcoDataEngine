"""Selected pressure and the UTC interpolation axis are separate physical coordinates."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from test_batch029_single_pressure_timed_linear_gap import scene
from test_raster_pchip_scoped_interval import VAR,ctx,pipe

A="vertical.metpy"
B="temporal.raster_linear"


def case():
    d=scene()
    d[VAR].values[1,1,3,3]=d[VAR].values[1,2,3,3]+2.4
    d=d.drop_vars("time_bounds")
    d.time.attrs.pop("bounds",None)
    d[VAR].attrs.update(temporal_semantics="instantaneous",physical_variable="air_temperature")
    d.attrs.update(source_role="model_estimate",source_id="true pressure layer archived independently")
    tg=pd.DatetimeIndex(d.time.values[[0,1]])+pd.Timedelta(minutes=20)
    a=dict(id="pressure",algorithm=A,parents=["source:0"],parameters={"vertical_coordinate":"pressure","target_levels":[875.]})
    b=dict(id="B",algorithm=B,parents=["pressure"],parameters={})
    c=replace(ctx(d),target_lat=tuple(d.lat.values),target_lon=tuple(d.lon.values),
              parameters={"raster_target_times":list(map(str,tg.to_numpy()))})
    return c,d,a,b,tg


def run(c,*nodes):
    return pipe().run_graph(c,dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False).data.dataset


def test_pressure_linear_same_physical_surface_new_utc_only_and_nc():
    c,d,a,b,q=case()
    v=run(c,a)
    m=run(c,a,b)
    expected=v[VAR].isel(pressure=0).interp(time=q)
    np.testing.assert_allclose(m[VAR],expected,rtol=0,atol=1e-10)
    x=d.copy(deep=True);x[VAR].values[1,1,3,3]+=.81
    stronger=run(replace(c,sources=(EcoDataBundle(x),)),a,b)
    assert float(abs(stronger[VAR]-m[VAR]).max())>.19
    inactive=d.copy(deep=True);inactive[VAR].values[:,0]+=.89
    np.testing.assert_array_equal(run(replace(c,sources=(EcoDataBundle(inactive),)),a,b)[VAR],m[VAR])
    f,_,_=export_dataset_as(m,"actual-pressure-and-temporal-linear","NetCDF",VAR)
    with xr.open_dataset(BytesIO(f)) as checked:
        xr.testing.assert_equal(checked[VAR],m[VAR])
        np.testing.assert_array_equal(checked.time,q)
        assert checked.pressure.item()==875. and checked.pressure.attrs["units"]=="hPa"
        assert checked.time.attrs["timezone"]=="UTC" and "time_bounds" not in checked


@pytest.mark.parametrize("reason",["multiple","outside","interval","local","exact","new_footprint","detached"])
def test_no_unknown_pressure_or_time_scope(reason):
    c,d,a,b,tg=case()
    if reason=="multiple":
        a["parameters"]["target_levels"]=[875.,930.]
        detail="one actually selected"
    elif reason=="outside":
        c=replace(c,parameters={"raster_target_times":[str(d.time.values[0]-np.timedelta64(1,"h"))]})
        detail="bracketed"
    elif reason=="interval":
        d[VAR].attrs["temporal_semantics"]="interval_mean"
        d["time_bounds"]=(("time","bounds"),np.c_[d.time.values,d.time.values+np.timedelta64(1,"h")])
        d.time.attrs["bounds"]="time_bounds"
        detail="not intervals"
    elif reason=="local":
        d.time.attrs["timezone"]="Asia/Shanghai"
        detail="instantaneous UTC"
    elif reason=="exact":
        c=replace(c,parameters={"raster_target_times":list(map(str,d.time.values))})
        detail="exact UTC selection"
    elif reason=="new_footprint":
        c=replace(c,target_lat=tuple(y+.001 for y in c.target_lat))
        detail="original spatial footprint"
    else:
        c=replace(c,sources=(EcoDataBundle(run(c,a)),))
        with pytest.raises(ValueError,match="actual live MetPy"):
            run(c,dict(b,parents=["source:0"]))
        return
    with pytest.raises(ValueError,match=detail):
        run(replace(c,sources=(EcoDataBundle(d),)),a,b)
