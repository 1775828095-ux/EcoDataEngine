from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from test_batch034_temporal_bounded_raster_footprint import grid
from test_raster_pchip_scoped_interval import VAR,ctx,pipe


def fixture():
    ds=grid(12).drop_vars("time_bounds")
    ds.time.attrs.pop("bounds")
    ds[VAR].attrs["temporal_semantics"]="instantaneous"
    noon=ds.time.values[0]+np.arange(6)*np.timedelta64(1,"D")+np.timedelta64(12,"h")
    native=np.sort(np.r_[noon-np.timedelta64(1,"h"),noon+np.timedelta64(1,"h")])
    ds=ds.assign_coords(time=native);ds.time.attrs.update(time_basis="UTC")
    p=pipe();a=dict(id="A",algorithm="temporal.raster_linear",parents=["source:0"],parameters={})
    b=dict(id="B",algorithm="temporal.xclim_statistics",parents=["A"],parameters={
        "statistic":"mean","target_frequency":"3D","temporal_semantics":"state"})
    c=replace(ctx(ds),parameters={"raster_target_times":list(map(str,noon))})
    return p,ds,noon,c,a,b


def test_daily_state_subprocess_is_not_day_average_or_extrapolated():
    p,ds,noon,c,a,b=fixture()
    def run(c,b=b):
        return p.run_graph(c,dict(nodes=[a,b],output="B"),auto_bridge=False,allow_method_replanning=False).data.dataset
    o=run(c)
    np.testing.assert_allclose(o[VAR],ds[VAR].values.reshape(2,6,6,6).mean(axis=1),atol=1.e-10)
    changed=ds.copy(deep=True);changed[VAR].values[2,2,2]+=3.6
    newer=run(replace(c,sources=(EcoDataBundle(changed),)))
    np.testing.assert_allclose((newer[VAR]-o[VAR]).values[:,2,2],[.6,0.],atol=1.e-10)
    raw,_,_=export_dataset_as(o,"actual-noon-sampled-state","NetCDF",VAR)
    with xr.open_dataset(BytesIO(raw)) as restored:
        np.testing.assert_array_equal(restored.daily_state_sample_utc,noon)
        assert restored[VAR].attrs["temporal_semantics"]=="period_statistic"
        assert np.all(restored.contributing_sample_count.values==3)
        assert "time_bounds" not in restored
    with pytest.raises(DAGError,match="instantaneous daily state"):
        run(c,dict(b,parameters=dict(b["parameters"],temporal_semantics="interval_mean")))
    with pytest.raises(DAGError,match="cannot be replaced with archived daily values"):
        run(c,dict(b,parameters=dict(b["parameters"],ape_daily_window={"required":True})))
    outside=replace(c,parameters={"raster_target_times":list(map(str,np.r_[noon[0]-np.timedelta64(1,"D"),noon]))})
    with pytest.raises(DAGError,match="bracketing"):
        run(outside)
    exact=ds.isel(time=np.arange(0,12,2))
    request=replace(c,sources=(EcoDataBundle(exact),),parameters={"raster_target_times":list(map(str,exact.time.values))})
    with pytest.raises(DAGError) as same:
        run(request)
    assert same.value.details["kind"]=="no_new_information"
