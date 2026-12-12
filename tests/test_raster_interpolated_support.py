"""Interpolation estimates of coarse areas/statistics are not true new areal values."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle

V="temperature"
COARSE=tuple(31.25+np.arange(4)*.5),tuple(-105.75+np.arange(4)*.5)
QUERY=tuple(np.linspace(31.32,32.65,5)),tuple(np.linspace(-105.67,-104.37,5))
STAMP=np.datetime64("2024-02-29T10:00:00","ns")


def make_geometry(axes):
    return xr.Dataset(coords={"lat":list(axes[0]),"lon":list(axes[1])},attrs={"crs":"EPSG:4326"})


def physical_source(support):
    lat=31.125+np.arange(8)*.25
    lon=-105.875+np.arange(8)*.25
    y,x=lat[:,None]-31,lon[None,:]+106
    ds=make_geometry((lat,lon))
    ds[V]=(("lat","lon"),283.1+2.5*y+.76*x+.27*x*y+.22*x**2+.13*y**2,
       dict(units="K",physical_variable="air_temperature",temporal_semantics="interval_mean",
            spatial_semantics=support,data_kind="continuous"))
    ds=ds.assign_coords(time=xr.DataArray(STAMP,attrs={"timezone":"UTC","bounds":"time_bounds"}))
    ds["time_bounds"]=("bounds", np.asarray([STAMP, STAMP+np.timedelta64(1,"h")]))
    if support=="cell_mean":
        for name,start in (("lat",31.),("lon",-106.)):
            bounds=start+np.arange(9)*.25
            ds[name+"_bounds"]=((name,"bounds"),np.column_stack((bounds[:-1],bounds[1:])))
            ds[name].attrs["bounds"]=name+"_bounds"
    ds.attrs.update(source_role="model_estimate",time_basis="UTC")
    return ds


@pytest.mark.parametrize("a,b,support,prior,statistic",[
    ("spatial.conservative","raster_task.spatial.xarray_cubic","cell_mean","cell_mean","mean"),
    ("spatial.xarray_max","raster_task.station.metpy_linear","point_estimate","cell_max","max"),
])
def test_interpolating_to_distinct_targets_preserves_data_but_not_original_areal_label(a,b,support,prior,statistic):
    registry=platform_registry()
    ds=physical_source(support)
    if "cubic" in b:
        axes, params=COARSE, {"cubic_target_grid":make_geometry(QUERY)}
    else:
        axes, params=QUERY, {"target_grid":make_geometry(COARSE)}
    ctx=AlgorithmContext((EcoDataBundle(ds),), V, "continuous", *axes,
        parameters=params,model_constraints={"unit":"K","output_unit":"K"})
    parent=registry.get(a).run(ctx).data
    assert parent.dataset[V].attrs["spatial_semantics"]==prior
    result=UnifiedAlgorithmPipeline(registry).compose(ctx,[a,b],auto_bridge=False)
    out=result.data.dataset
    np.testing.assert_array_equal(out.lat,QUERY[0])
    np.testing.assert_array_equal(out.lon,QUERY[1])
    assert out[V].shape==(5,5) and np.isfinite(out[V]).all()
    assert out[V].attrs["spatial_semantics"]=="grid_estimate"
    assert out[V].attrs["source_spatial_semantics"]==prior
    assert out[V].attrs["source_spatial_statistic"]==statistic
    assert out[V].attrs["spatial_statistic"]=="interpolated_"+statistic
    assert out.attrs["source_role"]=="model_estimate"
    xr.testing.assert_identical(ds.time_bounds,out.time_bounds)
    with xr.open_dataset(BytesIO(out.to_netcdf())) as reopened:
        assert reopened[V].attrs["spatial_semantics"]=="grid_estimate"
        xr.testing.assert_equal(reopened.time_bounds,ds.time_bounds)
    gate=registry.get("spatial.conservative").compatibility(replace(ctx,
      sources=(EcoDataBundle(out),),target_lat=COARSE[0],target_lon=COARSE[1]))
    assert not gate.eligible and "cell_mean or flux" in str(gate.reasons)


def test_noninterpolating_use_keeps_actual_same_grid_cell_support():
    registry=platform_registry()
    ds=physical_source("cell_mean")
    ctx=AlgorithmContext((EcoDataBundle(ds),),V,"continuous",tuple(ds.lat.values),tuple(ds.lon.values),
        model_constraints={"unit":"K"})
    out=registry.get("raster_task.spatial.xarray_cubic").run(ctx).data.dataset
    assert out[V].attrs["spatial_semantics"]=="cell_mean"
    assert "source_spatial_semantics" not in out[V].attrs
