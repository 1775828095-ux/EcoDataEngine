"""Known raster input units, scalar CF intervals, and distinct stage grids."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle

VAR="temperature"
CLOCK=np.datetime64("2024-02-29T10:00:00","ns")
CONSTRAINTS={"output_unit":"K"}


def input_grid(n,*,interval=False,unit="K"):
    lat=np.linspace(31.25,32.75,n)
    lon=np.linspace(-105.75,-104.25,n)
    ds=xr.Dataset({VAR:(("lat","lon"),291.+lat[:,None]+lon[None,:]*.3,
         dict(units=unit,physical_variable="air_temperature",spatial_semantics="point_estimate",
              temporal_semantics="interval_mean" if interval else "instantaneous",data_kind="continuous"))},
        coords=dict(lat=lat,lon=lon,time=xr.DataArray(CLOCK,attrs={"timezone":"UTC"})),
        attrs={"crs":"EPSG:4326","source_role":"model_estimate","time_basis":"UTC"})
    if interval:
        ds["time_bounds"]=("bnds",np.asarray([CLOCK,CLOCK+np.timedelta64(1,"h")]))
        ds.time.attrs["bounds"]="time_bounds"
        ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="hours since 2024-02-29"
    return ds


def geometry(lat,lon):
    return xr.Dataset(coords={"lat":list(lat),"lon":list(lon)},attrs={"crs":"EPSG:4326"})


def test_spatial_average_to_raster_nearest_preserves_real_scalar_cf_interval_without_inventing_units():
    registry=platform_registry()
    raw=input_grid(4,interval=True)
    grid=geometry([31.5,32.5],[-105.5,-104.5])
    fine=((31.6,31.8,32.2,32.4),(-105.4,-105.2,-104.8,-104.6))
    case=AlgorithmContext((EcoDataBundle(raw),),VAR,"continuous",*fine,
                         parameters={"target_grid":grid},model_constraints=CONSTRAINTS)
    result=UnifiedAlgorithmPipeline(registry).compose(case,["spatial.xarray_mean","raster_task.spatial.nearest"],auto_bridge=False)
    out=result.data.dataset
    assert out[VAR].shape==(4,4) and out[VAR].attrs["units"]=="K"
    assert out.time.values==CLOCK and out.time.attrs["bounds"]=="time_bounds"
    xr.testing.assert_equal(out.time_bounds,raw.time_bounds)
    with xr.open_dataset(BytesIO(out.to_netcdf())) as parsed:
        xr.testing.assert_equal(parsed.time_bounds,raw.time_bounds)
    unlabelled=raw.drop_vars("time_bounds")
    check=registry.get("spatial.xarray_mean").run(replace(case,sources=(EcoDataBundle(unlabelled),))).data.dataset
    assert "bounds" not in check.time.attrs


@pytest.mark.parametrize("declared,expected",[(None,None),("unknown",None),("K","mm"),("K","degC")])
def test_missing_or_differently_scaled_units_still_fail(declared,expected):
    registry=platform_registry()
    raw=input_grid(4)
    if declared is None:raw[VAR].attrs.pop("units")
    else:raw[VAR].attrs["units"]=declared
    ctx=AlgorithmContext((EcoDataBundle(raw),),VAR,"continuous",(31.5,32.5),(-105.5,-104.5),
                         model_constraints={"unit":expected} if expected else {})
    why=registry.get("raster_task.spatial.nearest").compatibility(ctx)
    assert not why.eligible and "matching declared units" in str(why.reasons)


def test_metpy_raster_uses_its_explicit_axes_and_downstream_uses_own_coarse_grid():
    registry=platform_registry()
    raw=input_grid(3,interval=True)
    a,b="raster_task.station.metpy_linear","spatial.xarray_mean"
    fine=((31.32,31.72,32.12,32.52),(-105.68,-105.28,-104.88,-104.48))
    coarse=geometry([31.52,32.32],[-105.48,-104.68])
    ctx=AlgorithmContext((EcoDataBundle(raw),),VAR,"continuous",*fine,
                         model_constraints=CONSTRAINTS,parameters={"target_grid":coarse})
    step=registry.get(a).run(ctx).data.dataset
    assert step[VAR].shape==(4,4)
    np.testing.assert_array_equal(step.lat,fine[0])
    np.testing.assert_array_equal(step.lon,fine[1])
    assert step[VAR].attrs["spatial_semantics"]=="point_estimate"
    xr.testing.assert_equal(step.time_bounds,raw.time_bounds)
    result=UnifiedAlgorithmPipeline(registry).compose(ctx,[a,b],auto_bridge=False)
    out=result.data.dataset
    assert out[VAR].shape==(2,2) and out.time.values==CLOCK
    np.testing.assert_array_equal(out.lat,coarse.lat)
    np.testing.assert_array_equal(out.lon,coarse.lon)
    xr.testing.assert_equal(out.time_bounds,raw.time_bounds)
    with xr.open_dataset(BytesIO(out.to_netcdf())) as parsed:
        xr.testing.assert_equal(parsed.time_bounds,raw.time_bounds)
    np.testing.assert_allclose(out[VAR],step[VAR].values.reshape(2,2,2,2).mean(axis=(1,3)),atol=1e-10,rtol=0)
    gate=registry.get("spatial.regrid.conservative").compatibility(
        replace(ctx,sources=(EcoDataBundle(step),),target_lat=tuple(coarse.lat.values),target_lon=tuple(coarse.lon.values)))
    assert not gate.eligible and "cell_mean or flux" in str(gate.reasons)



def test_mismatched_crs_on_its_explicit_raster_geometry_still_fails():
    registry=platform_registry()
    raw=input_grid(3)
    fine=((31.32,31.72,32.12,32.52),(-105.68,-105.28,-104.88,-104.48))
    conflict=geometry(*fine).assign_attrs(crs="EPSG:3857")
    ctx=AlgorithmContext((EcoDataBundle(raw),),VAR,"continuous",*fine,
                         model_constraints=CONSTRAINTS,parameters={"target_grid":conflict})
    guard=registry.get("raster_task.station.metpy_linear").compatibility(ctx)
    assert not guard.eligible and "CRS differs" in str(guard.reasons)
