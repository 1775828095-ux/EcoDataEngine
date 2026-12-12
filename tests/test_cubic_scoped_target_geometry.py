"""Exact cubic geometry bindings and verified input sample count, without relabelling."""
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
STAMP=np.datetime64("2024-02-29T10:00:00","ns")
MID=((31.20,31.58,31.96,32.34),(-105.78,-105.40,-105.02,-104.64))
FINE=((31.35,31.55,31.75,31.95,32.17),(-105.61,-105.45,-105.24,-105.05,-104.83))
IDW="raster_task.fusion.idw"
RASTER_CUBIC="raster_task.spatial.xarray_cubic"
MAXIMUM="spatial.xarray_max"
CUBIC="spatial.xarray_cubic"


def grid(axes):
    return xr.Dataset(coords=dict(lat=list(axes[0]),lon=list(axes[1])),attrs={"crs":"EPSG:4326"})


def source(axes):
    ds=grid(axes)
    x=(ds.lon.values[None,:]+106)
    y=(ds.lat.values[:,None]-31)
    ds[VAR]=(("lat","lon"),283.1+2.5*y+.76*x+.27*x*y+.22*x**2+.13*y**2,
            dict(units="K",physical_variable="air_temperature",
               temporal_semantics="interval_mean",spatial_semantics="point_estimate",data_kind="continuous"))
    ds=ds.assign_coords(time=xr.DataArray(STAMP,attrs={"timezone":"UTC","bounds":"time_bounds"}))
    ds["time_bounds"]=("bounds",np.asarray([STAMP,STAMP+np.timedelta64(1,"h")]))
    ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="hours since 2024-02-29"
    ds.attrs.update(source_role="model_estimate",time_basis="UTC")
    return ds


def context(ds,axes,**params):
    return AlgorithmContext((EcoDataBundle(ds),),VAR,"continuous",*axes,parameters=params,
                            model_constraints={"unit":"K","output_unit":"K"})


def both_axes_equal(ds,axes):
    np.testing.assert_array_equal(ds.lat,axes[0])
    np.testing.assert_array_equal(ds.lon,axes[1])


def check_reopened(ds,original):
    with xr.open_dataset(BytesIO(ds.to_netcdf())) as reopened:
        xr.testing.assert_equal(reopened[VAR],ds[VAR])
        xr.testing.assert_equal(reopened.time_bounds,original.time_bounds)
        assert reopened.time.attrs["bounds"]=="time_bounds"


def test_raster_cubic_serializes_its_actual_target_not_stale_idw_axes():
    reg=platform_registry()
    ds=source((tuple(np.linspace(31.0,32.5,5)),tuple(np.linspace(-105.95,-104.44,5))))
    ctx=context(ds,MID,target_grid=grid(FINE))
    parent=reg.get(IDW).run(ctx).data.dataset
    both_axes_equal(parent,MID)
    pipe=UnifiedAlgorithmPipeline(reg)
    out=pipe.compose(ctx,[IDW,RASTER_CUBIC],auto_bridge=False).data.dataset
    both_axes_equal(out,FINE)
    expected=reg.get(RASTER_CUBIC).run(context(parent,FINE,target_grid=grid(FINE))).data.dataset
    xr.testing.assert_equal(out[VAR],expected[VAR])
    assert np.isfinite(out[VAR]).all()
    check_reopened(out,ds)


def test_maximum_and_cubic_take_two_explicit_bound_grids_and_keep_semantics():
    reg=platform_registry()
    raw=(tuple(31.01+np.arange(8)*.19),tuple(-105.97+np.arange(8)*.19))
    mid=(tuple(31.105+np.arange(4)*.38),tuple(-105.875+np.arange(4)*.38))
    fine=tuple(np.linspace(31.18,32.17,5)),tuple(np.linspace(-105.80,-104.83,5))
    ds=source(raw)
    ctx=context(ds,mid,target_grid=grid(mid),cubic_target_grid=grid(fine))
    a=reg.get(MAXIMUM).run(ctx).data.dataset
    np.testing.assert_allclose(a[VAR],ds[VAR].values.reshape(4,2,4,2).max(axis=(1,3)),atol=1.e-10)
    both_axes_equal(a,mid)
    assert a[VAR].attrs["spatial_semantics"]=="cell_max"
    combined=UnifiedAlgorithmPipeline(reg).compose(ctx,[MAXIMUM,CUBIC],auto_bridge=False)
    out=combined.data.dataset
    both_axes_equal(out,fine)
    control=reg.get(CUBIC).run(context(a,fine,target_grid=grid(fine))).data.dataset
    xr.testing.assert_equal(out[VAR],control[VAR])
    assert out[VAR].attrs["spatial_semantics"]=="grid_estimate"
    assert out[VAR].attrs["spatial_statistic"]=="interpolated_max"
    trace=next(entry for entry in combined.report["trace"] if entry["operation"]==CUBIC)
    assert trace["outputs"]["field"]["metadata"]["report"]["target_geometry_source"]=="explicit_scoped_cubic_target_grid"
    check_reopened(out,ds)
    altered=a.copy(deep=True)
    altered[VAR].values[1,1]+=3.
    got=reg.get(CUBIC).run(context(altered,fine,target_grid=grid(fine))).data.dataset
    assert float(np.max(np.abs(out[VAR]-got[VAR])))>3.


@pytest.mark.parametrize("invalid",["raw_values","missing_crs","different_crs","too_few","missing_cell"])
def test_cubic_does_not_guess_scope_or_make_up_intermediate_samples(invalid):
    reg=platform_registry()
    ds=source(MID)
    approved=grid(FINE)
    if invalid=="raw_values":
        approved[VAR]=(("lat","lon"),np.zeros((5,5)))
    elif invalid=="missing_crs":
        approved.attrs.pop("crs")
    elif invalid=="different_crs":
        approved.attrs["crs"]="EPSG:3857"
    elif invalid=="too_few":
        ds=ds.isel(lon=slice(0,3))
    elif invalid=="missing_cell":
        ds[VAR].values[0,0]=np.nan
    ctx=context(ds,MID,target_grid=grid(MID),cubic_target_grid=approved)
    plugin=reg.get(CUBIC)
    if invalid=="missing_cell":
        with pytest.raises(Exception,match="Cubic interpolation requires finite source cells"):
            plugin.run(ctx)
    else:
        why=plugin.compatibility(ctx)
        assert not why.eligible and why.reasons



def test_proposal_cannot_inject_unbound_cubic_coordinates():
    registry=platform_registry()
    ctx=context(source(MID),MID,target_grid=grid(MID))
    with pytest.raises(ValueError,match="Undeclared recommended parameters"):
        UnifiedAlgorithmPipeline(registry).compose(ctx,[(CUBIC,{"cubic_target_grid":"unverified"})],auto_bridge=False)
