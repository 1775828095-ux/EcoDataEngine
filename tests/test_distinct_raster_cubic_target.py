"""Both cubic execution stages use their own prebound genuine geometric targets."""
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
A="spatial.xarray_cubic"
B="raster_task.spatial.xarray_cubic"
STAMP=np.datetime64("2024-02-29T10:00:00","ns")
RAW=(tuple(np.linspace(31.,32.5,6)),tuple(np.linspace(-106.,-104.4,6)))
MID=((31.20,31.58,31.96,32.34),(-105.78,-105.40,-105.02,-104.64))
FINAL=((31.35,31.55,31.75,31.95,32.17),(-105.61,-105.45,-105.24,-105.05,-104.83))


def geom(coords):
    return xr.Dataset(coords=dict(lat=list(coords[0]),lon=list(coords[1])),attrs={"crs":"EPSG:4326"})


def fixture():
    ds=geom(RAW)
    y,x=ds.lat.values[:,None]-31,ds.lon.values[None,:]+106
    value=283.1+2.5*y+.76*x+.27*x*y+.44*np.sin(2.7*y)*np.cos(2.1*x)
    ds[V]=(("lat","lon"),value,dict(units="K",physical_variable="air_temperature",
          temporal_semantics="interval_mean",spatial_semantics="point_estimate",data_kind="continuous"))
    ds=ds.assign_coords(time=xr.DataArray(STAMP,attrs={"timezone":"UTC","bounds":"time_bounds"}))
    ds["time_bounds"]=("bounds",np.asarray([STAMP, STAMP+np.timedelta64(1,"h")]))
    ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="hours since 2024-02-29"
    ds.attrs.update(time_basis="UTC",source_role="model_estimate")
    return AlgorithmContext((EcoDataBundle(ds),),V,"continuous",*MID,model_constraints={"unit":"K"},
      parameters={"target_grid":geom(RAW),"cubic_target_grid":geom(MID),"raster_cubic_target_grid":geom(FINAL)})


def test_repeated_cubic_uses_two_actual_coordinate_sets_and_never_relables_values():
    reg=platform_registry()
    ctx=fixture()
    a=reg.get(A).run(ctx).data
    np.testing.assert_array_equal(a.dataset.lat,MID[0])
    np.testing.assert_array_equal(a.dataset.lon,MID[1])
    local=replace(ctx,sources=(a,))
    b=reg.get(B).run(local)
    assert b.report["target_geometry_source"]=="explicit_raster_cubic_target_grid"
    expected=b.data.dataset
    result=UnifiedAlgorithmPipeline(reg).compose(ctx,[A,B],auto_bridge=False)
    out=result.data.dataset
    assert np.isfinite(out[V]).all() and out[V].shape==(5,5)
    np.testing.assert_array_equal(out.lat,FINAL[0])
    np.testing.assert_array_equal(out.lon,FINAL[1])
    xr.testing.assert_equal(out[V],expected[V])
    assert out[V].attrs["spatial_semantics"]=="point_estimate"
    xr.testing.assert_identical(out.time_bounds,ctx.sources[0].dataset.time_bounds)
    with xr.open_dataset(BytesIO(out.to_netcdf())) as read:
        xr.testing.assert_equal(read.time_bounds,ctx.sources[0].dataset.time_bounds)
    edited=a.dataset.copy(deep=True);edited[V].values[1,1]+=2.
    changed=reg.get(B).run(replace(local,sources=(EcoDataBundle(edited),))).data.dataset
    assert float(np.max(np.abs(changed[V]-out[V])))>1.


@pytest.mark.parametrize("failure",["data","different_crs","missing_crs","clock"])
def test_raster_target_only_binds_verified_geometry(failure):
    r=platform_registry()
    c=fixture()
    geometry=c.parameters["raster_cubic_target_grid"].copy(deep=True)
    if failure=="data":geometry["unexpected_data"]=(("lat","lon"),np.zeros((5,5)))
    if failure=="different_crs":geometry.attrs["crs"]="EPSG:3857"
    if failure=="missing_crs":geometry.attrs.pop("crs")
    if failure=="clock":geometry=geometry.assign_coords(time=STAMP+np.timedelta64(5,"h"))
    bad=replace(c,parameters=dict(c.parameters,raster_cubic_target_grid=geometry))
    assert r.get(A).compatibility(bad).eligible  # B resource doesn't alter A.
    assert not r.get(B).compatibility(bad).eligible


def test_public_recommendation_cannot_inject_raster_target_resource_as_node_parameter():
    r=platform_registry()
    with pytest.raises(ValueError, match="Undeclared recommended parameters"):
        UnifiedAlgorithmPipeline(r).compose(fixture(),[(B,{"raster_cubic_target_grid":"unapproved"})],auto_bridge=False)
