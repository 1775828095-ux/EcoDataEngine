"""A core cubic estimate cannot masquerade as a cell average on changed geometry."""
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
SOURCE=(tuple(31.125+np.arange(8)*.25),tuple(-105.875+np.arange(8)*.25))
COARSE=(tuple(31.25+np.arange(4)*.5),tuple(-105.75+np.arange(4)*.5))
FINAL=(tuple(np.linspace(31.32,32.65,5)),tuple(np.linspace(-105.67,-104.37,5)))


def geom(axes):
    return xr.Dataset(coords={"lat":list(axes[0]),"lon":list(axes[1])},attrs={"crs":"EPSG:4326"})


def areal(support="cell_mean"):
    ds=geom(SOURCE)
    x,y=ds.lon.values[None,:]+106.,ds.lat.values[:,None]-31.
    ds[VAR]=(("lat","lon"),283. + 2.5*y + .76*x + .27*x*y + .22*x**2,
          dict(units="K",physical_variable="air_temperature",data_kind="continuous",
               temporal_semantics="interval_mean",spatial_semantics=support))
    ds=ds.assign_coords(time=xr.DataArray(STAMP,attrs={"timezone":"UTC","bounds":"time_bounds"}))
    ds["time_bounds"]=("bounds",np.asarray([STAMP,STAMP+np.timedelta64(1,"h")]))
    ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="hours since 2024-02-29"
    for axis,start in (("lat",31.),("lon",-106.)):
        bound=start+np.arange(9)*.25
        ds[axis+"_bounds"]=((axis,"bounds"),np.column_stack([bound[:-1],bound[1:]]))
        ds[axis].attrs["bounds"]=axis+"_bounds"
    ds.attrs.update(source_role="model_estimate",time_basis="UTC",spatial_semantics=support)
    return ds


def context(ds,target=COARSE,**parameters):
    return AlgorithmContext((EcoDataBundle(ds),),VAR,"continuous",*target,parameters=parameters,
                            model_constraints={"unit":"K","output_unit":"K"})


def test_conservative_to_core_cubic_publishes_estimates_and_blocks_a_new_areal_constraint():
    registry=platform_registry()
    source=areal()
    case=context(source,cubic_target_grid=geom(FINAL))
    a,b="spatial.regrid.conservative","spatial.xarray_cubic"
    stage=registry.get(a).run(case).data.dataset
    assert stage[VAR].attrs["spatial_semantics"]=="cell_mean"
    # Check A independently against true area weights in the exact fixture.
    area=np.diff(np.sin(np.deg2rad(np.arange(31.,33.01,.25))))[:,None]*np.ones((1,8))
    coarse_area=area.reshape(4,2,4,2).sum(axis=(1,3))
    np.testing.assert_allclose(stage[VAR],(source[VAR].values*area).reshape(4,2,4,2).sum(axis=(1,3))/coarse_area)
    answer=UnifiedAlgorithmPipeline(registry).compose(case,[a,b],auto_bridge=False)
    output=answer.data.dataset
    assert answer.report["connection"]["status"]=="QUALITY_ACCEPTED"
    assert output[VAR].shape==(5,5) and np.isfinite(output[VAR]).all()
    np.testing.assert_array_equal(output.lat,FINAL[0])
    np.testing.assert_array_equal(output.lon,FINAL[1])
    assert output.attrs["spatial_semantics"]==output[VAR].attrs["spatial_semantics"]=="grid_estimate"
    assert output[VAR].attrs["source_spatial_semantics"]=="cell_mean"
    assert output[VAR].attrs["spatial_statistic"]=="interpolated_mean"
    xr.testing.assert_identical(output.time_bounds,source.time_bounds)
    with xr.open_dataset(BytesIO(output.to_netcdf())) as reopened:
        assert reopened[VAR].attrs["spatial_semantics"]=="grid_estimate"
        xr.testing.assert_equal(reopened.time_bounds,source.time_bounds)
    failure=registry.get(a).compatibility(replace(case,sources=(EcoDataBundle(output),)))
    assert not failure.eligible and "cell_mean or flux" in str(failure.reasons)


@pytest.mark.parametrize("support,axes",[("cell_mean",SOURCE),("point_estimate",FINAL)])
def test_identity_cell_support_and_point_estimates_do_not_get_relabelled(support,axes):
    reg=platform_registry()
    ds=areal(support)
    got=reg.get("spatial.xarray_cubic").run(context(ds,axes,cubic_target_grid=geom(axes))).data.dataset
    assert got[VAR].attrs["spatial_semantics"]==support
    assert "source_spatial_semantics" not in got[VAR].attrs
    xr.testing.assert_identical(got.time_bounds,ds.time_bounds)
