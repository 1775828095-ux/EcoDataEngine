"""Native multi-pressure point fields are remapped horizontally before real vertical interpolation."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_areal_support_boundaries import operation, run
from test_pressure_level_consumers import LEVELS, TARGET, netcdf, pnode, raw_profile
from test_workflow_spatial_gap49 import FINE, ctx


def test_true_common_native_pressure_profiles_survive_one_horizontal_gridding_step():
    grid=raw_profile()
    yy,xx=np.meshgrid(grid.lat.values,grid.lon.values,indexing="ij")
    samples=xr.Dataset({"x":(("pressure","point"),grid.x.values.reshape(3,16),dict(grid.x.attrs,spatial_semantics="point_sample"))},
        coords=dict(pressure=grid.pressure,point=np.arange(16),lat=("point",yy.ravel()),lon=("point",xx.ravel()),time=grid.time),
        attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="native-sounding-array",source_role="measured"))
    context=ctx(samples,target=TARGET)
    a=operation("A","bridge.points_to_grid",["source:0"],method="linear")
    b=pnode("B",("A",))
    actual=run(context,a)
    assert actual.x.shape==(3,4,4) and actual.pressure.attrs["units"]=="hPa"
    assert actual.attrs["source_role"]==actual.x.attrs["source_role"]=="model_estimate"
    assert actual.x.attrs["spatial_semantics"]=="grid_estimate"
    np.testing.assert_array_equal(actual.pressure,LEVELS)
    result=run(context,a,b)
    netcdf(result,scalar=False)
    increased=samples.copy(deep=True)
    increased.x.values[1]+=1.
    response=run(replace(context,sources=(EcoDataBundle(increased),)),a,b)
    np.testing.assert_allclose(response.x-result.x,.75)
    complete_support=run(replace(context,sources=(EcoDataBundle(grid),)),dict(b,parents=["source:0"]))
    netcdf(complete_support,scalar=False)
    for thin in (samples.sel(pressure=900.,drop=True),samples.sel(pressure=[900.])):
        with pytest.raises(DAGError,match="one explicit vertical coordinate"):
            run(replace(context,sources=(EcoDataBundle(thin),)),a,b)
    wrong=samples.copy(deep=True);wrong.pressure.attrs["units"]="m"
    with pytest.raises(DAGError,match="pressure coordinate in Pa, hPa or mbar"):
        run(replace(context,sources=(EcoDataBundle(wrong),)),a,b)
    bad=samples.copy(deep=True);bad.x.values[1,1]=np.nan
    with pytest.raises(DAGError,match="finite actual values at every pressure"):
        run(replace(context,sources=(EcoDataBundle(bad),)),a,b)
    with pytest.raises(DAGError,match="no new target coordinates"):
        run(replace(context,target_lat=FINE,target_lon=FINE),a,b)
    with pytest.raises(DAGError,match="inside its actual sampled footprint"):
        run(replace(context,target_lat=(.12,*TARGET)),a,b)
