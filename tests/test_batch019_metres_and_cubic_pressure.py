"""Scoped physical levels feed distinct raster interpolation, never a new area value."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_areal_support_boundaries import operation, run
from test_pressure_level_consumers import LEVELS, TARGET, netcdf, pnode, raw_profile
from test_selected_kriging_level_consumers import HEIGHT, O3, base, readback
from test_workflow_spatial_gap49 import FINE, ctx

CUBIC="raster_task.spatial.xarray_cubic"
IDW="raster_task.fusion.idw"


def target(labels):
    return xr.Dataset(coords=dict(lon=list(labels),lat=list(labels)),attrs={"crs":"EPSG:4326"})


@pytest.mark.parametrize("operation_id",[CUBIC,IDW])
def test_ordinary3d_actual_metres_supply_genuine_raster_input(operation_id):
    c,train=base(TARGET)
    if operation_id==CUBIC:
        c=replace(c,parameters=dict(c.parameters,raster_cubic_target_grid=target(TARGET)))
    a=operation("a",O3,["source:0"])
    b=operation("b",operation_id,["a"])
    output=run(c,a,b)
    assert output.x.shape==(4,4) and output.x.attrs["spatial_semantics"]=="grid_estimate"
    readback(output)
    alt=train.copy();alt.loc[0,"value"]+=2.5
    assert abs(run(replace(c,observations=alt),a,b).x-output.x).max().item()>.05
    with pytest.raises(DAGError,match="no implicit layer selection"):
        run(replace(c,parameters=dict(c.parameters,target_z=[HEIGHT,450.])),a,b)
    repeated=replace(c,target_lat=FINE,target_lon=FINE,parameters=dict(c.parameters,raster_cubic_target_grid=target(FINE)))
    with pytest.raises(DAGError,match="no new target coordinates"):
        run(repeated,a,b)


def test_horizontal_cubic_preserves_all_real_original_pressure_planes_for_vertical_b():
    raw=raw_profile()
    c=ctx(raw,target=TARGET,parameters={"raster_cubic_target_grid":target(TARGET)})
    a=operation("a",CUBIC,["source:0"])
    b=pnode("b",("a",))
    profile=run(c,a)
    assert profile.x.shape==(3,4,4)
    assert profile.x.attrs["spatial_semantics"]=="grid_estimate"
    np.testing.assert_array_equal(profile.pressure,LEVELS)
    current=run(c,a,b)
    netcdf(current,scalar=False)
    revised=raw.copy(deep=True);revised.x.values[1]+=1.
    after=run(replace(c,sources=(EcoDataBundle(revised),)),a,b)
    np.testing.assert_allclose(after.x-current.x,.75,atol=1e-8,rtol=0)
    flat=raw.sel(pressure=900.,drop=True)
    with pytest.raises(DAGError,match="one explicit vertical coordinate"):
        run(replace(c,sources=(EcoDataBundle(flat),)),a,b)
    mislabeled=raw.copy(deep=True);mislabeled.pressure.attrs["units"]="m"
    with pytest.raises(DAGError,match="pressure coordinate in Pa, hPa or mbar"):
        run(replace(c,sources=(EcoDataBundle(mislabeled),)),a,b)
