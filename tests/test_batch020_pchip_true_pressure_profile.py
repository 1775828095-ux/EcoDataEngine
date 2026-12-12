"""Horizontal PCHIP carries all genuine pressure levels without inventing area."""
from dataclasses import replace

import numpy as np
import pytest

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_areal_support_boundaries import operation, run
from test_pressure_level_consumers import LEVELS, TARGET, netcdf, pnode, raw_profile
from test_workflow_spatial_gap49 import FINE, ctx


def test_true_pressure_profile_runs_pchip_then_vertical_at_the_actual_utc():
    raw=raw_profile()
    source=ctx(raw,target=TARGET)
    a=operation("A","raster_task.pchip",["source:0"])
    b=pnode("B",("A",))
    selected=run(source,a)
    assert selected.x.shape==(3,4,4)
    np.testing.assert_array_equal(selected.pressure,LEVELS)
    assert selected.pressure.attrs["units"]=="hPa"
    assert selected.x.attrs["spatial_semantics"]=="grid_estimate"
    assert selected.x.attrs["source_role"]=="model_estimate"
    result=run(source,a,b)
    netcdf(result,scalar=False)
    updated=raw.copy(deep=True);updated.x.values[1]+=1.
    moved=run(replace(source,sources=(EcoDataBundle(updated),)),a,b)
    np.testing.assert_allclose(moved.x-result.x,.75,atol=1e-9,rtol=0)
    partial=raw.sel(pressure=900.,drop=True)
    with pytest.raises(DAGError,match="one explicit vertical coordinate"):
        run(replace(source,sources=(EcoDataBundle(partial),)),a,b)
    met=raw.copy(deep=True);met.pressure.attrs["units"]="m"
    with pytest.raises(DAGError,match="pressure coordinate in Pa, hPa or mbar"):
        run(replace(source,sources=(EcoDataBundle(met),)),a,b)
    with pytest.raises(DAGError,match="inside the actual source footprint"):
        run(replace(source,target_lat=(-2.,*TARGET[1:])),a,b)
    with pytest.raises(DAGError,match="no new target coordinates"):
        run(replace(source,target_lat=FINE,target_lon=FINE),a,b)
