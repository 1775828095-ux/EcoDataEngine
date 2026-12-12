"""Horizontal estimates use real selected pressure or every genuine profile level."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_areal_support_boundaries import operation, run
from test_pressure_level_consumers import P, LEVELS, TARGET, netcdf, pnode, raw_profile
from test_workflow_spatial_gap49 import FINE, ctx

BI="raster_task.spatial.bilinear"
ORD="raster_task.station.pykrige_ordinary"
PCH="raster_task.pchip"


def test_bilinear_wrapper_remaps_genuine_layer_values_horizontally_before_vertical():
    raw=raw_profile()
    context=ctx(raw,target=TARGET)
    a=operation("A",BI,["source:0"])
    b=pnode("B",("A",))
    actual=run(context,a)
    assert actual.x.shape==(3,4,4)
    np.testing.assert_array_equal(actual.pressure,LEVELS)
    np.testing.assert_allclose(actual.x,raw.x.interp(lat=list(TARGET),lon=list(TARGET)))
    assert actual.x.attrs["spatial_semantics"]=="grid_estimate"
    assert actual.x.attrs["source_role"]=="model_estimate"
    final=run(context,a,b)
    netcdf(final,scalar=False)
    shifted=raw.copy(deep=True);shifted.x.values[1]+=1.
    newer=run(replace(context,sources=(EcoDataBundle(shifted),)),a,b)
    np.testing.assert_allclose(newer.x-final.x,.75)
    wrong=raw.copy(deep=True);wrong.pressure.attrs["units"]="m"
    with pytest.raises(DAGError,match="pressure coordinate in Pa, hPa or mbar"):
        run(replace(context,sources=(EcoDataBundle(wrong),)),a,b)
    flat=raw.sel(pressure=900.,drop=True)
    with pytest.raises(DAGError,match="one explicit vertical coordinate"):
        run(replace(context,sources=(EcoDataBundle(flat),)),a,b)


@pytest.mark.parametrize("operator",[BI,ORD,PCH])
def test_exact_metpy_pressure_supplies_numeric_horizontal_estimate_at_same_pressure(operator):
    raw=raw_profile()
    context=ctx(raw,target=TARGET)
    a=pnode()
    b=operation("B",operator,["A"])
    final=run(context,a,b)
    netcdf(final,scalar=True)
    assert final.x.shape==(4,4) and final.x.attrs["spatial_semantics"]=="grid_estimate"
    assert final.x.attrs["source_role"]=="model_estimate"
    changed=raw.copy(deep=True);changed.x.values[1,1,1]+=3.
    alternate=run(replace(context,sources=(EcoDataBundle(changed),)),a,b)
    assert abs(alternate.x-final.x).max().item()>.08
    with pytest.raises(DAGError,match="inside the actual source footprint"):
        run(replace(context,target_lat=(-2.,*TARGET[1:])),a,b)
    with pytest.raises(DAGError,match="no new target coordinates"):
        run(replace(context,target_lat=FINE,target_lon=FINE),a,b)
    upstream=run(context,a)
    with pytest.raises(DAGError,match="actual upstream MetPy execution record"):
        run(replace(context,sources=(EcoDataBundle(upstream),)),dict(b,parents=["source:0"]))
    if operator==ORD:
        with pytest.raises(DAGError,match="Select exactly one actual MetPy pressure"):
            run(context,pnode(levels=(P,925.)),b)
    else:
        profile=run(context,pnode(levels=(P,925.)),b)
        assert profile.x.shape==(2,4,4) and profile.x.attrs["spatial_semantics"]=="grid_estimate"
        np.testing.assert_array_equal(profile.pressure,[P,925.])
