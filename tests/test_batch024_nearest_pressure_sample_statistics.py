"""Preserve verified pressure/time; never label sampled statistics as actual area."""
from dataclasses import replace

import numpy as np
import pytest

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_areal_support_boundaries import operation, run
from test_pressure_level_consumers import LEVELS, TARGET, P, netcdf, pnode, raw_profile
from test_workflow_spatial_gap49 import COARSE, FINE, ctx

NEAREST="raster_task.spatial.nearest"


def test_metpy_singleton_pressure_reaches_new_raster_nearest_labels_without_losing_clock():
    raw=raw_profile()
    c=ctx(raw,target=TARGET)
    a=pnode()
    b=operation("B",NEAREST,["A"])
    upstream=run(c,a)
    result=run(c,a,b)
    netcdf(result,scalar=True)
    assert result.x.attrs["spatial_semantics"]=="grid_estimate"
    assert result.x.attrs["source_role"]=="model_estimate"
    direct=upstream.x.isel(pressure=0).interp(lat=list(TARGET),lon=list(TARGET),method="nearest")
    np.testing.assert_allclose(result.x,direct)
    changed=raw.copy(deep=True);changed.x.values[1,1,1]+=3.
    altered=run(replace(c,sources=(EcoDataBundle(changed),)),a,b)
    assert abs(altered.x-result.x).max().item()>.2
    with pytest.raises(DAGError,match="actual upstream MetPy execution record"):
        run(replace(c,sources=(EcoDataBundle(upstream),)),dict(b,parents=["source:0"]))
    with pytest.raises(DAGError,match="inside the actual source footprint"):
        run(replace(c,target_lat=(-1.,*TARGET[1:])),a,b)
    with pytest.raises(DAGError,match="no new target coordinates"):
        run(replace(c,target_lat=FINE,target_lon=FINE),a,b)
    full=run(c,pnode(levels=(P,925.)),b)
    np.testing.assert_array_equal(full.pressure,[P,925.])


@pytest.mark.parametrize("statistic",["median","mean"])
def test_at_true_pressure_samples_remain_samples_and_interpolant_is_not_a_verified_statistic(statistic):
    raw=raw_profile()
    raw.x.attrs["spatial_semantics"]="point_sample"
    raw.attrs["source_role"]="measured"
    c=ctx(raw,target=COARSE)
    a=operation("A","spatial.xarray_"+statistic,["source:0"])
    b=pnode("B",("A",))
    true_stat=run(c,a)
    assert true_stat.x.attrs["spatial_statistic"]=="sample_"+statistic
    assert true_stat.x.attrs["spatial_semantics"]=="grid_estimate"
    assert true_stat.attrs["source_role"]=="model_estimate"
    np.testing.assert_array_equal(true_stat.pressure,LEVELS)
    np.testing.assert_allclose(true_stat.x,getattr(np,statistic)(raw.x.values.reshape(3,2,2,2,2),axis=(2,4)))
    current=run(c,a,b)
    netcdf(current,scalar=False)
    assert current.x.attrs["spatial_statistic"]=="interpolated_sample_"+statistic
    assert current.x.attrs["spatial_semantics"]=="grid_estimate"
    exact=run(c,a,pnode("B",("A",),(900.,)))
    assert exact.x.attrs["spatial_statistic"]=="sample_"+statistic
    varied=raw.copy(deep=True);varied.x.values[1]+=1.
    changed=run(replace(c,sources=(EcoDataBundle(varied),)),a,b)
    np.testing.assert_allclose(changed.x-current.x,.75)
