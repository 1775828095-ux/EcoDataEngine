"""Actual pressure sample maxima and dynamic calibration keep their physical roles."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_areal_support_boundaries import operation, run
from test_pressure_level_consumers import P, LEVELS, netcdf, pnode, raw_profile
from test_workflow_spatial_gap49 import COARSE, FINE, TIME, ctx


def test_point_pressure_maximum_is_a_sample_statistic_not_an_area_or_interpolated_truth():
    profile=raw_profile()
    profile.x.attrs["spatial_semantics"]="point_sample"
    c=ctx(profile,target=COARSE)
    a=operation("A","spatial.xarray_max",["source:0"])
    b=pnode("B",("A",))
    maxima=run(c,a)
    assert maxima.x.attrs["spatial_semantics"]=="grid_estimate"
    assert maxima.x.attrs["spatial_statistic"]=="sample_max"
    np.testing.assert_array_equal(maxima.pressure,LEVELS)
    np.testing.assert_allclose(maxima.x,profile.x.values.reshape(3,2,2,2,2).max(axis=(2,4)))
    result=run(c,a,b)
    assert result.x.attrs["spatial_semantics"]=="grid_estimate"
    assert result.x.attrs["spatial_statistic"]=="interpolated_sample_max"
    np.testing.assert_allclose(result.x.values[0],maxima.x.values[1]*.75+maxima.x.values[2]*.25)
    netcdf(result,scalar=False)
    exact=run(c,a,pnode("B",("A",),(900.,)))
    assert exact.x.attrs["spatial_statistic"]=="sample_max"
    with pytest.raises(DAGError,match="one explicit vertical coordinate"):
        run(replace(c,sources=(EcoDataBundle(profile.sel(pressure=900.,drop=True)),)),a,b)


def test_dynamic_selected_pressure_only_binds_distinct_same_instant_measured_rows():
    profile=raw_profile()
    yy,xx=np.meshgrid(np.linspace(.34,1.64,6),np.linspace(.35,1.65,6),indexing="ij")
    x,y=xx.ravel(),yy.ravel()
    obs=pd.DataFrame(dict(latitude=y,longitude=x,station_id=[f"independent-{i}" for i in range(len(x))],
        unit="1",variable="x",qc_flag="VALID",split="train",pressure=P,pressure_unit="hPa",time=pd.Timestamp(TIME),
        value=6+x+4*y+np.cos(x+2*y)))
    obs.attrs.update(source_id="separate-pressure-measurements",source_role="measured",crs="EPSG:4326",
        time_basis="UTC",temporal_semantics="instantaneous")
    c=ctx(profile,target=FINE,observations=obs)
    a=pnode()
    b=operation("B","bias.dynamic_regime",["A"])
    result=run(c,a,b)
    netcdf(result,scalar=True)
    changed=profile.copy(deep=True);changed.x.values[1,1,1]+=3.
    assert abs(run(replace(c,sources=(EcoDataBundle(changed),)),a,b).x-result.x).max().item()>.1
    new=run(replace(c,observations=obs.assign(value=obs.value+2)),a,b)
    assert abs(new.x-result.x).max().item()>.1
    with pytest.raises(DAGError,match="same explicitly measured pressure"):
        run(replace(c,observations=obs.assign(pressure=900.)),a,b)
    with pytest.raises(DAGError,match="exactly the actual grid epoch"):
        run(replace(c,observations=obs.assign(time=obs.time+pd.Timedelta(hours=1))),a,b)
    fake=obs.copy();fake.attrs["source_id"]=profile.attrs["source_id"]
    with pytest.raises(DAGError,match="distinct measured source identity"):
        run(replace(c,observations=fake),a,b)
    mean=profile.copy(deep=True);mean.x.attrs["temporal_semantics"]="mean"
    with pytest.raises(DAGError,match="instantaneous support"):
        run(replace(c,sources=(EcoDataBundle(mean),)),a,b)
