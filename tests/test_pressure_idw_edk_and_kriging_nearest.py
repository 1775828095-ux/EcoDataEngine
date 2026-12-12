"""An executed physical level can feed only a matching, meaningful horizontal calculation."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_areal_support_boundaries import operation, run
from test_pressure_level_consumers import P, TARGET, netcdf, pnode, raw_profile
from test_selected_kriging_level_consumers import HEIGHT, U3, base, readback
from test_workflow_spatial_gap49 import FINE, TIME, ctx


def test_pressure_idw_uses_actual_values_only_on_new_same_pressure_centres():
    raw=raw_profile()
    context=ctx(raw,target=TARGET)
    a=pnode()
    b=operation("B","raster_task.fusion.idw",["A"])
    output=run(context,a,b)
    netcdf(output,scalar=True)
    assert output.x.attrs["spatial_semantics"]=="grid_estimate"
    assert output.attrs["source_role"]=="model_estimate"
    modified=raw.copy(deep=True);modified.x.values[1,1,1]+=3.
    assert abs(run(replace(context,sources=(EcoDataBundle(modified),)),a,b).x-output.x).max().item()>.1
    with pytest.raises(DAGError,match="Select exactly one actual MetPy pressure level"):
        run(context,pnode(levels=(900.,875.)),b)
    with pytest.raises(DAGError,match="no new target coordinates"):
        run(replace(context,target_lat=FINE,target_lon=FINE),a,b)
    with pytest.raises(DAGError,match="inside the actual source footprint"):
        run(replace(context,target_lat=(-2.,*TARGET[1:])),a,b)


def test_universal_height_nearest_changes_grid_values_and_keeps_height_and_clock():
    c,train=base(TARGET)
    a=operation("A",U3,["source:0"])
    b=operation("B","raster_task.spatial.nearest",["A"])
    prior=run(c,a)
    result=run(c,a,b)
    readback(result)
    assert result.x.attrs["spatial_semantics"]=="grid_estimate"
    expected=prior.x.sel(z=HEIGHT).interp(lat=list(TARGET),lon=list(TARGET),method="nearest")
    np.testing.assert_allclose(result.x,expected)
    modified=train.copy();modified.loc[0,"value"]+=2.5
    changed=run(replace(c,observations=modified),a,b)
    assert abs(result.x-changed.x).max().item()>.05
    with pytest.raises(DAGError,match="no implicit layer selection"):
        run(replace(c,parameters=dict(c.parameters,target_z=[HEIGHT,500.])),a,b)
    with pytest.raises(DAGError,match="inside the actual source footprint"):
        run(replace(c,target_lat=(-2.,*TARGET[1:])),a,b)


def test_edk_same_pressure_uses_independent_stations_and_the_named_parent_drift():
    axes=np.linspace(.25,1.75,6)
    profile=raw_profile().drop_vars(["lat_bounds","lon_bounds"],errors="ignore").interp(lat=axes,lon=axes)
    yy,xx=np.meshgrid(axes,axes,indexing="ij")
    true=4.+1.8*xx+.6*yy+.2*np.sin(xx+2*yy)+.3*xx*yy
    profile.x.values[:]=true[None,:,:]+(profile.pressure.values[:,None,None]-P)*.05
    subset=np.ix_([0,2,4,5],[0,2,4,5])
    obs=pd.DataFrame(dict(latitude=yy[subset].ravel(),longitude=xx[subset].ravel(),
        station_id=[f"independent-pressure-{i}" for i in range(16)],
        unit="1",variable="x",qc_flag="VALID",split="train",pressure=P,pressure_unit="hPa",time=pd.Timestamp(TIME),
        value=true[subset].ravel()+.012*np.cos(np.arange(16))))
    held=obs.iloc[:1].assign(station_id="held",split="holdout",value=1e5)
    obs=pd.concat((obs,held),ignore_index=True)
    obs.attrs.update(source_id="separate-pressure-campaign",source_role="measured",crs="EPSG:4326",
        time_basis="UTC",temporal_semantics="instantaneous")
    c=ctx(profile,target=tuple(axes),observations=obs)
    a=pnode()
    b=operation("B","fusion.kriging_edk",["A"])
    output=run(c,a,b)
    netcdf(output,scalar=True)
    assert output.x.attrs["spatial_semantics"]=="grid_estimate"
    modified=profile.copy(deep=True);modified.x.values[1,3,3]+=.8
    altered=replace(c,sources=(EcoDataBundle(modified),))
    assert abs(run(altered,a,b).x-output.x).max().item()>.2
    obs2=obs.copy();obs2.loc[obs2.split.eq("train"),"value"]+=2.
    np.testing.assert_allclose(run(replace(c,observations=obs2),a,b).x-output.x,2.,rtol=0,atol=1e-3)
    obs3=obs.copy();obs3.loc[obs3.split.eq("holdout"),"value"]=-1e5
    np.testing.assert_array_equal(run(replace(c,observations=obs3),a,b).x,output.x)
    drift=run(c,a).isel(pressure=0).rename({"x":"separate_drift"})
    np.testing.assert_array_equal(run(replace(c,auxiliaries=(drift,)),a,b).x,
                                  run(replace(altered,auxiliaries=(drift,)),a,b).x)
    with pytest.raises(DAGError,match="same explicitly measured pressure"):
        run(replace(c,observations=obs.assign(pressure=P+1.)),a,b)
    with pytest.raises(DAGError,match="exactly the actual grid epoch"):
        run(replace(c,observations=obs.assign(time=obs.time+pd.Timedelta(hours=1))),a,b)
