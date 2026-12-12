"""Horizontal interpolation and affine require genuine pressure and clocks."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_areal_support_boundaries import operation, run
from test_workflow_spatial_gap49 import CAL_POINTS, FINE, TIME, ctx, grid, stations, time_stamp

P=875.
LEVELS=[1000.,900.,800.]
TARGET=(.4,.77,1.12,1.55)


def raw_profile():
    raw=time_stamp(grid(FINE,shift=4)).assign_attrs(source_id="actual-pressure-grid")
    values=raw.x.values[None,:,:]+(np.asarray(LEVELS)[:,None,None]-P)*.05
    ds=raw.drop_vars("x").assign_coords(pressure=xr.DataArray(LEVELS,dims="pressure",
        attrs={"standard_name":"air_pressure","units":"hPa"}))
    ds["x"]=(("pressure","lat","lon"),values,dict(raw.x.attrs))
    return ds


def netcdf(dataset, *, scalar):
    one,_=artifact(dataset,"verified-pressure.nc","x")
    with xr.open_dataset(BytesIO(one[1])) as file:
        assert file.pressure.dims==(() if scalar else ("pressure",))
        assert file.pressure.item()==P and file.pressure.attrs["units"]=="hPa"
        assert np.asarray(file.time.values,dtype="datetime64[ns]")==TIME
        np.testing.assert_allclose(file.x,dataset.x)


def pnode(id="A",parents=("source:0",),levels=(P,)):
    return operation(id,"vertical.metpy",list(parents),vertical_coordinate="pressure",target_levels=list(levels))


def test_explicit_single_pressure_feeds_distinct_raster_cubic_without_losing_utc():
    raw=raw_profile()
    geometry=xr.Dataset(coords=dict(lat=list(TARGET),lon=list(TARGET)),attrs={"crs":"EPSG:4326"})
    c=ctx(raw,target=TARGET,parameters={"raster_cubic_target_grid":geometry})
    a=pnode()
    b=operation("B","raster_task.spatial.xarray_cubic",["A"])
    out=run(c,a,b)
    netcdf(out,scalar=True)
    assert out.x.shape==(4,4) and out.x.attrs["spatial_semantics"]=="grid_estimate"
    revised=raw.copy(deep=True);revised.x.values[1,1,1]+=3.
    assert abs(run(replace(c,sources=(EcoDataBundle(revised),)),a,b).x-out.x).max().item()>.2
    with pytest.raises(DAGError,match="Select exactly one actual MetPy pressure level"):
        run(c,pnode(levels=(900.,875.)),b)
    guessed=run(c,a)
    with pytest.raises(DAGError,match="actual upstream MetPy execution record"):
        run(replace(c,sources=(EcoDataBundle(guessed),)),dict(b,parents=["source:0"]))


def test_actual_pressure_profile_survives_nearest_before_vertical_interpolation():
    raw=raw_profile()
    c=ctx(raw,target=TARGET)
    a=operation("A","raster_task.spatial.nearest",["source:0"])
    b=pnode("B",("A",))
    moved=run(c,a)
    assert moved.x.shape==(3,4,4)
    np.testing.assert_array_equal(moved.pressure,LEVELS)
    assert moved.pressure.attrs["units"]=="hPa"
    result=run(c,a,b)
    netcdf(result,scalar=False)
    altered=raw.copy(deep=True)
    altered.x.values[1,:,:]+=1.
    result2=run(replace(c,sources=(EcoDataBundle(altered),)),a,b)
    np.testing.assert_allclose(result2.x-result.x,.75)
    with pytest.raises(DAGError,match="one explicit vertical coordinate"):
        run(replace(c,sources=(EcoDataBundle(raw.sel(pressure=900.,drop=True)),)),a,b)


def test_selected_pressure_calibrates_only_independent_same_pressure_measured_observations():
    raw=raw_profile()
    train=stations(CAL_POINTS,prefix="outside-source-file").drop(columns="z").assign(pressure=P,pressure_unit="hPa")
    train.attrs.update(source_id="real-separate-pressure-campaign",source_role="measured",crs="EPSG:4326",
        time_basis="UTC",temporal_semantics="instantaneous")
    c=ctx(raw,observations=train,parameters={"calibration_observations":train})
    a=pnode()
    b=operation("B","bias.station_affine",["A"])
    result=run(c,a,b)
    netcdf(result,scalar=True)
    exact_pa=replace(c,parameters={"calibration_observations":train.assign(pressure=P*100.,pressure_unit="Pa")})
    xr.testing.assert_allclose(run(exact_pa,a,b).x,result.x)
    with pytest.raises(DAGError,match="same explicitly measured pressure"):
        run(replace(c,parameters={"calibration_observations":train.assign(pressure=890.)}),a,b)
    with pytest.raises(DAGError,match="same explicitly measured pressure"):
        run(replace(c,parameters={"calibration_observations":train.drop(columns=["pressure","pressure_unit"]).assign(z=P)}),a,b)
    fake=train.copy()
    fake.attrs["source_id"]="actual-pressure-grid"
    with pytest.raises(DAGError,match="identified independent calibration source"):
        run(replace(c,parameters={"calibration_observations":fake}),a,b)
    with pytest.raises(DAGError,match="Background and observation times differ"):
        run(replace(c,parameters={"calibration_observations":train.assign(time=train.time+pd.Timedelta(hours=1))}),a,b)
