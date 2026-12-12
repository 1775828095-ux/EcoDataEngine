"""Connect only an actually requested 3-D Kriging height to horizontal consumers."""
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
from test_workflow_spatial_gap49 import (CAL_POINTS, FINE, KRIGE_POINTS, STATION_OPTS, TIME, ctx,
                                            grid, stations, time_stamp)

U3="station.pykrige_universal3d"
O3="station.pykrige_ordinary3d"
AFF="bias.station_affine"
RA="raster_task.station.pykrige_ordinary"
HEIGHT=350.


def base(target=FINE):
    raw=time_stamp(grid(FINE,shift=4))
    train=stations(KRIGE_POINTS,prefix="input-A")
    train.attrs.update(vertical_datum="same local metre elevation for all fixture stations")
    context=ctx(raw,target=target,observations=train,parameters=dict(STATION_OPTS,
        target_grid=raw.drop_vars("x"),target_z=[HEIGHT],vertical_unit="m"))
    return context,train


def readback(dataset):
    pair,_=artifact(dataset,"selected-x.nc","x")
    with xr.open_dataset(BytesIO(pair[1])) as file:
        assert file.z.dims==() and file.z.item()==HEIGHT and file.z.attrs["units"]=="m"
        assert np.asarray(file.time.values,dtype="datetime64[ns]")==TIME
        np.testing.assert_allclose(file.x,dataset.x)


def test_explicit_actual_universal_krige_level_calibrates_only_independent_measured_same_height():
    c,train=base()
    fit=stations(CAL_POINTS,prefix="independent-B").assign(z=HEIGHT,elevation_unit="m")
    fit.attrs.update(vertical_unit="m",source_role="measured",source_id="independent-measured-B",
        time_basis="UTC",temporal_semantics="instantaneous",crs="EPSG:4326",
        vertical_datum=train.attrs["vertical_datum"])
    c=replace(c,parameters=dict(c.parameters,calibration_observations=fit))
    a=operation("three",U3,["source:0"])
    b=operation("affine",AFF,["three"])
    out=run(c,a,b)
    readback(out)
    assert "kriging_variance" in run(c,a) and "kriging_variance" not in out
    assert out.x.attrs["spatial_semantics"]=="point_estimate"
    modified=train.copy();modified.loc[0,"value"]+=2.5
    varied=run(replace(c,observations=modified),a,b)
    assert abs(out.x-varied.x).max().item()>.05
    measured_shift=fit.assign(value=fit.value+2.)
    independently_changed=run(replace(c,parameters=dict(c.parameters,calibration_observations=measured_shift)),a,b)
    np.testing.assert_allclose(independently_changed.x-out.x,2)
    for invalid,reason in ((fit.assign(z=HEIGHT+1),"same explicit physical height"),
            (fit.drop(columns="z"),"same explicit physical height"),
            (fit.assign(time=fit.time+pd.Timedelta(hours=1)),"Background and observation times differ")):
        with pytest.raises(DAGError,match=reason):
            run(replace(c,parameters=dict(c.parameters,calibration_observations=invalid)),a,b)
    with pytest.raises(DAGError,match="no implicit layer selection"):
        run(replace(c,parameters=dict(c.parameters,target_z=[HEIGHT,500.])),a,b)


def test_ordinary_3d_level_supplies_genuine_new_2d_centres_without_fabricating_area():
    target=(.4,.81,1.17,1.63)
    c,train=base(target)
    a=operation("three",O3,["source:0"])
    b=operation("centres",RA,["three"])
    prior=run(c,a)
    assert prior.x.dims==("z","lat","lon") and prior.z.item()==HEIGHT
    out=run(c,a,b)
    assert out.x.dims==("lat","lon") and out.x.attrs["spatial_semantics"]=="grid_estimate"
    np.testing.assert_array_equal(out.lat,target)
    readback(out)
    modified=train.copy();modified.loc[0,"value"]+=2.5
    changed=run(replace(c,observations=modified),a,b)
    assert abs(out.x-changed.x).max().item()>.05
    with pytest.raises(DAGError,match="no implicit layer selection"):
        run(replace(c,parameters=dict(c.parameters,target_z=[HEIGHT,500.])),a,b)
    with pytest.raises(DAGError,match="already on target grid"):
        run(replace(c,target_lat=FINE,target_lon=FINE),a,b)

    # A file that merely claims the modeled origin cannot substitute for
    # the actual registered 3-D execution and its recorded target levels.
    fake=replace(c,sources=(EcoDataBundle(prior),))
    with pytest.raises(DAGError,match="actual upstream execution record"):
        run(fake,dict(b,parents=["source:0"]))
