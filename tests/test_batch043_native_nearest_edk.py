"""Native nearest creates a true bounded application clock used by independent EDK."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import ValidationError
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph, run
from test_batch024_prior_exact_spatial import backend_report
from test_batch027_affine_and_eqm_physical_routes import physical_grid, VAR

A="temporal.raster_nearest"
B="fusion.kriging_edk"
AA=("native",A,["source:0"],{})
BB=("independent",B,["native"],{})


def fixture():
    a=physical_grid("2025-07-12T12",9,instantaneous=True).isel(time=slice(0,None,2))
    epoch=pd.Timestamp(a.time.values[1])+pd.Timedelta(minutes=20)
    yy=np.linspace(float(a.lat[0])+.025,float(a.lat[-1])-.023,4)
    xx=np.linspace(float(a.lon[0])+.031,float(a.lon[-1])-.029,4)
    y,x=np.meshgrid(yy,xx,indexing="ij")
    signal=a[VAR].isel(time=1).interp(lat=xr.DataArray(y.ravel(),dims="station"),
        lon=xr.DataArray(x.ravel(),dims="station")).values
    obs=pd.DataFrame(dict(station_id=[f"measured-outside-A-model-{i}" for i in range(len(signal))],
        latitude=y.ravel(),longitude=x.ravel(),time=epoch,value=1.023*signal-5.41+.075*np.sin(.89*np.arange(len(signal))),
        variable=a[VAR].attrs["physical_variable"],unit=a[VAR].attrs["units"],qc_flag="VALID",
        source_role="measured",split="train"))
    obs.attrs.update(source_id="independent-surface-thermometers",crs="EPSG:4326",source_role="measured",
                     time_basis="UTC",temporal_semantics="instantaneous")
    gy=np.linspace(float(a.lat[0])+.091,float(a.lat[-1])-.085,4)
    gx=np.linspace(float(a.lon[0])+.086,float(a.lon[-1])-.092,5)
    target=xr.Dataset(coords=dict(lat=gy,lon=gx),attrs=dict(crs="EPSG:4326"))
    c=AlgorithmContext((EcoDataBundle(a),),VAR,"continuous",tuple(gy),tuple(gx),observations=obs,
        model_constraints={"unit":"K"},parameters=dict(raster_target_times=[epoch.isoformat()],
        observation_crs="EPSG:4326",target_grid=target))
    return c,a,obs,epoch


def test_actual_nearest_native_value_and_independent_measured_utc_affect_edk():
    c,a,obs,epoch=fixture()
    v=run(c,graph(AA)).data.dataset
    np.testing.assert_array_equal(v[VAR].values[0],a[VAR].values[1])
    full=run(c,graph(AA,BB))
    receipt=backend_report(full,B)
    z=full.data.dataset
    assert receipt["actual_verified_nearest_drift"] and receipt["parent_numeric_values_used"]
    assert z.time.values==epoch.to_datetime64()
    assert z.time.attrs["time_basis"]=="UTC"
    edit=a.copy(deep=True);edit[VAR].values[1,-3:,-3:]+=.86
    dA=run(replace(c,sources=(EcoDataBundle(edit),)),graph(AA,BB)).data.dataset
    changed=obs.copy(deep=True);changed.loc[5,"value"]+=.63
    dB=run(replace(c,observations=changed),graph(AA,BB)).data.dataset
    assert float(abs(dA[VAR]-z[VAR]).max())>.06 and float(abs(dB[VAR]-z[VAR]).max())>.08
    not_used=a.copy(deep=True);not_used[VAR].values[0,:,:]+=8.
    same=run(replace(c,sources=(EcoDataBundle(not_used),)),graph(AA,BB)).data.dataset
    np.testing.assert_array_equal(same[VAR],z[VAR])
    with xr.open_dataset(BytesIO(artifact(z,"scoped-b43-actual-nearest-edk.nc",VAR)[0][1])) as read:
        np.testing.assert_array_equal(read.time,z.time)
        np.testing.assert_array_equal(read[VAR],z[VAR])


@pytest.mark.parametrize("kind,why",[
    ("bad-time","actual model UTC instant"),("held","protected measurement partitions"),
    ("misleading-partition","protected measurement partitions"),
    ("different-unit","measured variable and unit"),("same-model-file","separate original measured"),
    ("height-label","separate original measured"),("station-outside","covered station and target"),
    ("target-outside","covered station and target"),("endpoint","bracketing the new instant"),
    ("ties","tied native clocks"),("holdout-model","not intervals or protected"),
    ("interval","not intervals or protected"),("unknown-UTC","time_basis"),
    ("aux","no substituted auxiliaries"),("different-target-clock","target geometry does not declare"),
])
def test_native_nearest_edk_rejects_unsupported_values_before_fitting(kind,why):
    c,a,obs,epoch=fixture()
    if kind=="bad-time":
        c=replace(c,observations=obs.assign(time=obs.time+pd.Timedelta(minutes=17)))
    elif kind=="held":
        c=replace(c,observations=obs.assign(split=["holdout"]+["train"]*(len(obs)-1)))
    elif kind=="misleading-partition":
        c=replace(c,observations=obs.assign(partition=["holdout"]+["train"]*(len(obs)-1)))
    elif kind=="different-unit":
        c=replace(c,observations=obs.assign(unit="mm"))
    elif kind=="same-model-file":
        q=obs.copy(deep=True);q.attrs["source_id"]=a.attrs["source_id"].upper()
        c=replace(c,observations=q)
    elif kind=="height-label":
        c=replace(c,observations=obs.assign(z=150.))
    elif kind=="station-outside":
        q=obs.copy(deep=True);q.loc[0,"latitude"]=float(a.lat[0])-.015
        c=replace(c,observations=q)
    elif kind=="target-outside":
        y=np.asarray(c.target_lat).copy();y[0]=float(a.lat[0])-.012
        c=replace(c,target_lat=tuple(y),parameters={**c.parameters,
            "target_grid":c.parameters["target_grid"].assign_coords(lat=y)})
    elif kind in {"endpoint","ties"}:
        t=pd.Timestamp(a.time.values[0])-pd.Timedelta(hours=1) if kind=="endpoint" else (
          pd.Timestamp(a.time.values[0])+pd.Timedelta(hours=1))
        c=replace(c,parameters={**c.parameters,"raster_target_times":[t.isoformat()]})
    elif kind=="holdout-model":
        c=replace(c,sources=(EcoDataBundle(a.assign_attrs(split="final_test")),))
    elif kind=="interval":
        a[VAR].attrs["temporal_semantics"]="interval_mean"
        a["time_bounds"]=(("time","bound"),np.c_[a.time.values,a.time.values+np.timedelta64(2,"h")])
        a.time.attrs["bounds"]="time_bounds"
    elif kind=="unknown-UTC":
        a.time.attrs.update(time_basis="local")
    elif kind=="aux":
        c=replace(c,auxiliaries=(a.isel(time=1),))
    else:
        t=c.parameters["target_grid"].assign_coords(time=epoch.to_datetime64()+np.timedelta64(1,"m"))
        t.time.attrs.update(time_basis="UTC")
        c=replace(c,parameters={**c.parameters,"target_grid":t})
    with pytest.raises((ValueError,ValidationError),match=why):
        run(c,graph(AA,BB))
