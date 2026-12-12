"""B45 #020/#100 exact live interior drift and separately identified raw measurements."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph, run
from test_batch024_prior_exact_spatial import backend_report
from test_batch027_affine_and_eqm_physical_routes import physical_grid,VAR

EDK="fusion.kriging_edk"


def fixture(method):
    q=physical_grid("2025-08-19T17",1,instantaneous=True)
    q[VAR].attrs["spatial_semantics"]="grid_estimate"
    q[VAR].values[0,2,2]=np.nan
    AA=("real_native_gap",f"reconstruction.grid_gap_{method}",["source:0"],dict(grid_gap_recovery=True,**(
        {"grid_gap_interior_only":True} if method=="linear" else {})))
    B=("actual_EDK",EDK,["real_native_gap"],{})
    init=AlgorithmContext((EcoDataBundle(q),),VAR,"continuous")
    pre=run(init,graph(AA)).data.dataset.isel(time=0,drop=False)
    y,x=np.meshgrid(np.linspace(float(q.lat[0])+.026,float(q.lat[-1])-.021,4),
                    np.linspace(float(q.lon[0])+.033,float(q.lon[-1])-.028,4),indexing="ij")
    actual=pre[VAR].interp(lat=xr.DataArray(y.ravel(),dims="station"),lon=xr.DataArray(x.ravel(),dims="station")).values
    o=pd.DataFrame(dict(station_id=[f"independent original surface site {i}" for i in range(16)],
        latitude=y.ravel(),longitude=x.ravel(),time=pd.Timestamp(q.time.values[0]),value=.986*actual+3.765+.071*np.sin(.73*np.arange(16)),
        source_role="measured",split="train",qc_flag="VALID",unit="K",variable="air_temperature"))
    o.attrs.update(crs="EPSG:4326",source_role="measured",source_id="different measured open network",time_basis="UTC",
                  temporal_semantics="instantaneous")
    gy=np.linspace(float(q.lat[0])+.091,float(q.lat[-1])-.085,4)
    gx=np.linspace(float(q.lon[0])+.086,float(q.lon[-1])-.092,5)
    geometry=xr.Dataset(coords=dict(lat=gy,lon=gx),attrs=dict(crs="EPSG:4326"))
    return replace(init,observations=o,target_lat=tuple(gy),target_lon=tuple(gx),parameters=dict(
                    observation_crs="EPSG:4326",target_grid=geometry)),q,o,AA,B


@pytest.mark.parametrize("method",["linear","cubic"])
def test_edk_uses_actual_repaired_value_and_separate_original_station_response(method):
    c,d,o,a,b=fixture(method)
    pre=run(c,graph(a)).data.dataset
    np.testing.assert_array_equal(np.argwhere(pre.grid_gap_recovered.values),[[0,2,2]])
    raw_finite=np.isfinite(d[VAR].values)
    np.testing.assert_array_equal(pre[VAR].values[raw_finite],d[VAR].values[raw_finite])
    launch=run(c,graph(a,b));z=launch.data.dataset;r=backend_report(launch,EDK)
    assert r["actual_verified_interior_drift"]==method and r["parent_numeric_values_used"]
    assert r["upstream_interior_recovered_cells"]==1 and z.time.ndim==0
    assert z.time.values==d.time.values[0] and "time_bounds" not in z and "grid_gap_recovered" not in z
    delta=d.copy(deep=True);delta[VAR].values[0,1:4,1:4]+=.98
    stations=o.copy(deep=True);stations.loc[5,"value"]+=.64
    x=run(replace(c,sources=(EcoDataBundle(delta),)),graph(a,b)).data.dataset
    y=run(replace(c,observations=stations),graph(a,b)).data.dataset
    assert float(abs(x[VAR]-z[VAR]).max())>.01
    assert float(abs(y[VAR]-z[VAR]).max())>.2
    with xr.open_dataset(BytesIO(artifact(z,"true-interior-fit.nc",VAR)[0][1])) as out:
        np.testing.assert_array_equal(out.time,z.time)
        np.testing.assert_array_equal(out[VAR],z[VAR])


@pytest.mark.parametrize("method",["linear","cubic"])
@pytest.mark.parametrize("fault,why",[
    ("clock","actual model UTC instant"),("held","protected measurement partitions"),
    ("same","separate original measured"),("negative_provenance","separate original measured"),
    ("units","measured variable and unit"),("footprint","covered station and target"),
    ("area","verified native interior gap mask"),("fallback_boundary","interior|Interior"),
    ("complete","verified native interior gap mask|Interior-only recovery requires bounded isolated gaps"),("held_model","or protected data"),
])
def test_edk_does_not_reuse_wrong_clock_protected_or_unverified_interior(method,fault,why):
    c,d,o,a,b=fixture(method)
    if fault=="clock":
        c=replace(c,observations=o.assign(time=o.time+pd.Timedelta(minutes=17)))
    elif fault=="held":
        c=replace(c,observations=o.assign(partition=["holdout"]+["train"]*(len(o)-1)))
    elif fault=="same":
        o.attrs["source_id"]=d.attrs["source_id"].upper()
    elif fault=="negative_provenance":
        c=replace(c,observations=o.assign(pressure=875.,pressure_unit="hPa"))
    elif fault=="units":
        c=replace(c,observations=o.assign(unit="mm"))
    elif fault=="footprint":
        o.loc[5,"latitude"]=float(d.lat[0])-.021
    elif fault=="area":
        d[VAR].attrs["spatial_semantics"]="cell_mean"
    elif fault=="fallback_boundary":
        d[VAR].values[0,0,0]=np.nan
    elif fault=="complete":
        d[VAR].values[0,2,2]=284.4
    else:
        d.attrs["split"]="final_test"
    with pytest.raises(ValueError,match=why):
        run(c,graph(a,b))
