"""Whole graph real A donor values and separately measured exact B time."""
from dataclasses import replace
import json
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch027_affine_and_eqm_physical_routes import physical_grid,VAR
from test_batch057_native_prior_forest import specimen

A=("A","temporal.raster_nearest",["source:0"],{})
B=("B","fusion.station_rf_joint",["A"],{})

def witness():
    model=physical_grid("2025-07-01T04",9,instantaneous=True)
    model[VAR].attrs.update(spatial_semantics="grid_estimate")
    req=model.time.values[4]+np.timedelta64(17,"m")
    c,_,_,_,obs,_=specimen(42)
    met=c.auxiliaries[0].assign_coords(time=req)
    obs=obs.assign(time=pd.Timestamp(req).tz_localize("UTC"))
    return replace(c,sources=(EcoDataBundle(model),),observations=obs,auxiliaries=(met,),
                   parameters=dict(raster_target_times=[str(req)],observation_crs="EPSG:4326",
                                   feature_groups={"weather":["humidity"]})),model,obs,req

def test_074_actual_bounded_nearest_donor_and_independent_B_stations():
    c,m,obs,t=witness();f=graph(A,B)
    result=run(c,f);ds=result.data.dataset
    receipt=backend_report(result,B[1])
    assert receipt["model_feature_parent"]==A[1]
    assert np.datetime64(receipt["model_feature_true_original_nearest_donor_UTC"])==m.time.values[4]
    assert ds.time.ndim==0 and ds.time.values==t
    assert ds.rf_joint_native_model_donor_utc.values==m.time.values[4]
    q=m.copy(deep=True);q[VAR].values[4,2:5,1:4]+=4.6
    a=run(replace(c,sources=(EcoDataBundle(q),)),f).data.dataset
    b=obs.copy(deep=True);b.loc[4:16,"value"]+=.81
    y=run(replace(c,observations=b),f).data.dataset
    da=float(abs(a[VAR]-ds[VAR]).max());db=float(abs(y[VAR]-ds[VAR]).max())
    assert min(da,db)>.1
    with xr.open_dataset(BytesIO(artifact(ds,"B57-074-exact-source-nearest-joint.nc",VAR)[0][1])) as reopened:
        np.testing.assert_array_equal(reopened[VAR],ds[VAR])
        assert reopened.time.values==t and reopened.rf_joint_native_model_donor_utc.values==m.time.values[4]
    print("B57_HISTORY "+json.dumps(dict(case=74,verdict="N",actual_A_original_donor_UTC=str(m.time.values[4]),
       separate_target_and_B_station_UTC=str(t),A_only_numeric_K=da,B_only_current_sensor_K=db,NC=True)))

@pytest.mark.parametrize("bad,why",[("held","protected"),("outside","no exact or endpoint extrapolation"),
 ("midpoint","ambiguous nearest donor"),("clock","bracketed UTC actual hour"),("Bdate","same-UTC|windows differ|observation times differ")])
def test_074_fail_closed_on_unknown_clock_non_native_or_wrong_independent_sensors(bad,why):
    c,m,o,t=witness();p=dict(c.parameters)
    if bad=="held":m=m.assign_attrs(split="holdout")
    if bad=="outside":p["raster_target_times"]=[str(m.time.values[-1]+np.timedelta64(1,"h"))]
    if bad=="midpoint":p["raster_target_times"]=[str(m.time.values[4]+np.timedelta64(30,"m"))]
    if bad=="clock":
        z=m.time.values.copy();z[1]+=np.timedelta64(6,"m");m=m.assign_coords(time=z)
        m.time.attrs.update(time_basis="UTC")
    if bad=="Bdate":o=o.assign(time=o.time+pd.Timedelta(minutes=12))
    with pytest.raises(ValueError,match=why):
        run(replace(c,sources=(EcoDataBundle(m),),observations=o,parameters=p),graph(A,B))
