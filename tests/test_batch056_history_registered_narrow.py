"""Actual independent fixed-area and same-UTC two-cohort registered tests."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph, run, netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_exact_background_rf_edk import inputs as rf_scene, RA, VAR
from test_batch053_detail_native_nearest_hourly import hourly, B as DETAIL_B, area_oracle, change

def log(**values):
    print("B56_HISTORY "+json.dumps(values,ensure_ascii=False))

FFILL=("A","baseline.temporal_ffill",["source:0"],{})
AFFINE=("B","bias.station_affine",[RA[0]],{})

def test_047_orig_historical_donor_is_retained_separately_from_real_detail_estimate():
    c, raw, anchor=hourly();v=c.variable
    # A forward fill must not substitute the much different right neighbor.
    raw=raw.copy(deep=True);raw[v].values[6,2,2]+=.49
    c=change(c,raw)
    a=run(c,graph(FFILL)).data.dataset
    assert a[v].values[5,2,2]==raw[v].values[4,2,2]
    out=run(c,graph(FFILL,DETAIL_B)).data.dataset
    k=out[v].attrs.get("native_temporal_recovery_provenance")
    assert k and out[v].attrs.get("recovery_mask") is None
    np.testing.assert_array_equal(out[k].values,a[v+"__recovered"].values)
    assert int(out[k].sum())==1 and out[k].dims==("time","recovery_source_lat","recovery_source_lon")
    z=raw.copy(deep=True);z[v].values[4,2,2]+=.51
    other=run(change(c,z),graph(FFILL,DETAIL_B)).data.dataset
    da=float(abs(other[v]-out[v]).values[5,2,2]);assert da>.2
    for r in (out,other): np.testing.assert_allclose(area_oracle(r[v]),anchor[v],rtol=0,atol=1.e-10)
    # The independent original B cell-area measurements may change, at the
    # same physical support and UTC, while the A source is held exactly fixed.
    from ecodata.algorithms.spatiotemporal_detail import Reconstruction
    rec=c.parameters["reconstruction"]
    aa=anchor.copy(deep=True);aa[v].values[5,1,1]+=.08
    rr=Reconstruction(rec.fine,aa,dict(variable=v,target_lat=list(raw.lat.values),
               target_lon=list(raw.lon.values),target_times=list(map(str,raw.time.values))))
    bc=replace(c,parameters=dict(c.parameters,reconstruction=rr))
    b=run(bc,graph(FFILL,DETAIL_B)).data.dataset
    db=float(abs(b[v]-out[v]).values[5,2,2]);assert db>.04
    np.testing.assert_allclose(area_oracle(b[v]),aa[v],rtol=0,atol=1.e-10)
    label,content=artifact(out,"B56-047-forward-native-Detail.nc",v)[0]
    with xr.open_dataset(BytesIO(content)) as fresh:
        np.testing.assert_array_equal(fresh[k],out[k]); np.testing.assert_array_equal(fresh.time,raw.time)
        np.testing.assert_array_equal(fresh[v],out[v])
        np.testing.assert_allclose(area_oracle(fresh[v]),anchor[v],rtol=0,atol=1.e-10)
    log(case=47,verdict="N",A_only_new_B_at_recovered_cell_AOD=da,B_original_anchor_only_AOD=db,
        genuine_A_donor_UTC=str(raw.time.values[4]),new_B_UTC=str(raw.time.values[5]),
        original_cell_support_separate=True,readback=True)


@pytest.mark.parametrize("bad,reason",[("held","Locked scoring"),("clock","regular unique actual UTC"),("first","Finite parent fields")])
def test_047_never_grants_time_bounds_held_or_an_unbracketed_fill(bad,reason):
    c,raw,_=hourly();v=c.variable
    if bad=="held":raw=raw.assign_attrs(split="acceptance")
    if bad=="clock":
        t=raw.time.values.copy();t[5]+=np.timedelta64(17,"m")
        raw=raw.assign_coords(time=t);raw.time.attrs.update(time_basis="UTC")
    if bad=="first":raw=raw.copy(deep=True);raw[v].values[0,2,2]=np.nan
    with pytest.raises(ValueError,match=reason):
        run(change(c,raw),graph(FFILL,DETAIL_B))


def test_061_real_independent_same_UTC_rf_affine_uses_distinct_station_cohort():
    c,raw,obs,b=rf_scene()
    # EDK flag is a different receiver; bind only the explicit B station
    # resource. A's separate meteorological covariate is not used to fit B.
    c=replace(c,parameters={k:v for k,v in c.parameters.items() if "edk_" not in k})
    params=dict(c.parameters,calibration_observations=b)
    c=replace(c,parameters=params)
    exact=run(c,graph(RA,AFFINE));out=exact.data.dataset
    front=run(c,graph(RA)).data.dataset
    report=backend_report(exact,AFFINE[1])
    assert report["verified_disjoint_live_background_rf_affine"] and report["training_count"]==len(b)
    assert out.time.ndim==0 and out.time.values==raw.time.values
    assert out[VAR].attrs["spatial_semantics"]=="grid_estimate"
    assert out[VAR].attrs["source_role"]=="model_estimate" and not out[VAR].attrs.get("split")
    assert float(abs(out[VAR]-front[VAR]).max())>.05
    aa=obs.copy(deep=True);aa.loc[5:13,"value"]+=.68
    a_only=run(replace(c,observations=aa),graph(RA,AFFINE)).data.dataset
    bb=b.copy(deep=True);bb.loc[5:12,"value"]+=.59
    b_only=run(replace(c,parameters=dict(c.parameters,calibration_observations=bb)),graph(RA,AFFINE)).data.dataset
    da=float(abs(a_only[VAR]-out[VAR]).max());db=float(abs(b_only[VAR]-out[VAR]).max())
    assert min(da,db)>.05
    netcdf(out,VAR)
    log(case=61,verdict="N",A_only_numeric=da,B_only_independent_station=db,unit=out[VAR].attrs["units"],
        distinct_A=len(obs),distinct_B=len(b),actual_UTC=str(raw.time.values),readback=True)


@pytest.mark.parametrize("bad,reason",[("clock","actual model UTC"),("held","protected"),
    ("reused-id","disjoint"),("reused-location","disjoint"),("reused-source","separately named"),("detached","detached")])
def test_061_rejects_unverifiable_rf_calibration_affine_cohorts(bad,reason):
    c,_,a,b=rf_scene()
    c=replace(c,parameters={k:v for k,v in c.parameters.items() if "edk_" not in k})
    if bad=="clock":b["time"]+=pd.Timedelta(minutes=17)
    if bad=="held":b.loc[1,"split"]="holdout"
    if bad=="reused-id":b.loc[1,"station_id"]=a.loc[4,"station_id"]
    if bad=="reused-location":b.loc[1,["latitude","longitude"]]=a.loc[4,["latitude","longitude"]].to_numpy()
    if bad=="reused-source":b.attrs["source_id"]=a.attrs["source_id"]
    c=replace(c,parameters=dict(c.parameters,calibration_observations=b))
    chain=graph(RA,AFFINE)
    if bad=="detached":
        q=run(c,graph(RA)).data.dataset
        c=replace(c,sources=(EcoDataBundle(q),),auxiliaries=())
        chain=graph(("B",AFFINE[1],["source:0"],{}))
    with pytest.raises(ValueError,match=reason):run(c,chain)
