"""Known areal support survives a uniform prior monthly factor; points do not."""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from types import SimpleNamespace
area=SimpleNamespace(A="bias.prior_series_monthly_ratio",B="spatial.conservative",
    PROOF="verified_native_areal_monthly_conservative",MODEL="monthly_area_original_model",
    MEASURED="monthly_area_independent_reference",STATE_SCOPE="strictly_earlier_native_area_monthly_ratio")
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.field_workflows import selected_result,verify
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_remediation50_cycle008_conservative_station import fixture as base, area_oracle,APP,OLD,GEOMETRY,DF,V
from test_remediation50_cycle008_honest_points import step
from test_batch021_history_output_directions import graph,netcdf,run

STATE="g-true-earlier-global-area-ratio.nc"


def label_start(d):
    t=d.time.attrs.copy(); enc=d.time.encoding.copy()
    d=d.assign_coords(time=d.time_bounds.values[:,0])
    d.time.attrs.update(t);d.time.encoding.update(enc)
    return d


def setup(folder,*,alt=False,a=0.,geometry=0,fault=None,explicit=False):
    _,_,live,older,point,prior,target=base(folder,alt=alt,shape=geometry)
    raw=label_start(live)
    past=label_start(older)
    obs=past[V].copy(deep=True)
    before=past[V].assign_attrs({**past[V].attrs,"source_id":raw.attrs["source_id"],"source_role":"historical_simulation","split":"train"})
    obs.attrs.update(source_id="distinct-old-measured-native-area-map-AL09",source_role="measured",split="train")
    sm=pd.DatetimeIndex(past.time_bounds[:,0].values).month.to_numpy()
    ratio=(1.11+.014*sm+.07*np.cos(sm*.91)+a*(.15+.045*np.sin(sm)))[:,None,None]
    obs.values[:]=before.values*ratio + .019*np.arange(len(raw.lat))[None,:,None]
    axes_area=(np.diff(np.sin(np.deg2rad(past.lat_bounds.values)),axis=1).ravel()[:,None]*
               np.diff(np.deg2rad(past.lon_bounds.values),axis=1).ravel()[None,:])
    s=np.array([(obs.values[sm==i]*axes_area).sum()/(before.values[sm==i]*axes_area).sum() for i in range(1,13)])
    listed=np.arange(1,13) if fault!="missing-month" else np.r_[np.arange(1,12),13]
    coeff=xr.Dataset({"monthly_ratio":("month",s.copy()),area.MODEL:before,area.MEASURED:obs,
                      "time_bounds":past.time_bounds,"lat_bounds":past.lat_bounds,"lon_bounds":past.lon_bounds},
        coords=dict(month=listed),attrs=dict(ecodata_resource_role="state",ecodata_resource_for=raw.attrs["source_id"],
           ecodata_resource_variable=V,calibration_source_id=raw.attrs["source_id"],retained_entity_id=raw.attrs["source_id"],
           training_end=str(pd.Timestamp(past.time.values[-1])),time_basis="UTC",unit="mm/day",crs="EPSG:4326",
           split="train",fit_scope=area.STATE_SCOPE))
    for ax in ("time","lat","lon"):
        coeff[ax].attrs.update(past[ax].attrs)
    if fault=="same-source":
        coeff[area.MEASURED].attrs["source_id"]=raw.attrs["source_id"]
    if fault=="stale":
        coeff.monthly_ratio.values[5]+=.17
    if fault=="held-axis":
        coeff.time.attrs["partition"]="holdout"
    if fault=="right":
        raw=live if alt else live.assign_coords(time=live.time_bounds.values[:,1])
        raw.time.attrs.update(bounds="time_bounds",time_basis="UTC")
    if fault=="missing-true-area":
        raw=raw.drop_vars("lat_bounds");raw.lat.attrs.pop("bounds")
    if fault=="opaque":
        coeff=coeff.drop_vars([area.MODEL,area.MEASURED])
    if fault=="prior-shift":
        coeff.lat_bounds.values[1,0]-=.005
    if fault=="earlier-shape":
        coeff[area.MEASURED].attrs["spatial_semantics"]="point"
    if fault=="target-no-bounds":
        target=target.drop_vars("lon_bounds");target.lon.attrs.pop("bounds")
    if fault=="point":
        raw=point.copy(deep=True)
    raw.to_netcdf(folder/APP)
    coeff.to_netcdf(folder/STATE)
    target.to_netcdf(folder/GEOMETRY)
    scan,_=Scanner().scan(folder)
    ids={q["name"]:[f"D{i}.F{k}" for k,f in enumerate(q["fields"],1) if f["name"]==V or
                    q["name"]==GEOMETRY and f["name"]=="geometry" or q["name"]==STATE]
         for i,q in enumerate(scan["rows"],1)}
    p=make_field_workflow_protocol(scan,{"fields":[fid for name in (APP,STATE,GEOMETRY) for fid in ids[name]]},{},{})
    a,b=dict(id="A",algorithm=area.A,parents=ids[APP],parameters={}),dict(id="B",algorithm=area.B,parents=["A"],parameters={})
    opts=dict(graph=dict(nodes=[a,b],output="B"))
    if explicit:
        state=next(f"D{i}.F{k}" for i,t in enumerate(scan["rows"],1) if t["name"]==STATE
                   for k,f in enumerate(t["fields"],1) if f["name"]=="monthly_ratio")
        opts["resource_bindings"]={"target_grid":ids[GEOMETRY][0],"fitted_state":state}
    return scan,field_workflow_option(opts,dict(id="actual-uniform-monthly-area-proof",field_workflow_protocol=p)),raw,coeff,target


def checked(folder,*,expected=True,**kwargs):
    scan,row,raw,s,g=setup(folder,**kwargs)
    snap=lambda:sha256((folder/DF).read_bytes()).hexdigest()
    held=snap()
    verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"][-1]
    z=selected_result(scan,row);proof,=z["original_report"]
    assert proof["output_read_back"]
    if formal:=proof.get("formal_acceptance"):
        assert formal["score"]["status"]=="not_scored",formal
    state=proof["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    a=s.monthly_ratio.values[pd.DatetimeIndex(raw.time.values).month.to_numpy()-1]
    oracle=area_oracle(raw,g)*a[:,None,None]
    with xr.open_dataset(BytesIO(z["files"][0][1])) as nc:
        x=nc[V].values.copy()
        np.testing.assert_array_equal(nc.time_bounds,raw.time_bounds)
        if expected:
            np.testing.assert_allclose(x,oracle,atol=2.e-9,rtol=0)
            assert state[area.PROOF] and not state["original_station_or_held_measurement_used"]
            assert nc[V].attrs["spatial_semantics"]=="cell_mean" and nc[V].attrs["source_role"]=="model_estimate"
            for k in ("lat","lon"):
                name=g[k].attrs["bounds"]
                np.testing.assert_array_equal(nc[name],g[name])
        assert snap()==held
    return x,float(abs(x-oracle).max()),raw,g


@pytest.mark.parametrize("alt",[False,True])
def test_C10_real_native_area_not_a_station_can_use_earlier_monthly_A_then_conserve(tmp_path,alt):
    x,error,original,target=checked(tmp_path/"normal",alt=alt)
    a,*_=checked(tmp_path/"only-actual-earlier-A-area-fit",alt=alt,a=.49)
    b,*_=checked(tmp_path/"only-actual-B-geometry",alt=alt,geometry=1)
    # Same already verified conservative computation without A, with the
    # same exact source and target. The independent overlap oracle is not
    # the only bypass witness.
    from ecodata.algorithms import legacy_daily_conservative_station as legacy
    geometry=target.drop_vars("geometry")
    c=AlgorithmContext((EcoDataBundle(original),),V,"continuous",target_lat=tuple(geometry.lat.values),
         target_lon=tuple(geometry.lon.values),parameters=dict(target_grid=geometry,**{legacy.KEY:legacy.TOKEN}))
    bypass=platform_registry().get(area.B).run(c).data.dataset
    np.testing.assert_allclose(bypass[V],area_oracle(original,target),atol=2.e-10,rtol=0)
    a_change,b_change,bypass_delta=float(abs(a-x).max()),float(abs(b-x).max()),float(abs(bypass[V].values-x).max())
    assert min(a_change,b_change,bypass_delta)>.3
    print("REM50C10 "+json.dumps(dict(original_id="10-062",alt=alt,A_moves_new_B_mm_per_day=a_change,
          B_own_physical_footprint_only_mm_per_day=b_change,bypass_difference_mm_per_day=bypass_delta,
          area_oracle_max_delta=error,earlier_12_month_complete=True,actual_source_and_target_CF=True,
          separate_native_support_no_station=True,holdout_digest=True,desktop=True,NC=True)))


@pytest.mark.parametrize("alt",[False,True])
def test_C10_older_explicit_monthly_area_numerics_have_no_new_guessed_bounds(tmp_path,alt):
    x,error,*_=checked(tmp_path/"explicit",alt=alt,expected=False,explicit=True)
    assert np.isfinite(x).all()
    print("C10_AREA_ORACLE "+json.dumps(dict(alt=alt,area_error=error)))


@pytest.mark.parametrize("fault,reason",[
    ("same-source","distinct prior measured-area"),
    ("stale","disagree with complete independent"),("held-axis","reserved for independent evaluation"),
    ("right","left-labelled UTC"),("missing-true-area","explicit CF"),
    ("opaque","retained actual earlier"),("prior-shift","spatial bounds"),
    ("earlier-shape","actual paired cell means"),("target-no-bounds","explicit CF"),
])
def test_C10_no_untrue_or_unproved_area_monthly_recipe(tmp_path,fault,reason):
    scan,row,*_=setup(tmp_path/"invalid",fault=fault)
    verify(scan,[row]);assert not row["field_trial_passed"]
    assert reason.casefold() in row["field_trials"][-1]["failure"]["reason"].casefold(),row["field_trials"][-1]


def test_C10_original_real_single_station_monthly_fits_but_cannot_become_area(tmp_path):
    _,_,raw,_,point,_,target=base(tmp_path/"point" )
    gauge=point.copy(deep=True);gauge[V].values[:]=np.nan_to_num(gauge[V].values,nan=3.)
    fit=xr.Dataset(dict(monthly_ratio=("month",1.+np.arange(1,13)/12.)),coords=dict(month=np.arange(1,13)),
            attrs=dict(calibration_source_id=gauge.attrs["source_id"],training_end="2016-01-31",split="train",unit="mm/day"))
    c=AlgorithmContext((EcoDataBundle(gauge),),V,"continuous",target_lat=tuple(target.lat.values),
             target_lon=tuple(target.lon.values),parameters=dict(fitted_state=fit,target_grid=target.drop_vars("geometry")))
    a=step("A",area.A,["source:0"])
    one=run(c,graph(a)).data.dataset
    assert float(abs(one[V]-gauge[V]).max())>.3 and one[V].shape[1:]==(1,1)
    netcdf(one,V)
    with pytest.raises(ValueError,match="cell_mean or flux"):
        run(c,graph(a,step("B",area.B,["A"])))
