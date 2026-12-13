"""Fix two exact older model→station attempts without priors or roles masquerading as current truth."""
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop.field_workflows import verify,selected_result
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_workflow_station_grid_pairs import _write

RATIO="bias.prior_series_ratio"
AFFINE="bias.prior_series_affine"
BA="fusion.station_grid_affine"
BR="fusion.station_grid_ratio"
V="precip"
AID="local-native-weather-model-32"
GID="measured-daily-field-station-82"


def fixture(root,method,*,alt=False,move=0.,prior_obs=0.,a_fit_change=0.,bad=None,raw_bypass=False,dry=False):
    root.mkdir()
    days=45
    old_days=366 if alt else 365
    app_start="2024-06-01" if alt else "2025-05-01"
    past_start="2020-01-01" if alt else "2019-01-01"
    app_day=np.arange(days,dtype=float)
    prior_day=np.arange(old_days,dtype=float)
    def pattern(t,shift):
        return (6.9+.014*t+.66*np.sin(.25*t)+.14*(t%9)+shift)[:,None,None] +                 .17*np.arange(3)[None,:,None]+.22*np.arange(3)[None,None,:]
    vals=pattern(app_day,.23 if alt else .05)
    earlier=pattern(prior_day,-.4 if alt else .4)
    if dry:
        vals[[4,9,12,19,23,34],1,1]=[.8,1.35,2.6,.5,1.1,3.]
        earlier[np.arange(4,old_days,9),1,1]=.6+.04*(np.arange(4,old_days,9)%13)
    vals[9,1,1]+=move
    current_model=_write(root,"a-app-model.nc",AID,app_start,days,values=vals,right=alt)
    old_model=_write(root,"c-older-model.nc",AID,past_start,old_days,role="historical_simulation",
                     link=AID,values=earlier,right=alt)
    current_gauge=_write(root,"b-measured-app.nc",GID,app_start,days,station=True,role="observations",
                     link=AID,station_id=GID,holes=(9,25,31),right=alt)
    instrument_truth=(1.43+prior_obs)*earlier[:,1,1] + (2.65 if method==AFFINE else 0.)
    earlier_gauge=_write(root,"d-earlier-measured.nc",GID,past_start,old_days,station=True,role="training_reference",
                   link=GID,station_id=GID,values=instrument_truth[:,None,None],right=alt)
    for d in (current_model,old_model):
        d.attrs["source_role"]="simulation"
        for axis in ("lat","lon"):
            vals=d[axis].values
            key=f"{axis}_bounds"
            d[key]=((axis,"cell_coords"),np.stack([vals-.25,vals+.25],axis=1))
            d[axis].attrs["bounds"]=key
    oldA=pattern(np.arange(49.),-.2 if alt else .05)
    raw_obs=(1.18+a_fit_change)*oldA+(-3.45 if dry else .62)+.01*np.sin(oldA*2.91)
    assert np.isfinite(raw_obs).all() and np.min(raw_obs)>0.
    fit_clock=pd.date_range("2016-12-03" if alt else "2017-02-10",periods=len(oldA),freq="D")
    finish=fit_clock[-1]+pd.Timedelta(days=1)
    assert finish<old_model.time_bounds.values[0,0]
    state_meta=dict(ecodata_resource_role="state", ecodata_resource_for=AID,ecodata_resource_variable=V,
                calibration_source_id=AID,training_end=str(fit_clock[-1]),retained_entity_id=AID,
                split="train",unit="mm/day",time_basis="UTC",crs="EPSG:4326")
    if method==RATIO:
        k=float(raw_obs.sum()/oldA.sum())
        state=xr.Dataset(dict(mean_ratio=xr.DataArray(k)),attrs=state_meta)
    else:
        k,b=np.polyfit(oldA.ravel(),raw_obs.ravel(),1)
        dims=("time","lat","lon")
        meta=dict(current_model[V].attrs,split="train")
        state=xr.Dataset(dict(affine_slope=xr.DataArray(k),affine_intercept=xr.DataArray(b),
             area_affine_original_model=(dims,oldA,dict(meta,source_id=AID,source_role="historical_simulation")),
             area_affine_independent_reference=(dims,raw_obs,dict(meta,source_id="independent-area-network-product-33",
                                                               source_role="measured")),
             time_bounds=(("time","nbounds"),np.stack([fit_clock,fit_clock+pd.Timedelta(days=1)],axis=1))),
             coords=dict(time=fit_clock,lat=current_model.lat,lon=current_model.lon),
             attrs=dict(state_meta,fit_scope="strictly_earlier_native_areal_affine"))
        state.time.attrs.update(bounds="time_bounds",time_basis="UTC")
        state.time.encoding["units"]=state.time_bounds.encoding["units"]="days since 1990-01-01"
        for axis in ("lat","lon"):
            state[f"{axis}_bounds"]=current_model[f"{axis}_bounds"]
        if bad=="fake":
            state.affine_slope.values[...] = 1.6
        if bad=="opaque":
            state=state.drop_vars(["area_affine_original_model","area_affine_independent_reference"])
        if bad=="wrong-area":
            state.lon_bounds.values[0,0]-=.05
        if bad=="alias":
            state.area_affine_independent_reference.attrs["source_id"]=GID
        if bad=="shift-time":
            state.time_bounds.values[2,0]+=np.timedelta64(1,"h")
        if bad=="held":
            state.area_affine_independent_reference.attrs["split"]="holdout"
        if bad=="late":
            state.attrs["training_end"]=str(old_model.time_bounds.values[0,0])
    for name,ds in (("a-app-model.nc",current_model),("c-older-model.nc",old_model),
                    ("d-earlier-measured.nc",earlier_gauge),("e-scoped-fixed-state.nc",state)):
        ds.to_netcdf(root/name)
    scan,_=Scanner().scan(root)
    ids={r["name"]:[f"D{i}.F{j}" for j,f in enumerate(r["fields"],1) if (f["name"]==V or r["name"]=="e-scoped-fixed-state.nc")]
            for i,r in enumerate(scan["rows"],1)}
    selection=[f for fields in ids.values() for f in fields]
    proto=make_field_workflow_protocol(scan,{"fields":selection},{},{})
    bmethod=BR if method==RATIO else BA
    appid,=ids["a-app-model.nc"]
    if raw_bypass:
        nodes=[dict(id="estimate",algorithm=bmethod,parents=[appid],parameters={})]
    else:
        nodes=[dict(id="prior",algorithm=method,parents=[appid],parameters={}),
               dict(id="estimate",algorithm=bmethod,parents=["prior"],parameters={})]
    return scan,field_workflow_option(dict(graph=dict(nodes=nodes,output="estimate")),
             dict(id="scope-exact-prior-first-gauge-fusion",field_workflow_protocol=proto)),current_gauge,instrument_truth,app_day


def selected(root,method,**opts):
    s,w,g,study,now=fixture(root,method,**opts)
    verify(s,[w])
    assert w["field_trial_passed"],repr(w["field_trials"][-1]["failure"]) if not w["field_trial_passed"] else w["field_trials"]
    chosen=selected_result(s,w)
    info,=chosen["original_report"]
    assert info["output_read_back"] and not info.get("formal_acceptance")
    assert [n["algorithm"] for n in info["executed_graph"]["nodes"]]==(
            [BR if method==RATIO else BA] if opts.get("raw_bypass") else [method,BR if method==RATIO else BA])
    m=info["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    assert m["training_pairs"]==(366 if opts.get("alt") else 365) and m["filled"]==3 and not m["reference_used"]
    assert m["historical_replay"]["application_labels_used_for_fitting"] is False
    with xr.open_dataset(BytesIO(chosen["files"][0][1])) as product:
        z=product[V].values[:,0,0].copy()
        current=g[V].values[:,0,0]
        np.testing.assert_array_equal(z[np.isfinite(current)],current[np.isfinite(current)])
        np.testing.assert_array_equal(product.time_bounds,g.time_bounds)
        np.testing.assert_array_equal(np.flatnonzero(product[V+"__recovered"]),[9,25,31])
    return z,m,w


@pytest.mark.parametrize("a",[RATIO,AFFINE])
@pytest.mark.parametrize("alt",[False,True])
def test_exact_desktop_prior_grid_uses_live_model_and_independent_gauge(tmp_path,a,alt):
    y,notes,workflow=selected(tmp_path/"full",a,alt=alt)
    if a==AFFINE:
        assert notes["historical_replay"]["verified_independent_areal_affine_precalibration"]["prior_paired_cells"]==441
    assert notes["historical_replay"]["operations"]==[a]
    assert any(x["role"]=="earlier_fixed_ratio_state" or x["role"]=="earlier_fixed_areal_affine_state"
               for x in workflow["automatic_connections"])
    shifted,*_=selected(tmp_path/"only-a-local-day",a,alt=alt,move=1.4)
    independent,*_=selected(tmp_path/"only-earlier-gauge",a,alt=alt,prior_obs=.21)
    bare,*_=selected(tmp_path/"without-prior-a",a,alt=alt,raw_bypass=True)
    assert shifted[9]-y[9]==pytest.approx(1.4*1.43,abs=1e-9)
    np.testing.assert_array_equal(np.flatnonzero(abs(shifted-y)>1e-8),[9])
    np.testing.assert_array_equal(np.flatnonzero(abs(independent-y)>1e-8),[9,25,31])
    # Positive global affine/scalar rescaling is algebraically absorbed by
    # retraining the station model. Exact data flow != distinct accuracy gain.
    np.testing.assert_allclose(y,bare,rtol=0,atol=1e-9)
    print(json.dumps(dict(original_id="02-068" if a==RATIO else "03-013",alternate=alt,
           A_only_new_station_peak_mm_day=float(shifted[9]-y[9]),
           B_earlier_gauge_only_mm_day=float(independent[9]-y[9]),
           withoutA_global_retrain_difference=float(np.max(abs(bare-y))),NC=True)))


@pytest.mark.parametrize("bad,why",[
    ("fake","coefficients"),("opaque","actual independent earlier areal"),
    ("wrong-area","spatial bounds"),("alias","independent earlier areal"),
    ("shift-time","interval"),("held","independent earlier areal"),
    ("late","strictly before"),
])
def test_same_source_late_opaque_or_stale_area_coefficients_never_used(tmp_path,bad,why):
    s,r,*_=fixture(tmp_path/"no",AFFINE,bad=bad)
    verify(s,[r])
    assert not r["field_trial_passed"]
    assert why in r["field_trials"][-1]["failure"]["reason"],repr(r["field_trials"][-1])


@pytest.mark.parametrize("alt",[False,True])
def test_03013_actual_dry_competition_proves_a_specific_change_not_raw_passthrough(tmp_path,alt):
    y,notes,_=selected(tmp_path/"full-dry",AFFINE,alt=alt,dry=True)
    a=notes["historical_replay"]["verified_independent_areal_affine_precalibration"]
    assert a["first_fit_held_or_gauge_used"] is False
    assert a["application_dry_model_cell_projections"]>=5 and a["earlier_dry_model_cell_projections"]>30
    # Only the actual upstream model's earlier, distinct areal calibration
    # changes. Raw application, B older station, raw prior grid and geometry
    # remain identical. Their scatter changes after the physical dry cutoff.
    adjusted,*_=selected(tmp_path/"only-first-earlier-areal",AFFINE,alt=alt,dry=True,a_fit_change=.31)
    changed=float(np.max(abs(adjusted-y)))
    assert changed>.03
    individual,*_=selected(tmp_path/"only-b-earlier-gauge",AFFINE,alt=alt,dry=True,prior_obs=.21)
    measured_delta=float(np.max(abs(individual-y)))
    assert measured_delta>.03
    bare,*_=selected(tmp_path/"bypass-real-A",AFFINE,alt=alt,dry=True,raw_bypass=True)
    assert np.max(abs(y-bare))>.05
    moved,*_=selected(tmp_path/"change-live-modeled-dry-day",AFFINE,alt=alt,dry=True,move=2.6)
    assert np.flatnonzero(abs(moved-y)>1e-8).tolist()==[9] and abs(moved[9]-y[9])>.3
    print(json.dumps(dict(original_id="03-013",alternate=alt,dry_day_explicit=True,
      true_A_fit_only_moves_B_new=float(changed),unchanged_original_measurements=True,
      B_independent_prior_gauge_only=float(measured_delta),
      without_A_difference=float(np.max(abs(y-bare))),A_local_contrast_at_dry_day=float(moved[9]-y[9]),
      projected_live=int(a["application_dry_model_cell_projections"]),projected_earlier=int(a["earlier_dry_model_cell_projections"]),NC=True)))


@pytest.mark.parametrize("alt",[False,True])
def test_02068_global_prior_a_coefficient_cancels_against_separately_refitted_B(tmp_path,alt):
    from ecodata.algorithms.contracts import AlgorithmContext
    from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.core.schemas import EcoDataBundle
    base,*_=selected(tmp_path/"end",RATIO,alt=alt)
    changed,*_=selected(tmp_path/"A-state-only",RATIO,alt=alt,a_fit_change=.31)
    bypass,*_=selected(tmp_path/"remove-A",RATIO,alt=alt,raw_bypass=True)
    np.testing.assert_allclose(changed,base,rtol=0,atol=1e-9)
    np.testing.assert_allclose(bypass,base,rtol=0,atol=1e-9)
    def a_only(path,fit_change):
        fixture(path,RATIO,alt=alt,a_fit_change=fit_change)
        with xr.open_dataset(path/"a-app-model.nc") as current, xr.open_dataset(path/"e-scoped-fixed-state.nc") as retained:
            q=AlgorithmContext((EcoDataBundle(current.load()),),V,"continuous",
                               parameters=dict(fitted_state=retained.load()))
        g=dict(nodes=[dict(id="A",algorithm=RATIO,parents=["source:0"],parameters={})],output="A")
        work=UnifiedAlgorithmPipeline(platform_registry()).run_graph(q,g,auto_bridge=False,allow_method_replanning=False)
        ds=work.data.dataset
        ds.to_netcdf(path/"actual-only-A.nc")
        with xr.open_dataset(path/"actual-only-A.nc") as saved:
            np.testing.assert_array_equal(saved.time_bounds,ds.time_bounds)
            np.testing.assert_array_equal(saved[V],ds[V])
            return saved[V].values.copy()
    direct_base=a_only(tmp_path/"sole-a-base",0.0)
    direct_fit=a_only(tmp_path/"sole-a-coeff-modified",.31)
    max_a=float(np.max(abs(direct_fit-direct_base)))
    assert max_a>.2
    print(json.dumps(dict(original_id="02-068",alternate=alt,strict_A_coeff_check=True,
             A_itself_moves_mm_day=float(max_a),B_refit_cancels_change=float(np.max(abs(changed-base))),
             bypass_also_equivalent=float(np.max(abs(bypass-base))),NC=True)))
