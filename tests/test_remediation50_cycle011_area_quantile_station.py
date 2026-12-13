"""The original areal EQM/QDM runs twice, with a separate matched point fit."""
from hashlib import sha256
from io import BytesIO
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms import station_grid_areal_quantile as native
from ecodata.algorithms.station_grid_fusion import check_daily_station_parent
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.field_workflows import selected_result,verify
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_batch021_history_output_directions import graph,run
from test_remediation50_cycle008_conservative_station import (
    fixture as true_area,APP,POINT,OLD,PRIOR,MODEL,STATION,DF,V,GAPS,declare)
from test_remediation50_cycle008_honest_points import step
from test_remediation50_cycle010_exact_historical_boundaries import earlier_same_area,typed_a
from test_workflow_station_grid_pairs import _write
import test_remediation50_cycle009_native_station_covariates as cubic

CASES={"11-033":(native.EQM,"fusion.station_grid_ratio"),
       "11-043":(native.QDM,"fusion.station_grid_affine")}
FIT_MODEL="e-oldest-original-model.nc"
FIT_REF="g-oldest-independent-native-area-measurement.nc"


def physical_folder(tmp,case,*,alt=False,adjust_a=0.,adjust_b=0.,fault=None,bypass=False):
    method,station=CASES[case]
    _,_,app,older,gauge,older_gauge,_=true_area(tmp,alt=alt,only_B=adjust_b)
    if method==native.QDM and fault!="short":
        # Like-for-like UTC full-year unlabeled model cohorts (365 and
        # 366 in the alternate), separated by many years. Four true gauges
        # missing within each application series.
        origin=f"{2024 if alt else 2023}-01-01"
        n=len(older.time)
        g=_write(tmp,APP,MODEL,origin,n,right=alt)
        old_meta=dict(app[V].attrs)
        vy=np.arange(n)[:,None,None]
        yy,xx=np.indices((6,6))
        field=8.8+.37*(vy%13)+.58*yy+.41*xx+.085*(yy+xx)**2+(.16+.124*yy*xx)*np.sin(.41*vy+.23*yy-.19*xx)
        coords={k:app[k].values.copy() for k in ("lat","lon")}
        app=g.drop_dims(["lat","lon"]).assign_coords(**coords)
        app[V]=(("time","lat","lon"),field,old_meta)
        app=declare(app,coords,dict(lat=.4,lon=.4)).assign_attrs(source_role="simulation")
        sta={k:gauge[k].values.copy() for k in ("lat","lon")}
        gauge=_write(tmp,POINT,STATION,origin,n,right=alt,station=True,role="observations",link=MODEL,
          station_id=STATION,holes=tuple(GAPS)).assign_coords(**sta)
        held=gauge.copy(deep=True)
        held[V].values[:]=11.+np.sin(.4*np.arange(n))[:,None,None]
        held.attrs.update(source_id="genuinely-locked-examination",split="holdout",ecodata_resource_role="acceptance")
        held.to_netcdf(tmp/DF)
    first,last=earlier_same_area(older,V,shift=np.timedelta64(733 if alt else 744,"D"),obs_change=0.)
    raw_last=last[V].values
    raw_last[:]+=adjust_a*(.66+.43*np.sin(first[V].values*.55)+.15*np.cos(np.arange(len(last.time))*.48)[:,None,None])
    for ds,k in ((first,native.MODEL),(last,native.MEASURED)):
        ds.attrs.update(ecodata_resource_role=k,ecodata_resource_for=MODEL,ecodata_resource_variable=V)
    if fault=="held-phase":
        last.attrs["phase"]="acceptance"
    if fault=="held-axis":
        last.time.attrs["partition"]="holdout"
    if fault=="held-alias":
        last=last.rename({"time_bounds":"reporting_bound_intervals"})
        last.time.attrs["bounds"]="reporting_bound_intervals"
        last.reporting_bound_intervals.attrs["validation_role"]="locked"
    if fault=="held-earlier-model":
        older.time.attrs["partition"]="holdout"
    if fault=="held-earlier-point":
        older_gauge.time.attrs["validation_role"]="locked"
    if fault=="held-live-raw":
        app.time.attrs["partition"]="acceptance"
    if fault=="shifted-prior-gauge":
        d=older_gauge
        older_gauge=older_gauge.assign_coords(time=d.time.values+np.timedelta64(1,"D"))
        older_gauge.time.attrs.update(d.time.attrs)
        older_gauge.time_bounds.values[:]+=np.timedelta64(1,"D")
    if fault=="outside-gauge":
        y=float(app.lat.values[-1])+.5
        gauge=gauge.assign_coords(lat=[y]);older_gauge=older_gauge.assign_coords(lat=[y])
    if fault=="false-older-measure":
        last.attrs["source_id"]=STATION
    if fault=="false-footprint":
        lt=last.lat.copy(deep=True)
        last=last.assign_coords(lat=lt+.011)
        last.lat.attrs.update(lt.attrs)
        last.lat_bounds.values[:]+=.011
    if fault=="misdated-cohort":
        first=first.assign_coords(time=first.time.values+np.timedelta64(1,"D"))
        first.time_bounds.values[:]+=np.timedelta64(1,"D")
        first.time.attrs.update(bounds="time_bounds",time_basis="UTC")
    if fault=="overlap":
        d=first
        dt=older.time.values[0]-first.time.values[12]
        first=first.assign_coords(time=first.time.values+dt)
        first.time_bounds.values[:]+=dt
        first.time.attrs.update(d.time.attrs)
        last=last.assign_coords(time=last.time.values+dt)
        last.time_bounds.values[:]+=dt
        last.time.attrs.update(d.time.attrs)
    for ds,name in ((app,APP),(older,OLD),(gauge,POINT),(older_gauge,PRIOR),(first,FIT_MODEL),(last,FIT_REF)):
        for dim in ["time",ds.time.attrs.get("bounds","time_bounds")]:
            ds[dim].encoding.update(units="days since 2000-01-01")
        ds.to_netcdf(tmp/name)
    assets={APP,POINT,OLD,PRIOR,FIT_MODEL,FIT_REF}
    scan,_=Scanner().scan(tmp)
    ids={row["name"]:next(f"D{i}.F{k}" for k,f in enumerate(row["fields"],1) if f["name"]==V)
         for i,row in enumerate(scan["rows"],1) if row["name"] in assets}
    protocol=make_field_workflow_protocol(scan,{"fields":list(ids.values())},{},{})
    nodes=[] if bypass else [dict(id="A",algorithm=method,parents=[ids[APP]],parameters={"nquantiles":10})]
    nodes.append(dict(id="B",algorithm=station,parents=[ids[APP] if bypass else "A"],parameters={}))
    options=dict(graph=dict(nodes=nodes,output="B"))
    item=field_workflow_option(options,dict(id="A-area-prior-then-independent-point-B",field_workflow_protocol=protocol))
    return scan,item,(app,older,gauge,older_gauge,first,last)


def get(tmp,case,**kw):
    scan,row,assets=physical_folder(tmp,case,**kw)
    held=sha256((tmp/DF).read_bytes()).hexdigest()
    verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"][-1]
    result=selected_result(scan,row)
    report,=result["original_report"]
    assert report["output_read_back"] and not report.get("formal_acceptance")
    f=report["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    assert f["filled"]==len(GAPS) and not f["reference_used"]
    a,b,g,pg,ar_model,ar_obs=assets
    assert f["training_pairs"]==len(pg.time)
    history=f["historical_replay"]
    if kw.get("bypass"):
        x,y=a,b
        assert not history["operations"]
    else:
        method,_=CASES[case]
        proof=history[native.RECEIPT]
        assert proof["earlier_actual_A_replayed"] and not proof["held_station_values_used"]
        assert proof["computed_qdm_ranks_from_each_entire_unlabeled_model_block"]==(method==native.QDM)
        assert history["operations"]==[method] and not history["application_labels_used_for_fitting"]
        # Independently execute the official estimator from its original
        # areal files on each real period, then compute B's tiny point formula.
        cfg=AlgorithmContext((EcoDataBundle(a),),V,"continuous",parameters=dict(nquantiles=10,
             calibration_source_id=MODEL,historical_simulation=ar_model[V].assign_attrs(split="train"),
             training_reference=ar_obs[V].assign_attrs(split="train")))
        x,y=typed_a(cfg,a,method),typed_a(cfg,b,method)
    site={k:float(g[k].item()) for k in ("lat","lon")}
    xx=x[V].sel(**site,method="nearest").values
    yy=y[V].sel(**site,method="nearest").values
    true=pg[V].values[:,0,0]
    expect=(xx*true.sum()/yy.sum() if case=="11-033" else np.polyval(np.polyfit(yy,true,1),xx))
    with xr.open_dataset(BytesIO(result["files"][0][1])) as nc:
        t=nc[V].values[:,0,0].copy()
        gs=g[V].values[:,0,0]
        np.testing.assert_array_equal(t[np.isfinite(gs)],gs[np.isfinite(gs)])
        np.testing.assert_array_equal(nc.time_bounds,g.time_bounds)
        np.testing.assert_array_equal(np.flatnonzero(nc[V+"__recovered"]),GAPS)
        np.testing.assert_allclose(t[GAPS],expect[GAPS],rtol=0,atol=3.e-9)
        assert nc[V].attrs["units"]=="mm/day" and nc[V].attrs["spatial_semantics"]=="point"
        if not kw.get("bypass"):
            assert nc.attrs["source_role"]=="mixed_station_observations_and_model_estimates"
            assert "ecodata_resource_role" not in nc.attrs
            with pytest.raises(ValueError,match="measured provenance|Processed point estimates"):
                check_daily_station_parent(nc,V)
    assert sha256((tmp/DF).read_bytes()).hexdigest()==held
    return t


@pytest.mark.parametrize("case",CASES)
@pytest.mark.parametrize("alt",[False,True])
def test_C11_checked_earlier_areal_fits_replayed_before_independent_missing_station(tmp_path,case,alt):
    t=get(tmp_path/"original",case,alt=alt)
    a=get(tmp_path/"only-earliest-independent-area-labels",case,alt=alt,adjust_a=.93)
    b=get(tmp_path/"only-separate-earlier-point-labels",case,alt=alt,adjust_b=.58)
    bypass=get(tmp_path/"skip-A",case,alt=alt,bypass=True)
    bypass_change=get(tmp_path/"skip-A-and-change-earliest-area-labels",case,alt=alt,bypass=True,adjust_a=.93)
    np.testing.assert_array_equal(bypass,bypass_change)
    da,db,dby=[float(np.max(abs(x-t))) for x in (a,b,bypass)]
    assert min(da,db,dby)>.025,(da,db,dby)
    assert np.flatnonzero(abs(a-t)>1.e-9).tolist()==GAPS.tolist()
    assert np.flatnonzero(abs(b-t)>1.e-9).tolist()==GAPS.tolist()
    print("REM50C11 "+json.dumps(dict(original_id=case,alt=alt,only_earliest_true_area_A_new_B_mm_day=da,
        independent_B_earlier_point_new_B_mm_day=db,bypass_diff_mm_day=dby,bypass_ignores_A=True,
        verified_earlier_same_official_operator=True,three_strictly_separate_windows=True,
        physical_native_area_and_distinct_point=True,original_gauge_and_holdout_unchanged=True,
        affected_only_new_b_values=True,NC=True,Desktop=True)))


@pytest.mark.parametrize("fault,reason",[("held-axis","independent evaluation"),("held-alias","independent evaluation"),
    ("held-phase","not retained evaluation data"),
    ("held-earlier-model","independent evaluation"),("held-earlier-point","independent evaluation"),
    ("held-live-raw","independent evaluation"),("outside-gauge","unambiguously inside"),
    ("shifted-prior-gauge","same exact UTC reporting"),("false-older-measure","distinct physical"),
    ("false-footprint","same original cell bounds"),("misdated-cohort","aligned oldest"),("overlap","strictly before")])
def test_C11_complete_EQM_cannot_bind_held_linked_wrong_area_or_overlaps(tmp_path,fault,reason):
    scan,row,_=physical_folder(tmp_path/"negative","11-033",fault=fault)
    verify(scan,[row])
    assert not row["field_trial_passed"]
    assert reason in row["field_trials"][-1]["failure"]["reason"],row["field_trials"][-1]


def test_C11_QDM_comparable_original_rank_blocks_required(tmp_path):
    scan,row,_=physical_folder(tmp_path/"short-rank-vs-year","11-043",fault="short")
    verify(scan,[row])
    assert not row["field_trial_passed"]
    assert "same-sized complete earlier" in row["field_trials"][-1]["failure"]["reason"]


@pytest.mark.parametrize("alt",[False,True])
def test_C11_cubic_true_model_centres_before_whole_month_ratio(tmp_path,alt,monkeypatch):
    case="11-038"
    monkeypatch.setitem(cubic.CASES,case,("spatial.xarray_cubic","fusion.station_grid_monthly_ratio","cubic"))
    t=cubic.selected(tmp_path/"complete",case,alt=alt)
    a=cubic.selected(tmp_path/"change-only-A-model-centre",case,alt=alt,a=1.4)
    b=cubic.selected(tmp_path/"change-only-B-independent-gauge",case,alt=alt,b=.34)
    bypass=cubic.selected(tmp_path/"bypass",case,alt=alt,bypass=True)
    bypass_a=cubic.selected(tmp_path/"reciprocal-bypass",case,alt=alt,bypass=True,a=1.4)
    da,db,dby=[float(np.max(abs(x-t))) for x in (a,b,bypass)]
    assert min(da,db,dby)>.025,(da,db,dby)
    np.testing.assert_array_equal(bypass,bypass_a)
    assert np.flatnonzero(abs(a-t)>1.e-9).tolist()==[6]
    print("REM50C11 "+json.dumps(dict(original_id=case,alt=alt,A_non_nearest_native_center_mm_day=da,
         B_independent_earlier_gauge_mm_day=db,bypass_diff_mm_day=dby,bypass_ignores_A=True,
         earlier_UTC_calendar_days=366 if alt else 365,true_native_centres_and_separate_gauge=True,
         original_gauge_and_holdout_unchanged=True,affected_only_new_b_values=True,NC=True,Desktop=True)))


@pytest.mark.parametrize("fault,reason",[("missing-earlier-month","complete earlier UTC calendar"),
                                         ("wrong-station","unique actual cubic target"),
                                         ("held","Missing checked earlier")])
def test_C11_native_cubic_monthly_keeps_actual_clock_site_and_reservations(tmp_path,fault,reason,monkeypatch):
    monkeypatch.setitem(cubic.CASES,"11-038",("spatial.xarray_cubic","fusion.station_grid_monthly_ratio","cubic"))
    scan,row,*_=cubic.fixture(tmp_path/"actual-invalid","11-038",fault=fault)
    verify(scan,[row]);assert not row["field_trial_passed"]
    assert reason.casefold() in row["field_trials"][-1]["failure"]["reason"].casefold()


def test_C11_locked_CF_alias_prevents_subsetting_oldest_values_in_normal_desktop(tmp_path,monkeypatch):
    from ecodata.desktop import workflow_inputs

    scan,row,_=physical_folder(tmp_path/"held-native-oldest","11-033",fault="held-alias")
    original=workflow_inputs._subset
    checked=[]
    def intercept(ds,field,tile):
        identity=ds.attrs.get("ecodata_resource_role")
        assert identity!=native.MEASURED,"A protected oldest numeric field was subset for fitting"
        checked.append(identity)
        return original(ds,field,tile)
    monkeypatch.setattr(workflow_inputs,"_subset",intercept)
    verify(scan,[row])
    assert checked and not row["field_trial_passed"]
    assert "reserved for independent evaluation" in row["field_trials"][-1]["failure"]["reason"]
