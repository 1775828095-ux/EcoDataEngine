"""Exact complete prior-model/independent native gauge controls for #07-051/060/063."""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.field_workflows import selected_result,verify
from ecodata.desktop.pair_processing import artifact
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_batch021_history_output_directions import graph,run
from test_remediation50_cycle002_station_grid_prior import fixture as earlier_area_fixture
from test_workflow_station_grid_pairs import _write

A_MONTH="bias.prior_series_monthly_ratio"
A_AREA="bias.prior_series_affine"
B_AFFINE="fusion.station_grid_affine"
B_RATIO="fusion.station_grid_ratio"
B_MONTH="fusion.station_grid_monthly_ratio"
V="precip"
MODEL="river-valley-native-3x3-rain-model-41"
GAUGE="river-valley-original-station-gauge-41"
AREA="distinct-earlier-area-product-8"
HOLES=[3,9,25,31,62,86]
STATE="e-fixed-older-a.nc"
APP="a-current-model.nc"
OLD="c-earth-model-before.nc"
CURRENT="b-current-gauge.nc"
OLD_OBS="d-old-native-gauge.nc"


def _read(path):
    with xr.open_dataset(path) as ds:
        return ds.load()


def _bundle(root,target,*,bypass=False,coeff_only=False,include_duplicate=False):
    scan,_=Scanner().scan(root)
    # The simulated user-approved scope includes the small, explicitly
    # declared state member (coefficients, real paired data and CF bounds).
    # The platform still decides which record fills what port automatically.
    ids={x["name"]:[f"D{i}.F{k}" for k,f in enumerate(x["fields"],1)
          if f["name"]==V or x["name"] in {STATE,"f-duplicate-state.nc"} and
             (not coeff_only or f["name"]=="monthly_ratio")]
          for i,x in enumerate(scan["rows"],1)}
    names=(APP,CURRENT,OLD,OLD_OBS,STATE)+(("f-duplicate-state.nc",) if include_duplicate else ())
    fields=[f for name in names for f in ids.get(name,[])]
    protocol=make_field_workflow_protocol(scan,{"fields":fields},{},{})
    appid,=ids[APP]
    a=A_AREA if target==B_MONTH else A_MONTH
    nodes=[] if bypass else [dict(id="prior",algorithm=a,parents=[appid],parameters={})]
    nodes.append(dict(id="predict",algorithm=target,parents=[appid if bypass else "prior"],parameters={}))
    row=field_workflow_option(dict(graph=dict(nodes=nodes,output="predict")),
                              dict(id="test-complete-native-c7-entry",field_workflow_protocol=protocol))
    return scan,row


def _station_holdout(root):
    # Kept as a separate locked file, never included in development field
    # selection or in either role. A digest is checked after trial + readback.
    eid="held-exam-gauge-after-close"
    d=_write(root,"z-locked-station-accept.nc",eid,"2026-12-17",17,station=True,station_id=eid)
    d.attrs.update(split="holdout",ecodata_resource_role="acceptance")
    d.to_netcdf(root/"z-locked-station-accept.nc")
    return (root/"z-locked-station-accept.nc")


def _sha(p):
    return sha256(p.read_bytes()).hexdigest()


def native_month(root,*,alt=False,aonly=0.,bonly=0.,fault=None):
    root.mkdir()
    n=366 if alt else 365
    start="2024-06-02" if alt else "2025-05-03"
    old="2020-01-01" if alt else "2019-01-01"
    old_A_clock=pd.date_range("2016-01-01" if alt else "2017-01-01",periods=n)
    hclock=pd.date_range(old,periods=n)
    clock=pd.date_range(start,periods=90)
    assert old_A_clock[-1]+pd.Timedelta(days=1)<hclock[0] and hclock[-1]+pd.Timedelta(days=1)<clock[0]
    right=fault=="right-label"  # False for both physically qualified monthly A fixtures.
    def patterned(t,scale):
        u=np.arange(t.size)
        return (5.2+.73*np.cos(u*.21)+.25*(u%9)+.016*u+scale)[:,None,None]+ \
                 .14*np.arange(3)[None,:,None]+.2*np.arange(3)[None,None,:]
    app=patterned(clock,.35 if alt else .12)
    pre=patterned(hclock,-.05 if alt else .26)
    a_model=patterned(old_A_clock,.19)
    m=old_A_clock.month.to_numpy()
    a_gauged=(1.05+.032*m+.125*np.sin(m*.91)+aonly*(1.+np.cos(m*1.14)))[:,None,None]*a_model
    a_gauged+=.13*np.sin(np.arange(n)*.61)[:,None,None]
    mm=hclock.month.to_numpy()
    b_gauge=(1.233+.12*np.sin(mm*.37)+bonly)*pre[:,1,1]+1.15+.09*np.sin(np.arange(n)*.67)
    point=_write(root,CURRENT,GAUGE,start,len(clock),station=True,role="observations",link=MODEL,
                 station_id=GAUGE,holes=HOLES,right=right)
    background=_write(root,APP,MODEL,start,len(clock),values=app,right=right)
    train=_write(root,OLD,MODEL,old,n,role="historical_simulation",link=MODEL,right=right,values=pre)
    training_reference=_write(root,OLD_OBS,GAUGE,old,n,station=True,role="training_reference",link=GAUGE,
                             station_id=GAUGE,right=right,values=b_gauge[:,None,None])
    for fl,d in ((APP,background),(OLD,train)):
        d.attrs["source_role"]="simulation"
        for dim in ("lat","lon"):
            axis=d[dim].values
            d[f"{dim}_bounds"]=((dim,"cell_bounds"),np.column_stack([axis-.25,axis+.25]))
            d[dim].attrs["bounds"]=f"{dim}_bounds"
        d.to_netcdf(root/fl)
    if fault=="held":
        training_reference.attrs["split"]="holdout"
        training_reference.to_netcdf(root/OLD_OBS)
    # Build a fixed product from actual earlier measured/model areal pairs.
    # Neither those measurements nor B's older gauge nor current values are
    # used for each other's fits. B's older station has a different identity.
    fitted=np.array([a_gauged[m==k].sum()/a_model[m==k].sum() for k in range(1,13)])
    assert np.isfinite(fitted).all() and np.ptp(fitted)>.16
    capture=dict(unit="mm/day",ecodata_resource_role="state",ecodata_resource_for=MODEL,
         ecodata_resource_variable=V,retained_entity_id=MODEL,calibration_source_id=MODEL,
         split="train",training_end=str(old_A_clock[-1]),time_basis="UTC",crs="EPSG:4326")
    if fault=="late":
        capture["training_end"]=str(hclock[0])
    months=np.arange(1,13) if fault!="missing-month" else np.r_[np.arange(1,12),13]
    coeff=xr.Dataset(dict(monthly_ratio=("month",fitted)),coords={"month":months},attrs=capture)
    coeff.to_netcdf(root/STATE)
    met=dict(original_a_fit_pairs=n*9,old_station_fit_days=n,independent_area_ancestry=AREA,
             min_old_month_count=int(np.bincount(mm)[1:].min()))
    return point,met


def native_area(root,*,alt=False,aonly=0.,bonly=0.,fault=None):
    adverse={"opaque":"opaque","late":"late","held":"held","fake":"fake","area":"wrong-area","same-gauge":"alias"}
    earlier_area_fixture(root,A_AREA,alt=alt,a_fit_change=aonly,prior_obs=bonly,dry=fault!="no-dry",
                         bad=adverse.get(fault))
    for a,b in [("a-app-model.nc",APP),("b-measured-app.nc",CURRENT),("c-older-model.nc",OLD),
                ("d-earlier-measured.nc",OLD_OBS),("e-scoped-fixed-state.nc",STATE)]:
        (root/a).rename(root/b)
    # Another adversarial case: actual CF label exists, but its purported
    # interval does not match the original observed station time.
    if fault=="negative-model":
        model=_read(root/APP)
        model[V].values[6,0,0]=-.04
        model.to_netcdf(root/APP)
    if fault=="utc":
        old=_read(root/OLD)
        old.time_bounds.values[8,1]+=np.timedelta64(2,"h")
        old.time.encoding["units"]=old.time_bounds.encoding["units"]="hours since 1990-01-01"
        old.to_netcdf(root/OLD)
    point=_read(root/CURRENT)
    return point,dict(original_a_fit_pairs=441,old_station_fit_days=366 if alt else 365)


def stage(root,target,*,alt=False,aonly=0.,bonly=0.,bypass=False):
    fn=native_area if target==B_MONTH else native_month
    raw,setup=fn(root,alt=alt,aonly=aonly,bonly=bonly)
    lock=_station_holdout(root)
    before,station_before=_sha(lock),_sha(root/CURRENT)
    scan,row=_bundle(root,target,bypass=bypass)
    verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"][-1]
    result=selected_result(scan,row)
    proof,=result["original_report"]
    assert proof["output_read_back"] and not proof.get("formal_acceptance")
    b=proof["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    hist=b["historical_replay"]
    a=A_AREA if target==B_MONTH else A_MONTH
    assert [n["algorithm"] for n in proof["executed_graph"]["nodes"]]==([target] if bypass else [a,target])
    assert hist["operations"]==([] if bypass else [a])
    assert b["training_pairs"]==setup["old_station_fit_days"]
    assert b["reference_used"] is False and hist["application_labels_used_for_fitting"] is False
    if not bypass:
        assert any(n.get("role")=="daily_measured_station_parent" for n in row["automatic_connections"])
        assert any(n.get("role")==("earlier_fixed_areal_affine_state" if target==B_MONTH else "earlier_fixed_ratio_state")
                   for n in row["automatic_connections"])
    with xr.open_dataset(BytesIO(result["files"][0][1])) as z:
        expected=raw[V].values[:,0,0]
        x=z[V].values[:,0,0].copy()
        mask=np.isnan(expected)
        np.testing.assert_array_equal(x[~mask],expected[~mask])
        np.testing.assert_array_equal(np.flatnonzero(z[V+"__recovered"]),np.flatnonzero(mask))
        np.testing.assert_array_equal(z.time_bounds,raw.time_bounds)
        assert z[V].attrs["spatial_semantics"]=="point" and z[V].attrs["units"]=="mm/day"
        if not bypass and target==B_MONTH:
            assert z.attrs["source_role"]==z[V].attrs["source_role"]=="mixed_station_observations_and_model_estimates"
            assert not {"ecodata_resource_role","ecodata_resource_for"}&z.attrs.keys()
            from ecodata.algorithms.station_grid_fusion import check_daily_station_parent
            with pytest.raises(ValueError,match="measured provenance"):
                check_daily_station_parent(z,V)
        assert np.isfinite(x).all() and (x>=0.).all()
    assert _sha(lock)==before and _sha(root/CURRENT)==station_before
    return x,b,setup,mask


def actual_A(root,target):
    app,state=(_read(root/APP),_read(root/STATE))
    a=A_AREA if target==B_MONTH else A_MONTH
    c=AlgorithmContext((EcoDataBundle(app),),V,"continuous",parameters=dict(fitted_state=state),
                       model_constraints=dict(nonnegative=True))
    x=run(c,graph(("A",a,["source:0"],{}))).data.dataset
    with xr.open_dataset(BytesIO(artifact(x,"native-model-A-only.nc",V)[0][1])) as data:
        np.testing.assert_array_equal(data[V],x[V])
        np.testing.assert_array_equal(data.time_bounds,app.time_bounds)
        return data[V].values.copy()


@pytest.mark.parametrize("case,b",[("07-051",B_AFFINE),("07-060",B_RATIO),("07-063",B_MONTH)])
@pytest.mark.parametrize("alt",[False,True])
def test_true_same_site_remaining_rain_gaps_use_actual_prior_A_and_independent_B_measurements(tmp_path,case,b,alt):
    p,q,r,s=[tmp_path/n for n in ("complete","only-older-A-fit","only-older-B-gauge","same-raw-bypass")]
    x,fit,details,mask=stage(p,b,alt=alt)
    y,_,_,_=stage(q,b,alt=alt,aonly=.31 if b==B_MONTH else .17)
    survey,_,_,_=stage(r,b,alt=alt,bonly=.23)
    no_a,_,_,_=stage(s,b,alt=alt,bypass=True)
    dy,ds,shortcut=(abs(j-x) for j in (y,survey,no_a))
    m=float(dy.max());independent=float(ds.max());without=float(shortcut.max())
    a_standalone=float(np.max(abs(actual_A(p,b)-actual_A(q,b))))
    assert a_standalone>.5 and min(m,independent,without)>.07
    assert np.any(mask) and np.count_nonzero(dy[~mask])==0 and np.count_nonzero(ds[~mask])==0
    proof=fit["historical_replay"].get("verified_independent_areal_affine_precalibration",{})
    if b==B_MONTH:
        assert proof["affected_training_station_days"]>10 and proof["affected_missing_station_days"]>=1
        assert proof["first_fit_held_or_gauge_used"] is False
        assert len(fit["coefficients"]["monthly_ratio"])==12
    print("REM50C7 "+json.dumps(dict(original_id=case,alternate=alt,current_station_fills=int(mask.sum()),
       before_measurements_auto_paired=True,original_station_uncopied=True,holdout_sha_unchanged=True,
       only_A_older_real_fit_moves_A=a_standalone,only_A_older_fit_moves_B_new_mm_per_day=m,
       only_B_older_original_gauge_moves_B_new_mm_per_day=independent,without_A_difference_mm_per_day=without,
       NC=True,desktop=True,monthly_affine_proof=proof,**details)))


@pytest.mark.parametrize("fault,reason",[("missing-month","12 real months"),("right-label","left-labelled"),
                                        ("held","Missing checked earlier"),("late","predate")])
def test_monthly_A_refuses_wrong_calendar_time_or_current_exam_labels(tmp_path,fault,reason):
    p=tmp_path/"mismatched";native_month(p,fault=fault)
    scan,row=_bundle(p,B_RATIO);verify(scan,[row])
    assert not row["field_trial_passed"] and reason in row["field_trials"][-1]["failure"]["reason"],row["field_trials"][-1]


@pytest.mark.parametrize("fault,reason",[("opaque","independent earlier areal"),("late","strictly before"),
                                       ("held","independent earlier areal"),("fake","coefficients"),
                                       ("area","spatial bounds"),("same-gauge","independent earlier areal"),
                                       ("utc","interval"),("no-dry","physical dry projection"),
                                       ("negative-model","Invalid daily precipitation input")])
def test_monthly_B_refuses_fake_opaque_or_redundant_first_bias(tmp_path,fault,reason):
    p=tmp_path/"not-independent";native_area(p,fault=fault)
    scan,row=_bundle(p,B_MONTH);verify(scan,[row])
    assert not row["field_trial_passed"] and reason in row["field_trials"][-1]["failure"]["reason"],row["field_trials"][-1]


def test_automatic_binding_never_guesses_between_two_real_monthly_states(tmp_path):
    p=tmp_path/"two-eligible-files";native_month(p)
    duplicate=_read(p/STATE)
    duplicate["monthly_ratio"]*=1.12
    duplicate.to_netcdf(p/"f-duplicate-state.nc")
    with pytest.raises(ValueError,match="多份固定历史状态"):
        _bundle(p,B_RATIO,include_duplicate=True)
