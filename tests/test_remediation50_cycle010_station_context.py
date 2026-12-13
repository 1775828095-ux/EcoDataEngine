"""Exact prior/native station controls for variance weighting and cell medians."""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop.field_workflows import selected_result,verify
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_remediation50_cycle009_native_station_covariates import (
    fixture as area_seed,APP,OBS,HIST,PRIOR,TARGET,LOCK,V,FILL,
)
from test_station_grid_inverse_variance_replay import files as weighted_seed,IDENTITIES

MEDIAN="spatial.xarray_median"
WEIGHTED="fusion.uncertainty_weighted"
AFFINE="fusion.station_grid_affine"
MONTHLY="fusion.station_grid_monthly_ratio"


def read(path):
    with xr.open_dataset(path) as x:
        return x.load()


def option(path,a,b,initial,*,explicit=False,angle=None,bypass=False):
    scan,_=Scanner().scan(path)
    ids={r["name"]:next(f"D{i}.F{k}" for k,f in enumerate(r["fields"],1) if f["name"] in {V,"geometry"})
         for i,r in enumerate(scan["rows"],1)}
    proto=make_field_workflow_protocol(scan,{"fields":[q for n,q in ids.items() if n!=LOCK]},{},{})
    nodes=[] if bypass else [dict(id="A",algorithm=a,parents=[ids[n] for n in initial],parameters={})]
    nodes.append(dict(id="B",algorithm=b,parents=[ids[initial[0]] if bypass else "A"],
                      parameters={"sampling":angle} if angle else {}))
    raw=dict(graph=dict(nodes=nodes,output="B"))
    if explicit and not bypass:
        raw["resource_bindings"]={"target_grid":ids[TARGET]}
    return scan,field_workflow_option(raw,dict(id="C10-complete-native-contract",field_workflow_protocol=proto))


def retain_exam(path,gauge,alt):
    held=gauge.copy(deep=True)
    held[V].values[:]=12.+.25*np.sin(np.arange(held.sizes["time"]))[:,None,None]
    held.attrs.update(source_id=f"locked-independent-local-other-evaluation-{alt}",split="holdout",ecodata_resource_role="acceptance")
    held.to_netcdf(path/LOCK)


def fitted_output(s,row,path,gauge,missing,expects,a,b,alt):
    def digest():return sha256((path/LOCK).read_bytes()).hexdigest()
    before=digest()
    verify(s,[row])
    assert row["field_trial_passed"],row["field_trials"][-1]
    output=selected_result(s,row); proto,=output["original_report"]
    assert proto["output_read_back"] and not proto.get("formal_acceptance")
    info=proto["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    hist=info["historical_replay"]
    assert hist["operations"]==([a] if a else [])
    assert not hist["application_labels_used_for_fitting"] and not info["reference_used"]
    assert info["training_pairs"]==(366 if alt else 365) and info["filled"]==3
    with xr.open_dataset(BytesIO(output["files"][0][1])) as nc:
        z=nc[V].values[:,0,0].copy(); observations=gauge[V].values[:,0,0]
        good=np.isfinite(observations)
        np.testing.assert_array_equal(z[good],observations[good])
        np.testing.assert_allclose(z[~good],expects[~good],atol=2.e-8,rtol=0)
        np.testing.assert_array_equal(nc.time_bounds,gauge.time_bounds)
        np.testing.assert_array_equal(np.flatnonzero(nc[V+"__recovered"]),missing)
        assert nc[V].attrs["spatial_semantics"]=="point"
        if a==MEDIAN:
            from ecodata.algorithms.station_grid_fusion import check_daily_station_parent
            assert nc.attrs["source_role"]==nc[V].attrs["source_role"]=="mixed_station_observations_and_model_estimates"
            assert "ecodata_resource_role" not in nc.attrs
            with pytest.raises(ValueError,match="measured provenance"):
                check_daily_station_parent(nc,V)
    assert digest()==before
    return z,hist,info


def median_input(path,b,*,alt=False,a=0.,g=0.,fault=None,explicit=False,bypass=False):
    area_seed(path,"09-095",alt=alt,explicit=True)
    ap,older,gauge,truth,geo=(read(path/n) for n in (APP,HIST,OBS,PRIOR,TARGET))
    # Non-separable original cell values: median is a real predictor and
    # cannot be replaced by an area mean or the native nearest value.
    for d,apply in ((ap,True),(older,False)):
        n=np.arange(len(d.time))[:,None,None]
        y,x=np.indices((4,4))
        values=(3.8+.23*(n%13)+.24*np.cos(n*.24)+.35*y+.61*x+
                .29*x*y+.13*np.sin(.39*n+.3*y*x)+.017*n)
        values[:,0,0]-=.71
        if apply:
            values[6,0,1]+=a
        d[V].values[:]=values
    comp=lambda d:np.median(d[V].values[:,:2,:2],axis=(1,2))
    t=pd.DatetimeIndex(older.time_bounds[:,0].values).month.to_numpy()
    u=pd.DatetimeIndex(ap.time_bounds[:,0].values).month.to_numpy()
    q=comp(older)
    obs=(1.12+.027*t+g)*q if b==MONTHLY else 1.44*q+.98+.071*np.cos(np.arange(len(q))*.13)+g*(.7+q*.05)
    truth[V].values[:,0,0]=obs
    if fault=="held-axis":
        older.time.attrs["partition"]="holdout"
    if fault=="held-model-bounds":
        older=older.rename({"time_bounds":"actual_intervals_utc"})
        older.time.attrs["bounds"]="actual_intervals_utc"
        older.actual_intervals_utc.attrs["validation_role"]="locked"
    if fault=="damaged-cells":
        older[V].values[11,1,0]=np.nan
    if fault=="false-centres":
        for d in (ap,older):
            d[V].attrs["spatial_semantics"]="grid_estimate"
    if fault=="target-true-boundary":
        for d in (gauge,truth):
            d.coords["lat"]=[float(geo.lat.values.mean())]
    if fault=="wrong-gauge":
        truth.attrs.update(station_id="wrong-entirely-different-physical-gauge")
    if fault=="fit-overlap":
        stamp=ap.time.values[0]-older.time.values[-1]+np.timedelta64(8,"D")
        for d in (older,truth):
            d.coords["time"]=d.time+stamp
            d.time.attrs["bounds"]="time_bounds"
            d.time_bounds.values[:]+=stamp
    if fault=="missing-month":
        older=older.isel(time=slice(0,-33));truth=truth.isel(time=slice(0,-33))
        for d in (older,truth):
            d.attrs["training_end"]=str(pd.Timestamp(d.time_bounds.values[-1,0]).date())
    for n,d in ((APP,ap),(HIST,older),(OBS,gauge),(PRIOR,truth),(TARGET,geo)):
        d.to_netcdf(path/n)
    scan,row=option(path,MEDIAN,b,[APP],explicit=explicit or fault=="not-nearest",angle="bilinear" if fault=="not-nearest" else None,bypass=bypass)
    if fault:
        return scan,row
    raw=np.asarray(ap[V])[:,1,1] if bypass else comp(ap)
    prior=np.asarray(older[V])[:,1,1] if bypass else q
    if b==MONTHLY:
        coeff=np.array([obs[t==i].sum()/prior[t==i].sum() for i in range(1,13)])
        oracle=raw*coeff[u-1]
    else:
        oracle=np.polyval(np.polyfit(prior,obs,1),raw)
    return fitted_output(scan,row,path,gauge,FILL,oracle,None if bypass else MEDIAN,b,alt)


@pytest.mark.parametrize("ident,b",[("10-043",AFFINE),("10-088",MONTHLY)])
@pytest.mark.parametrize("alt",[False,True])
def test_C10_live_median_valid_B_automatic_quantitative_on_two_true_prior_cohorts(tmp_path,ident,b,alt):
    base,proof,fit=median_input(tmp_path/"normal",b,alt=alt)
    moved,*_=median_input(tmp_path/"only-A-non-nearest-median-cell",b,a=.28,alt=alt)
    independent,*_=median_input(tmp_path/"only-B-own-independent-prior-gauge",b,g=.17,alt=alt)
    bare,*_=median_input(tmp_path/"skip-actual-A",b,bypass=True,alt=alt)
    bare2,*_=median_input(tmp_path/"skip-A-while-altering-non-nearest",b,bypass=True,a=.28,alt=alt)
    np.testing.assert_array_equal(bare,bare2)
    np.testing.assert_array_equal(np.flatnonzero(abs(moved-base)>1.e-8),[6])
    np.testing.assert_array_equal(np.flatnonzero(abs(independent-base)>1.e-8),FILL)
    aa,bb,bypass=(float(abs(x-base).max()) for x in (moved,independent,bare))
    assert min(aa,bb,bypass)>.025
    assert proof["verified_native_median_station"]["complete_calendar_months"] is (b==MONTHLY)
    print("REM50C10 "+json.dumps(dict(original_id=ident,alt=alt,A_moves_new_B_mm_per_day=aa,
      B_earlier_own_measurements_moves_new_mm_per_day=bb,bypass_difference_mm_per_day=bypass,
      A_only_bypass_effect_exact_zero=True,earlier_pairs=366 if alt else 365,
      separate_station_actual_daily_clock=True,holdout_digest=True,registered=False,desktop=True,NC=True)))


@pytest.mark.parametrize("alt",[False,True])
@pytest.mark.parametrize("b",[AFFINE,MONTHLY])
def test_C10_even_explicit_median_target_needs_protected_replay_extension(tmp_path,b,alt):
    z,h,_=median_input(tmp_path/"explicit",b,explicit=True,alt=alt)
    assert np.isfinite(z).all()


@pytest.mark.parametrize("b,bad,reason",[
    (AFFINE,"held-axis","reserved for independent evaluation"),
    (MONTHLY,"held-model-bounds","reserved for independent evaluation"),
    (AFFINE,"damaged-cells","exact complete-cell"),
    (AFFINE,"false-centres","original model-cell means"),
    (MONTHLY,"target-true-boundary","unambiguous inside one"),
    (AFFINE,"wrong-gauge","different physical station"),
    (MONTHLY,"fit-overlap","overlaps"),
    (MONTHLY,"missing-month","complete earlier UTC calendar"),
    (AFFINE,"not-nearest","nearest station sampling"),
])
def test_C10_median_keeps_old_Holdout_finite_and_native_geometry_guards(tmp_path,b,bad,reason):
    scan,row=median_input(tmp_path/"invalid",b,fault=bad)
    verify(scan,[row])
    assert not row["field_trial_passed"] and reason.casefold() in row["field_trials"][-1]["failure"]["reason"].casefold(),row["field_trials"][-1]


def weighted_input(path,*,alt=False,a=0.,g=0.,w=0.,bypass=False,fault=None):
    weighted_seed(path)
    pairs={}
    for historical in (False,True):
        phase="earlier" if historical else "current"
        days=(366 if historical else 37) if alt else (365 if historical else 36)
        clock_start=("2020-01-01" if historical else "2025-09-01") if alt else ("2022-01-01" if historical else "2024-01-01")
        native=np.arange(days)[:,None,None]
        local=np.arange(9).reshape(3,3)
        drifts=[6.1+.26*i+.25*(native%17)+.15*local+.24*np.cos(.35*native+.21*local+i) for i in (0,1)]
        prior_sd=[.23+.05*i+.04*(local%3)+.013*np.cos(.2*native+local*.37+i) for i in (0,1)]
        if alt:
            drifts[1]+=.15*np.sin(native*.13)
        for i,sid in enumerate(IDENTITIES):
            name=f"{phase}-model-{i}.nc";template=read(path/name)
            d=template.isel(time=slice(0,1)).drop_dims("time")
            tt=pd.date_range(clock_start,periods=days)
            right=bool(alt)
            dates=tt+pd.Timedelta(days=int(right))
            d=d.assign_coords(time=dates)
            if historical:
                d.attrs["training_end"]=str(tt[-1].date())
            rr=drifts[i].copy()
            if not historical and i==1:
                rr[7,1,1]+=a
                prior_sd[i][7,1,1]*=1.+w
            d[V]=(("time","lat","lon"),rr,template[V].attrs)
            d["uncertainty"]=(("time","lat","lon"),prior_sd[i],dict(template.uncertainty.attrs,
                calibration_end="2019-04-16" if historical and alt else "2024-07-20" if alt
                else template.uncertainty.attrs["calibration_end"]))
            if historical and i==1 and fault=="borrowed-live-sigma":
                d.uncertainty.attrs["calibration_end"]="2024-07-20"
            if historical and i==1 and fault=="wrong-sigma-origin":
                d.uncertainty.attrs["ecodata_resource_for"]=IDENTITIES[0]
            if historical and i==1 and fault=="protected-earlier-sigma":
                d.uncertainty.attrs["split"]="holdout"
            d["time_bounds"]=(("time","nbounds"),np.c_[tt.values,(tt+pd.Timedelta(days=1)).values])
            d.time.attrs.update(bounds="time_bounds",time_basis="UTC")
            if historical and i==1 and fault=="held-model-axis":
                d.time.attrs["partition"]="holdout"
            d.time.encoding["units"]=d.time_bounds.encoding["units"]="days since 1990-01-01"
            d.to_netcdf(path/name);drifts[i]=rr
        m=drifts[0][:,1,1]
        wa,wb=1./prior_sd[0]**2,1./prior_sd[1]**2
        weighted=((wa*drifts[0]+wb*drifts[1])/(wa+wb))[:,1,1]
        labelname=f"{phase}-gauge.nc";template=read(path/labelname)
        gauge=template.drop_dims("time").assign_coords(time=dates)
        vv=1.27*weighted+.72+.16*np.sin(np.arange(days)*.41) if historical else 7.1+.15*(np.arange(days)%18)
        if historical:
            vv+=g*(.61+.043*np.arange(days)%5)
            gauge.attrs["training_end"]=str(tt[-1].date())
        else:
            vv[[7,15,30]]=np.nan
        gauge[V]=(("time","lat","lon"),vv[:,None,None],template[V].attrs)
        gauge["time_bounds"]=(("time","nbounds"),np.c_[tt.values,(tt+pd.Timedelta(days=1)).values])
        gauge.time.attrs.update(bounds="time_bounds",time_basis="UTC")
        gauge.time.encoding["units"]=gauge.time_bounds.encoding["units"]="days since 1990-01-01"
        gauge.to_netcdf(path/labelname)
        pairs[phase]=(weighted,m,gauge)
    ar,raw,gauge=pairs["current"];hr,old,gprior=pairs["earlier"]
    retain_exam(path,gauge,alt)
    scatter=option(path,WEIGHTED,AFFINE,["current-model-0.nc","current-model-1.nc"],bypass=bypass)
    if fault:
        return scatter
    expected=np.polyval(np.polyfit(old if bypass else hr,gprior[V].values.ravel(),1),raw if bypass else ar)
    return fitted_output(*scatter,path,gauge,[7,15,30],expected,None if bypass else WEIGHTED,AFFINE,alt)


@pytest.mark.parametrize("alt",[False,True])
def test_C10_two_native_weighted_models_and_affine_independent_history_preexisting(tmp_path,alt):
    base,report,_=weighted_input(tmp_path/"two-native",alt=alt)
    a,*_=weighted_input(tmp_path/"only-A-second-model-live",alt=alt,a=1.46)
    err,*_=weighted_input(tmp_path/"only-A-independent-live-sigma",alt=alt,w=.75)
    b,*_=weighted_input(tmp_path/"only-B-native-earlier-gauge",alt=alt,g=.31)
    z,*_=weighted_input(tmp_path/"without-A-use-original-grid",alt=alt,bypass=True)
    zz,*_=weighted_input(tmp_path/"without-A-baseline-and-A-moving-secondary",alt=alt,bypass=True,a=1.46)
    np.testing.assert_array_equal(z,zz)
    ade,ee,bde,dif=(float(abs(x-base).max()) for x in (a,err,b,z))
    assert min(ade,ee,bde,dif)>.025
    assert report["native_inverse_variance"]["application_sigma_reused"] is False
    assert len(report["native_inverse_variance"]["earlier"]["sources"])==2
    print("REM50C10 "+json.dumps(dict(original_id="10-028",alt=alt,A_moves_new_B_mm_per_day=ade,
      A_only_per_native_sigma_moves_new_B=ee,B_earlier_own_measurements_moves_new_mm_per_day=bde,
      bypass_difference_mm_per_day=dif,A_only_bypass_effect_exact_zero=True,earlier_pairs=366 if alt else 365,
      separate_station_actual_daily_clock=True,holdout_digest=True,registered=False,desktop=True,NC=True)))


@pytest.mark.parametrize("fault,why",[("borrowed-live-sigma","calibration must predate"),
      ("wrong-sigma-origin","independently calibrated native standard deviation"),
      ("protected-earlier-sigma","Held-out data cannot provide workflow uncertainty"),
      ("held-model-axis","reserved for independent evaluation")])
def test_C10_no_shared_live_or_ineligible_uncertainty_to_fit_B(tmp_path,fault,why):
    scan,row=weighted_input(tmp_path/"bad",fault=fault)
    verify(scan,[row]);assert not row["field_trial_passed"]
    assert why in row["field_trials"][-1]["failure"]["reason"],row["field_trials"][-1]
