"""C7 exact registered fusion chains and tested scientific boundaries."""
from dataclasses import replace
from io import BytesIO
import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.raster_reconstruction_task import grid_edges
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch024_prior_exact_spatial import backend_report
from test_fix50_cycle003_fusion_pairs import log,swap,spatial_case
from test_fix50_cycle005_fusion_pairs import modeled_peer,checked_area
from test_fix50_cycle006_fusion_pairs import cells_with_edges

CHECK_NEW=os.environ.get("FUSION_C7_SEALED")!="1"
M="fusion.primary_weighted_mean"
W="fusion.uncertainty_weighted"
E="fusion.kriging_edk"
N="constraint.series_nonnegative"
R="fusion.station_grid_monthly_ratio"
S="bias.prior_series_monthly_ratio"
C="raster_task.coarse_consistency"
BIL="spatial.bilinear"
NEAR="raster_task.spatial.nearest"
KNN="baseline.temporal_calendar_knn"
MED="baseline.temporal_hour_median"


@pytest.mark.parametrize("variant",[0,1])
@pytest.mark.parametrize(("row","producer"),[("07-069",N),("08-023",S)])
def test_real_same_site_weighted_daily_model_not_observations(row,producer,variant):
    from test_batch025_extreme_preserve_roles_and_real_fallback import data,station,V,SID,GAUGE
    app,old,gauge,peer=data();v=V
    if variant:
        app=station(app[v].values+.27,"2026-02-01",SID)
        peer=station(peer[v].values+.11,"2026-02-01",peer.attrs["source_id"])
        old=station(old[v].values+.1,"2019-01-01",SID,split="train")
        gauge=station(gauge[v].values+.21,"2019-01-01",GAUGE,role="measured",split="train")
    if producer==N:
        app[v].values[22]=-1.25
        p={}
        expected=app[v].clip(min=0)
    else:
        months=old.time_bounds.values[:,0].astype("datetime64[M]").astype(int)%12+1
        ratio=np.array([float(gauge[v].values[months==m].sum()/old[v].values[months==m].sum()) for m in range(1,13)])
        state=xr.Dataset(dict(monthly_ratio=("month",ratio)),coords=dict(month=np.arange(1,13)),
            attrs=dict(calibration_source_id=SID,training_end=str(old.time.values[-1]),split="train",unit="mm"))
        assert np.ptp(ratio)>.007 and len(months)==1460
        app_months=app.time_bounds.values[:,0].astype("datetime64[M]").astype(int)%12
        expected=app[v]*ratio[app_months]
        p=dict(fitted_state=state)
    c=AlgorithmContext(tuple(EcoDataBundle(x) for x in (app,peer)),v,"continuous",parameters=p,
                        model_constraints={"unit":"mm","nonnegative":True})
    a=("real_A_daily",producer,["source:0"],{})
    b=("B_independent_same_site_model",M,[a[0],"source:1"],dict(primary_index=0,primary_share=.73))
    flow=graph(a,b)
    solo=run(c,graph(a)).data.dataset
    np.testing.assert_allclose(solo[v],expected,atol=1e-11,rtol=0)
    end=run(c,flow).data.dataset
    np.testing.assert_allclose(end[v],.73*expected+.27*peer[v],atol=1e-11,rtol=0)
    n=app.copy(deep=True);n[v].values[22 if producer==N else 31]+=2.12
    z=peer.copy(deep=True);z[v].values[24]+=.81
    aa=float(abs(run(swap(c,n,peer),flow).data.dataset[v]-end[v]).max())
    bb=float(abs(run(swap(c,app,z),flow).data.dataset[v]-end[v]).max())
    assert min(aa,bb)>.15
    wrong=peer.assign_coords(time=peer.time+np.timedelta64(17,"m"))
    with pytest.raises(DAGError):run(swap(c,app,wrong),flow)
    if producer==S:
        no=state.isel(month=slice(1,None))
        with pytest.raises(DAGError,match="each of the 12"):
            run(replace(c,parameters={"fitted_state":no}),flow)
        late=state.assign_attrs(training_end="2040-01-01")
        with pytest.raises(DAGError,match="precede"):
            run(replace(c,parameters={"fitted_state":late}),flow)
    if CHECK_NEW:
        for bad in (peer.assign_coords(lat=peer.lat+.016),peer.assign_attrs(partition="holdout"),
                    peer.assign_attrs(source_id=app.attrs["source_id"].upper()),peer.assign_attrs(source_role="measured")):
            with pytest.raises(DAGError):
                run(swap(c,app,bad),flow)
    netcdf(end,v)
    log(row,variant=variant,A_only_mm=aa,B_only_mm=bb,earlier_fitted_months=12 if producer==S else None,
        final_does_not_claim_uncertainty=not "uncertainty" in end,netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
def test_08_011_monthly_station_mixed_blends_only_live_model_gaps(variant,tmp_path):
    from test_fix50_cycle001_fusion_pairs import _station_ratio_cycle
    c,app,gauge,peer,a,b,holes=_station_ratio_cycle();v=c.variable
    if variant:
        delta=np.timedelta64(386,"D")
        def move(d):
            q=d.assign_coords(time=d.time+delta).copy(deep=True)
            q.time.attrs.update(d.time.attrs)
            q.time_bounds.values[:]+=delta
            if q.attrs.get("training_end"):
                q.attrs["training_end"]=str(pd.Timestamp(q.attrs["training_end"])+pd.Timedelta(delta))
            return q
        app,gauge,peer=map(move,(app,gauge,peer))
        pri={k:move(ds) for k,ds in c.parameters["prior_resources"].items()}
        c=replace(swap(c,app,gauge,peer),parameters={**c.parameters,"prior_resources":pri})
    # Fit a real different ratio per actual earlier month.
    a=(a[0],R,a[2],a[3])
    resources=c.parameters["prior_resources"]
    obs=resources["training_reference"].copy(deep=True)
    hist=resources["historical_simulation"]
    prior_month=obs.time_bounds.values[:,0].astype("datetime64[M]").astype(int)%12
    coef=1.13+.064*np.arange(12)+.11*np.sin(np.arange(12)*.81)
    obs[v].values[:,0,0]=hist[v].values[:,3,3]*coef[prior_month]
    c=replace(c,parameters={**c.parameters,"prior_resources":{**resources,"training_reference":obs}})
    out_a=run(c,graph(a)).data.dataset
    months=gauge.time_bounds.values[:,0].astype("datetime64[M]").astype(int)%12
    pred=app[v].values[holes,3,3]*coef[months[holes]]
    np.testing.assert_allclose(out_a[v].values.ravel()[holes],pred,atol=1e-10,rtol=0)
    kept=np.isfinite(gauge[v].values.ravel())
    old=gauge[v].values.ravel()
    result=run(c,graph(a,b));out=result.data.dataset
    np.testing.assert_array_equal(out[v].values.ravel()[kept],old[kept])
    np.testing.assert_allclose(out[v].values.ravel()[holes],.71*pred+.29*peer[v].values.ravel()[holes],atol=1e-10,rtol=0)
    assert int(out[out[v].attrs["recovery_mask"]].sum())==len(holes)
    newa=app.copy(deep=True);newa[v].values[holes[0],3,3]+=1.32
    newb=peer.copy(deep=True);newb[v].values[holes[1],0,0]+=.79
    da=(run(swap(c,newa,gauge,peer),graph(a,b)).data.dataset[v]-out[v]).values.ravel()
    db=(run(swap(c,app,gauge,newb),graph(a,b)).data.dataset[v]-out[v]).values.ravel()
    assert np.flatnonzero(da).tolist()==[holes[0]] and np.flatnonzero(db).tolist()==[holes[1]] and max(da)>.7 and max(db)>.20
    for wrong in (peer.assign_attrs(source_role="measured"),peer.assign_attrs(partition="holdout"),
                  peer.assign_attrs(source_id=app.attrs["source_id"].upper()),peer.assign_coords(lat=peer.lat+.018)):
        with pytest.raises(DAGError):
            run(swap(c,app,gauge,wrong),graph(a,b))
    with pytest.raises(DAGError,match="protect retained observations"):
        run(swap(c,out_a,peer),graph((b[0],b[1],["source:0","source:1"],b[3])))
    with xr.open_dataset(BytesIO(artifact(out,"monthly-recovered-days-only.nc",v)[0][1])) as read:
        np.testing.assert_array_equal(read[v].values.ravel()[kept],old[kept])
        np.testing.assert_array_equal(read.time_bounds,gauge.time_bounds)
    desktop=False
    desktop_A=None
    if CHECK_NEW and variant==0:
        from ecodata.desktop.field_workflows import selected_result,verify
        from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
        from ecodata.desktop.scan import Scanner
        def check_desktop(folder,current):
            folder.mkdir()
            for filename,d in (("a-native-model.nc",current),("b-original-survey-gauge.nc",gauge),
                ("c-earlier-model.nc",hist),("d-earlier-survey-observations.nc",obs),("e-independent-model.nc",peer)):
                d.to_netcdf(folder/filename)
            scan,_=Scanner().scan(folder)
            ids={row["name"]:next(f"D{i}.F{j}" for j,z in enumerate(row["fields"],1) if z["name"]==v)
                 for i,row in enumerate(scan["rows"],1)}
            protocol=make_field_workflow_protocol(scan,{"fields":list(ids.values())},{},{})
            route=graph((a[0],a[1],[ids["a-native-model.nc"]],a[3]),
                        (b[0],b[1],[a[0],ids["e-independent-model.nc"]],b[3]))
            row=field_workflow_option(dict(graph=route,variable=v),dict(id="verified-monthly-gap-mix",
                                      field_workflow_protocol=protocol))
            verify(scan,[row])
            assert row["field_trial_passed"],[(x.get("failure") or {}).get("reason") for x in row["field_trials"]]
            payload=selected_result(scan,row)
            receipt,=payload["original_report"]
            assert [x["algorithm"] for x in receipt["executed_graph"]["nodes"]]==[a[1],b[1]]
            assert receipt["output_read_back"] and "formal_acceptance" not in receipt
            with xr.open_dataset(BytesIO(payload["files"][0][1])) as read:
                np.testing.assert_array_equal(read.time_bounds,gauge.time_bounds)
                np.testing.assert_array_equal(read[v].values.ravel()[kept],old[kept])
                assert np.flatnonzero(read[read[v].attrs["recovery_mask"]]).tolist()==holes.tolist()
                return read[v].values.ravel().copy()
        z0=check_desktop(tmp_path/"complete_original",app)
        z1=check_desktop(tmp_path/"only_original_A_changed",newa)
        np.testing.assert_allclose(z0,out[v].values.ravel(),atol=1e-10,rtol=0)
        np.testing.assert_allclose(z1-z0,da,atol=1e-10,rtol=0)
        desktop=True
        desktop_A=float(max(z1-z0))
    netcdf(out,v)
    log("08-011",variant=variant,only_real_model_gap_days=len(holes),untouched_original_measured=int(kept.sum()),
        A_gap_only_mm_day=float(max(da)),B_gap_only_mm_day=float(max(db)),
        desktop_scan_verify_select_given_graph=desktop,desktop_A_gap_only_mm_day=desktop_A,netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
@pytest.mark.parametrize(("row","method"),[("08-007",BIL),("08-028",NEAR)])
def test_moved_centre_only_soft_pattern_with_independent_measured_area(row,method,variant):
    c,raw,a,fine=spatial_case("spatial.xarray_min");v=c.variable
    a=(a[0],method,a[2],a[3])
    if variant:
        delta=np.timedelta64(17,"D")
        raw=raw.assign_coords(time=raw.time+delta).copy(deep=True)
        raw.time.attrs.update(time_basis="UTC",bounds="time_bounds")
        raw.time_bounds.values[:]+=delta
        raw[v].values[:]+=.23*np.sin(np.indices(raw[v].shape).sum(axis=0))
    vals=np.array([[278.86,279.94],[280.72,281.30]])+.08*variant
    coarse=cells_with_edges(grid_edges(fine,"lat")[::2],grid_edges(fine,"lon")[::2],v,vals,raw[v].attrs,
                   identity="original separate true coarse area thermometers",role="measured",clock=raw.time)
    coarse["time_bounds"]=raw.time_bounds.variable
    c=replace(swap(c,raw),parameters={**c.parameters,"coarse_reference":coarse})
    b=("truthful_area_B",C,[a[0]],{})
    pre=run(c,graph(a)).data.dataset
    assert pre[v].attrs["spatial_semantics"]=="grid_estimate"
    result=run(c,graph(a,b));out=result.data.dataset
    assert backend_report(result,C)["original_coarse_measured_area_used"]
    assert out[v].attrs["spatial_semantics"]=="cell_mean" and out[v].attrs["source_role"]=="model_estimate"
    q=raw.copy(deep=True);q[v].values[2:4,2:4]+=1.21
    p=coarse.copy(deep=True);p[v].values[1,0]+=.47
    da=float(abs(run(swap(c,q),graph(a,b)).data.dataset[v]-out[v]).max())
    db=float(abs(run(replace(c,parameters={**c.parameters,"coarse_reference":p}),graph(a,b)).data.dataset[v]-out[v]).max())
    assert min(da,db)>.35
    er=checked_area(out,coarse,v);assert er<1e-7
    for bad in (coarse.assign_attrs(source_role="model_estimate"),coarse.assign_attrs(partition="holdout"),
                coarse.assign_coords(time=coarse.time+np.timedelta64(17,"m"))):
        with pytest.raises(DAGError):
            run(replace(c,parameters={**c.parameters,"coarse_reference":bad}),graph(a,b))
    with pytest.raises(DAGError,match="support"):
        run(swap(c,pre),graph((b[0],C,["source:0"],{})))
    with xr.open_dataset(BytesIO(artifact(out,"measured-area-not-interpolated-points.nc",v)[0][1])) as read:
        assert checked_area(read,coarse,v)<1e-7
    netcdf(out,v)
    log(row,variant=variant,A_only_K=da,B_measured_only_K=db,spherical_error_K=er,netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
def test_07_093_EDK_uses_live_drift_measured_hits_and_disjoint_third_model(variant):
    from test_batch043_native_nearest_edk import fixture
    c,src,obs,_=fixture();v=c.variable
    t=src.time.values[1]+np.timedelta64(29*variant,"D")
    src=src.isel(time=1).assign_coords(time=t).copy(deep=True)
    src.time.attrs.update(time_basis="UTC",timezone="UTC")
    src.attrs.update(source_id="actual named original drift forecast",source_role="model_estimate",time_basis="UTC")
    src[v].attrs.update(source_role="model_estimate",spatial_semantics="grid_estimate",temporal_semantics="instantaneous")
    obs=obs.assign(time=pd.Timestamp(t))
    if variant:
        src[v].values[:]+=.11*np.sin(np.indices(src[v].shape).sum(0));obs["value"]+=.15*np.sin(np.arange(len(obs)))
    c=replace(swap(c,src),observations=obs,parameters={k:p for k,p in c.parameters.items() if k!="raster_target_times"})
    a=("actual_scalar_native_EDK",E,["source:0"],{})
    b=("independent_third_native_model",M,[a[0],"source:1"],dict(primary_index=0,primary_share=.78))
    d=run(c,graph(a)).data.dataset.assign_coords(time=src.time)
    i,j=np.indices(d[v].shape)
    p=modeled_peer(d,v,282.+.22*i+.13*j+.073*i*j+.17*variant)
    c=swap(c,src,p)
    flow=graph(a,b)
    result=run(c,flow);out=result.data.dataset
    np.testing.assert_allclose(out[v],.78*d[v]+.22*p[v],atol=1e-10,rtol=0)
    witness=backend_report(result,E)
    assert out.time.values==t and witness["drift_cv_r2"]>.85 and witness["parent_numeric_values_used"]
    assert backend_report(result,M)["verified_distinct_original_EDK_model_peer"]
    assert "uncertainty" not in out and "uncertainty_covariance_assumption" not in out.attrs
    xa=src.copy(deep=True);xa[v].values[-3:,-3:]+=1.27
    w=obs.copy(deep=True);w.loc[5,"value"]+=.82
    b2=p.copy(deep=True);b2[v].values[1,1]+=.89
    sa=float(abs(run(swap(c,xa,p),flow).data.dataset[v]-out[v]).max())
    st=float(abs(run(replace(c,observations=w),flow).data.dataset[v]-out[v]).max())
    sb=float(abs(run(swap(c,src,b2),flow).data.dataset[v]-out[v]).max())
    assert min(sa,st,sb)>.065
    for bad in (p.assign_attrs(source_id=src.attrs["source_id"].upper()),p.assign_attrs(source_id=obs.attrs["source_id"].upper()),
                p.assign_attrs(partition="holdout"),p.assign_attrs(source_role="measured"),
                p.assign_coords(time=p.time+np.timedelta64(17,"m"))):
        with pytest.raises(DAGError):
            run(swap(c,src,bad),flow)
    with pytest.raises(DAGError,match="actual model UTC"):
        run(replace(c,observations=obs.assign(time=obs.time+pd.Timedelta(minutes=17))),flow)
    netcdf(out,v)
    log("07-093",variant=variant,A_original_drift_only_K=sa,A_independent_station_only_K=st,B_raw_model_only_K=sb,
        actual_cv_R2=witness["drift_cv_r2"],netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
@pytest.mark.parametrize(("row","method"),[("08-006",KNN),("08-046",MED)])
def test_calendar_complement_does_not_use_A_values_for_new_estimate(row,method,variant):
    from test_batch030_hour_median_preserves_utc_rain_totals import native,V
    from ecodata.algorithms.station_series import station_target_from_dataset
    v=V
    t=pd.Timestamp("2025-01-19T00" if not variant else "2025-06-03T00")
    gold=.27+.018*(np.arange(5*24)%24)+.11*np.sin(np.arange(5*24)*.29)
    hole=32+variant*27
    a0=native(t,gold+.017*np.cos(np.arange(len(gold))))
    a1=native(t,gold+.17+.033*np.cos(np.arange(len(gold))*.57)).assign_attrs(source_id="different original hourly rain model")
    appertime=t-pd.Timedelta(days=49)
    obs=native(appertime,.39+.22*np.sin(np.arange(41*24)*.099)+.003*(np.arange(41*24)%24),True)
    for d,scale in ((a0,.23),(a1,.37)):
        d[v].values[hole]=np.nan
        # Known independent earlier simulation errors; no assignment of
        # guessed scale to the application observations or to filled B hours.
        err=np.random.default_rng(2309756 + int(scale*100) + variant).normal(0,scale,820)
        d["uncertainty"]=d[v].copy(data=np.full(len(d.time),np.std(err,ddof=1))).assign_attrs(
            units="mm",uncertainty_kind="standard_deviation",uncertainty_for_variable=v)
    c=AlgorithmContext(tuple(EcoDataBundle(d) for d in (a0,a1)),v,"continuous",
         parameters=dict(allow_training=True,verified_station_target=station_target_from_dataset(obs,v),
                         prior_resources={"training_reference":obs}),model_constraints={"unit":"mm"})
    a=("actual_model_fusion",W,["source:0","source:1"],{})
    b=("independent_earlier_calendar_baseline",method,[a[0]],{})
    flow=graph(a,b)
    raw=run(c,graph(a)).data.dataset
    assert np.flatnonzero(raw[v].isnull()).tolist()==[hole]
    out=run(c,flow).data.dataset
    assert np.isfinite(out[v]).all() and int(out[out[v].attrs["recovery_mask"]].sum())==1
    q=a0.copy(deep=True);q[v].values[hole-1]+=.91
    second=run(swap(c,q,a1),flow).data.dataset
    delta=(second[v]-out[v]).values
    assert np.flatnonzero(delta).tolist()==[hole-1] and abs(delta[hole-1])>.3 and delta[hole]==0
    history=obs.copy(deep=True);history[v].values[:]+=.63
    p=run(replace(c,parameters={**c.parameters,"prior_resources":{"training_reference":history}}),flow).data.dataset
    dd=(p[v]-out[v]).values
    assert np.flatnonzero(dd).tolist()==[hole] and dd[hole]==pytest.approx(.63)
    # Actual B bypass with the complete independently modeled clock and earlier
    # measured archive yields the same new gap value, not B(A.numeric).
    bypass=run(swap(c,a0),graph((b[0],method,["source:0"],{}))).data.dataset
    assert bypass[v].values[hole]==out[v].values[hole]
    for wrong in (obs.assign_coords(lat=obs.lat+.012),obs.assign_attrs(split="holdout"),
                  obs.assign_coords(time=obs.time+np.timedelta64(70,"D"))):
        with pytest.raises((DAGError,ValueError)):
            run(replace(c,parameters={**c.parameters,"prior_resources":{"training_reference":wrong}}),flow)
    with xr.open_dataset(BytesIO(artifact(out,"calendar-complement-not-A-numeric-into-gap.nc",v)[0][1])) as read:
        assert np.flatnonzero(read[read[v].attrs["recovery_mask"]].values).tolist()==[hole]
        np.testing.assert_array_equal(read.time_bounds,a0.time_bounds)
    netcdf(out,v)
    log(row,variant=variant,A_retained_value_change_mm=float(delta[hole-1]),B_new_gap_after_A_only_mm=0.,
        B_new_gap_after_independent_measured_history_only_mm=float(dd[hole]),same_exact_B_gap_without_A=True,
        only_one_new_recovery_hour=True,training_rows=len(obs.time),netcdf=True)
