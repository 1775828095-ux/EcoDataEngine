"""Exact retry cases on independent controlled scientific inputs.

Formal acceptance is not claimed. Negative probes exercise same graph and
distinguish valid physical alternatives from invented inputs.
"""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.raster_reconstruction_task import overlap_weights
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch025_extreme_preserve_roles_and_real_fallback import (
    data as rain, execute as run_rain, node, station, perturb, verify_seal, E, SID
)
from test_batch026_station_grid_gap_nearest import daily, APP, OLD, MODEL, GAUGE, V as RAIN
from test_qp_explicit_station_time_bounds import fixture as qp_fixture
from test_batch015_coarse_consistency_exact_interval import fixture as coarse_fixture

P="constraint.declared_range_projection"
G="bridge.grid_to_points"
M="fusion.primary_weighted_mean"
W="fusion.uncertainty_weighted"
C="raster_task.coarse_consistency"
Q="downscale.qp"
S="fusion.station_grid_ratio"


def record(case, **kw):
    print(json.dumps(dict(original_id=case,**kw),ensure_ascii=False))


def swap(c,*d):
    return replace(c,sources=tuple(EcoDataBundle(x) for x in d))


def controlled_sigma(template, variable, scales, *, source_id, producer, calibration_end):
    sigma=template[[variable,*[v for v in ("time_bounds","lat_bounds","lon_bounds") if v in template]]].copy(deep=True)
    sigma=sigma.rename({variable:"uncertainty"})
    sigma.uncertainty.values[:]=np.broadcast_to(scales,sigma.uncertainty.shape)
    sigma.uncertainty.attrs.update(uncertainty_kind="standard_deviation",uncertainty_for_variable=variable)
    sigma.attrs.update(source_id=f"independent-prior-error-archive-{source_id}",
           ecodata_resource_role="output_uncertainty",ecodata_resource_variable=variable,
           ecodata_resource_for=source_id,uncertainty_for_algorithm=producer,
           ecodata_resource_provenance="independent_calibration",calibration_end=calibration_end)
    return sigma


def test_02_013_extreme_site_to_actual_inverse_variance_same_prior_recipe():
    app,old,ref,peer=rain()
    v="precipitation"
    extreme=node("actual_xsdba_extreme",E,["source:0"])
    weight=node("inverse_variance",W,["actual_xsdba_extreme","source:1"])
    # Independent earlier error experiment after the 2021-24 fitting interval,
    # on different dates and using separately generated gauge/model errors.
    j=np.arange(370.)
    rng=np.random.default_rng(61325)
    actual=rng.gamma(3.,.95,len(j))
    for t in range(7,len(j)-3,7):
        actual[t:t+3]+=np.array([.2,1.,.3])*rng.weibull(1.7)*15.
    first=.17+.97*actual+rng.uniform(-.03,.31,len(j))
    second=.40+.87*actual+rng.uniform(.04,.76,len(j))
    # The original archive spans 1460 days up to 2024-12-30. Place the
    # error calibration in an independent earlier period by not altering the
    # fit pair or using application. Shift the complete application to 2026.
    app=station(app[v].values,"2026-02-01",SID)
    peer=station(peer[v].values,"2026-02-01",peer.attrs["source_id"])
    calibration=station(first,"2025-01-02",SID)
    true=station(actual+.02*np.cos(j),"2025-01-02","surveyed-independent-calibration-gauge",
                 role="measured")
    zs,_=run_rain([extreme],[calibration],old,ref)
    std_a=float((zs[v]-true[v]).std(ddof=1))
    std_b=float(np.std(second-true[v].values,ddof=1))
    assert min(std_a,std_b)>.03
    base,_=run_rain([extreme],[app],old,ref)
    sigma=controlled_sigma(base,v,std_a,source_id=SID,producer=E,calibration_end="2026-01-07")
    peer["uncertainty"]=xr.full_like(peer[v],std_b).assign_attrs(units="mm",uncertainty_kind="standard_deviation",
        uncertainty_for_variable=v)
    extra={"workflow_uncertainty_candidates":(sigma,)}
    def go(a,b,config=extra):return run_rain([extreme,weight],[a,b],old,ref,extra=config)[0]
    out=go(app,peer)
    expected=(base[v]/std_a**2+peer[v]/std_b**2)/(std_a**-2+std_b**-2)
    np.testing.assert_allclose(out[v],expected,atol=1e-11,rtol=0)
    peak=int(np.argmax(app[v].values))
    shift=go(perturb(app,peak,2.3),peer)
    db=go(app,perturb(peer,peak,1.7))
    da=float(abs(shift[v]-out[v]).max());back=float(abs(db[v]-out[v]).max())
    assert min(da,back)>.02
    with pytest.raises(ValueError,match="must precede"):
        go(app,peer,{"workflow_uncertainty_candidates":(sigma.assign_attrs(calibration_end="2026-03-01"),)})
    with pytest.raises(ValueError,match="Held-out"):
        go(app,peer,{"workflow_uncertainty_candidates":(sigma.assign_attrs(partition="holdout"),)})
    with pytest.raises(ValueError,match="different stations|coordinate labels"):
        go(app,peer.assign_coords(lat=peer.lat+.03))
    verify_seal(out,app)
    record("02-013",calibration_pairs=len(j),prior_pairs=len(old.time),application_days=len(app.time),
           A_only_mm=da,B_only_mm=back,sigma=[std_a,std_b],negative=["held calibration","future calibration","shifted site"],netcdf=True)


def test_02_020_declared_range_with_valid_grid_independent_stations_and_true_hours():
    c=qp_fixture();raw=c.sources[0].dataset.copy(deep=True);v=c.variable
    raw=raw.assign_attrs(source_role="model_estimate")
    raw[v].attrs["source_role"]="model_estimate"
    raw[v].values[0,0,0]=-.18
    # Keep valid actual timestamps; the two independent observed periods were
    # native three-hour station records. Run true temporal aggregation before
    # A. B explicitly constrains the supplied model averages, not raw truth.
    a0=("clock","temporal.semantic_resample",["source:0"],{"target_time_frequency":"3h"})
    a=("clipped",P,["clock"],{"target_valid_range":[4.3,9.0]})
    b=("real_QP",Q,["clipped"],{})
    def go(raw,*steps,ctx=c):return run(swap(ctx,raw),graph(*steps)).data.dataset
    p=go(raw,a0,a);out=go(raw,a0,a,b)
    assert p[v].values[0,0,0]==pytest.approx(4.3)
    area=lambda f:f[v].values.reshape(2,2,2,2,2).mean(axis=(2,4))
    np.testing.assert_allclose(area(out),p[v],atol=1e-5,rtol=0)
    np.testing.assert_array_equal(out.time_bounds,p.time_bounds)
    ch=raw.copy(deep=True);ch[v].values[4,1,1]+=1.16
    moved=go(ch,a0,a,b)
    assert (area(moved)-area(out))[1,1,1]==pytest.approx(1.16/3,abs=1e-5)
    obs=c.observations.copy(deep=True);obs.loc[3,"value"]+=1.3
    independently=go(raw,a0,a,b,ctx=replace(c,observations=obs))
    db=float(abs(independently[v]-out[v]).max());assert db>.05
    np.testing.assert_allclose(area(independently),area(out),atol=1e-5,rtol=0)
    with pytest.raises(DAGError,match="target|refinement|partition"):
        go(raw,a0,a,b,ctx=replace(c,target_lat=tuple(np.array(c.target_lat)+.13)))
    obs.loc[0,"interval_end"]+=pd.Timedelta(minutes=17)
    with pytest.raises(DAGError,match="interval endpoints differ"):
        go(raw,a0,a,b,ctx=replace(c,observations=obs))
    netcdf(out,v)
    record("02-020",A_only_area_ug_m3=float((area(moved)-area(out))[1,1,1]),B_station_only_ug_m3=db,
           actual_QP_fine_cells=out[v].size,no_observed_area_claim=True,negative=["offset grid","wrong station interval"],netcdf=True)


def test_02_008_projected_fuse_requires_actual_final_area_projection():
    raw,ref,c,_=coarse_fixture(1);v=c.variable
    raw=raw.isel(time=0).assign_attrs(source_role="model_estimate")
    ref.time_bounds.values[1]=raw.time_bounds.values[1]
    c=swap(c,raw)
    c=replace(c, model_constraints={"unit":"1","nonnegative":True})
    a=("first_area",C,["source:0"],{})
    b=("fused",W,["first_area","source:1"],{})
    final=("restore_exact_area",C,["fused"],{})
    ly=overlap_weights(np.arange(31,33.1,.5),[31.,32.,33.],True)
    lx=overlap_weights(np.arange(110,112.1,.5),[110.,111.,112.])
    area=lambda m:ly@np.asarray(m)@lx.toarray().T
    earlier=raw.copy(deep=True)
    earlier=earlier.assign_coords(time=earlier.time.values-np.timedelta64(400,"D"))
    earlier.time.attrs.update(raw.time.attrs)
    earlier.time_bounds.values[:]-=np.timedelta64(400,"D")
    earlier_ref=ref.copy(deep=True).assign_coords(time=earlier.time.copy())
    earlier_ref.time_bounds.values[:]=earlier.time_bounds.values
    earlier_ref.time.attrs.update(ref.time.attrs)
    i,j=np.indices((4,4));t=earlier[v].values+.021*i+.017*j
    earlier_ref[v].values[:]=area(t)
    err_A=[];err_peer=[]
    for seed in range(16):
        l=np.random.default_rng(29087+seed);r=np.random.default_rng(80295+seed)
        actual=earlier.copy(deep=True)
        actual[v].values[:]=t+l.normal(0,.015+.003*i+.002*j,t.shape)
        cc=replace(swap(c,actual),parameters={"coarse_reference":earlier_ref})
        z=run(cc,graph(a)).data.dataset
        err_A.append(z[v].values-t)
        err_peer.append(r.normal(0,.022+.001*i+.002*j,t.shape))
    sig_a=np.std(err_A,axis=0,ddof=1)
    sig_peer=np.std(err_peer,axis=0,ddof=1)
    applied=run(c,graph(a)).data.dataset
    peer=raw.copy(deep=True).assign_attrs(source_id="independent-fine-aerosol-network-B")
    peer[v].values[:]=raw[v]+.05+.022*j
    peer["uncertainty"]=xr.full_like(peer[v],1.).copy(data=sig_peer).assign_attrs(
        units="1",uncertainty_kind="standard_deviation",uncertainty_for_variable=v)
    sigma=controlled_sigma(applied,v,sig_a,source_id=raw.attrs["source_id"],producer=C,
        calibration_end=str(earlier.time_bounds.values[1]))
    c=replace(swap(c,raw,peer),parameters={"coarse_reference":ref,"workflow_uncertainty_candidates":(sigma,)})
    pre=run(c,graph(a,b)).data.dataset
    native=(applied[v]/sig_a**2+peer[v]/sig_peer**2)/(sig_a**-2+sig_peer**-2)
    np.testing.assert_allclose(pre[v],native,atol=1e-12,rtol=0)
    err=float(abs(area(pre[v])-ref[v]).max());assert err>.01
    out=run(c,graph(a,b,final)).data.dataset
    np.testing.assert_allclose(area(out[v]),ref[v],atol=1e-8,rtol=0)
    assert "uncertainty" not in out
    ch=raw.copy(deep=True);ch[v].values[1,0]+=.096
    peer_shift=peer.copy(deep=True);peer_shift[v].values[3,1]+=.13
    move=run(swap(c,ch,peer),graph(a,b,final)).data.dataset
    other=run(swap(c,raw,peer_shift),graph(a,b,final)).data.dataset
    da=float(abs(move[v]-out[v]).max());db=float(abs(other[v]-out[v]).max())
    assert min(da,db)>.011
    for q in (move,other):np.testing.assert_allclose(area(q[v]),ref[v],atol=1e-8,rtol=0)
    with pytest.raises(ValueError,match="must precede"):
        new={**c.parameters,"workflow_uncertainty_candidates":(sigma.assign_attrs(calibration_end="2030-01-01"),)}
        run(replace(c,parameters=new),graph(a,b,final))
    with pytest.raises(ValueError,match="Locked scoring"):
        run(replace(c,parameters={**c.parameters,"coarse_reference":ref.assign_attrs(split="holdout")}),graph(a,b,final))
    netcdf(out,v)
    record("02-008",prior_error_experiments=16,pre_terminal_coarse_AOD_error=err,
           after_coarse_AOD_error=float(abs(area(out[v])-ref[v]).max()),A_only_AOD=da,B_only_AOD=db,
           no_post_projection_sigma_claim=True,negative=["future calibration","protected coarse"],netcdf=True)


@pytest.mark.parametrize("qualified_negatives",[False,True],ids=["exact-positive","physical-negatives"])
def test_02_028_live_native_raster_sample_only_blends_identical_surveyed_points(qualified_negatives):
    raw,_,c,_=coarse_fixture(8);v=c.variable
    raw=raw.assign_attrs(source_role="model_estimate")
    raw[v].attrs["source_role"]="model_estimate"
    target=xr.Dataset(coords=dict(lat=("point",[31.32,31.48,31.90,32.30]),
                     lon=("point",[110.6,110.44,111.51,111.67])),attrs=dict(
                     crs="EPSG:4326",source_id="independently-surveyed-target-points",source_role="target_geometry"))
    a=("sampled",G,["source:0","source:2"],{"method":"linear"})
    b=("weighted",M,["sampled","source:1"],dict(primary_index=0,primary_share=.73))
    before=run(swap(c,raw,target),graph((a[0],a[1],["source:0","source:1"],a[3]))).data.dataset
    t=np.arange(raw.sizes["time"])[:,None];j=np.arange(4)[None]
    values=.194+.021*t+.048*j+.004*np.cos(.5*t*j)
    peer=before[[v,"time_bounds"]].copy(deep=True).assign_attrs(
        source_id="independent-modeled-native-same-surveyed-points",source_role="forecast")
    peer[v].values[:]=values
    peer[v].attrs.update(source_role="forecast")
    def go(a0,b1):return run(swap(c,a0,b1,target),graph(a,b)).data.dataset
    out=go(raw,peer)
    np.testing.assert_allclose(out[v],.73*before[v]+.27*peer[v],atol=1e-12,rtol=0)
    np.testing.assert_array_equal(out.time_bounds,raw.time_bounds)
    np.testing.assert_array_equal(out.lat,peer.lat)
    np.testing.assert_array_equal(out.lon,peer.lon)
    ch=raw.copy(deep=True);ch[v].values[2,:2,:2]+=.08
    other=peer.copy(deep=True);other[v].values[3,2]+=.11
    da=float(abs(go(ch,peer)[v]-out[v]).max());db=float(abs(go(raw,other)[v]-out[v]).max())
    assert min(da,db)>.02
    netcdf(out,v)
    if not qualified_negatives:
        record("02-028",correct_coincident_point_baseline=True,A_only_AOD=da,B_only_AOD=db,netcdf=True)
        return
    for bad,pattern in [
        (peer.assign_coords(lat=peer.lat+.017),"coordinate labels"),
        (peer.assign_attrs(source_id=" "+raw.attrs["source_id"].upper()+" "),"independent model"),
        (peer.assign_attrs(split="holdout"),"Held-out"),
    ]:
        with pytest.raises(DAGError,match=pattern):
            go(raw,bad)
    assert "uncertainty_covariance_assumption" not in out.attrs and "uncertainty" not in out
    assert out[v].attrs["spatial_semantics"]=="point_estimate" and out[v].attrs["source_role"]=="model_estimate"
    netcdf(out,v)
    record("02-028",before_real_values_checked=int(before[v].size),A_only_AOD=da,B_only_AOD=db,
           no_uncertainty_claim=True,negative=["unindexed geographic mismatch","casefolded source alias","protected peer"],netcdf=True)


def _station_ratio_cycle():
    v=RAIN;yr,xr_=np.indices((7,7));holes=np.array([8,31])
    a=4.+(np.arange(len(APP))%17)[:,None,None]+.29*yr+.53*xr_+.071*yr*xr_
    earlier=4.5+(np.arange(len(OLD))%19)[:,None,None]+.31*yr+.41*xr_+.11*yr*xr_
    current=19.+(np.arange(len(APP))%12)
    current[holes]=np.nan
    gauge=daily(APP,current[:,None,None],site=True,role="observations")
    app=daily(APP,a)
    historical=daily(OLD,earlier,role="historical_simulation")
    reference=daily(OLD,1.62*earlier[:,3:4,3:4],site=True,role="training_reference")
    other=daily(APP,(12.1+.57*(np.arange(len(APP))%13))[:,None,None],site=True)
    other.attrs.update(source_id="independent-native-modeled-rain-forecaster",source_role="forecast")
    c=AlgorithmContext(tuple(EcoDataBundle(i) for i in (app,gauge,other)),v,"continuous",
        tuple(gauge.lat.values),tuple(gauge.lon.values),
        model_constraints={"unit":"mm/day","nonnegative":True},
        parameters={"allow_training":True,"prior_resources":{"training_reference":reference,
                                  "historical_simulation":historical}})
    a=("ratio",S,["source:0","source:1"],{"sampling":"nearest"})
    b=("same_site_coefficients",M,["ratio","source:2"],{"primary_index":0,"primary_share":.71})
    return c,app,gauge,other,a,b,holes


def test_02_058_keep_real_gauge_values_and_reblend_only_recovered_days():
    c,app,gauge,peer,a,b,holes=_station_ratio_cycle();v=c.variable
    prior=run(c,graph(a)).data.dataset
    src=gauge[v].values.ravel();good=np.isfinite(src)
    np.testing.assert_array_equal(prior[v].values.ravel()[good],src[good])
    assert np.isfinite(prior[v]).all()
    out=run(c,graph(a,b)).data.dataset
    np.testing.assert_array_equal(out[v].values.ravel()[good],src[good])
    mix=.71*prior[v].values.ravel()[holes]+.29*peer[v].values.ravel()[holes]
    np.testing.assert_allclose(out[v].values.ravel()[holes],mix,atol=1e-12,rtol=0)
    assert out.attrs["source_role"]=="mixed_station_observations_and_model_estimates"
    np.testing.assert_array_equal(np.flatnonzero(out[out[v].attrs["recovery_mask"]]),holes)
    np.testing.assert_array_equal(out.time_bounds,gauge.time_bounds)
    changed=app.copy(deep=True);changed[v].values[8,3,3]+=1.31
    ch_peer=peer.copy(deep=True);ch_peer[v].values[31,0,0]+=1.4
    shift=run(swap(c,changed,gauge,peer),graph(a,b)).data.dataset
    other=run(swap(c,app,gauge,ch_peer),graph(a,b)).data.dataset
    delta=(shift[v]-out[v]).values.ravel()
    d_other=(other[v]-out[v]).values.ravel()
    assert np.flatnonzero(delta).tolist()==[8] and np.flatnonzero(d_other).tolist()==[31]
    assert delta[8]==pytest.approx(.71*1.62*1.31)
    assert d_other[31]==pytest.approx(.29*1.4)
    for candidate,why in [
        (peer.assign_attrs(source_id=" "+MODEL.upper()+" "),"distinct, unscored"),
        (peer.assign_attrs(partition="holdout"),"distinct, unscored"),
        (peer.assign_attrs(station_id="different-physical-site"),"same real station"),
    ]:
        with pytest.raises(DAGError,match=why):
            run(swap(c,app,gauge,candidate),graph(a,b))
    lost=replace(c,sources=(EcoDataBundle(prior),EcoDataBundle(peer)))
    expected=(b[0],b[1],["source:0","source:1"],b[3])
    with pytest.raises(DAGError,match="protect retained observations"):
        run(lost,graph(expected))
    netcdf(out,v)
    record("02-058",observed_days_preserved=int(good.sum()),recovered_days=holes.tolist(),
           A_only_mm_per_day=float(delta[8]),B_only_mm_per_day=float(d_other[31]),
           negative=["alias","holdout","other site","detached"],netcdf=True)


def test_01_093_live_ordinary3d_centres_refused_as_coarse_means_but_true_area_still_runs():
    from test_workflow_spatial_gap49 import (CAL_POINTS, COARSE, FINE, KRIGE_POINTS, REG,
        STATION_OPTS, ctx, grid, stations, time_stamp)

    raw=time_stamp(grid(COARSE,shift=4))
    training=stations(KRIGE_POINTS)
    training["value"]+=.015*training.z
    native=ctx(raw,target=COARSE,observations=training,
        parameters=dict(STATION_OPTS,target_z=[150.,350.],vertical_unit="m"))
    a=("ordinary_3d","station.pykrige_ordinary3d",["source:0"],{})
    prediction=run(native,graph(a)).data.dataset
    assert prediction.x.dims==("z","lat","lon") and prediction.z.attrs["units"]=="m"
    movement=float(abs(prediction.x.sel(z=350.)-prediction.x.sel(z=150.)).max())
    assert movement>1e-8
    # Keep A trained on its original stations; B independently receives real
    # training measurements at exactly one height and the same original UTC.
    gauges=stations(CAL_POINTS,prefix="independent-QP-measurements").assign(z=350.)
    gauges.attrs.update(source_id="original-independent-fixed-level-gauges",vertical_unit="m")
    b=("solver",Q,["source:0"],{})
    second=replace(native,target_lat=FINE,target_lon=FINE,observations=gauges)
    with pytest.raises(DAGError,match="vertical layers need an explicitly selected"):
        run(swap(second,prediction),graph(b))
    plane=prediction.sel(z=350.)
    with pytest.raises(DAGError,match="actual areal coarse values"):
        run(swap(second,plane),graph(b))
    real=raw.assign_coords(z=xr.DataArray(350.,attrs={"units":"m"}))
    out=run(swap(second,real),graph(b)).data.dataset
    assert out.z.item()==350.
    np.testing.assert_allclose(out.x.values.reshape(2,2,2,2).mean(axis=(1,3)),raw.x,atol=2e-5)
    for ds in (prediction,out):netcdf(ds,"x")
    record("01-093",live_A_backend="PyKrige Ordinary3D",real_level_difference=movement,
           A_grid_centre_point_estimates_not_real_areas=True,
           independent_real_area_B_same_level_out=int(out.x.size),negative=["unselected layers","selected centre estimates"],
           netcdf=True)


def test_02_058_same_graph_desktop_automatically_loads_distinct_earlier_roles(tmp_path):
    from io import BytesIO

    from ecodata.desktop.field_workflows import selected_result, verify
    from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner

    c,app,gauge,peer,a,b,holes=_station_ratio_cycle();v=c.variable
    past=c.parameters["prior_resources"]
    def desktop(place,move=0.):
        place.mkdir()
        grid=app.copy(deep=True);grid[v].values[8,3,3]+=move
        files={"a-prime-grid.nc":grid,"b-independent-gauge.nc":gauge,
               "c-prior-forecast.nc":past["historical_simulation"],"d-prior-gauge.nc":past["training_reference"],
               "e-second-independent-forecast.nc":peer}
        for name,d in files.items():d.to_netcdf(place/name)
        scan,_=Scanner().scan(place)
        found={row["name"]:next(f"D{i}.F{j}" for j,f in enumerate(row["fields"],1) if f["name"]==v)
               for i,row in enumerate(scan["rows"],1)}
        protocol=make_field_workflow_protocol(scan,{"fields":list(found.values())},{},{})
        shape=graph((a[0],a[1],[found["a-prime-grid.nc"]],a[3]),
                    (b[0],b[1],[a[0],found["e-second-independent-forecast.nc"]],b[3]))
        row=field_workflow_option(dict(graph=shape,variable=v),dict(id="live-ratio-to-preserved-primary",
                               field_workflow_protocol=protocol))
        verify(scan,[row])
        assert row["field_trial_passed"],[(q.get("failure",{}).get("kind"),q.get("failure",{}).get("reason"),q.get("failure",{}).get("message")) for q in row["field_trials"]]
        final=selected_result(scan,row)
        receipt,=final["original_report"]
        assert receipt["output_read_back"] and "formal_acceptance" not in receipt
        assert [z["algorithm"] for z in receipt["executed_graph"]["nodes"]]==[S,M]
        weight=next(z["outputs"]["field"]["metadata"]["report"] for z in receipt["trace"] if z["operation"]==M)
        assert weight["retained_observations_unchanged"] and weight["blended_only_recovered_modeled_days"]==2
        with xr.open_dataset(BytesIO(final["files"][0][1])) as saved:
            np.testing.assert_array_equal(saved.time_bounds,gauge.time_bounds)
            np.testing.assert_array_equal(np.flatnonzero(saved[saved[v].attrs["recovery_mask"]]),holes)
            obs=np.isfinite(gauge[v].values)
            np.testing.assert_array_equal(saved[v].values[obs],gauge[v].values[obs])
            return saved[v].values.ravel().copy()
    before=desktop(tmp_path/"base")
    new=desktop(tmp_path/"different-current",1.31)
    actual=new-before
    assert np.flatnonzero(actual).tolist()==[8]
    assert actual[8]==pytest.approx(.71*1.62*1.31)
    record("02-058",desktop=True,scan_verify_selected=True,A_only_mm_per_day=float(actual[8]),
           measured_days_untouched=70,netcdf=True)
