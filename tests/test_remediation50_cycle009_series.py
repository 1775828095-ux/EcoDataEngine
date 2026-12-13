"""C9 station direction remediation on qualified controlled original layouts."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.core.schemas import EcoDataBundle as wrap
from ecodata.core.exceptions import ValidationError
from test_batch021_history_output_directions import graph,run
from test_remediation50_cycle003_series import read_artifact,station_desktop,reopen_desktop

MEDIAN="spatial.xarray_median"
MEAN="spatial.xarray_mean"
LOCATE="bridge.station_series"
MONTHLY="bias.prior_series_monthly_ratio"
DAILY_LINEAR="reconstruction.daily_linear"
DAILY_FFILL="reconstruction.daily_ffill"
VAR="field"


def emit(i,**w):print("REM50C9 "+json.dumps(dict(original_id=i,**w),sort_keys=True))


def series_layout(alt, gaps=()):
    from test_batch017_sampled_station_histories import center_mean_fixture
    d,h,g,_=center_mean_fixture()
    d,h,g=(a.assign_coords(lat=a.lat+.42*alt,lon=a.lon+.57*alt) for a in (d,h,g))
    y,x=[a.values.reshape(-1,2).mean(1) for a in (d.lat,d.lon)]
    g=g.assign_coords(lat=[y[1]],lon=[x[1]])
    if alt:
        h,g=(a.isel(time=slice(365,None)) for a in (h,g))
    geom=xr.Dataset(coords=dict(lat=y,lon=x),attrs=dict(crs="EPSG:4326",source_id=f"independent known native nested grid {alt}",
                     ecodata_resource_role="target_grid",ecodata_resource_provenance="geometry",
                     ecodata_resource_variable=VAR,ecodata_resource_for=d.attrs["source_id"],split="train"))
    for model in [d,h]:
        p=np.indices(model[VAR].shape)[0,...]
        # Distinguish the authentic median from a raw center or the average.
        model[VAR].values[:,3,3]+=2.0+.7*alt+.23*np.sin(p[:,3,3])
        model[VAR].values[:,2,2]-=.6
    if gaps:
        d[VAR].values[list(gaps)]=np.nan
    return d,h,g,geom


def target_descriptor(g):
    # The surveyed file contributes location metadata only, not its values.
    return g.isel(time=slice(0,2)).assign_attrs(ecodata_resource_role="station_series_target")


def grid_file(geom):
    return geom.assign(target_mesh=(("lat","lon"),np.ones((len(geom.lat),len(geom.lon))),dict(units="1")))


def context(d,g,geom,prior=None):
    params=dict(target_grid=geom,verified_station_target=station_target_from_dataset(g,VAR))
    if prior is not None: params["prior_resources"]=dict(historical_simulation=prior,training_reference=g)
    return AlgorithmContext((wrap(d),),VAR,"continuous",target_lat=tuple(geom.lat.values),target_lon=tuple(geom.lon.values),
                            parameters=params,model_constraints={"nonnegative":True})


def stat(s,method):
    f=s[VAR].values[:,2:4,2:4]
    return (np.median if method==MEDIAN else np.mean)(f,axis=(1,2))


@pytest.mark.parametrize("alt",[False,True])
def test_actual_center_median_monthly_with_replayed_independent_earlier_daily_rain(tmp_path,alt):
    d,h,g,geometry=series_layout(alt)
    a=("a",MEDIAN,["source:0"],{}); b=("b",MONTHLY,["site"],dict(replay_training_prefix=True))
    loc=("site",LOCATE,["a"],dict(series_kind="daily_precipitation"))
    c=context(d,g,geometry,h)
    r=run(c,graph(a,loc,b)); z=r.data.dataset
    mo=h.time.dt.month.values;bmo=d.time.dt.month.values
    factors=np.array([g[VAR].values[mo==m,0,0].sum()/stat(h,MEDIAN)[mo==m].sum() for m in range(1,13)])
    expected=stat(d,MEDIAN)*factors[bmo-1]
    np.testing.assert_allclose(z[VAR].values[:,0,0],expected,rtol=0,atol=1e-9)
    assert np.max(abs(stat(d,MEDIAN)-stat(d,MEAN)))>.2
    proof=r.report["resource_preparation"]["prior_graph_replay"]
    assert proof["station_point_pair"]["sample_medians_not_area_integrals"] and proof["training_records"]==len(h.time)
    assert z[VAR].attrs["spatial_semantics"]=="point_estimate" and z[VAR].attrs["source_role"]=="model_estimate"
    d2=d.copy(deep=True);d2[VAR].values[7,2:4,2:4]+=.71
    dep=run(context(d2,g,geometry,h),graph(a,loc,b)).data.dataset
    delta=float((dep[VAR]-z[VAR]).values[7,0,0]);assert delta==pytest.approx(.71*factors[bmo[7]-1])
    gg=g.copy(deep=True);gg[VAR].values[mo==bmo[7]]*=1.08
    ref=run(context(d,gg,geometry,h),graph(a,loc,b)).data.dataset
    np.testing.assert_allclose(ref[VAR].values[:,0,0],expected*np.where(bmo==bmo[7],1.08,1.),rtol=0,atol=1e-9)
    for bad,msg in [(g.assign_attrs(split="holdout"),"protected|train|held"),
                    (g.assign_coords(lat=g.lat+.02),"station|centre")]:
        bad_ctx=replace(c,parameters={**c.parameters,"prior_resources":dict(historical_simulation=h,training_reference=bad)})
        with pytest.raises(ValueError,match="(?i)"+msg):
            run(bad_ctx,graph(a,loc,b))
    nz=read_artifact(z,VAR)
    np.testing.assert_array_equal(nz[VAR],z[VAR]);np.testing.assert_array_equal(nz.time_bounds,d.time_bounds)
    emit("09-091",alt=alt,entry="registered",A_only=delta,B_only_month_factor=1.08,earlier_days=len(h.time),NetCDF=True)
    files=[("a-model.nc",d,VAR),("b-grid.nc",grid_file(geometry),"target_mesh"),("c-earlier-model.nc",h,VAR),("d-prior-actual-gauge.nc",g,VAR)]
    scan,row=station_desktop(tmp_path/"monthly",files,("a",MEDIAN,[files[0][0]],{}),("b",MONTHLY,["a"],{}),
                           selected=[files[0][0]])
    p,report=reopen_desktop(scan,row)
    np.testing.assert_allclose(p[VAR],z[VAR],rtol=0,atol=1e-9)
    assert report["output_read_back"]
    emit("09-091",alt=alt,entry="ordinary_desktop",NetCDF=True)


@pytest.mark.parametrize("alt",[False,True])
@pytest.mark.parametrize(("i","method","recovery"),[("09-078",MEDIAN,DAILY_FFILL),("09-093",MEAN,DAILY_LINEAR)])
def test_actual_grid_centres_supply_new_daily_station_estimates(tmp_path,i,method,recovery,alt):
    gaps=[7,13,14,24,29] if not alt else [4,8,9,18,23,34]
    d,_h,g,geo=series_layout(alt,gaps)
    if alt:
        # This second original product labels the same real 24-h intervals at
        # their end rather than their start; the archive is not shifted.
        ac=dict(d.time.attrs)
        d=d.assign_coords(time=xr.DataArray(d.time_bounds.values[:,1],dims="time",attrs=ac))
        d.time.encoding["units"]=d.time_bounds.encoding["units"]="days since 2000-01-01"
    g=target_descriptor(g)
    a=("a",method,["source:0"],{}); loc=("loc",LOCATE,["a"],dict(series_kind="daily_precipitation"))
    b=("b",recovery,["loc"],{})
    q=context(d,g,geo)
    p=run(q,graph(a,loc)).data.dataset
    z=run(q,graph(a,loc,b)).data.dataset
    base=stat(d,method)
    expected=(pd.Series(base).ffill() if recovery==DAILY_FFILL else pd.Series(base).interpolate()).values
    np.testing.assert_array_equal(np.flatnonzero(z[z[VAR].attrs["recovery_mask"]]),gaps)
    np.testing.assert_allclose(z[VAR].values[:,0,0],expected,rtol=0,atol=1e-9)
    np.testing.assert_allclose(p[VAR].values[:,0,0],base,rtol=0,atol=1e-9,equal_nan=True)
    np.testing.assert_array_equal(z.time_bounds,d.time_bounds)
    assert z[VAR].attrs["spatial_semantics"]=="point_estimate" and z[VAR].attrs["source_role"]=="model_estimate"
    moved=d.copy(deep=True);moved[VAR].values[gaps[0]-1,2:4,2:4]+=1.2
    w=run(context(moved,g,geo),graph(a,loc,b)).data.dataset
    delta=float((w[VAR]-z[VAR]).values[gaps[0],0,0]);assert delta==pytest.approx(1.2 if recovery==DAILY_FFILL else .6)
    # Survey geometry (including source identity) is required; its values are not used.
    g2=g.copy(deep=True);g2[VAR].values[:]+=130
    same=run(context(d,g2,geo),graph(a,loc,b)).data.dataset
    np.testing.assert_array_equal(same[VAR],z[VAR])
    for bad,msg in [(g.assign_coords(lon=g.lon+.04),"site|centre"),(g.assign_attrs(source_id=d.attrs["source_id"]),"independent")]:
        with pytest.raises(ValueError,match="(?i)"+msg):
            run(context(d,bad,geo),graph(a,loc,b))
    bad=d.copy(deep=True);bad.time_bounds.values[10,1]+=np.timedelta64(1,"h")
    with pytest.raises(ValueError,match="(?i)bounds|interval"):
        run(context(bad,g,geo),graph(a,loc,b))
    with pytest.raises(ValueError,match="actual live"):
        run(replace(q,sources=(wrap(read_artifact(z,VAR)),)),graph(("loc",LOCATE,["source:0"],loc[3]),b))
    saved=read_artifact(z,VAR)
    np.testing.assert_array_equal(saved.time_bounds,d.time_bounds);np.testing.assert_array_equal(saved[VAR],z[VAR])
    emit(i,alt=alt,entry="registered",A_only_at_new_B_days=delta,B_fills=len(gaps),unchanged_location_values_unused=True,NetCDF=True)
    files=[("a-model.nc",d,VAR),("b-grid.nc",grid_file(geo),"target_mesh"),("c-surveyed-location.nc",g,VAR)]
    scan,row=station_desktop(tmp_path/"daily",files,("a",method,[files[0][0]],{}),("b",recovery,["a"],{}),selected=[files[0][0]])
    y,r=reopen_desktop(scan,row)
    np.testing.assert_allclose(y[VAR],z[VAR],rtol=0,atol=1e-9)
    assert r["output_read_back"]
    emit(i,alt=alt,entry="ordinary_desktop",NetCDF=True)

RES="fusion.residual"
SEM="temporal.semantic"
KNN="baseline.temporal_calendar_knn"


def desktop_residual_development(scan,row,algorithm):
    from ecodata.desktop.field_workflows import verify,selected_result

    verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    assert row["execution_release"]["status"]=="training_only"
    trial=next(t for t in row["field_trials"] if t["status"]=="PASS")
    assert trial["phase"]=="development" and trial["output_read_back"]
    proof=[step for step in trial["trace"] if step["operation"]==algorithm]
    assert len(proof)==1
    ru=proof[0]["outputs"]["field"]["metadata"]["report"]
    assert not ru.get("phase_preserved_actual_parent"),ru
    lock=scan["_workflow_sample_locks"][(row["task"],row["scope"]["variable"])]
    with pytest.raises(ValueError,match="观测不能作为正式验收"):
        selected_result(scan,row)
    assert scan["_workflow_sample_locks"][(row["task"],row["scope"]["variable"])].signature==lock.signature
    assert lock.signature not in scan.get("_workflow_acceptance_started",set())
    return ru


def residual_input(alt,step,*,station_gap=False):
    from test_batch027_affine_and_eqm_physical_routes import physical_grid,VAR as T
    from test_batch044_residual_cubic_original_hour import gauges
    t=pd.date_range("2025-10-17" if alt else "2025-03-20",freq=f"{step}h",periods=18*24//step)
    d=physical_grid(t[0],len(t),instantaneous=True).assign_coords(time=t)
    d=d.assign_coords(lat=d.lat+.34*alt,lon=d.lon+.18*alt)
    d.attrs.update(source_id=f"native independent residual model scenario {alt} {step}",source_role="forecast")
    d.time.attrs.update(time_basis="UTC",timezone="UTC")
    for axis in ("lat","lon"):
        a=d[axis].values
        q=(a[1]-a[0])/2
        d[axis+"_bounds"]=((axis,"edge"),np.column_stack((a-q,a+q)))
        d[axis].attrs["bounds"]=axis+"_bounds"
    if station_gap:
        holes=[13,51,127,208,314] if not alt else [9,51,144,219,347]
        d[T].values[holes,2,2]=np.nan
    measured=gauges(d)
    measured.attrs.update(ecodata_resource_provenance="measured",ecodata_resource_role="observations",
                          ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=T)
    return d,measured,gauges,T


@pytest.mark.parametrize("alt",[False,True])
def test_live_real_multiple_residual_epochs_interpolated_and_no_single_plane_clock(tmp_path,alt):
    d,m,_,v=residual_input(alt,3 if alt else 2)
    a=("a",RES,["source:0","source:1"],{}); b=("b",SEM,["a"],dict(target_time_frequency="1h"))
    c=AlgorithmContext((wrap(d),wrap(m)),v,"continuous")
    p=run(c,graph(a)).data.dataset
    z=run(c,graph(a,b)).data.dataset
    t=pd.date_range(d.time.values[0],d.time.values[-1],freq="h")
    oracle=p[v].interp(time=t)
    np.testing.assert_allclose(z[v],oracle,rtol=0,atol=1e-9)
    assert z[v].attrs.get("temporal_semantics")=="instantaneous" and z[v].attrs.get("source_role")=="model_estimate"
    assert "time_bounds" not in z and z.time.attrs["time_basis"]=="UTC"
    new=~np.isin(z.time.values,d.time.values)
    assert new.sum()>100
    altered=d.copy(deep=True);altered[v].values[7,2,2]+=1.44
    aa=run(replace(c,sources=(wrap(altered),wrap(m))),graph(a,b)).data.dataset
    an=float(abs(aa[v]-z[v]).isel(time=new).max());assert an>.6
    gauges=m.copy(deep=True);gauges["value"].values[:]+=.57
    zz=run(replace(c,sources=(wrap(d),wrap(gauges))),graph(a,b)).data.dataset
    np.testing.assert_allclose((zz[v]-z[v]).isel(time=new),.57,rtol=0,atol=1e-8)
    with pytest.raises(ValueError,match="(?i)requires a time dimension"):
        run(replace(c,sources=(wrap(d.isel(time=0)),wrap(m))),graph(a,b))
    time=m.time.values.copy()+np.timedelta64(13,"m")
    moved=m.assign(time=(m.time.dims,time))
    with pytest.raises(ValueError,match="(?i)every actual upstream grid instant"):
        run(replace(c,sources=(wrap(d),wrap(moved))),graph(a,b))
    q=d.copy(deep=True);q.time.attrs["time_basis"]="LOCAL"
    with pytest.raises((ValueError,ValidationError),match="(?i)UTC|time_basis"):
        run(replace(c,sources=(wrap(q),wrap(m))),graph(a,b))
    saved=read_artifact(z,v)
    np.testing.assert_array_equal(saved.time,t)
    for x in ("lat","lon"):
        np.testing.assert_array_equal(saved[x+"_bounds"],d[x+"_bounds"])
    np.testing.assert_array_equal(saved[v],z[v])
    emit("09-073",alt=alt,entry="registered",A_only_at_new_B_instants=an,A_current_measured_only=.57,new_B_instants=int(new.sum()),NetCDF=True)
    files=[("a-native-background.nc",d,v),("b-real-current-gauges.nc",m,"value")]
    sc,row=station_desktop(tmp_path/"res-sem",files,("a",RES,[files[0][0]],{}),b,selected=[files[0][0]])
    proof=desktop_residual_development(sc,row,SEM)
    assert proof["new_modeled_UTC_instants"]>0
    emit("09-073",alt=alt,entry="ordinary_desktop_development_only",NetCDF=True,formal_selection_blocked=True)


@pytest.mark.parametrize("alt",[False,True])
def test_residual_site_prior_only_fills_genuine_missing_utc_hours(tmp_path,alt):
    from test_remediation50_cycle007_series import hourly,T as STATION_V
    d,m,_gauges,v=residual_input(alt,1,station_gap=True)
    starts=pd.date_range("2024-01-17" if alt else "2023-07-18",periods=40*24,freq="h")
    prior=hourly(starts,280.1+.63*np.sin(np.arange(len(starts))/24.)+.45*np.cos(starts.hour.to_numpy()*.32),alt=alt,measured=True)
    prior=prior.rename({STATION_V:v}).assign_coords(lat=d.lat.values[2],lon=d.lon.values[2]).drop_vars("time_bounds")
    prior.time.attrs.pop("bounds",None)
    prior[v].attrs.update(physical_definition=d[v].attrs["physical_definition"],temporal_semantics="instantaneous",source_role="measured")
    prior.attrs.update(source_id=f"independent much earlier thermometer at the real survey site {alt}",
                       ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=v)
    a=("a",RES,["source:0","source:1"],{});loc=("loc",LOCATE,["a"],dict(series_kind="hourly"))
    b=("b",KNN,["loc"],{})
    def ctx(model=d,history=prior):
        return AlgorithmContext((wrap(model),wrap(m)),v,"continuous",parameters=dict(allow_training=True,
                     verified_station_target=station_target_from_dataset(prior,v),prior_resources={"training_reference":history}))
    c=ctx()
    orig=run(c,graph(a,loc)).data.dataset
    z=run(c,graph(a,loc,b)).data.dataset
    holes=np.isnan(d[v].values[:,2,2]); assert holes.sum()==5
    np.testing.assert_array_equal(z[v].values[~holes],orig[v].values[~holes])
    np.testing.assert_array_equal(z[z[v].attrs["recovery_mask"]].values.astype(bool),holes)
    assert z[v].notnull().all() and z[v].attrs["source_role"]=="model_estimate"
    changed=d.copy(deep=True);changed[v].values[17,2,2]+=.61
    A=run(ctx(changed),graph(a,loc,b)).data.dataset
    assert float((A[v]-z[v]).values[17])==pytest.approx(.61)
    np.testing.assert_array_equal(A[v].values[holes],z[v].values[holes])
    measured=prior.copy(deep=True);measured[v].values[:]+=.53
    B=run(ctx(history=measured),graph(a,loc,b)).data.dataset
    np.testing.assert_allclose((B[v]-z[v]).values[holes],.53,rtol=0,atol=1e-9)
    np.testing.assert_array_equal(B[v].values[~holes],z[v].values[~holes])
    for old,msg in [(prior.assign_attrs(source_id=m.attrs["source_id"]),"earlier|separate"),
                    (prior.assign_coords(lon=prior.lon+.04),"station|location"),
                    (prior.assign_attrs(split="holdout"),"held|protected|train")]:
        with pytest.raises(ValueError,match="(?i)"+msg):
            run(ctx(history=old),graph(a,loc,b))
    saved=read_artifact(z,v)
    np.testing.assert_array_equal(saved[v],z[v]);np.testing.assert_array_equal(saved.time,d.time)
    emit("09-071",alt=alt,entry="registered",A_only_retained=.61,A_only_B_new=0.,B_older_measurement_only=.53,B_fills=int(holes.sum()),NetCDF=True)
    files=[("a-native-background.nc",d,v),("b-real-current-gauges.nc",m,"value"),("c-independent-early-thermometer.nc",prior,v)]
    sc,row=station_desktop(tmp_path/"res-knn",files,("a",RES,[files[0][0]],{}),("b",KNN,["a"],{}),selected=[files[0][0]])
    proof=desktop_residual_development(sc,row,KNN)
    assert proof["filled"]>0
    emit("09-071",alt=alt,entry="ordinary_desktop_development_only",NetCDF=True,formal_selection_blocked=True)

SCALING="bias.xsdba_scaling"
DYNAMIC="bias.dynamic_regime"


@pytest.mark.parametrize("alt",[False,True])
@pytest.mark.parametrize(("i","method"),[("09-076",SCALING),("09-096",DYNAMIC)])
def test_two_real_prior_corrections_are_alternatives_not_a_second_fit(i,method,alt):
    from hashlib import sha256
    from test_remediation50_cycle004_history_control import histories,VAR as V

    c,d,old,held,clock,hsh=histories(alt,method==DYNAMIC)
    observed=c.parameters["training_reference"]
    assert len(observed.time)==730 and np.array_equal(old.time,observed.time)
    ratios=(observed.groupby("time.month").sum()/old[V].groupby("time.month").sum())
    if ratios.shape[1:]==(1,1):
        ratios=ratios.squeeze(("lat","lon"),drop=True)
    st=xr.Dataset({"monthly_ratio":ratios},attrs=dict(calibration_source_id=d.attrs["source_id"],
                    training_end=str(old.time_bounds.values[-1,1]),replay_grid_support="exact_post_transform"))
    cc=replace(c,parameters={**c.parameters,"fitted_state":st})
    a=("a",method,["source:0"],{}); b=("b",MONTHLY,["source:0"],{})
    x=run(cc,graph(a)).data.dataset
    y=run(cc,graph(b)).data.dataset
    assert np.isfinite(x[V]).all() and np.isfinite(y[V]).all()
    want=d[V]*st.monthly_ratio.sel(month=d.time.dt.month)
    np.testing.assert_allclose(y[V],want,rtol=0,atol=1e-9)
    v1,v2=[float(abs(t[V]-d[V]).max()) for t in (x,y)]
    assert min(v1,v2)>.2
    for t in (x,y):np.testing.assert_array_equal(read_artifact(t,V)[V],t[V])
    path=("b",MONTHLY,["a"],{})
    with pytest.raises(ValueError,match="(?i)second bias correction|already calibrated"):
        run(cc,graph(a,path))
    u=("unit","units.harmonize",["a"],dict(target_unit="mm/day"))
    with pytest.raises(ValueError,match="(?i)second bias correction|already calibrated"):
        run(cc,graph(a,u,("b",MONTHLY,["unit"],{})))
    with pytest.raises(ValueError,match="(?i)second bias correction|already calibrated"):
        run(replace(cc,sources=(wrap(read_artifact(x,V)),)),graph(b))
    np.testing.assert_array_equal(held.time,clock)
    assert sha256(held[V].values.tobytes()).hexdigest()==hsh
    emit(i,alt=alt,entry="registered_separate_positive_controls_and_guards",A_independent_change=v1,
         B_independent_change=v2,months=12,earlier_days=len(old.time),held_unchanged=True,NetCDF=True)

IDW="fusion.idw"
K3="station.pykrige_universal3d"
FALLBACK="fusion.series_missing_fallback"


def snapshot_fallback(alt,method):
    from test_remediation001_measured_and_vertical_routing import real3d
    from ecodata.io.structures import table_dataset
    cx,d,o,_a,_b=real3d(int(alt))
    v="temp"
    p=cx.parameters["target_grid"]
    y,x=list(p.lat.values),list(p.lon.values)
    z=list(cx.parameters["target_z"]) if method==K3 else None
    if method==IDW:
        o=o.iloc[18:27].drop(columns=["z","elevation_unit"]).copy(deep=True)
        d=d.isel(z=0,drop=True).copy(deep=True)
        d.attrs.pop("vertical_datum",None)
    d.attrs.update(source_id=f"independent actual original query geometry {method} {alt}")
    d[v].attrs.update(physical_definition="Same colocated instantaneous air temperature in absolute kelvin")
    o["source_role"]="measured"
    o["time"]=o["time"].map(lambda t:pd.Timestamp(t).isoformat()+"Z")
    o.attrs.update(source_id=f"independent contemporaneous measured network {method} {alt}")
    dims=("z","lat","lon") if z is not None else ("lat","lon")
    coords=dict(lat=y,lon=x,time=d.time)
    if z is not None: coords["z"]=xr.DataArray(z,dims="z",attrs=d.z.attrs)
    grid=np.indices(tuple(len(coords[k]) for k in dims),dtype=float)
    values=285.9+.53*grid[-2]+.44*grid[-1]
    if z is not None:values+=.32*grid[0]
    primary=xr.Dataset({v:(dims,values,{**d[v].attrs,"source_role":"forecast",
                           "spatial_semantics":"point_estimate" if z is not None else "grid_estimate"})},
                coords=coords,attrs={**d.attrs,"source_role":"forecast",
                                    "source_id":f"independent raw model with real native outages {method} {alt}",
                                    "ecodata_resource_role":"modeled_fallback_primary","ecodata_resource_for":d.attrs["source_id"],
                                    "ecodata_resource_provenance":"model_estimate","ecodata_resource_variable":v,"split":"train"})
    ix=(1,1,2) if z is not None else (1,2)
    second=(0,2,1) if z is not None else (2,1)
    primary[v].values[ix]=np.nan;primary[v].values[second]=np.nan
    d.time.attrs.update(time_basis="UTC",timezone="UTC")
    primary.time.attrs.update(time_basis="UTC",timezone="UTC")
    base=AlgorithmContext((wrap(d),wrap(primary)),v,"continuous",tuple(y),tuple(x),observations=o,
                parameters=dict(observation_crs="EPSG:4326",observation_time_basis="UTC",**(
                    dict(target_grid=p,target_z=z,vertical_unit="m") if z is not None else {})),
                model_constraints={"unit":"K"})
    raw=table_dataset(o,crs="EPSG:4326")
    raw.attrs.update(o.attrs,ecodata_resource_role="observations",ecodata_resource_provenance="measured",
                     ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=v,split="train")
    return base,d,primary,raw,(ix,second),v


@pytest.mark.parametrize("alt",[False,True])
@pytest.mark.parametrize(("i","method"),[("09-080",K3),("10-013",IDW)])
def test_qualified_interpolation_donates_exact_missing_cells_not_a_surface_broadcast(tmp_path,i,method,alt):
    c,d,primary,raw,idx,v=snapshot_fallback(alt,method)
    a=("a",method,["source:0"],{}); b=("b",FALLBACK,["source:1","a"],dict(primary_index=0))
    A=run(c,graph(a)).data.dataset
    assert np.isfinite(A[v]).all() and A.time.values==d.time.values
    out=run(c,graph(a,b)).data.dataset
    holes=np.isnan(primary[v].values)
    np.testing.assert_array_equal(out[out[v].attrs["modeled_fallback_mask"]].values.astype(bool),holes)
    np.testing.assert_array_equal(out[v],np.where(holes,A[v],primary[v]))
    changed=c.observations.copy(deep=True);changed["value"]+=.79
    only_a=run(replace(c,observations=changed),graph(a,b)).data.dataset
    np.testing.assert_allclose((only_a[v]-out[v]).values[holes],.79,rtol=0,atol=1e-8)
    np.testing.assert_array_equal(only_a[v].values[~holes],out[v].values[~holes])
    primary2=primary.copy(deep=True);primary2[v].values[(0,)*primary[v].ndim]+=.64
    only_b=run(replace(c,sources=(wrap(d),wrap(primary2))),graph(a,b)).data.dataset
    np.testing.assert_array_equal(only_b[v].values[holes],out[v].values[holes])
    assert float((only_b[v]-out[v]).values[(0,)*primary[v].ndim])==pytest.approx(.64)
    # Incorrect coverage was the original failure, not a reason to broadcast.
    bad=primary.isel(z=0,drop=True) if method==K3 else primary.expand_dims(member=[0])
    with pytest.raises(ValueError,match="(?i)incompatible named axes|native shape"):
        run(replace(c,sources=(wrap(d),wrap(bad))),graph(a,b))
    wrong=primary.assign_coords(time=primary.time+np.timedelta64(13,"m"))
    with pytest.raises(ValueError,match="(?i)same actual.*time|verified UTC"):
        run(replace(c,sources=(wrap(d),wrap(wrong))),graph(a,b))
    with pytest.raises(ValueError,match="primary snapshot already has all") as skip:
        run(c,graph(a,("b",FALLBACK,["a","source:1"],dict(primary_index=0))))
    assert skip.value.details["kind"]=="no_new_information" and not skip.value.details["no_operation"]["executed"]
    for faulty in (primary.assign_attrs(split="holdout"),primary.assign_attrs(source_id=d.attrs["source_id"])):
        with pytest.raises(ValueError,match="(?i)independent|held|protected"):
            run(replace(c,sources=(wrap(d),wrap(faulty))),graph(a,b))
    q=read_artifact(out,v)
    np.testing.assert_array_equal(q[v],out[v]);np.testing.assert_array_equal(q.time,d.time)
    if method==K3:
        np.testing.assert_array_equal(q.z,primary.z);assert q.z.attrs["vertical_datum"]==primary.z.attrs["vertical_datum"]
        bad=primary.copy(deep=True);bad.z.attrs["vertical_datum"]="unknown local vertical datum"
        with pytest.raises(ValueError,match="same real metre levels and vertical datum"):
            run(replace(c,sources=(wrap(d),wrap(bad))),graph(a,b))
    else:
        bad=primary.copy(deep=True);bad[v].attrs["physical_definition"]="Different temperature height"
        with pytest.raises(ValueError,match="same physical definition"):
            run(replace(c,sources=(wrap(d),wrap(bad))),graph(a,b))
    emit(i,alt=alt,entry="registered_modeled_donor",A_only_at_B_new=.79,independent_primary_only_preserved=.64,
         actual_B_filled=int(holes.sum()),A_as_primary_typed_skip=True,NetCDF=True)
    files=[("a-native-model-geometry.nc",d,v),("b-independent-original-primary.nc",primary,v),
           ("c-current-measured-snapshot.nc",raw,"value")]
    sc,row=station_desktop(tmp_path/"fallback",files,("a",method,[files[0][0]],{}),("b",FALLBACK,["a"],{}),selected=[files[0][0]])
    actual,report=reopen_desktop(sc,row)
    np.testing.assert_allclose(actual[v],out[v],rtol=0,atol=1e-8);assert report["output_read_back"]
    emit(i,alt=alt,entry="ordinary_desktop",NetCDF=True)
