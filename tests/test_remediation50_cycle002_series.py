"""Exact second cycle series handoffs, scoped to truthful original clocks and roles."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.interpolate import PchipInterpolator

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.resource_preparation import prepare
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.core.exceptions import ValidationError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_remediation50_cycle001_series import affine_fixture,readback,A_DAILY,B_AFFINE,T,FALLBACK
from test_workflow_station_grid_pairs import _write,_out
from test_workflow_station_series import dataset,algorithm_context,VAR
from test_batch027_affine_and_eqm_physical_routes import physical_grid,VAR as TEMP

def bundle(ds):
    return EcoDataBundle(ds)
def source(c,*ds):
    return replace(c,sources=tuple(map(bundle,ds)))
def info(case,**properties):
    print("REM50SERIES "+json.dumps(dict(original_id=case,**properties),sort_keys=True))

GRID_POINTS="bridge.grid_to_points"
@pytest.mark.parametrize('kind',[0,1])
def test_02_063_sampled_model_fills_actual_collocated_point_only(kind):
    raw=physical_grid(["2025-07-13T09","2025-08-28T17"][kind],5+kind,instantaneous=True)
    y=[30.16+kind*.07,30.77,31.41,31.74];x=[110.22,110.91+kind*.05,111.32,111.70]
    survey=xr.Dataset(coords=dict(lat=("point",y),lon=("point",x)),
                      attrs=dict(crs="EPSG:4326",source_id="actual surveyed four point coordinates",source_role="target_geometry"))
    a=("a",GRID_POINTS,["source:0","source:1"],dict(method="linear"))
    b=("b",FALLBACK,["source:2","a"],dict(primary_index=0))
    c=AlgorithmContext((bundle(raw),bundle(survey)),TEMP,"continuous")
    sampled=run(c,graph(a)).data.dataset
    primary=sampled.copy(deep=True).assign_attrs(source_id="independent surveyed-site model",source_role="forecast")
    primary[TEMP].values[:]=278.9+.21*np.arange(raw.sizes["time"])[:,None]+.26*np.arange(len(y))[None,:]
    gaps=([0,3],[1,2]);primary[TEMP].values[gaps]=np.nan
    # Preserve the actual sites and time, but estimate them independently.
    expect=raw[TEMP].interp(lat=xr.DataArray(y,dims="point"),lon=xr.DataArray(x,dims="point"))
    joined=run(source(c,raw,survey,primary),graph(a,b)).data.dataset
    np.testing.assert_allclose(joined[TEMP],np.where(np.isfinite(primary[TEMP]),primary[TEMP],expect),rtol=0,atol=1e-10)
    moved=raw.copy(deep=True);moved[TEMP].values[0]+=.81
    changed=run(source(c,moved,survey,primary),graph(a,b)).data.dataset[TEMP]-joined[TEMP]
    assert np.argwhere(abs(changed.values)>1e-9).tolist()==[[0,1]]
    np.testing.assert_allclose(changed.values[0,1],.81,rtol=0,atol=1e-10)
    independent=primary.copy(deep=True);independent[TEMP].values[1,1]+=.72
    revised=run(source(c,raw,survey,independent),graph(a,b)).data.dataset[TEMP]-joined[TEMP]
    assert np.argwhere(abs(revised.values)>1e-9).tolist()==[[1,1]]
    # Same integer point labels but different physical sites used to bypass xarray's label-only alignment.
    for invalid,expected in [(primary.assign_coords(lon=('point',np.array(x)+.09)),"(?i)physical point|coordinates"),
        (primary.assign({TEMP:primary[TEMP].assign_attrs(units="degC")}),"(?i)unit"),
        (primary.assign_attrs(time_basis="LOCAL"),"(?i)actual.*time|UTC"),
        (primary.assign_coords(time=primary.time.values+np.timedelta64(19,'m')),"(?i)actual.*time|coordinates|match"),
        (primary.assign_attrs(source_role='measured'),"(?i)modeled|measure"),
        (primary.assign_attrs(split='holdout'),"(?i)held|protected|evaluation"),
        (primary.assign_attrs(source_id=raw.attrs['source_id'].upper()),"(?i)independent|distinct")]:
        with pytest.raises(ValueError,match=expected):
            run(source(c,raw,survey,invalid),graph(a,b))
    readback(joined,TEMP)
    info("02-063",variant=kind,actual_A_donor_delta=float(changed.values[0,1]),independent_B_primary_delta=float(revised.values[1,1]),
         filled_count=2,physical_points=len(y),wrong_geometry_rejected=True,netcdf=True)

@pytest.mark.parametrize('kind',[0,1])
def test_02_086_exact_utc_selection_then_actual_linear_fill(kind):
    raw=physical_grid(["2025-02-06T13","2025-04-17T04"][kind],12+kind,instantaneous=True)
    from test_batch041_root_verified_calendar_and_nearest import genuine_spatial_bounds
    raw=genuine_spatial_bounds(raw)
    raw[TEMP].attrs.update(spatial_semantics="cell_mean",physical_definition="native instantaneous area-mean air temperature")
    z=raw.time.values;sel=np.arange(1,10+kind);gap=4+kind
    raw[TEMP].values[gap,2,3]=np.nan
    bounds=z[sel]
    a=("a","bridge.select_time",["source:0"],dict(timestamps=list(map(str,bounds))))
    b=("b","baseline.temporal_linear",["a"],{})
    c=AlgorithmContext((bundle(raw),),TEMP,"continuous",tuple(raw.lat.values),tuple(raw.lon.values),model_constraints={"unit":"K"})
    result=run(c,graph(a,b));out=result.data.dataset
    recorded=next(x["outputs"]["field"]["metadata"]["report"] for x in result.report["trace"] if x["operation"]==b[1])
    assert recorded["actual_exact_original_hourly_subset"] is True
    np.testing.assert_array_equal(out.time,bounds)
    for axis in ("lat","lon"):
        np.testing.assert_array_equal(out[axis+"_bounds"],raw[axis+"_bounds"])
    expected=raw[TEMP].values[sel].copy()
    d=gap-1
    expected[d,2,3]=(expected[d-1,2,3]+expected[d+1,2,3])/2
    np.testing.assert_allclose(out[TEMP],expected,rtol=0,atol=1e-10)
    pert=raw.copy(deep=True);pert[TEMP].values[gap-1,2,3]+=1.2;pert[TEMP].values[0]+=500.
    shifted=run(source(c,pert),graph(a,b)).data.dataset[TEMP]-out[TEMP]
    np.testing.assert_allclose(shifted.values[d,2,3],.6,rtol=0,atol=1e-10)
    assert np.argwhere(abs(shifted.values)>1e-9).tolist()==[[d-1,2,3],[d,2,3]]
    bad=("a",a[1],a[2],dict(timestamps=[str(bounds[0]+np.timedelta64(9,"m")),*list(map(str,bounds[1:]))]))
    with pytest.raises(ValueError,match="(?i)time|source|actual|exact"):
        run(c,graph(bad,b))
    irregular=("a",a[1],a[2],dict(timestamps=list(map(str,np.delete(bounds,2)))))
    with pytest.raises(ValueError,match="(?i)regular unique.*UTC"):
        run(c,graph(irregular,b))
    marks=np.asarray(["train"]*len(raw.time),dtype=object);marks[gap-1]="holdout"
    for unsafe, match in [(raw.assign_attrs(split="holdout"),"(?i)locked|held|evaluation|protected"),
                          (raw.assign(partition=("time",marks)),"(?i)locked|held|evaluation|protected"),
                          (raw.assign({TEMP:raw[TEMP].assign_attrs(spatial_semantics="grid_estimate")}),"(?i)cell means")]:
        with pytest.raises(ValueError,match=match):
            run(source(c,unsafe),graph(a,b))
    readback(out,TEMP)
    info("02-086",variant=kind,selected_native_labels=len(bounds),filled_actual_gap=float(expected[d,2,3]),
         change_only_A=float(shifted.values[d,2,3]),unselected_outside_inert=True,netcdf=True)

@pytest.mark.parametrize('kind',[0,1])
def test_03_008_ratio_then_real_remaining_measured_fallback(tmp_path,kind):
    from ecodata.desktop.field_workflows import verify
    from ecodata.desktop.recommendations import make_field_workflow_protocol,field_workflow_option
    from ecodata.desktop.scan import Scanner

    first,second=((9,43),(14,38))[kind]
    started=["2001-01-01","2004-02-04"][kind];old=["1999-01-01","2000-01-01"][kind]
    site="same-gauge-geographical-station"
    def trial(folder,a_shift=0.,b_shift=0.,wrong=None):
        folder.mkdir()
        model=_write(folder,"model.nc","native-model",started,78,holes=(second,))
        if a_shift:
            model.precip.values[first,1,1]+=a_shift;model.to_netcdf(folder/"model.nc")
        _write(folder,"model-history.nc","native-model",old,365+kind,role="historical_simulation",link="native-model")
        g=_write(folder,"gauge.nc",site,started,78,station=True,station_id=site,
                   role="observations",link="native-model",factor=2.7,holes=(first,second))
        historic=_write(folder,"gauge-history.nc",site,old,365+kind,station=True,station_id=site,
                       role="training_reference",link=site,factor=2.4)
        backup=_write(folder,"auxiliary.nc","separate-actual-instrument",started,78,station=True,
                      station_id="wrong-real-place" if wrong=="site" else site,factor=1.5,
                      bad_role="simulation" if wrong=="modeled" else None)
        backup.attrs["entity_id"]=backup.attrs["station_id"]
        if wrong=="held":backup.attrs.update(split="holdout")
        backup.precip.values[second,0,0]+=b_shift;backup.to_netcdf(folder/"auxiliary.nc")
        scan,_=Scanner().scan(folder)
        ids={r["name"]:next(f"D{i}.F{j}" for j,f in enumerate(r["fields"],1) if f["name"]=="precip")
             for i,r in enumerate(scan["rows"],1)}
        nodes=graph(("a","fusion.station_grid_ratio",[ids["model.nc"]],dict(sampling=("nearest","bilinear")[kind])),
                    ("b",FALLBACK,["a",ids["auxiliary.nc"]],dict(primary_index=0)))
        proto=make_field_workflow_protocol(scan,{"fields":list(ids.values())},{},{})
        try:
            row=field_workflow_option(dict(graph=nodes),dict(id=f"two-independent-actual-sites-{kind}",field_workflow_protocol=proto))
        except ValueError as e:
            if wrong:return str(e)
            raise
        verify(scan,[row])
        if wrong:
            assert not row["field_trial_passed"]
            return row["field_trials"][-1]["failure"]["reason"]
        assert row["field_trial_passed"],row["field_trials"]
        out,rep=_out(scan,row,verified=True)
        assert rep["output_read_back"]
        np.testing.assert_array_equal(out.time_bounds,g.time_bounds)
        np.testing.assert_array_equal(np.flatnonzero(out.precip__recovered.values[:,0,0]),[first])
        np.testing.assert_array_equal(np.flatnonzero(out.precip__fallback_observed.values[:,0,0]),[second])
        y=g.precip.values[:,0,0].copy()
        y[first]=model.precip.values[first,1,1]*2.4;y[second]=backup.precip.values[second,0,0]
        np.testing.assert_allclose(out.precip.values[:,0,0],y,rtol=0,atol=1e-9)
        return out.precip.values[:,0,0]
    baseline=trial(tmp_path/"both")
    aa=trial(tmp_path/"only-A",a_shift=.6)-baseline
    bb=trial(tmp_path/"only-B",b_shift=.8)-baseline
    np.testing.assert_allclose([aa[first],bb[second]],[1.44,.8],rtol=0,atol=1e-9)
    assert np.flatnonzero(abs(aa)>1e-9).tolist()==[first] and np.flatnonzero(abs(bb)>1e-9).tolist()==[second]
    if not kind:
        for bogus,reason in [("site","(?i)same station|different"),("modeled","(?i)measured|provenance"),("held","(?i)holdout|protect|reserved")]:
            import re
            assert re.search(reason,trial(tmp_path/bogus,wrong=bogus))
    info("03-008",variant=kind,first_model_gap=first,independent_gauge_gap=second,
         only_A=float(aa[first]),only_B=float(bb[second]),ordinary_desktop_trial=True,netcdf=True)

PCHIP="raster_task.pchip"
MEDIAN="spatial.xarray_median"
def make_affine(method,kind):
    raw,_,cal,tab=affine_fixture(kind)
    raw=raw.drop_vars("uncertainty");raw[T].attrs.pop("uncertainty_variable")
    if method==PCHIP:
        y=np.linspace(raw.lat.min().item()+.018,raw.lat.max().item()-.017,7)
        x=np.linspace(raw.lon.min().item()+.018,raw.lon.max().item()-.017,8)
    else:
        y=raw.lat.values.reshape(3,2).mean(1)
        x=raw.lon.values.reshape(3,2).mean(1)
    target=xr.Dataset(coords=dict(lat=y,lon=x,time=xr.DataArray(raw.time.values,attrs={"time_basis":"UTC"})),
                      attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="separate definitive model sample geometry"))
    c=AlgorithmContext((bundle(raw),),T,"continuous",tuple(y),tuple(x),
        parameters=dict(target_grid=target,calibration_observations=cal,observation_crs="EPSG:4326"),model_constraints={"unit":"K"})
    return c,raw,cal,tab,target

@pytest.mark.parametrize(("ident","method"),[("03-010",PCHIP),("03-020",MEDIAN)])
@pytest.mark.parametrize("kind",[0,1])
def test_actual_spatial_background_plus_independent_same_utc_affine(ident,method,kind):
    c,d,cal,tab,target=make_affine(method,kind)
    a=("a",method,["source:0"],{});b=("b",B_AFFINE,["a"],{})
    gathered=run(c,graph(a)).data.dataset
    out=run(c,graph(a,b)).data.dataset
    y,x=target.lat.values,target.lon.values
    if method==MEDIAN:
        invalid=target.assign_coords(time=target.time+np.timedelta64(17,"m"))
        invalid.time.attrs["time_basis"]="UTC"
        with pytest.raises(ValueError,match="(?i)scalar UTC"):
            run(replace(c,parameters={**c.parameters,"target_grid":invalid}),graph(a,b))
        still=run(replace(c,parameters={**c.parameters,"target_grid":target.drop_vars("time")}),graph(a,b)).data.dataset
        np.testing.assert_array_equal(out[T],still[T])
    if method==PCHIP:
        expected=PchipInterpolator(d.lon,PchipInterpolator(d.lat,d[T].values,axis=0)(y),axis=1)(x)
    else:
        expected=np.median(d[T].values.reshape(3,2,3,2),axis=(1,3))
        assert gathered[T].attrs["spatial_statistic"]=="sample_median"
    np.testing.assert_allclose(gathered[T],expected,rtol=0,atol=1e-9)
    measured_support=gathered[T].interp(lat=xr.DataArray(tab.latitude.values,dims="station"),lon=xr.DataArray(tab.longitude.values,dims="station"))
    slope,intercept=np.polyfit(measured_support,tab.value,1)
    np.testing.assert_allclose(out[T],gathered[T]*slope+intercept,rtol=0,atol=1e-9)
    assert out.time.values==d.time.values and out.time.ndim==0
    before=d.copy(deep=True);before[T].values[1:3,2:4]+=1.17
    shifted=run(source(c,before),graph(a,b)).data.dataset
    aa=float(abs(shifted[T]-out[T]).max());assert aa>.05
    other=cal.copy(deep=True);other["value"].values[:]+=.55
    def true_b(raw):
        return run(replace(c,parameters={**c.parameters,"calibration_observations":raw}),graph(a,b)).data.dataset
    np.testing.assert_allclose(true_b(other)[T]-out[T],.55,rtol=0,atol=1e-8)
    bad_clock=cal.copy(deep=True);bad_clock["time"].values[:]=[pd.Timestamp(d.time.values+np.timedelta64(13,"m")).isoformat()+"Z"]*len(tab)
    with pytest.raises(ValueError,match="(?i)time|UTC"):
        true_b(bad_clock)
    held=cal.copy(deep=True).assign(split=cal.split.astype(object));held["split"].values[-1]="holdout"
    changed=held.copy(deep=True);changed["value"].values[-1]+=10_000.
    xr.testing.assert_identical(true_b(changed)[T],true_b(held)[T])
    readback(out,T)
    info(ident,variant=kind,A_only=aa,B_only=.55,utc=str(out.time.values),new_grid=list(out[T].shape),holdout_inert=True,netcdf=True)

@pytest.mark.parametrize('kind',[0,1])
def test_03_019_double_prior_never_layers_two_distinct_bias_fits(kind):
    app=dataset("D",32,daily=True,station=True,earliest=["2025-02-02","2025-08-21"][kind])
    old=dataset("D",365+kind,daily=True,station=True,earliest=["2022-01-01","2020-01-01"][kind],split="train")
    gauge=dataset("D",365+kind,daily=True,station=True,measured=True,earliest=["2022-01-01","2020-01-01"][kind],split="train")
    factor=.99+.042*gauge.time.dt.month.values
    gauge[VAR].values[:]=old[VAR].values*factor[:,None,None]
    for d in (app,old,gauge):d.time.encoding["units"]=d.time_bounds.encoding["units"]="days since 2000-01-01"
    pri=dict(training_reference=gauge,historical_simulation=old)
    c=algorithm_context(app,allow_training=True,prior_resources=pri)
    c=prepare(c,pri,None,dict(task="temporal"),input_variable=VAR)
    a=("a",A_DAILY,["source:0"],{})
    b=("b","bias.prior_series_monthly_ratio",["a"],{})
    aa=run(c,graph(a)).data.dataset
    standalone=run(c,graph((b[0],b[1],["source:0"],{}))).data.dataset
    assert np.isfinite(aa[VAR]).all() and np.isfinite(standalone[VAR]).all()
    assert float(abs(aa[VAR]-standalone[VAR]).max())>.1
    locked=dataset("D",32,daily=True,station=True,measured=True,earliest=pd.Timestamp(app.time.values[0]),split="holdout")
    locked=locked.assign_attrs(source_id="independent application gauge, held from both fits",source_role="independent_validation")
    locked.time.encoding["units"]=locked.time_bounds.encoding["units"]="days since 2000-01-01"
    # These same independently held labels do not enter the above fits. A
    # simple numerical comparison uses them only after both outputs exist.
    xr.testing.assert_equal(aa.time_bounds,locked.time_bounds)
    xr.testing.assert_equal(standalone.time_bounds,locked.time_bounds)
    errors=[float(((z[VAR]-locked[VAR])**2).mean()) for z in (aa,standalone)]
    assert np.isfinite(errors).all() and len(set(errors))==2
    with pytest.raises(ValueError,match="second bias correction"):
        run(c,graph(a,b))
    unit=("u","units.harmonize",["a"],dict(target_unit="mm/day"))
    with pytest.raises(ValueError,match="second bias correction"):
        run(c,graph(a,unit,(b[0],b[1],["u"],{})))
    f,_=artifact(aa,"real-global-ratio.nc",VAR)
    with xr.open_dataset(BytesIO(f[1])) as got:
        with pytest.raises(ValueError,match="Already calibrated"):
            run(source(c,got.load()),graph((b[0],b[1],["source:0"],{})))
    readback(standalone,VAR)
    info("03-019",variant=kind,two_independent_executable_alternatives=True,early_reference_days=365+kind,
         same_locked_policy=True,held_days=32,persisted_second_guard=True,netcdf=True)

@pytest.mark.parametrize('kind',[0,1])
def test_03_031_explicit_output_projection_then_native_nearest( kind):
    d=physical_grid(["2025-05-23T06","2025-08-27T04"][kind],7,instantaneous=True)
    d.attrs.update(source_id="physical-optical-fraction-model",source_role="model_estimate")
    d[TEMP].attrs.update(units="1",physical_variable="fractional_vegetation_cover",physical_definition="fractional vegetation canopy cover at model centres",
                         valid_min=0.,valid_max=1.)
    z,y,x=np.indices(d[TEMP].shape)
    d[TEMP].values[:]=.13+.071*z+.032*y+.021*x+.02*np.sin(.3*x*y+kind)
    plain=d.time.values
    query=plain[[1,3,5]]+np.timedelta64(22,"m")
    lim=(.24+.02*kind,.62+.013*kind)
    c=AlgorithmContext((bundle(d),),TEMP,"continuous",tuple(d.lat.values),tuple(d.lon.values),
        model_constraints={"unit":"1","valid_range":[0.,1.]},
        parameters={"target_valid_range":lim,"raster_target_times":list(map(str,query))})
    a=("a","constraint.declared_range_projection",["source:0"],{})
    b=("b","temporal.raster_nearest",["a"],{})
    out=run(c,graph(a,b)).data.dataset
    desired=np.clip(d[TEMP].values,*lim)[[1,3,5]]
    np.testing.assert_allclose(out[TEMP],desired,rtol=0,atol=1e-10)
    assert np.any(d[TEMP].values[[1,3,5]]!=desired)
    np.testing.assert_array_equal(out.time,query)
    delta=.09
    q=d.copy(deep=True);q[TEMP].values[3,2,2]+=delta
    shifted=run(source(c,q),graph(a,b)).data.dataset[TEMP]-out[TEMP]
    np.testing.assert_allclose(shifted.values[1,2,2],delta,rtol=0,atol=1e-10)
    assert np.argwhere(abs(shifted.values)>1e-9).tolist()==[[1,2,2]]
    bad=d.copy(deep=True);bad[TEMP].values[2,0,0]=1.2
    with pytest.raises(ValidationError,match="(?i)物理范围|range|quality"):
        run(source(c,bad),graph(a,b))
    readback(out,TEMP)
    info("03-031",variant=kind,true_nearest_A_delta=float(shifted.values[1,2,2]),projected_cells=int(np.count_nonzero(d[TEMP].values[[1,3,5]]!=desired)),
         physically_invalid_raw_rejected=True,netcdf=True)


@pytest.mark.parametrize(("ident","method"),[("03-010",PCHIP),("03-020",MEDIAN)])
def test_ordinary_small_approved_spatial_background_auto_pairs_affine(tmp_path,ident,method):
    from ecodata.desktop.field_workflows import verify,selected_result
    from ecodata.desktop.recommendations import make_field_workflow_protocol,field_workflow_option
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources
    c,raw,cal,tab,target=make_affine(method,0)
    raw.to_netcdf(tmp_path/"a-original-native-grid.nc")
    cal.to_netcdf(tmp_path/"b-original-calibration.nc")
    target=target.assign(geometry=(("lat","lon"),np.zeros((len(target.lat),len(target.lon))),dict(units="1")))
    target.to_netcdf(tmp_path/"c-approved-target.nc")
    scan,_=Scanner().scan(tmp_path)
    ids,checked={},{}
    for idx,row in enumerate(scan["rows"],1):
        name,v=row["name"],dict(zip("abc",(T,"value","geometry")))[row["name"][0]]
        label=next(f"D{idx}.F{j}" for j,f in enumerate(row["fields"],1) if f["name"]==v)
        ids[name]=label;checked[label]=dict(variable_name=v)
    orig=ids["a-original-native-grid.nc"]; dest=ids["c-approved-target.nc"]
    proto=make_field_workflow_protocol(scan,dict(fields=[orig,dest]),{},checked)
    include_training_resources(scan,proto,checked)
    route=graph(("a",method,[orig],{}),("b",B_AFFINE,["a"],{}))
    row=field_workflow_option(dict(graph=route,variable=T,resource_bindings=dict(target_grid=dest)),
                             dict(id="cycle002-ordinary-affine",field_workflow_protocol=proto))
    assert "calibration_observations" not in row["resource_bindings"]
    verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    out=selected_result(scan,row);p,=out["original_report"]
    assert p["output_read_back"]
    b=next(x["outputs"]["field"]["metadata"]["report"] for x in p["trace"] if x["operation"]==B_AFFINE)
    assert b["scoped_calibration_observations"] and b["reference_used"] is False
    with xr.open_dataset(BytesIO(out["files"][0][1])) as reopened:
        expected=run(c,graph(("a",method,["source:0"],{}),("b",B_AFFINE,["a"],{}))).data.dataset
        np.testing.assert_allclose(reopened[T],expected[T],rtol=0,atol=1e-9)
        np.testing.assert_array_equal(reopened.time,expected.time)
    info(ident,ordinary_desktop_trial=True,raw_calibration_auto=True,netcdf=True)


def test_median_original_time_axis_without_scalar_geometry_unchanged():
    from test_batch027_affine_and_eqm_physical_routes import physical_grid,VAR as V
    z=physical_grid("2025-03-11T06",4,instantaneous=True)
    candidates={k:z[k].values.reshape(3,2).mean(1) for k in ("lat","lon")}
    geometry=xr.Dataset(coords=candidates,attrs={"crs":"EPSG:4326"})
    c=AlgorithmContext((bundle(z),),V,"continuous",tuple(geometry.lat.values),tuple(geometry.lon.values),parameters={"target_grid":geometry})
    out=run(c,graph(("a",MEDIAN,["source:0"],{}))).data.dataset
    np.testing.assert_array_equal(out.time,z.time)
    np.testing.assert_allclose(out[V],np.median(z[V].values.reshape(4,3,2,3,2),axis=(2,4)),rtol=0,atol=1e-9)
    readback(out,V)
