"""Batch21 true calibration outputs and exact registered, physically typed consumers."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch009_station_affine_history import REG, VAR
from test_batch010_station_ratio_and_daily_scaling import daily_scaling_context
from test_batch011_unit_affine_daily_dqm import dqm_fixture
from test_metpy_verified_epoch import context as metpy_context, STAMP
from test_workflow_prior_gap49 import rain

DQM="bias.xsdba_dqm"
LINEAR="reconstruction.daily_linear"
MODERN="spatial.regrid.conservative"
LEGACY="spatial.conservative"
MONTHLY="bias.prior_series_monthly_ratio"
RATIO="bias.prior_series_ratio"
AFFINE="bias.prior_series_affine"
METPY="station.metpy_linear"
XCLIM="temporal.xclim_statistics"
CUBIC="spatial.xarray_cubic"
AREAL="precipitation"
THERM="temperature"


def graph(*nodes):
    return dict(nodes=[dict(id=i,algorithm=a,parents=parents,parameters=opt) for i,a,parents,opt in nodes],
                output=nodes[-1][0])


def run(ctx,workflow):
    return UnifiedAlgorithmPipeline(REG).run_graph(ctx,workflow,auto_bridge=False,allow_method_replanning=False)


def netcdf(ds, name):
    f,_=artifact(ds,"exact-batch021-registered.nc",name)
    with xr.open_dataset(BytesIO(f[1])) as fresh:
        np.testing.assert_allclose(fresh[name],ds[name],atol=1e-12,rtol=0)
        for axis in ("time","lat","lon"):
            if axis in ds.coords:
                np.testing.assert_array_equal(fresh[axis],ds[axis])
        if "time_bounds" in ds:
            np.testing.assert_array_equal(fresh.time_bounds,ds.time_bounds)


def test_040_true_dqm_gaps_are_filled_only_from_actual_adjusted_neighbours():
    app,hist,independent,held=dqm_fixture()
    t=np.arange(len(hist.time),dtype=float)
    # A true full retained simulation, not a patched hole masquerading as training data.
    hist[VAR].values[:,0,0] = 12.+3*np.sin(t*.13)+.8*np.cos(t*.037)+.013*t
    assert np.isfinite(hist[VAR]).all() and np.isfinite(independent[VAR]).all()
    assert hist.attrs["source_id"]==app.attrs["source_id"]!=independent.attrs["source_id"]
    assert np.array_equal(hist.time_bounds,independent.time_bounds) and hist.time_bounds.values[-1,1]<app.time.values[0]
    params=dict(training_reference=independent[VAR].assign_attrs(split="train"),
                historical_simulation=hist[VAR].assign_attrs(split="train"),
                verified_station_target=station_target_from_dataset(independent,VAR))
    ctx=replace(daily_scaling_context(app,hist,independent),parameters=params)
    A=("dqm",DQM,["source:0"],dict(nquantiles=10,adjustment_kind="+"))
    B=("linear",LINEAR,["dqm"],{})
    missing=np.flatnonzero(~np.isfinite(app[VAR].values[:,0,0]))
    before=run(ctx,graph(A)).data.dataset
    after=run(ctx,graph(A,B))
    ds=after.data.dataset
    assert ds.attrs["bias_adjustment_applied"]==DQM and missing.tolist()==[3,35]
    assert np.flatnonzero(~np.isfinite(before[VAR].values[:,0,0])).tolist()==missing.tolist()
    assert np.flatnonzero(ds[VAR+"__recovered"].values[:,0,0]).tolist()==missing.tolist()
    assert np.isfinite(ds[VAR]).all()
    expected=before[VAR].values[:,0,0].copy()
    expected[missing]=(expected[missing-1]+expected[missing+1])/2
    np.testing.assert_allclose(ds[VAR].values[:,0,0],expected,rtol=0,atol=1e-10)
    assert np.max(abs(expected[missing]-(app[VAR].values[missing-1,0,0]+app[VAR].values[missing+1,0,0])/2))>.4
    donor=app.copy(deep=True);donor[VAR].values[4,0,0]+=.8
    revised=run(replace(ctx,sources=(EcoDataBundle(donor),)),graph(A,B)).data.dataset
    assert abs(float(revised[VAR].values[3,0,0]-ds[VAR].values[3,0,0]))>.15
    complete=app.assign({VAR:app[VAR].interpolate_na("time")})
    from ecodata.algorithms.dag import DAGError
    with pytest.raises(DAGError,match="没有缺口.*不执行重复补缺"):
        run(replace(ctx,sources=(EcoDataBundle(complete),)),graph(A,B))
    netcdf(ds,VAR)


def cell_bounds(ds,width):
    for dim in ("lat","lon"):
        bounds=dim+"_bnds";v=ds[dim].values
        ds[bounds]=((dim,"spatial_bounds"),np.column_stack([v-width/2,v+width/2.]))
        ds[dim].attrs["bounds"]=bounds
        ds[dim].attrs["units"]="degrees_north" if dim=="lat" else "degrees_east"
    return ds


def area_pair():
    lat=np.arange(24.75,26.75,.5);lon=np.arange(-108.25,-106.25,.5)
    def inputs(start,n):
        t=np.arange(n,dtype=float)
        y,x=np.indices((len(lat),len(lon)))
        field=(6.+.021*t[:,None,None]+.3*np.sin(t[:,None,None]/8)+.31*y[None]+.47*x[None]
               +.08*x[None]*y[None])
        result=cell_bounds(rain(start,n,(lat,lon),field),.5)
        return result.assign_attrs(source_role="forecast")
    app,old=inputs("2025-02-15",42),inputs("2022-01-01",730)
    ref=old.copy(deep=True)
    ref.attrs.update(source_id="independent-earlier-areal-precipitation",source_role="measured",
        ecodata_resource_provenance="measured",split="train",ecodata_resource_role="training_reference",
        ecodata_resource_for=old.attrs["source_id"],ecodata_resource_variable=AREAL)
    old.attrs.update(split="train",ecodata_resource_role="historical_simulation",
        ecodata_resource_for=old.attrs["source_id"],ecodata_resource_variable=AREAL)
    months=old.time.dt.month.values
    y,x=np.indices((len(lat),len(lon)))
    factor=1.04+.026*months[:,None,None]+.019*y[None]+.012*x[None]
    ref[AREAL].values[:]=factor*old[AREAL].values + .021*np.sin(np.arange(len(months))[:,None,None]*.52)
    target=cell_bounds(xr.Dataset(coords=dict(lat=[25.,26.],lon=[-108.,-107.]),attrs=dict(crs="EPSG:4326")),1.)
    return app,old,ref,target


def independent_areas(values,bounds):
    w=np.diff(np.sin(np.deg2rad(bounds.values)),axis=1).ravel()
    result=np.empty((len(values),2,2))
    for y in (0,1):
        for x in (0,1):
            block=values[:,y*2:y*2+2,x*2:x*2+2]
            weight=w[y*2:y*2+2]
            result[:,y,x]=(block.mean(axis=2)*weight[None]).sum(axis=1)/weight.sum()
    return result


@pytest.mark.parametrize("ordinal,A,B",[(44,MONTHLY,MODERN),(50,RATIO,LEGACY)])
def test_calibrated_real_areas_feed_conservative_on_exact_distinct_geometry(ordinal,A,B):
    app,hist,obs,target=area_pair()
    original=app[AREAL].values.copy()
    if A==MONTHLY:
        # Actual bridge applies to the early and current model; B consumes
        # the monthly ratio estimated on all 730 independent same-cell pairs.
        for ds in (app,hist):
            ds[AREAL].values[:]/=1000
            ds[AREAL].attrs["units"]="m/day"
        month=hist.time.dt.month.values
        weight=np.stack([obs[AREAL].values[month==m].sum(axis=0)/(hist[AREAL].values[month==m]*1000.).sum(axis=0)
                         for m in range(1,13)])
        factors=weight[app.time.dt.month.values-1]
        nodes=[("units","units.harmonize",["source:0"],dict(target_unit="mm/day")),
               ("prior",A,["units"],dict(replay_training_prefix=True))]
        params=dict(prior_resources=dict(historical_simulation=hist,training_reference=obs))
    else:
        factors=float(obs[AREAL].sum()/hist[AREAL].sum())
        state=xr.Dataset(dict(mean_ratio=xr.DataArray(factors)),
            attrs=dict(calibration_source_id=app.attrs["source_id"],training_end=str(hist.time.values[-1]),unit="mm/day"))
        nodes=[("prior",A,["source:0"],{})]
        params=dict(fitted_state=state)
    cfg=AlgorithmContext((EcoDataBundle(app),),AREAL,"continuous",target_lat=tuple(target.lat.values),
                         target_lon=tuple(target.lon.values),parameters=dict(target_grid=target,**params))
    route=graph(*nodes,("mapped",B,["prior"],{}))
    upstream=run(cfg,graph(*nodes))
    np.testing.assert_allclose(upstream.data.dataset[AREAL].values,original*factors,atol=1e-10,rtol=0)
    if A==MONTHLY:
        proof=upstream.report["resource_preparation"]["prior_graph_replay"]
        assert proof["operations"]==["units.harmonize"] and proof["training_records"]==730
        assert proof["native_calibration_footprint_verified"]
        assert not proof["downstream_geometry_used_for_fitting"]
        bad = obs.copy(deep=True);bad.lat_bnds.values[:]+=.03
        with pytest.raises(ValueError,match="spatial bounds disagree"):
            run(replace(cfg,parameters=dict(cfg.parameters,prior_resources=dict(historical_simulation=hist,
                        training_reference=bad))),route)
        mixed=target.assign(future_application=(("lat","lon"),np.ones((2,2))))
        with pytest.raises(ValueError,match="geometry-only targets"):
            run(replace(cfg,parameters=dict(cfg.parameters,target_grid=mixed)),route)
    result=run(cfg,route)
    ds=result.data.dataset
    assert [n["algorithm"] for n in result.report["graph"]["nodes"]][-2:]==[A,B]
    expected=independent_areas(original*factors,app.lat_bnds)
    np.testing.assert_allclose(ds[AREAL].values,expected,atol=1e-10,rtol=0)
    assert ds[AREAL].attrs["spatial_semantics"]=="cell_mean" and ds[AREAL].attrs["units"]=="mm/day"
    assert ds.attrs["calibration_signature"]==A.removeprefix("bias.")
    np.testing.assert_array_equal(ds.time_bounds,app.time_bounds)
    change=app.copy(deep=True);change[AREAL].values[6,1,1]+=.8/(1000 if A==MONTHLY else 1)
    moved=run(replace(cfg,sources=(EcoDataBundle(change),)),route).data.dataset
    d=(moved[AREAL]-ds[AREAL]).values
    assert np.count_nonzero(abs(d)>1e-10)==1 and d[6,0,0]>.18
    if A==MONTHLY:
        assert not np.allclose(expected,independent_areas(original,app.lat_bnds))
    netcdf(ds,AREAL)


def test_064_genuinely_instant_metpy_grid_cannot_supply_a_month_of_daily_statistics():
    cfg=metpy_context()
    A=("snapshot",METPY,["source:0"],{})
    B=("month",XCLIM,["snapshot"],dict(statistic="mean",target_frequency="MS",temporal_semantics="interval_mean",
                                        ape_complete_periods=True))
    current=run(cfg,graph(A)).data.dataset
    assert current[THERM].shape==(3,3) and np.isfinite(current[THERM]).all()
    assert current.time.dims==() and current.time.values==STAMP and "time_bounds" not in current
    altered=cfg.observations.copy(deep=True);altered.loc[:,"value"]+=.7
    shifted=run(replace(cfg,observations=altered),graph(A)).data.dataset
    np.testing.assert_allclose(shifted[THERM]-current[THERM],.7,atol=1e-10)
    netcdf(current,THERM)
    with pytest.raises(ValueError,match="Invalid time|daily|instant|scalar"):
        run(cfg,graph(A,B))


def temperature_grid(start,count,axes):
    tt=np.arange(count,dtype=float)
    y,x=np.meshgrid(axes[0],axes[1],indexing="ij")
    return (281.+.019*tt[:,None,None] + .6*(y[None]-30.) + .44*(x[None]-110.)
            +.12*(x[None]-110.)*(y[None]-30.)+.09*(y[None]-30.)**3)
    

def test_098_calibrated_full_modeled_grid_drives_actual_xarray_cubic():
    native=(30.+.2*np.arange(6),110.+.2*np.arange(6))
    goal=([30.17,30.53,30.82],[110.14,110.46,110.81])
    current=pd.date_range("2025-03-01",periods=42,freq="D")
    past=pd.date_range("2022-01-01",periods=730,freq="D")
    raw=temperature_grid(current[0],len(current),native)
    history=temperature_grid(past[0],len(past),native)
    tn=np.arange(len(past))
    gauge=1.035*history-7.0+.03*np.cos(tn[:,None,None]*.13)
    attrs=dict(units="K",spatial_semantics="grid_estimate",physical_variable="air_temperature",
               data_kind="continuous",temporal_semantics="interval_mean",time_basis="UTC")
    dataset=xr.Dataset({THERM:(("time","lat","lon"),raw,attrs),
           "time_bounds":(("time","bounds"),np.column_stack([current.values,(current+pd.Timedelta(days=1)).values]))},
           coords=dict(time=current,lat=native[0],lon=native[1]),attrs=dict(crs="EPSG:4326",time_basis="UTC",
                        source_id="old-new-same-physical-gridded-temperature",source_role="forecast"))
    dataset.time.attrs["bounds"]="time_bounds"
    dataset.time.encoding["units"]=dataset.time_bounds.encoding["units"]="days since 2000-01-01"
    slope,intercept=np.polyfit(history.ravel(),gauge.ravel(),1)
    state=xr.Dataset(dict(affine_slope=xr.DataArray(slope),affine_intercept=xr.DataArray(intercept)),
        attrs=dict(calibration_source_id=dataset.attrs["source_id"],training_end=str(past[-1]),unit="K"))
    geo=xr.Dataset(coords=dict(lat=goal[0],lon=goal[1]),attrs=dict(crs="EPSG:4326"))
    ctx=AlgorithmContext((EcoDataBundle(dataset),),THERM,"continuous",target_lat=tuple(goal[0]),target_lon=tuple(goal[1]),
                         parameters=dict(cubic_target_grid=geo,fitted_state=state))
    A=("affine",AFFINE,["source:0"],{})
    B=("cubic",CUBIC,["affine"],{})
    result=run(ctx,graph(A,B))
    ds=result.data.dataset
    expected=temperature_grid(current[0],len(current),goal)*slope+intercept
    np.testing.assert_allclose(ds[THERM],expected,atol=.0015,rtol=0)
    # xarray's multidimensional cubic implementation uses a numerical sparse
    # spline solve; also compare against the independent direct interpolator on
    # the actual previously calibrated native field, not the ideal polynomial.
    reference=dataset[THERM].copy(data=raw*slope+intercept).interp(lat=geo.lat,lon=geo.lon,method="cubic")
    np.testing.assert_allclose(ds[THERM],reference,atol=1e-10,rtol=0)
    assert [n["algorithm"] for n in result.report["graph"]["nodes"]]==[AFFINE,CUBIC]
    assert ds.attrs["calibration_signature"]=="prior_series_affine" and ds[THERM].attrs["spatial_semantics"]=="grid_estimate"
    change=dataset.copy(deep=True);change[THERM].values[9,2,2]+=.7
    other=run(replace(ctx,sources=(EcoDataBundle(change),)),graph(A,B)).data.dataset
    d=(other[THERM]-ds[THERM]).values
    assert np.flatnonzero(np.abs(d).max(axis=(1,2))>1e-10).tolist()==[9] and np.max(np.abs(d))>.1
    netcdf(ds,THERM)
    wrong=geo.assign_attrs(crs="EPSG:3857")
    with pytest.raises(ValueError,match="CRS differs"):
        run(replace(ctx,parameters=dict(ctx.parameters,cubic_target_grid=wrong)),graph(A,B))


def desktop_case(folder,items,workflow,variable,*,catalog=None,target=None,history=False,hold=None):
    from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources

    keys={}
    checked={}
    for label,ds,field in items:
        ds.to_netcdf(folder/(label+".nc"))
    active,_=Scanner().scan(folder)
    if catalog is not None:
        active["historical_resource_directory"]=str(catalog)
    fields={label+".nc":key for label,ds,key in items}
    for i,item in enumerate(active["rows"],1):
        name=item["name"]
        if name not in fields:
            continue
        j,field=next((j,field) for j,field in enumerate(item["fields"],1) if field["name"]==fields[name])
        key=f"D{i}.F{j}"
        keys[name[:-3]]=key
        checked[key]=dict(variable_name=field["name"],header=field.get("original_header",field["name"]))
    task=[keys["application"]] + ([keys[target]] if target else []) + ([keys[hold]] if hold else [])
    proposal=make_field_workflow_protocol(active,{"fields":task},{"target_unit":"mm/day"},checked)
    if history:
        include_training_resources(active,proposal,checked)
    for row in workflow["nodes"]:
        row["parents"]=[keys.get(p,p) for p in row["parents"]]
    row=field_workflow_option(dict(graph=workflow, variable=variable,
        **({"resource_bindings":dict(target_grid=keys[target])} if target else {})),
        dict(id="batch021-independent-history",field_workflow_protocol=proposal))
    return active,row


def test_044_desktop_catalogue_inputs_and_real_downstream_cf_bounds(tmp_path):
    from ecodata.desktop import field_workflows

    app,hist,obs,geo=area_pair()
    for ds in (app,hist):
        ds[AREAL].values[:]/=1000
        ds[AREAL].attrs["units"]="m/day"
    geo["mesh"]=(("lat","lon"),np.ones((2,2)),dict(units="1"))
    route=graph(("units","units.harmonize",["application"],dict(target_unit="mm/day")),
               ("prior",MONTHLY,["units"],{}),
               ("mapped",MODERN,["prior"],{}))
    scan,row=desktop_case(tmp_path,[("application",app,AREAL),("history",hist,AREAL),
             ("observation",obs,AREAL),("geometry",geo,"mesh")],route,AREAL,target="geometry",history=True)
    assert row["automatic_connections"][-1]["role"]=="same_upstream_prior"
    field_workflows.verify(scan,[row]); assert row["field_trial_passed"],row["field_trials"]
    selected=field_workflows.selected_result(scan,row)
    assert selected["original_report"][0]["output_read_back"]
    month=hist.time.dt.month.values
    factors=np.stack([obs[AREAL].values[month==m].sum(axis=0)/(hist[AREAL].values[month==m]*1000.).sum(axis=0)
                      for m in range(1,13)])
    expected=independent_areas(app[AREAL].values*1000.*factors[app.time.dt.month.values-1],app.lat_bnds)
    with xr.open_dataset(BytesIO(selected["files"][0][1])) as raw:
        np.testing.assert_allclose(raw[AREAL],expected,atol=1e-10,rtol=0)
        np.testing.assert_array_equal(raw.time_bounds,app.time_bounds)
    report=selected["original_report"][0]
    assert report["resources"]["prior_graph_replay"]["native_calibration_footprint_verified"]


def test_040_desktop_catalogue_can_run_without_accessing_held_gauge_values(tmp_path):
    from ecodata.desktop import field_workflows

    app,hist,obs,held=dqm_fixture()
    t=np.arange(len(hist.time),dtype=float)
    hist[VAR].values[:,0,0]=12.+3*np.sin(t*.13)+.8*np.cos(t*.037)+.013*t
    hist[VAR].attrs["split"]=obs[VAR].attrs["split"]="train"
    # A fitted-state file is deliberately absent; both actual independent local
    # training files are resolved under original identity by the catalogue.
    catalog=tmp_path/"prior-resource-catalogue"
    catalog.mkdir()
    for name,item in (("early-model",hist),("early-measured",obs)):
        item.to_netcdf(catalog/(name+".nc"))
    launch=tmp_path/"application-workflow";launch.mkdir()
    route=graph(("dqm",DQM,["application"],dict(nquantiles=10,adjustment_kind="+")),
                ("linear",LINEAR,["dqm"],{}))
    scan,row=desktop_case(launch,[("application",app,VAR),("held",held,VAR)],route,VAR,catalog=catalog,hold="held")
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    final=field_workflows.selected_result(scan,row)
    assert final["original_report"][0]["formal_acceptance"]["score"]["pairs"]==9
    with xr.open_dataset(BytesIO(final["files"][0][1])) as raw:
        assert np.isfinite(raw[VAR]).all()
        assert raw[VAR+"__recovered"].values[:,0,0].nonzero()[0].tolist()==[3,35]
        np.testing.assert_array_equal(raw.time_bounds,app.time_bounds)
