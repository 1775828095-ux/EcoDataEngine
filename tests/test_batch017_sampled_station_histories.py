"""Exact Batch17 physical station replay on original modeled fields."""
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from pyproj import Transformer
from rasterio.warp import calculate_default_transform

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.desktop import field_workflows
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources
from test_batch009_station_affine_history import VAR, REG, GEO, SIM, LAT, LON, fixture, runtime, assembled
from test_batch015_monthly_site_ratio_and_weighted import monthly_fixture

BILINEAR="spatial.regrid.bilinear"
WARP="bridge.reproject_crs"
MEAN="spatial.xarray_mean"
RATIO="bias.prior_series_ratio"
AFFINE="bias.prior_series_affine"
MONTHLY="bias.prior_series_monthly_ratio"
STATION="bridge.station_series"


def proposed(a,b,replay=True,bridge=True,options=None):
    g=assembled(a,replay=replay,with_bridge=bridge)
    g["nodes"][0]["parameters"]=options or {}
    g["nodes"][-1]["algorithm"]=b
    return g

def configured_desktop(tmp,app,hist,gauge,g,geometry):
    datasets=dict(app=app,hist=hist,gauge=gauge)
    if geometry is not None:
        datasets["geometry"]=geometry.assign(target_mesh=(("lat","lon"),np.ones((geometry.sizes["lat"],geometry.sizes["lon"])),dict(units="1")))
    for key,ds in datasets.items():ds.to_netcdf(tmp/(key+".nc"))
    scan,_=Scanner().scan(tmp)
    ids,checked={},{}
    for i,row in enumerate(scan["rows"],1):
        needed="target_mesh" if row["name"]=="geometry.nc" else VAR
        j,f=next((j,f) for j,f in enumerate(row["fields"],1) if f["name"]==needed)
        ident=f"D{i}.F{j}";ids[row["name"]]=ident;checked[ident]=dict(variable_name=needed,header=f.get("original_header",needed))
    bound=["app.nc"]+(["geometry.nc"] if geometry is not None else [])
    protocol=make_field_workflow_protocol(scan,{"fields":[ids[name] for name in bound]},
                                          {"target_unit":"mm/day"},checked)
    include_training_resources(scan,protocol,checked)
    g["nodes"][0]["parents"]=[ids["app.nc"]]
    row=field_workflow_option(dict(graph=g,resource_bindings={"target_grid":ids["geometry.nc"]} if geometry is not None else {}),
                             dict(id="batch017-station-sample",field_workflow_protocol=protocol))
    assert row["automatic_connections"][-1]["fields"]==dict(historical_simulation=ids["hist.nc"],training_reference=ids["gauge.nc"])
    return scan,row

def assert_real_desktop(tmp,app,hist,gauge,a,b,geometry,options,reference):
    scan,row=configured_desktop(tmp,app,hist,gauge,proposed(a,b,replay=False,bridge=False,options=options),geometry)
    assert [n["algorithm"] for n in row["graph"]["nodes"]]==[a,STATION,b]
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert len(lock.days)==9 and all(set(lock.days).isdisjoint(days) for days in scan["_workflow_development_days"].values())
    final=field_workflows.selected_result(scan,row)
    assert final["original_report"][0]["formal_acceptance"]["score"]["status"]=="not_scored"
    with xr.open_dataset(BytesIO(final["files"][0][1])) as dst:
        np.testing.assert_allclose(dst[VAR].values[:,0,0],reference,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(dst.time_bounds.values,app.time_bounds.values)

def test_35_modern_bilinear_station_ratio_actual_numeric_and_desktop(tmp_path):
    app,hist,gauge,_=fixture()
    def point(ds): return ds[VAR].interp(lat=LAT[1],lon=LON[1],method="linear").values
    factor=float(gauge[VAR].sum())/point(hist).sum()
    g=proposed(BILINEAR,RATIO)
    p=UnifiedAlgorithmPipeline(REG)
    old=p.run_graph(runtime(app,gauge,hist),g,auto_bridge=False)
    assert [n["algorithm"] for n in old.report["graph"]["nodes"]]==[BILINEAR,STATION,RATIO]
    np.testing.assert_allclose(old.data.dataset[VAR].values[:,0,0],point(app)*factor,rtol=0,atol=1e-10)
    raw=app.copy(deep=True);raw[VAR].values[7,3,3]+=2.5
    fixed=p.run_graph(runtime(raw,gauge,hist),g,auto_bridge=False)
    actual=(fixed.data.dataset[VAR]-old.data.dataset[VAR]).values[:,0,0]
    assert np.count_nonzero(abs(actual)>1e-10)==1 and actual[7]>1.5
    np.testing.assert_allclose(actual,(point(raw)-point(app))*factor,rtol=0,atol=1e-10)
    assert_real_desktop(tmp_path,app,hist,gauge,BILINEAR,RATIO,GEO,None,point(app)*factor)

def native_proj(ds):
    xy=Transformer.from_crs("EPSG:4326","EPSG:3857",always_xy=True)
    x0,y0=xy.transform(110.25,30.25)
    dst=ds.rename(lat="y",lon="x").assign_coords(x=x0+6000.*np.arange(len(ds.lon)),y=y0+6000.*np.arange(len(ds.lat)))
    dst.attrs.update(crs="EPSG:3857",source_role="forecast")
    dst.x.attrs.update(standard_name="projection_x_coordinate",units="m")
    dst.y.attrs.update(standard_name="projection_y_coordinate",units="m")
    return dst

def donor_index(raw,reference):
    x,y=raw.x.values,raw.y.values
    t,w,h=calculate_default_transform("EPSG:3857","EPSG:4326",len(x),len(y),x[0]-3000,y[0]-3000,x[-1]+3000,y[-1]+3000)
    grid_x=t.c+(np.arange(w)+.5)*t.a
    grid_y=(t.f+(np.arange(h)+.5)*t.e)[::-1]
    obj=(grid_x[np.argmin(abs(grid_x-float(reference.lon.item())))],grid_y[np.argmin(abs(grid_y-float(reference.lat.item())))])
    a,b=Transformer.from_crs("EPSG:4326","EPSG:3857",always_xy=True).transform(*obj)
    return int(np.argmin(abs(y-b))),int(np.argmin(abs(x-a)))

def test_23_true_projected_forecast_to_geographic_station_affine(tmp_path):
    a,h,gauge,_=fixture()
    app,hist=native_proj(a),native_proj(h)
    y,x=donor_index(app,gauge)
    sim=hist[VAR].values[:,y,x]; wanted=app[VAR].values[:,y,x]
    fit=np.polyfit(sim,gauge[VAR].values[:,0,0],1)
    assert fit[0]>0 and fit[1]>0
    opts=dict(target_crs="EPSG:4326",resampling="nearest")
    g=proposed(WARP,AFFINE,options=opts)
    p=UnifiedAlgorithmPipeline(REG)
    real=p.run_graph(runtime(app,gauge,hist),g,auto_bridge=False)
    ds=real.data.dataset
    np.testing.assert_allclose(ds[VAR].values[:,0,0],np.polyval(fit,wanted),rtol=0,atol=1e-10)
    rec=real.report["resource_preparation"]["prior_graph_replay"]
    assert rec["operations"]==[WARP,STATION] and rec["station_point_pair"]["true_crs_warp"]
    assert ds[VAR].attrs["source_role"]=="model_estimate" and ds.attrs["crs"]=="EPSG:4326"
    raw=app.copy(deep=True);raw[VAR].values[7,y,x]+=2.5
    varied=p.run_graph(runtime(raw,gauge,hist),g,auto_bridge=False).data.dataset
    d=(varied[VAR]-ds[VAR]).values[:,0,0]
    assert np.flatnonzero(abs(d)>1e-10).tolist()==[7] and d[7]==pytest.approx(2.5*fit[0])
    assert_real_desktop(tmp_path,app,hist,gauge,WARP,AFFINE,None,opts,np.polyval(fit,wanted))

def center_mean_fixture():
    app,hist,gauge=monthly_fixture()
    for forecast in (app,hist): forecast.attrs["source_role"]="forecast"
    lat=app.lat.values
    lon=app.lon.values
    tgt=xr.Dataset(coords=dict(lat=lat.reshape(-1,2).mean(axis=1),lon=lon.reshape(-1,2).mean(axis=1)),
                   attrs=dict(crs="EPSG:4326"))
    return app,hist,gauge,tgt

def test_71_nested_original_center_means_to_monthly_station_ratio(tmp_path):
    app,hist,gauge,geo=center_mean_fixture()
    def site(ds):return ds[VAR].values[:,2:4,2:4].mean(axis=(1,2))
    months=hist.time.dt.month.values
    independent=gauge[VAR].values[:,0,0]
    factors=np.array([independent[months==m].sum()/site(hist)[months==m].sum() for m in range(1,13)])
    g=proposed(MEAN,MONTHLY)
    def ctx(ds):return runtime(ds,gauge,hist,target_grid=geo)
    def precise(ds):return __import__("dataclasses").replace(ctx(ds),target_lat=tuple(geo.lat.values),target_lon=tuple(geo.lon.values))
    p=UnifiedAlgorithmPipeline(REG)
    result=p.run_graph(precise(app),g,auto_bridge=False)
    ds=result.data.dataset
    expected=site(app)*factors[app.time.dt.month.values-1]
    np.testing.assert_allclose(ds[VAR].values[:,0,0],expected,rtol=0,atol=1e-10)
    proof=result.report["resource_preparation"]["prior_graph_replay"]
    assert proof["operations"]==[MEAN,STATION] and proof["confirmed_calendar_months"]==list(range(1,13))
    assert proof["station_point_pair"]["sample_means_not_area_integrals"]
    raw=app.copy(deep=True);raw[VAR].values[7,3,3]+=2.5
    newer=p.run_graph(precise(raw),g,auto_bridge=False).data.dataset
    change=(newer[VAR]-ds[VAR]).values[:,0,0]
    assert np.flatnonzero(abs(change)>1e-10).tolist()==[7] and change[7]==pytest.approx(.625*factors[2])
    assert_real_desktop(tmp_path,app,hist,gauge,MEAN,MONTHLY,geo,None,expected)


@pytest.mark.parametrize("bad,reason",[
    ("not_projected","3857|没有"),
    ("other_warp","explicit projected"),
    ("wrong_unit_axes","in metres"),
    ("area_mean","centers|center"),
    ("unaligned_cells","nested bins"),
    ("unsustained_month","calendar year"),
])
def test_spatial_replay_rejects_wrong_geometry_or_unverified_source_support(bad,reason):
    from dataclasses import replace
    p=UnifiedAlgorithmPipeline(REG)
    if bad in {"not_projected","other_warp","wrong_unit_axes"}:
        app,hist,gauge,_=fixture()
        opts=dict(target_crs="EPSG:4326",resampling="nearest")
        if bad!="not_projected":app,hist=(native_proj(ds) for ds in (app,hist))
        else:
            for ds in (app,hist):ds.attrs["source_role"]="forecast"
        if bad=="other_warp":opts["resampling"]="bilinear"
        if bad=="wrong_unit_axes":
            app.x.attrs["units"]="km";hist.x.attrs["units"]="km"
        with pytest.raises(ValueError,match=reason):
            p.run_graph(runtime(app,gauge,hist),proposed(WARP,AFFINE,options=opts),auto_bridge=False)
        return
    app,hist,gauge,geo=center_mean_fixture()
    if bad=="area_mean":
        app[VAR].attrs["spatial_semantics"]="cell_mean";hist[VAR].attrs["spatial_semantics"]="cell_mean"
    if bad=="unaligned_cells":geo=geo.assign_coords(lat=geo.lat+.015)
    if bad=="unsustained_month":hist,gauge=(d.isel(time=slice(0,123)) for d in (hist,gauge))
    ctx=replace(runtime(app,gauge,hist,target_grid=geo),target_lat=tuple(geo.lat.values),target_lon=tuple(geo.lon.values))
    with pytest.raises(ValueError,match=reason):
        p.run_graph(ctx,proposed(MEAN,MONTHLY),auto_bridge=False)


def test_99_real_distinct_earlier_barnes_epochs_do_not_manufacture_current_qdm_time_series():
    from dataclasses import replace
    import pandas as pd
    from ecodata.core.schemas import EcoDataBundle
    from ecodata.desktop.pair_processing import artifact
    from test_metpy_verified_epoch import context

    name="temperature";barnes="station.metpy_barnes";qdm="bias.xsdba_qdm"
    env=context()
    engine=UnifiedAlgorithmPipeline(REG)
    a=dict(id="estimate",algorithm=barnes,parents=["source:0"],
           parameters=dict(minimum_neighbors=3,gamma=.3))
    def at(time,phase,unseen=False):
        stamp=xr.DataArray(np.datetime64(time,"ns"),attrs={"timezone":"UTC"})
        source=env.sources[0].dataset.assign_coords(time=stamp)
        geometry=env.parameters["target_grid"].assign_coords(time=stamp)
        stations=env.observations.copy(deep=True)
        stations["time"]=pd.to_datetime([time]*len(stations),utc=True)
        stations["variable"]="air_temperature"
        stations["value"]+=.31*phase+np.sin(.41*phase+np.arange(len(stations)))*.2
        stations["station_id"]=["upstream-measuring-network-"+str(i) for i in range(len(stations))]
        if unseen:stations.loc[3,"value"]+=2.
        return replace(env,sources=(EcoDataBundle(source),),observations=stations,
                       parameters=dict(**{**env.parameters,"target_grid":geometry},search_radius=275000.))
    def actual(sp):
        return engine.run_graph(sp,dict(nodes=[a],output="estimate"),auto_bridge=False).data.dataset
    epochs=pd.date_range("2023-01-01",periods=26,freq="D")+pd.Timedelta(hours=9)
    posts=[actual(at(stamp.to_datetime64(),i)) for i,stamp in enumerate(epochs)]
    assert all(ds.time.dims==() and ds.time.values==stamp.to_datetime64() for ds,stamp in zip(posts,epochs))
    earlier=xr.concat(posts,dim="time")
    assert len(np.unique(earlier.time.values))==26 and np.isfinite(earlier[name]).all()
    assert float(abs(earlier[name].isel(time=25)-earlier[name].isel(time=0)).max())>5.
    curtime=np.datetime64("2025-05-01T09:00:00")
    present=at(curtime,28)
    current=actual(present)
    other=actual(at(curtime,28,True))
    assert current.time.dims==() and current.time.values==curtime
    assert float(abs(other[name]-current[name]).max())>.1
    earlier_ref=earlier[name].copy(deep=True)
    t=np.arange(26,dtype=float)
    yy,xx=np.meshgrid(earlier.lat.values-31,earlier.lon.values+105,indexing="ij")
    earlier_ref.values[:]=285.+.27*t[:,None,None]+.5*yy[None]+.4*xx[None]
    earlier_ref.attrs.update(split="train",source_role="measured",spatial_semantics="point")
    historical=earlier[name].assign_attrs(split="train")
    assert float(abs(earlier_ref-earlier[name]).max())>.4
    attempt=replace(present,parameters=dict(**present.parameters,training_reference=earlier_ref,historical_simulation=historical))
    b=dict(id="adjust",algorithm=qdm,parents=["estimate"],parameters=dict(nquantiles=10))
    with pytest.raises((AttributeError,TypeError,ValueError),match="[Tt]ime|support|1-dimensional|dimension"):
        engine.run_graph(attempt,dict(nodes=[a,b],output="adjust"),auto_bridge=False,allow_method_replanning=False)
    f,_=artifact(current,"independent-current-barnes-epoch.nc",name)
    with xr.open_dataset(BytesIO(f[1])) as again:
        np.testing.assert_allclose(again[name],current[name])
        assert again.time.values==curtime and again.time.dims==()
