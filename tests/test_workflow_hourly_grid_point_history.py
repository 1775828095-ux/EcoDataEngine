"""Specific live grid-to-point sample adoption before single-station hourly history."""
from dataclasses import replace

import numpy as np
import pytest

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.station_series import StationSeriesBridge
from ecodata.core.schemas import EcoDataBundle

from test_workflow_station_series import LOCATION, VAR, algorithm_context, dataset

A = "bridge.grid_to_points"
B = "baseline.temporal_hour_median"
C = "bridge.station_series"


def plan(*, last=True):
    nodes = [dict(id="a", algorithm=A, parents=["source:0"], parameters={"method": "linear"})]
    if last:
        nodes.append(dict(id="b", algorithm=B, parents=["a"], parameters={}))
    return dict(nodes=nodes, output=nodes[-1]["id"])


def pair(*, lat=(LOCATION[0],), lon=(LOCATION[1],)):
    current = dataset("h", 25, missing=(3,)).assign_attrs(source_role="model_estimate")
    historical = dataset("h", 72, station=True, measured=True, earliest="2023-01-01", split="train")
    historical.attrs.update(ecodata_resource_for=current.attrs["source_id"], ecodata_resource_variable=VAR)
    ctx = algorithm_context(current, history=historical, points_lat=lat, points_lon=lon,
                            observation_crs="EPSG:4326")
    return ctx,historical


def actual_sample(ctx):
    return platform_registry().get(A).run(replace(ctx,parameters={**ctx.parameters,"method":"linear"})).data


def test_actual_grid_point_receipt_and_surveyed_location_normalize_without_resampling():
    ctx,historical = pair()
    pipe = UnifiedAlgorithmPipeline(platform_registry())
    a = pipe.run_graph(ctx, plan(last=False), allow_method_replanning=False).data.dataset[VAR]
    actual = pipe.run_graph(ctx, plan(), allow_method_replanning=False)
    out = actual.data.dataset
    assert [v["algorithm"] for v in actual.report["graph"]["nodes"]] == [A, C, B]
    assert out[VAR].dims == ("time",)
    assert out[VAR].attrs["spatial_semantics"] == "point_estimate"
    assert out.attrs["source_role"] == "model_estimate"
    assert out[VAR+"__recovered"].isel(time=3).item() == 1
    np.testing.assert_allclose(out[VAR].values[np.isfinite(a.values[:,0])], a.values[:,0][np.isfinite(a.values[:,0])])
    assert out[VAR].isel(time=3).item() == pytest.approx(float(historical[VAR].median()))
    assert any(entry["operation"]==C and entry["outputs"]["field"]["metadata"]["report"]["sampling"]==
               "verified upstream grid sample; no resampling" for entry in actual.report["trace"])


def test_already_sampled_grid_point_can_only_bind_the_actual_same_station_and_model_role():
    ctx,_ = pair(lat=(LOCATION[0]+.05,))
    pipe = UnifiedAlgorithmPipeline(platform_registry())
    bad = actual_sample(ctx)
    local = replace(ctx,sources=(bad,),parameters={**ctx.parameters,"series_kind":"hourly"})
    checked = StationSeriesBridge().compatibility(local)
    assert not checked.eligible and "differs from the independently verified station" in " ".join(checked.reasons)
    good_ctx,_ = pair()
    good = actual_sample(good_ctx)
    local = replace(good_ctx,sources=(EcoDataBundle(good.dataset.assign_attrs(source_role="measured"), good.history),),
                    parameters={**good_ctx.parameters,"series_kind":"hourly"})
    checked = StationSeriesBridge().compatibility(local)
    assert not checked.eligible and "explicitly modeled provenance" in " ".join(checked.reasons)


def test_multiple_points_or_unverified_disk_file_do_not_borrow_single_station_identity():
    ctx,_ = pair()
    pipe = UnifiedAlgorithmPipeline(platform_registry())
    one = actual_sample(ctx)
    copied = EcoDataBundle(one.dataset.copy(deep=True))
    local = replace(ctx,sources=(copied,),parameters={**ctx.parameters,"series_kind":"hourly"})
    assert not StationSeriesBridge().compatibility(local).eligible
    multi,_ = pair(lat=(LOCATION[0],LOCATION[0]+.05),lon=(LOCATION[1],LOCATION[1]+.05))
    array = actual_sample(multi)
    local = replace(multi,sources=(array,),parameters={**multi.parameters,"series_kind":"hourly"})
    assert not StationSeriesBridge().compatibility(local).eligible


@pytest.mark.parametrize("method", ["linear", "nearest", "ffill"])
def test_single_live_grid_point_to_baseline_without_training_retains_real_values(method):
    ctx,_ = pair()
    ctx = replace(ctx, parameters={key:value for key,value in ctx.parameters.items()
                                   if key not in {"prior_resources","allow_training"}})
    pipe = UnifiedAlgorithmPipeline(platform_registry())
    exact = plan()
    operation = exact["nodes"][-1]["algorithm"] = f"baseline.temporal_{method}"
    a = pipe.run_graph(ctx, plan(last=False), allow_method_replanning=False).data.dataset[VAR]
    result = pipe.run_graph(ctx, exact, allow_method_replanning=False)
    actual = result.data.dataset
    assert [node["algorithm"] for node in result.report["graph"]["nodes"]] == [A,C,operation]
    assert actual[VAR].dims == ("time",) and actual[VAR].attrs["spatial_semantics"] == "point_estimate"
    assert actual[VAR+"__recovered"].isel(time=3).item() == 1
    where = np.isfinite(a.values[:,0])
    np.testing.assert_allclose(actual[VAR].values[where],a.values[:,0][where])
    expected = (a[2,0]+a[4,0])*.5 if method == "linear" else a[2,0]
    assert actual[VAR].isel(time=3).item() == pytest.approx(float(expected))
    wrong_site = replace(ctx,parameters={**ctx.parameters,"points_lat":[LOCATION[0]+.05]})
    with pytest.raises(ValueError):
        pipe.run_graph(wrong_site,exact,allow_method_replanning=False)
    no_survey = replace(ctx,parameters={key:value for key,value in ctx.parameters.items() if key!="verified_station_target"})
    with pytest.raises(ValueError,match="per-entity"):
        pipe.run_graph(no_survey,exact,allow_method_replanning=False)


def test_actual_legacy_nearest_grid_can_locate_an_hourly_model_without_dropping_spatial_roles():
    ctx,_ = pair()
    source = ctx.sources[0].dataset
    ctx = replace(ctx, parameters={"verified_station_target": ctx.parameters["verified_station_target"]})
    # Pick an explicitly different target inside both the surveyed site and input domain.
    y, x = [source[axis].values for axis in ("lat", "lon")]
    ctx = replace(ctx,target_lat=tuple(np.linspace(y[0]+.01,y[-1]-.01,3)),
                  target_lon=tuple(np.linspace(x[0]+.01,x[-1]-.01,3)))
    a, b = "spatial.nearest", "baseline.temporal_linear"
    direct = plan(last=False)
    direct["nodes"][0].update(algorithm=a,parameters={})
    pipe = UnifiedAlgorithmPipeline(platform_registry())
    r = pipe.run_graph(ctx,direct,allow_method_replanning=False).data.dataset
    expected = r[VAR].sel(lat=LOCATION[0],lon=LOCATION[1],method="nearest")
    trial = {**direct, "nodes":direct["nodes"]+[dict(id="b",algorithm=b,parents=["a"],parameters={})], "output":"b"}
    result = pipe.run_graph(ctx,trial,allow_method_replanning=False)
    out = result.data.dataset
    assert [node["algorithm"] for node in result.report["graph"]["nodes"]]==[a,C,b]
    assert out[VAR].attrs["spatial_semantics"]=="point_estimate"
    assert out.attrs["source_role"]=="model_estimate"
    assert out[VAR+"__recovered"].isel(time=3).item()==1
    assert out[VAR].isel(time=3).item()==pytest.approx(float((expected[2]+expected[4])*.5))
    with pytest.raises(ValueError,match="per-entity"):
        pipe.run_graph(replace(ctx,parameters={}),trial,allow_method_replanning=False)


@pytest.mark.parametrize("producer,method", [("spatial.bilinear", "linear"), ("spatial.bilinear", "ffill"),
                                            ("spatial.bilinear", "nearest"), ("spatial.regrid.nearest", "ffill"),
                                            ("spatial.regrid.bilinear", "linear"), ("spatial.nearest", "nearest"),
                                            ("spatial.regrid.bilinear", "nearest"), ("spatial.regrid.nearest", "nearest"),
                                            ("spatial.regrid.nearest", "linear"),
                                            ("bridge.points_to_grid", "linear"),
                                            ("bridge.points_to_grid", "nearest"), ("bridge.points_to_grid", "ffill")])
def test_scoped_hourly_grids_need_actual_spatial_proof_and_do_not_repeat_complete_work(producer, method):
    from test_workflow_station_series import graph

    c,_ = pair()
    ds = c.sources[0].dataset
    opts = {}
    if producer == "bridge.points_to_grid":
        v = ds[VAR].isel(lat=[0,-1],lon=[0,-1]).stack(point=("lat","lon")).reset_index("point")
        ds = ds.drop_vars(VAR).drop_dims(["lat","lon"]).assign({VAR:v})
        opts = {"method":"linear"}
    c = replace(c,sources=(EcoDataBundle(ds),),
                parameters={key:value for key,value in c.parameters.items() if key=="verified_station_target"})
    consumer = f"baseline.temporal_{method}"
    g = graph(producer,consumer,options=opts)
    p = UnifiedAlgorithmPipeline(platform_registry())
    result = p.run_graph(c,g,allow_method_replanning=False)
    assert [n["algorithm"] for n in result.report["graph"]["nodes"]]==[producer,C,consumer]
    d = result.data.dataset
    assert d[VAR+"__recovered"].isel(time=3).item()==1
    assert d[VAR].attrs["spatial_semantics"]=="point_estimate"
    assert d.attrs["source_role"]=="model_estimate"
    with pytest.raises(ValueError,match="per-entity"):
        p.run_graph(replace(c,parameters={}),g,allow_method_replanning=False)
    if opts:
        with pytest.raises(ValueError,match="per-entity"):
            p.run_graph(replace(c,target_lat=(*c.target_lat,31.20)),g,allow_method_replanning=False)
        substitute = graph(producer,consumer,options={"method":"idw"})
        with pytest.raises(ValueError,match="per-entity"):
            p.run_graph(c,substitute,allow_method_replanning=False)
        if method == "linear":
            at_edge = ds.copy(deep=True)
            at_edge[VAR].loc[dict(time=at_edge.time[0].values)] = np.nan
            with pytest.raises(ValueError,match="per-entity"):
                p.run_graph(replace(c,sources=(EcoDataBundle(at_edge),)),g,allow_method_replanning=False)
    keep = ds.isel(time=slice(4,None))
    with pytest.raises(ValueError,match="没有缺口") as skip:
        p.run_graph(replace(c,sources=(EcoDataBundle(keep),)),g,allow_method_replanning=False)
    assert skip.value.details["kind"]=="no_new_information"
    assert skip.value.trace[-1]["status"]=="SKIPPED_NO_NEW_INFORMATION"



@pytest.mark.parametrize("method", ["linear", "ffill"])
def test_actual_projected_to_wgs84_warp_can_supply_hourly_baseline_but_same_crs_cannot(method):
    from test_workflow_station_series import graph

    p = UnifiedAlgorithmPipeline(platform_registry())
    context,_ = pair()
    params = {"verified_station_target":context.parameters["verified_station_target"]}
    context = replace(context,parameters=params)
    a = "bridge.reproject_crs"
    opt = {"target_crs":"EPSG:4326","resampling":"nearest"}
    prep = {"nodes":[dict(id="project",algorithm=a,parents=["source:0"],
                          parameters={**opt,"target_crs":"EPSG:32649"})],"output":"project"}
    metric = p.run_graph(context,prep,allow_method_replanning=False).data.dataset
    assert metric[VAR].dims==("time","y","x")
    transformed = replace(context,sources=(EcoDataBundle(metric),))
    baseline=f"baseline.temporal_{method}"
    g = graph(a,baseline,options=opt)
    actual = p.run_graph(transformed,g,allow_method_replanning=False)
    assert [step["algorithm"] for step in actual.report["graph"]["nodes"]]==[a,C,baseline]
    out = actual.data.dataset
    assert out[VAR+"__recovered"].isel(time=3).item()==1
    expected=(out[VAR].isel(time=2)+out[VAR].isel(time=4)).item()*.5 if method=="linear" else out[VAR].isel(time=2).item()
    assert out[VAR].isel(time=3).item()==pytest.approx(expected)
    assert out["lat"].item()==LOCATION[0] and out["lon"].item()==LOCATION[1]
    with pytest.raises(ValueError,match="per-entity"):
        p.run_graph(context,g,allow_method_replanning=False)



def test_a_verified_conservative_areal_hourly_result_is_not_a_point_even_with_actual_survey():
    from test_workflow_station_series import graph

    c,_ = pair()
    ds = c.sources[0].dataset
    ds[VAR].attrs["spatial_semantics"]="cell_mean"
    params={"verified_station_target":c.parameters["verified_station_target"]}
    c=replace(c,target_lat=(30.3,30.7),target_lon=(110.3,110.7),parameters=params)
    a="spatial.regrid.conservative"
    b="baseline.temporal_nearest"
    p=UnifiedAlgorithmPipeline(platform_registry())
    direct={"nodes":[dict(id="actual",algorithm=a,parents=["source:0"],parameters={})],"output":"actual"}
    area=p.run_graph(c,direct,allow_method_replanning=False).data.dataset
    assert area[VAR].attrs["spatial_semantics"]=="cell_mean" and np.isfinite(area[VAR].values).any()
    g=graph(a,b,station_series="hourly")
    with pytest.raises(ValueError,match="conservative areal product is a separate background"):
        p.run_graph(c,g,allow_method_replanning=False)
    raw=replace(c,sources=(EcoDataBundle(area),),parameters={**params,"series_kind":"hourly"})
    assert not StationSeriesBridge().compatibility(raw).eligible
