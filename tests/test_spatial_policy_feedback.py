import numpy as np
import pytest

from ecodata.desktop import recipe_trials, sampling_risk


def test_expand_stratified_without_duplicates():
    scope = dict(mode="stratified", population=5000, previous=list(range(63)), development_new=[], seed=9)
    def check(i):
        if i >= 63 and not seen:
            seen.append(i)
            return dict(rule="regression")
    seen = []
    result = sampling_risk.evaluate_revision_sample(5000, "cell", check, scope)
    assert len(result["sampling_limits"]) > 1
    assert len(set(result["inspected_indices"])) == result["inspected"] > 126
    assert result["failed"] == 1 and result["posterior_probability"] >= .95
    assert result["strata"][0]["inspected"] == 63


@pytest.mark.parametrize("fault", ["no_finite_reference", "missing_baseline"])
def test_reference_failure_keeps_original_cohort(fault):
    x = np.arange(4.)
    def check(i):
        bad = x * np.nan
        control, ref = (bad, x) if fault == "missing_baseline" else (x, bad)
        return i, *recipe_trials.score(x, control, ref, "spatial", retained=x)
    result = recipe_trials.audit(3, "cell", check, seed=1)
    assert result["status"] == "pending"
    assert result["acceptance_sampling"]["feedback"]["reference_issues"] == [fault]
    assert not recipe_trials.needs_revision(result)

def test_disjoint_tiles_and_out_of_sample_routing():
    from ecodata.desktop import spatial_group_policy as sp
    y,x = np.indices((40,40))
    a = 20.+x+y
    b = a+1
    truth = np.where(x<20,b,a)
    select = (x+y)%3==0
    policy = sp.fit(a,b,x,y,truth,select,dict(left=a,right=b),base="left",incumbent="left")
    assert policy["status"] == "FROZEN", policy
    assert not set(policy["discovery_tiles"]).intersection(policy["validation_tiles"])
    def run(n):
        return sp.deploy(policy,a,b,x,y,a,lambda key,i: {"left":a,"right":b}[key].flat[i],chunk=n)
    values,counts = run(39)
    np.testing.assert_array_equal(values,truth)
    assert counts["right"] == counts["left"] == 800
    np.testing.assert_array_equal(run(65536)[0],values)
    assert sp.confirm(policy,x,y,truth,~select,values,a,"air_temperature","K")
    corrupted = np.where(select,truth,a-10)
    again = sp.fit(a,b,x,y,corrupted,select,dict(left=a,right=b),base="left",incumbent="left")
    assert again["tree"] == policy["tree"]
    assert not sp.confirm(again,x,y,corrupted,~select,values,a,"air_temperature","K")


def test_modflow_policy_uses_distinct_regions():
    from types import SimpleNamespace
    import xarray as xr
    from ecodata.desktop.modflow6_fusion import fuse
    field = "hydraulic_conductivity"
    n = 48
    y,x = np.indices((n,n))
    first = 20.+x+y
    other = first+4.
    truth = first+np.where(x<24,.4,3.)
    def source(values, key):
        data = xr.DataArray(values,dims=("y","x"),attrs={"units":"m/day"},
                coords=dict(y=4000000.+100*y[:,0],x=500000.+100*x[0]))
        return SimpleNamespace(values=data,name=field,source=key,metadata=dict(provenance="benchmark"))
    a,b,ref = source(first,"a"),source(other,"b"),source(truth,"ref")
    grid = xr.Dataset({field:a.values},attrs={"crs":"EPSG:32648"})
    out,report = fuse(grid,(a,b,ref,[]),None,lambda _:None)
    assert report["spatial_policy"]["status"]=="FROZEN", str(report["spatial_policy"])[:700]
    assert report["default"]=="fusion"
    assert report["spatial_policy"]["audit"]["status"]=="checked"
    np.testing.assert_allclose(out.values,truth,atol=1.e-6)
    from ecodata.desktop.modflow6 import _summary
    assert _summary(report).count("1152 个单元") == 2
    assert report["selected_policy"]["branches"] == report["spatial_policy"]["branches"]


@pytest.mark.parametrize("abrupt",[True,False])
def test_static_grid_with_independent_reference(abrupt):
    import xarray as xr
    from rasterio.crs import CRS
    from rasterio.transform import from_origin
    from ecodata.desktop import windowed_grid_recipe as wr
    from ecodata.algorithms.platform_search import BlockedSearchValidation, BlockedReference
    n = 48
    y,x = np.indices((n,n))
    a = 270.+.2*x+.1*y if abrupt else 240.+x+.5*y
    b = a+2.
    truth = np.where(x<24,a+.3,a+1.7)
    lon,lat = 100.+np.arange(n)*.1,30.-np.arange(n)*.1
    name = "air_temperature"
    attrs = dict(units="K",physical_variable=name,temporal_semantics="static",spatial_semantics="grid_estimate")
    ref = xr.DataArray(truth,dims=("lat","lon"),coords=dict(lat=lat,lon=lon),name=name,attrs=attrs)
    ds = ref.copy(data=a).rename({"lat":"y","lon":"x"}).to_dataset().assign_attrs(crs="EPSG:4326")
    affine = from_origin(99.95,30.05,.1,.1)
    grid = wr.Grid(CRS.from_epsg(4326),affine,n,n,None,None,support="grid_estimate",physical_definition=name)
    task = dict(quantity=name,unit="K",static_selection_reference=BlockedSearchValidation(
        ref.where((x+y)%2==0).assign_attrs(split="search_validation"),name,axes=["space"]),
        static_independent_reference=BlockedReference(
        ref.where((x+y)%2==1).assign_attrs(split="independent_validation"),name,axes=["space"]))
    r,out = wr.grouped_static_product(task,grid,grid,affine,a,b,ds,wr.Resampling.bilinear)
    if abrupt:
        assert any(item["reason"]=="excessive_boundary_jump" for item in r["pruned"])
        assert r["status"]=="GROUP_AUDIT_FAILED" and out is None
        return
    assert r["status"]=="FROZEN",str(r)[:750]
    assert r["accuracy_confirmed"],r.get("delivery_review")
    assert out[name].dims==("y","x")
    np.testing.assert_allclose(out[name],truth,atol=1.e-6)


def test_daily_precipitation_needs_separate_review_and_matching_bounds():
    import xarray as xr
    from ecodata.desktop.independent_alignment import grouped_daily
    t = np.arange("2020-01-01","2020-01-17",dtype="datetime64[D]").astype("datetime64[ns]")
    attrs = dict(units="mm",temporal_semantics="accumulation",spatial_semantics="cell_mean")
    values = np.random.default_rng(19).uniform(1,8,(len(t),8,8))
    a = xr.Dataset(dict(precipitation=(("time","lat","lon"),values,attrs),
                        time_bounds=(("time","bounds"),np.column_stack((t,t+np.timedelta64(1,"D"))))),
                   coords=dict(time=t,lat=np.arange(8.)+30,lon=np.arange(8.)+90),
                   attrs=dict(time_basis="UTC",crs="EPSG:4326"))
    b = a.copy(deep=True)
    b.precipitation.values[:] += .25
    inputs = [("a",a),("b",b)]
    assert grouped_daily(inputs,{},{} )[0]["verdict"] == "UNAVAILABLE"
    request = dict(recommendation_isolation=dict(status="RESERVED"),confirmation_times=list(map(str,t[-4:])))
    report, output = grouped_daily(inputs,request,{})
    assert report["available_frames"] == 16 and not report["accuracy_confirmed"]
    assert report["reference_basis"] == "reduced_scale_grid_proxy"
    assert all(r["drawn"] == 64 and r["comparable"] == 36 for r in report["sample_support"])
    if output is not None:
        assert output.precipitation.shape == values.shape and report["delivery_review"]["recommended"]
    b.time_bounds.values[-1,1] += np.timedelta64(1,"h")
    with pytest.raises(ValueError,match="UTC"):
        grouped_daily(inputs,request,{})


def test_gaps_frozen_dispatch_preserves_observed_cells():
    import xarray as xr
    from ecodata.desktop.wrf_grid_gaps import _group_recovery
    y,x = np.indices((48,48))
    a = 20.+x+y
    truth = np.where(x<24,a+1,a)
    left = xr.Dataset(dict(t=(("lat","lon"),truth)),coords=dict(lat=y[:,0],lon=x[0]))
    right = left.copy(deep=True)
    right.t.values[:] = a+1
    held = left.t.copy(data=(x+y)%3==0)
    def recover(primary,donor):
        gap = primary.t.isnull()
        return primary.fillna(primary.t.copy(data=a)), primary.fillna(donor), gap, ~gap
    policy, run, score = _group_recovery("t",left,right,held,None,None,[],[],None,recover,"K")
    assert policy["status"] == "FROZEN", policy
    missing = left.t.copy(data=(x+y)%3==1)
    _,out,used,interpolated = run(left.where(~missing),right)
    np.testing.assert_array_equal(out.t,truth)
    np.testing.assert_array_equal(used,missing & (x<24))
    np.testing.assert_array_equal(interpolated,missing & (x>=24))
    assert score["dual_rmse"] < score["single_rmse"]


@pytest.mark.parametrize("block",[1,4])
def test_compose_time_separable_branches(tmp_path,block):
    import xarray as xr
    from ecodata.desktop.sampled_grid import _stream_graph
    from ecodata.algorithms.streaming_deployment import stream_frozen_graph
    a = np.arange(35,dtype="float32").reshape(7,5)-5
    a[::2,2] = np.nan
    b = np.ones_like(a)*3
    paths = []
    for i,v in enumerate([a,b]):
        attrs = dict(units="mm",physical_variable="precipitation_amount",
                     spatial_semantics="grid_estimate",temporal_semantics="instantaneous")
        path = tmp_path/f"s{i}.nc"
        xr.Dataset(dict(p=(("time","point"),v,attrs)),coords=dict(time=np.arange(7),
            point=np.arange(5))).to_netcdf(path,engine="netcdf4")
        paths.append(path)
    nodes = [dict(id=f"p{i}",algorithm="constraint.series_nonnegative",
                  parents=[f"source:{i}"],parameters={}) for i in (0,1)]
    nodes.append(dict(id="both",algorithm="fusion.series_missing_fallback",
                      parents=["p0","p1"],parameters=dict(primary_index=0)))
    graph = _stream_graph(dict(nodes=nodes,output="both"),True)
    receipt = stream_frozen_graph(paths,"p",graph,tmp_path/"full.nc",block_frames=block,
                                  model_constraints=dict(nonnegative=True))
    with xr.open_dataset(receipt["output"]) as ds:
        np.testing.assert_array_equal(ds.p,np.where(np.isfinite(a),np.maximum(a,0),b))
    assert receipt["values_read_back"]==a.size
