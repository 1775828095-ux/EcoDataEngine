from pathlib import Path
import numpy as np
import pytest
import xarray as xr


def test_real_windowed_review_keeps_sample_rows_separate(tmp_path):
    """Run selection, group audit and final confirmation without a preset decision."""
    import pandas as pd
    from ecodata.desktop import windowed_grid_recipe as wr
    from rasterio.transform import from_origin
    from rasterio.crs import CRS
    times=pd.date_range('2020-01-01',periods=48)
    transform=from_origin(90,42,1,1)
    source=wr.Grid(CRS.from_epsg(4326),transform,8,8,None,None,times=times,temporal='instantaneous',support='grid_estimate',physical_definition='2 m air temperature')
    attrs=dict(quantity='air_temperature',unit='K',mutation_reservation=dict(status='RESERVED'), mutation_confirmation_times=times[-12:])
    wave=np.broadcast_to(np.repeat(np.array([-1.,1.,-1.,1.]),2),(8,8))
    pairs=[]
    for i in range(len(times)):
        offset=np.sin(i)*0.2
        left=(280. if i%2 else 300.)+offset+wave
        right=left+3 if i%2 else 300+offset+2*wave
        pairs.append((left,right))
    template=xr.Dataset(dict(air_temperature=(('time','y','x'),np.zeros((len(times),8,8)))),coords=dict(time=times))
    report,out = wr.grouped_window_product(attrs,[],source,source,transform,
        [(i,i) for i in range(len(times))],pairs,template,wr.Resampling.bilinear,
        api_key=None,progress=None)
    assert report["verdict"] == "DYNAMIC_VALIDATED"
    assert report["batch_review"]["status"] == "checked"
    assert report["delivery_review"]["reference_basis"] == "reduced_scale_grid_proxy"
    assert report["delivery_review"]["recommended"]
    assert not report["delivery_review"]["accuracy_recommended"]
    assert sum(report["assignment_counts"].values()) == 3072
    assert report["review_rows"] == 3072 and report["deployment_frames"] == 48
    assert np.isfinite(out.air_temperature).all()
    path = tmp_path/"regime.nc"
    out.to_netcdf(path)
    with xr.open_dataset(path) as saved:
        xr.testing.assert_allclose(saved,out)


FRAME_CASES={"fusion.wavelet_detail_transfer": dict(wavelet_level=1,detail_index=1,detail_strength=.6), "fusion.guided_filter": dict(guide_index=1,radius_pixels=2,relative_eps=.001),"spatial.wavelet_lowpass": dict(wavelet_level=1),"spatial.denoise_tv":dict(noise_multiplier=1.),"spatial.denoise_bilateral":dict(noise_multiplier=1.,sigma_spatial_pixels=2.), "spatial.median_filter":{}}


@pytest.mark.parametrize("op",FRAME_CASES)
def test_frame_blocks_match_registered_whole_frame_kernel(tmp_path,op):
    from ecodata.desktop.sampled_grid import _stream_graph
    from ecodata.algorithms.streaming_deployment import stream_frozen_graph
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.algorithms.contracts import AlgorithmContext
    from ecodata.core.schemas import EcoDataBundle
    reg=platform_registry()
    params=FRAME_CASES[op]
    n=2 if op.startswith("fusion.") else 1
    raw=dict(nodes=[dict(id="x",algorithm=op,parents=[f"source:{i}" for i in range(n)],
                         parameters=params)],output="x")
    graph=_stream_graph(raw,False)
    arrays=[]
    paths=[]
    for i in range(2):
        values=np.random.default_rng(i).normal(280,1,(3,16,16))
        data=xr.Dataset(dict(v=(("time","lat","lon"),values,
            dict(units="K",physical_variable="air_temperature",physical_definition="2m temperature",
                 temporal_semantics="instantaneous",spatial_semantics="grid_estimate"))),
            coords=dict(time=np.arange(3),lat=np.arange(16),lon=np.arange(16)),
            attrs=dict(source_id=f"source{i}",crs="EPSG:4326"))
        paths.append(tmp_path/f"input{i}.nc")
        data.to_netcdf(paths[-1])
        arrays.append(data)
    expected=[]
    plugin=reg.get(op)
    for t in range(3):
        ctx=AlgorithmContext(sources=tuple(EcoDataBundle(d.isel(time=t)) for d in arrays[:n]),
            variable="v",semantic_type="continuous",parameters=params)
        expected.append(plugin.run(ctx).data.dataset.v.values)
    strips=op=="spatial.median_filter"
    if not strips:
        with pytest.raises(ValueError,match="Whole spatial frames"):
            stream_frozen_graph(paths,"v",graph,tmp_path/"bad.nc",block_rows=5)
    for step in (1,3):
        result=stream_frozen_graph(paths,"v",graph,tmp_path/f"out{step}.nc",
                        block_rows=5 if strips and step==3 else None,block_frames=step)
        with xr.open_dataset(result["output"]) as out:
            np.testing.assert_allclose(out.v,np.stack(expected),rtol=1e-9,atol=1e-9)
        assert result["values_read_back"]==3*16*16


def test_nested_revision_can_expand_unbalanced_strata():
    from ecodata.desktop import recipe_trials as rt, sampling_risk as sr
    # Only three untouched units remain. The initial 3+3 draw is inconclusive.
    scope = rt.revision_scope(dict(inspected_indices=list(range(197)),population=200,unit="tile"))
    assert scope and scope["mode"]=="stratified"
    seen=[]
    review=sr.evaluate_revision_sample(200,"tile",seen.append,scope)
    assert review["status"]=="checked" and review["posterior_probability"]>=.95
    assert len(seen)>6 and len(seen)==len(set(seen))
    assert {197,198,199}<=set(seen)


def test_local_search_leaves_verified_complement_unchanged():
    from ecodata.algorithms.group_optimization import optimize
    from ecodata.algorithms.dynamic_regime_selection import RegimeNode, resolve_scale_budget, build_observable_pair_frame
    from ecodata.desktop.group_graph_trials import GraphTrials, development_feedback, grid_seeds
    days=np.repeat(np.arange(30),40)
    a=np.tile(np.arange(40.),30)
    truth=a+np.where(a<10,.3,.95)
    x=build_observable_pair_frame(a,a+1)
    predictions=dict(a=a,b=a+1)
    budget=resolve_scale_budget(len(a),days)
    runner=GraphTrials("temperature","K",2,lambda k,g:(a+.3,{}),grid_seeds())
    f=development_feedback(x,predictions,truth,"a",np.flatnonzero(days<20),budget,runner)
    assert f["action"]=="local_search"
    tree=RegimeNode(node_id="root",condition=f["condition"],left=dict(node_id="l"),right=dict(node_id="r"))
    _,log=optimize(tree,x,predictions,truth,days,days<20,days>=20,"a",budget,.01,.5,graph_trials=runner)
    good,=[entry for entry in log["groups"] if entry.get("protected")]
    assert good["selected"]=="b" and "graph_trials" not in good
    assert any(g["reason"]=="local_gain_verified" for g in log["groups"])


def test_failed_window_does_not_lose_cohort_or_touch_confirmation():
    from ecodata.algorithms.group_racing import WindowPrediction
    from ecodata.algorithms.dynamic_regime_selection import resolve_scale_budget, build_observable_pair_frame
    from ecodata.desktop.group_graph_trials import GraphTrials, development_feedback
    days=np.repeat(np.arange(10),30)
    a=np.arange(300.)
    seen=[]
    def invalid(i):
        seen.append(i)
        return np.full(30,np.nan)
    preds=dict(a=a,b=a+1,broken=WindowPrediction(days,invalid))
    feedback=development_feedback(build_observable_pair_frame(a,a+1),preds,a+1,"a",
        np.flatnonzero(days<5),resolve_scale_budget(len(a),days),GraphTrials("temperature","K",2,None,[]))
    assert feedback["invalid_candidates"]=={"broken":"ValueError"} and seen==[0]
    assert set(preds)=={"a","b"} and feedback["inspected"]==150


def test_gap_group_provider_is_scoped():
    from ecodata.algorithms.registered_graph import group_provider,recommendation_session
    def propose(message):
        raise AssertionError("no request during provider discovery")
    with recommendation_session(propose,variables=["t"]):
        assert group_provider("t") is None
        propose.supports_group_graphs=True
        assert group_provider("t") is propose and group_provider("rain") is None
    assert group_provider("t") is None


def test_rejected_uniform_action_runs_bounded_search_with_no_label_transfer():
    from ecodata.algorithms.dynamic_regime_selection import resolve_scale_budget, build_observable_pair_frame
    from ecodata.desktop.group_graph_trials import GraphTrials, development_feedback, grid_family_seeds
    a=np.arange(300.)
    calls=[]
    def execute(key,graph):
        calls.append(key)
        return a+.9,{}
    gt=GraphTrials("temperature","K",2,execute,grid_family_seeds(),
                   continuation=dict(feedback_action="global_search"))
    report=development_feedback(build_observable_pair_frame(a,a+1),dict(a=a,b=a+1),a+.9,"a",
        np.arange(200),resolve_scale_budget(len(a),np.arange(len(a))),gt)
    assert report["action"]==report["prior_action"]=="global_search"
    assert 1<len(calls)<=report["trial_limit"]<=16


def test_native_order_restored_after_spatial_kernel(tmp_path):
    from ecodata.desktop.sampled_grid import _stream_graph
    from ecodata.algorithms.streaming_deployment import stream_frozen_graph
    from ecodata.desktop.group_graph_trials import unary
    paths=[]
    raw=unary("spatial.wavelet_lowpass",wavelet_level=1)
    graph=_stream_graph(raw,False)
    data=xr.Dataset(dict(v=(("time","lat","lon"),np.random.default_rng(34).normal(280,3,(2,15,17)),
            dict(units="K",physical_variable="air_temperature",physical_definition="2m temperature",
                 temporal_semantics="instantaneous",spatial_semantics="grid_estimate"))),
            coords=dict(time=np.arange(2),lat=np.arange(15),lon=np.arange(17)),
            attrs=dict(source_id="source0",crs="EPSG:4326"))
    reverse=dict(lon=slice(None,None,-1),lat=slice(None,None,-1))
    outputs=[]
    for i,ds in enumerate((data,data.isel(reverse))):
        path=tmp_path/f"input{i}.nc"
        ds.to_netcdf(path)
        dest=tmp_path/f"result{i}.nc"
        stream_frozen_graph([path],"v",graph,dest,reverse_axes=tuple(reverse) if i else ())
        with xr.open_dataset(dest) as out:
            outputs.append(out.load())
    xr.testing.assert_allclose(outputs[0],outputs[1].isel(reverse))


def test_filtered_donors_are_actually_scored(tmp_path):
    """All real finite-only filters must reach comparison on identical gaps."""
    from ecodata.desktop.wrf_grid_gaps import run
    name='air_temperature'
    attrs=dict(units='K', physical_variable=name, data_kind='continuous',
               spatial_semantics='grid_estimate', temporal_semantics='instantaneous',physical_definition='2m temperature')
    y,x=np.indices((48,48))
    truth=280.+.1*y+.17*x+.4*np.sin(.3*x)
    def ds(values):
        return xr.Dataset({name:(('lat','lon'),values,attrs)},
                       coords={'lat':20+np.arange(48.)/10.,'lon':110+np.arange(48.)/10.},
                       attrs={'crs':'EPSG:4326'})
    a,b=truth.copy(),truth.copy()+.001
    a[2,3]=np.nan
    b[(x+2*y)%3==0]+=1.5
    b[:,15:25]+=1
    task=dict(action='fusion',quantity=name,unit='K',fields=[(0,name),(1,name)],recipes=[])
    scan=dict(rows=[dict(format='NetCDF'),dict(format='NetCDF')])
    r=run(scan,'C1:fusion',task,[ds(a),ds(b)],tmp_path,model_id='wrf')
    e=r['original_report'][0]['wrf_gap_trial']
    p=e['spatial_policy']

    logs=[p["feedback"],*p["group_optimization"]["groups"]]
    scored={item["graph"]["nodes"][0]["algorithm"] for log in logs
            for item in log.get("graph_trials",[]) if item["status"]=="SCORED"
            and item["support"]["donor_cells"]>0}
    assert {k for k in FRAME_CASES if k.startswith("spatial.")}<=scored
    from io import BytesIO
    with xr.open_dataset(BytesIO(dict(r["files"])["product.nc"])) as product:
        observed=np.isfinite(a)
        np.testing.assert_allclose(product[name].values[observed],a[observed],rtol=0,atol=2.e-5)
        assert e["donor_cells"]<=e["original_missing_cells"]==1


def test_mixed_graph_still_requires_donor_control():
    from ecodata.desktop.wrf_grid_gaps import _donor_fallback,FALLBACK
    nodes=[dict(id="mix",algorithm="fusion.primary_weighted_mean",parents=["source:0","source:1"]),
           dict(id="fill",algorithm=FALLBACK,parents=["source:0","mix"],parameters=dict(primary_index=0))]
    assert not _donor_fallback(dict(output="fill",nodes=nodes))


def test_frozen_hourly_gap_rule_survives_new_dates_and_odd_chunks():
    from ecodata.desktop import spatial_group_policy as sp
    y,x=np.indices((32,32))
    a=np.broadcast_to(270.+x+y,(8,32,32))
    b=a+1.
    xx,yy=np.broadcast_to(x,a.shape),np.broadcast_to(y,a.shape)
    times=np.arange("2020-01-01","2020-01-05",dtype="datetime64[12h]").astype("datetime64[ns]")
    truth=np.where(np.arange(8)[:,None,None]%2,b,a)
    policy=sp.fit(a,b,xx,yy,truth,np.ones(a.shape,bool),dict(single=a,dual=b),
                  base="single",incumbent="dual",times=times)
    assert policy["status"]=="FROZEN",policy
    assert policy["tree"]["condition"]["feature"]=="hour"
    # Start the application on the opposite side of the split.
    later=times+np.timedelta64(30,"D")+np.timedelta64(12,"h")
    def resolve(key,ix):
        return dict(single=a,dual=b)[key].flat[ix]
    values,counts=sp.deploy(policy,a,b,xx,yy,b,resolve,chunk=313,times=later)
    np.testing.assert_allclose(values,np.where(np.arange(8)[:,None,None]%2,a,b))
    assert sum(counts.values())==a.size
    with pytest.raises(ValueError,match="calendar"):
        sp.deploy(policy,a,b,xx,yy,b,resolve)
