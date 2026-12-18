import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dynamic_regime_selection import build_observable_pair_frame
from ecodata.algorithms.streaming_deployment import stream_frozen_graph
from ecodata.desktop import recipe_trials as trials
from ecodata.desktop.recommendations import recommend_regime_plan
from ecodata.desktop.sampled_grid import _graph


def test_precision_is_for_defect_count_only():
    x = np.arange(280,300,dtype=np.float32)
    def run(v):
        return trials.score(v,x,x,"independent",retained=x,
                            request=dict(variable="air_temperature",unit="K"))
    metrics, issue = run(np.nextafter(x,np.float32(400)))
    assert not issue and metrics["candidate"]["RMSE"] > 0
    assert run(x+.1)[1]=="recipe_score_below_single_source"
    assert run(x*np.nan)[1]=="recipe_output_missing_on_reference"


def test_adaptive_review_and_diagnosis():
    checked = []
    def check(i):
        checked.append(i)
        if len(checked)<=3:
            return dict(unit=str(i),rule="regression")
    r = trials.sample_acceptance(5000,"date",check,excluded=[12],seed=11)
    assert r["inspected"]>126 and len(checked)==len(set(checked)) and 12 not in checked
    assert r["posterior_probability"]>=.95 and r["rejectable_share"]==.05
    assert trials.audit(5,"time",lambda i:(i,None,"insufficient_score_support"))[
        "acceptance_sampling"]["feedback"]["action"]=="check_reference"
    rows = [dict(unit=f"{d}/{i}/0") for d in range(6) for i in range(4)]
    def feedback(items):
        return trials.audit_feedback(dict(failed=len(items),failures=items,scored=len(rows)),rows)
    assert feedback(rows[:4])["axis"]=="time"
    assert feedback(rows[::4])["axis"]=="region"
    assert feedback(rows)["action"]=="global_search"


def learn(change=0):
    a = np.tile(np.arange(24,dtype=float),60)
    days = np.repeat(np.arange(60),24)
    sealed = days>=45
    tree = dict(node_id="root",condition=dict(feature="source_0",op="<",threshold=12),
                left=dict(node_id="low",candidate_id="a"),right=dict(node_id="high",candidate_id="b"))
    return recommend_regime_plan(build_observable_pair_frame(a,a+1),dict(a=a,b=a+1),
        a+np.where(a<12,.65,1)+change*sealed, days,confirmation_mask=sealed,
        fixed_strata=np.zeros(len(a)),baseline_id="a",task_id="windowed_grid_fusion",
        initial_classification=tree,refine_groups=True,review_unit="mm")


def test_confirmation_does_not_refit():
    r = learn()
    assert r["verdict"]=="DYNAMIC_VALIDATED", (r["group_optimization"],r["pruned_log"])
    assert r["batch_review"]["status"]=="checked"
    other = learn(10)
    assert other["frozen_tree"]==r["frozen_tree"]
    assert other["group_optimization"]==r["group_optimization"]
    assert other["verdict"]!="DYNAMIC_VALIDATED"


@pytest.mark.parametrize("frames",[1,4])
def test_applies_same_groups_at_new_positions(tmp_path,frames):
    r = learn()
    branches = dict(a=_graph(0,False),b=_graph(1,False))
    deployed = dict(**branches["a"],regime=r["frozen_tree"],branches=branches,
                    mixes=r["group_optimization"]["recipes"])
    a = np.arange(120,dtype="float32").reshape(5,24)%24
    paths = []
    for i,v in enumerate([a,a+1]):
        attrs = dict(units="mm",physical_variable="precipitation_amount",
            spatial_semantics="grid_estimate",temporal_semantics="instantaneous")
        ds = xr.Dataset(dict(p=(("time","point"),v,attrs)),coords=dict(time=np.arange(5),point=np.arange(24)))
        path = tmp_path/f"{i}.nc"
        ds.to_netcdf(path,engine="netcdf4")
        paths.append(path)
    receipt = stream_frozen_graph(paths,"p",deployed,tmp_path/"out.nc",block_frames=frames)
    with xr.open_dataset(receipt["output"]) as out:
        np.testing.assert_allclose(out.p,a+np.where(a<12,.65,1),atol=2e-6)
    assert sum(receipt["assignment_counts"].values())==120
    assert not receipt["selection_performed"]



def test_group_rollback_is_local():
    from ecodata.algorithms.dynamic_regime_selection import RegimeNode, resolve_scale_budget
    from ecodata.algorithms.group_optimization import optimize
    days = np.repeat(np.arange(12),60)
    a = np.tile(np.arange(60),12).astype(float)
    train = days<6
    truth = a+np.where(a<10, np.where(train,1,0),np.where(a<20,1,0))
    leaf = lambda k: dict(node_id=k,candidate_id="a")
    split = lambda k: dict(feature="source_0",op="<",threshold=k)
    tree = RegimeNode(node_id="root",condition=split(10),left=leaf("unstable"),
        right=dict(node_id="rest",condition=split(20),left=leaf("stable"),right=leaf("base")))
    frozen, report = optimize(tree,build_observable_pair_frame(a,a+1),dict(a=a,b=a+1),
        truth,days,train,~train,"a",resolve_scale_budget(len(a),days,scale_tier="small"),.01,.5)
    assert frozen.left.candidate_id=="a" and frozen.right.left.candidate_id=="b"
    assert report["groups"][0]["reason"]=="local_validation_failed"
    assert max(len(g["rounds"]) for g in report["groups"])<=3


def test_window_deploys_uncropped_and_matches_original_dates(monkeypatch):
    from types import SimpleNamespace
    import pandas as pd
    from ecodata.desktop import recommendations, windowed_grid_recipe as wr
    from rasterio.transform import from_origin
    from rasterio.crs import CRS
    times = pd.date_range("2020-01-01",periods=10)
    source = SimpleNamespace(times=times,crs=CRS.from_epsg(4326))
    attrs = dict(quantity="temp",unit="K",mutation_reservation=dict(status="RESERVED"),
                 mutation_confirmation_times=times[8:])
    selected = [(i,i) for i in range(2,10)]
    sample = [(np.ones((8,8)),np.full((8,8),2.)) for _ in selected]
    template = xr.Dataset(dict(temp=(("time","y","x"),np.zeros((10,12,12)))),coords=dict(time=times))
    transform = from_origin(0,12,1,1)
    def deployment():
        for i in reversed(range(10)):
            yield i,np.full((12,12),float(i)),np.full((12,12),i+2.),transform
    def frozen(*args,**kwargs):
        return dict(verdict="DYNAMIC_VALIDATED",frozen_tree=dict(node_id="root",
            condition=dict(feature="source_0",op="<",threshold=4),
            left=dict(node_id="early",candidate_id="secondary_grid"),
            right=dict(node_id="late",candidate_id="primary_grid")))
    monkeypatch.setattr(recommendations,"recommend_regime_plan",frozen)
    r,out = wr.grouped_window_product(attrs,[],source,source,transform,selected,sample,template,
        wr.Resampling.bilinear,api_key=None,progress=None,deployment=deployment())
    assert out.temp.shape==(10,12,12)
    assert r["assignment_counts"]["secondary_grid"]==4*12*12
    for i in range(10):
        np.testing.assert_equal(out.temp.values[i],i+2 if i<4 else i)



def test_calendar_and_location_follow_native_grid_order(tmp_path):
    import pandas as pd
    paths = []
    for i in (0,1):
        v = np.full((4,2,3),i+1,dtype="float32")
        attrs = dict(units="mm",physical_variable="precipitation_amount",
                     spatial_semantics="grid_estimate",temporal_semantics="instantaneous")
        ds = xr.Dataset(dict(p=(("time","lat","lon"),v,attrs)),coords=dict(
            time=pd.date_range("2024-01-30",periods=4),lat=[10.,11.],lon=[2.,3.,4.]))
        path = tmp_path/f"{i}.nc"
        ds.to_netcdf(path,engine="netcdf4")
        paths.append(path)
    tree = dict(node_id="root",condition=dict(feature="month",op=">",threshold=1),
        right=dict(node_id="jan",candidate_id="a"),
        left=dict(node_id="feb",condition=dict(feature="latitude",op=">",threshold=10.5),
            left=dict(node_id="north",candidate_id="b"),right=dict(node_id="south",candidate_id="a")))
    g = dict(_graph(0,False),regime=tree,grid_features=True,branches=dict(a=_graph(0,False),b=_graph(1,False)))
    report = stream_frozen_graph(paths,"p",g,tmp_path/"output.nc",block_frames=3)
    expected = np.ones((4,2,3))
    expected[2:,1,:] = 2
    with xr.open_dataset(report["output"]) as ds:
        np.testing.assert_equal(ds.p.values,expected)
