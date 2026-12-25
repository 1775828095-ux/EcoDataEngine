"""Controlled regressions and blockwise output oracle. Does not need source data."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import netCDF4 as nc
import numpy as np
import pandas as pd
import psutil

from ecodata.algorithms import dynamic_regime_selection as dr
from ecodata.algorithms.group_optimization import materialize, optimize
from ecodata.algorithms.streaming_deployment import stream_frozen_graph
from ecodata.desktop import paired_risk
from ecodata.desktop.recommendations import recommend_regime_plan
from ecodata.desktop.sampled_grid import _graph


def stress(safe):
    """A small region degrades; global daily error still beats the control."""
    day = np.repeat(np.arange(40), 20)
    risk = np.tile(np.arange(20)<4, 40)
    x = pd.DataFrame(dict(area=risk.astype(int)))
    tree = dr.RegimeNode(node_id="root",candidate_id="all",
                         condition=dict(feature="area",op=">",threshold=.5),
                         left=dict(node_id="risk",candidate_id="all"),
                         right=dict(node_id="stable",candidate_id="all"))
    pulse = np.where(day%5 == 0, 2., np.where(day<20, .1, 1.1))
    preds = {"base":np.ones(len(x)), "all":np.where(risk,1.6,.15),
             "local":np.where(risk,pulse,3.)}
    if safe:
        preds["safe"] = np.where(risk,.95,3.)
    chosen, log = optimize(tree,x,preds,np.zeros(len(x)),day,day<20,day>=20,"base",
                           dr.resolve_scale_budget(len(x),day),.01,.5,peak_limit=paired_risk.PEAK_LIMIT)
    materialize(preds,log["recipes"],log["recipes"])
    # An independent panel with pre-specified spikes at different positions.
    later = day+40
    preds["local"] = np.where(risk,np.where(later%7==1,2.,1.1),3.)
    materialize(preds,log["recipes"],log["recipes"])
    y, keys = dr.apply_frozen_policy(chosen,x,preds)
    return dict(alternative=safe, stable=chosen.right.candidate_id, risk=chosen.left.candidate_id,
                severe_region_days=int((y[risk].reshape(40,4).mean(axis=1)>1+paired_risk.PEAK_LIMIT).sum()),
                rmse=float(np.sqrt(np.mean(y*y))), repaired=log["local_repair"])


def routes():
    result = []
    for tree in [False,True]:
        original = paired_risk.propose
        try:
            if tree:
                paired_risk.propose = lambda *args: None
            hour = np.tile(np.arange(24,dtype=float),100)
            days = np.repeat(np.arange(100),24)
            def run(offset):
                return recommend_regime_plan(pd.DataFrame(dict(hour=hour)),
                    dict(base=hour,adjusted=hour+1),hour+(hour>=9)+offset*(days>=75),
                    days,task_id="paired_fusion",confirmation_mask=days>=75,
                    refine_groups=True,review_unit="mm",baseline_id="base",seed=42,
                    fixed_strata=np.zeros(len(hour)))
            good, shifted = run(0),run(-10)
            assert good["frozen_tree"] == shifted["frozen_tree"]
            result.append(dict(origin=good["rule_origin"],normal=good["verdict"],
                               shifted=shifted["verdict"],tree_unchanged=True))
        finally:
            paired_risk.propose = original
    return result


def learn_grid_rule():
    """Unseen output grids use this frozen split; no full-image labels enter training."""
    dates = np.repeat(np.arange(80), 20)
    contrast = np.tile([1., 49., 1., 51., 1.], 320)
    # Same paired alternatives as the production graphs below. Truth is
    # specified analytically for the controlled test only.
    a = np.repeat(np.arange(80, dtype=float) + 100., 20)
    target = a + 2 * (contrast > 20.)
    report = recommend_regime_plan(
        pd.DataFrame(dict(spatial_gradient=contrast)), dict(a=a, blend=a+2),
        target, dates, task_id="windowed_grid_fusion", variable="PM10", review_unit="ug/m3",
        baseline_id="a", refine_groups=True, confirmation_mask=dates >= 60,
        fixed_strata=np.zeros(len(dates)), seed=42)
    if report["verdict"] != "DYNAMIC_VALIDATED" or not report["batch_review"]["status"] == "checked":
        raise AssertionError((report["verdict"], report.get("pruned_log")))
    return report


def stream(work, count, learned=False, block_frames=4):
    paths = []
    plane = np.indices((512,512)).sum(0).astype("f4")
    plane[:,::61] += 50.
    plane = plane.astype("f4")
    for j in (0,1):
        path = work/f"input{j}.nc"
        paths.append(path)
        with nc.Dataset(path, "w") as ds:
            for name, size in [("time",count),("lat",512),("lon",512)]:
                ds.createDimension(name,size)
                coord = ds.createVariable(name,"i4",(name,))
                coord[:] = np.arange(size)
            v = ds.createVariable("pm", "f8" if learned else "f4", ("time","lat","lon"))
            v.setncatts(dict(physical_variable="PM10", units="ug/m3",
                            spatial_semantics="grid_estimate", temporal_semantics="instantaneous"))
            for i in range(count):
                v[i] = plane+i+8*j
    rule = dict(node_id="root",condition=dict(feature="spatial_gradient",op=">",threshold=20.),
                left=dict(node_id="high",candidate_id="blend"),right=dict(node_id="low",candidate_id="a"))
    audit = {}
    if learned:
        report = learn_grid_rule()
        rule = report["frozen_tree"]
        audit = dict(tree=rule, method=report["rule_origin"], decision=report["verdict"],
                     selection_rows=report["discovery_fit_rows"],
                     confirmation_rows=report["three_way_confirmation"]["equal_sample_count"])
    graph = dict(_graph(0,False),regime=rule,environment=dict(variable="PM10",unit="ug/m3"),
                 branches={"a":_graph(0,False),"blend":_graph(0,False,.75)})
    r = stream_frozen_graph(paths,"pm",graph,work/"result.nc",block_frames=block_frames)
    # Independent full-frame finite differences, no calls to the router.
    jumps = np.abs(np.diff(plane,axis=1))>20
    affected = np.pad(jumps,((0,0),(0,1))) | np.pad(jumps,((0,0),(1,0)))
    max_error = 0.
    with nc.Dataset(r["output"]) as f:
        for i in range(count):
            actual = np.asarray(f["pm"][i])
            expected = (plane+i+2*affected).astype(actual.dtype)
            if learned:
                # The executor's normalized weighted sum and a+2 can round
                # differently. Keep routing exact, separately bound roundoff.
                np.testing.assert_array_equal(actual != plane+i, affected)
                error = np.abs(actual-expected)
                if not np.all(error <= 2*np.spacing(expected)):
                    raise AssertionError("More than two representable steps from the independent oracle")
                max_error = max(max_error, float(error.max()))
            else:
                np.testing.assert_array_equal(actual,expected)
    assert r["assignment_counts"]["blend"] == int(affected.sum())*count
    mem = psutil.Process().memory_info()
    return dict(frames=count, oracle="exact_routing_2ulp" if learned else "exact",
                max_absolute_difference=max_error, peak_working_set_bytes=getattr(mem,"peak_wset",None),
                learning=audit, blocks=r["blocks"], block_frames=r["block_frames"],
                output_file_bytes=r["output_file_bytes"], input_file_bytes=r["input_file_bytes"],
                **{k:r[k] for k in ("assignment_counts","values_read_back","sha256_numeric","wall_seconds")})


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--frames",type=int)
    parser.add_argument("--block-frames",type=int,default=4)
    parser.add_argument("--learn",action="store_true")
    args = parser.parse_args()
    if args.frames:
        with TemporaryDirectory() as folder:
            report = stream(Path(folder),args.frames,args.learn,args.block_frames)
    else:
        report = dict(routes=routes(),mechanism=[stress(s) for s in (False,True)])
    print(report)
    args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
