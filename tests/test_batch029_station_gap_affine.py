"""Only independently verified daily model gap estimates can feed prior affine."""
from contextlib import ExitStack
from io import BytesIO

import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.desktop.field_workflows import selected_result, verify
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_inputs import bind_workflow_inputs
from test_batch026_station_grid_gap_nearest import APP, OLD, V, daily, REGISTRY
from test_batch028_station_grid_cubic_gap import XY, x, y

B = "fusion.station_grid_affine"
SLOPE = 1.57
OFFSET = 2.4


def oracle(values, method):
    kernel = NearestNDInterpolator if method == "nearest" else LinearNDInterpolator
    answer=values.copy()
    for i in np.flatnonzero(np.isnan(values).any(axis=(1,2))):
        line=answer[i].ravel()
        ok=np.isfinite(line)
        line[~ok]=kernel(XY[ok],line[ok])(XY[~ok])
    return answer


def case(path, method, *, move=0., reference_only=0., bad=None):
    path.mkdir()
    def plane(n):
        return 5.+np.arange(n)[:,None,None]%13+(x-x.min())[None]*.000083+(y-y.min())[None]*.000064
    app=plane(len(APP));past=plane(len(OLD))
    app[8,2,3]+=move
    app[8,3,3]=np.nan
    past[[19,157,225],3,3]=np.nan
    pred=oracle(app,method)[:,3,3]
    model=oracle(past,method)[:,3,3]
    l=(17.+np.arange(len(APP))%11).astype(float)
    l[[8,31]]=np.nan
    live=daily(APP,app)
    gauge=daily(APP,l[:,None,None],site=True,role="observations")
    raw_past=daily(OLD,past,role="historical_simulation")
    measure=daily(OLD,(SLOPE*model+OFFSET+reference_only)[:,None,None],site=True,role="training_reference")
    if bad=="held":
        measure.attrs["split"]="final_test"
    if bad=="edge":
        live[V].values[3,0,0]=np.nan
    if bad=="clock":
        raw_past.time_bounds.values[13,0]+=np.timedelta64(1,"h")
    if bad=="field":
        live[V].attrs["spatial_semantics"]="cell_mean"
    if bad=="many":
        raw_past[V].values[:70,3,3]=np.nan
    if bad=="not site":
        live[V].values[8,3,3]=pred[8]
        live[V].values[8,2,3]=np.nan
    for i,f in enumerate([live,gauge,raw_past,measure]):
        f.to_netcdf(path/f"{i:02}.nc")
    scan,_=Scanner().scan(path)
    ids=[next(f"D{i}.F{j}" for j,field in enumerate(src["fields"],1) if field["name"]==V)
         for i,src in enumerate(scan["rows"],1)]
    a=f"reconstruction.grid_gap_{method}"
    params=dict(grid_gap_recovery=True,**({"grid_gap_interior_only":True} if method=="linear" else {}))
    graph=[dict(id="gap",algorithm=a,parents=[ids[0]],parameters=params),
           dict(id="fuse",algorithm=B,parents=["gap"],parameters={})]
    opt=field_workflow_option(dict(graph=dict(nodes=graph,output="fuse"),variable=V),
                  dict(id="new-independent-earlier-affine",field_workflow_protocol=make_field_workflow_protocol(scan,dict(fields=ids),{},{})))
    return scan,opt,pred,gauge


def select(path, method, **kw):
    s,r,pred,gauge=case(path,method,**kw)
    verify(s,[r]);assert r["field_trial_passed"],r["field_trials"]
    report=selected_result(s,r)
    meta=report["original_report"][0]
    assert meta["output_read_back"] and "formal_acceptance" not in meta
    assert [node["algorithm"] for node in meta["executed_graph"]["nodes"]]==[f"reconstruction.grid_gap_{method}",B]
    detail=next(t["outputs"]["field"]["metadata"]["report"] for t in meta["trace"] if t["operation"]==B)
    assert detail["training_pairs"]==366 and detail["filled"]==2 and not detail["reference_used"]
    fit=detail["historical_replay"]
    assert not fit["application_labels_used_for_fitting"]
    gap=fit[f"checked_{method}_grid_gap"]
    assert gap["application"]["site_days"]==1 and gap["earlier"]["site_days"]==3
    with xr.open_dataset(BytesIO(report["files"][0][1])) as out:
        v=out[V].values[:,0,0]
        target=gauge[V].values[:,0,0]
        good=np.isfinite(target)
        np.testing.assert_array_equal(v[good],target[good])
        np.testing.assert_allclose(v[~good],pred[~good]*SLOPE+OFFSET+kw.get("reference_only",0.),rtol=0,atol=1e-9)
        np.testing.assert_array_equal(out.time_bounds,gauge.time_bounds)
        np.testing.assert_array_equal(np.flatnonzero(out[V+"__recovered"]),[8,31])
    return v,pred


@pytest.mark.parametrize("method",["nearest","linear"])
def test_exact_affine_uses_real_A_gap_and_separate_earlier_gauge(tmp_path,method):
    a,a_model=select(tmp_path/"real",method)
    b,b_model=select(tmp_path/"A-only",method,move=4.)
    c,_=select(tmp_path/"earlier-gauge-only",method,reference_only=.8)
    assert np.flatnonzero(abs(b-a)>1e-9).tolist()==[8]
    assert b[8]-a[8]==pytest.approx((b_model[8]-a_model[8])*SLOPE)
    assert np.flatnonzero(abs(c-a)>1e-9).tolist()==[8,31]


@pytest.mark.parametrize("method,bad,message",[
    ("nearest","held","Missing checked earlier"),("nearest","not site","actual model grid recovery"),
    ("nearest","field","modeled grid estimates"),("linear","edge","isolated interior"),
    ("linear","clock","interval"),("linear","many","gapped-plane work budget"),
])
def test_illegitimate_source_or_historical_replay_refused(tmp_path,method,bad,message):
    s,r,_,_=case(tmp_path/"reject",method,bad=bad)
    with pytest.raises(ValueError,match=message),ExitStack() as stack:
        c,g,_=bind_workflow_inputs(s,r["field_bindings"],r["graph"],stack,full=True,
                          resources=r.get("resource_bindings"),variable=V,registry=REGISTRY,task_id=r["task"])
        UnifiedAlgorithmPipeline(REGISTRY).run_graph(c,g,auto_bridge=False,allow_method_replanning=False)
