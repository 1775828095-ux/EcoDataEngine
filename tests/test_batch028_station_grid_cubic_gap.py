"""Scanner trial on native in-footprint cubic model estimates, not measured fills."""
from contextlib import ExitStack
from io import BytesIO

import numpy as np
import pytest
import xarray as xr
from pyproj import Transformer
from scipy.interpolate import CloughTocher2DInterpolator

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.desktop.field_workflows import selected_result, verify
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_inputs import bind_workflow_inputs
from test_batch026_station_grid_gap_nearest import APP, OLD, LAT, LON, V, daily, REGISTRY

A = "reconstruction.grid_gap_cubic"
B = "fusion.station_grid_ratio"
MODES = dict(grid_gap_recovery=True, grid_gap_interior_only=True)
FACTOR = 1.73
xx, yy = np.meshgrid(LON, LAT)
x, y = Transformer.from_crs("EPSG:4326",32649,always_xy=True).transform(xx,yy)
XY = np.column_stack([x.ravel(), y.ravel()])


def actual_cubic(Array):
    result=Array.copy()
    for k in np.flatnonzero(np.isnan(Array).any((1,2))):
        f=result[k].ravel()
        good=np.isfinite(f)
        f[~good]=CloughTocher2DInterpolator(XY[good],f[good])(XY[~good])
    return result


def edition(path, *, move=0., prior_move=0., fault=None):
    path.mkdir()
    def grids(n):
        return 4.+np.arange(n)[:,None,None]%17+(x-x.min())[None]*.00007+(y-y.min())[None]*.000083
    cur=grids(len(APP));prev=grids(len(OLD))
    cur[8,3,4]+=move
    cur[8,3,3]=np.nan
    prev[[19,157,225],3,3]=np.nan
    expected=actual_cubic(cur)[:,3,3]
    old_expected=actual_cubic(prev)[:,3,3]
    measured=(22.+np.arange(len(APP))%14).astype(float)
    measured[[8,31]]=np.nan
    raw=daily(APP,cur)
    prior=daily(OLD,prev,role="historical_simulation")
    s=daily(APP,measured[:,None,None],site=True,role="observations")
    h=daily(OLD,((FACTOR+prior_move)*old_expected)[:,None,None],site=True,role="training_reference")
    if fault=="edge":
        raw[V].values[0,0,0]=np.nan
    if fault=="diagonal":
        raw[V].values[8,2,2]=np.nan
    if fault=="overshoot":
        raw[V].values[8]=1.
        raw[V].values[8,3,3]=np.nan
        raw[V].values[8,2,2]=100.
    if fault=="wide-gaps":
        prior[V].values[:80,3,3]=np.nan
    if fault=="fake-obs":
        s.attrs["source_role"]="model_estimate"
    if fault=="held":
        h.attrs["split"]="final_test"
    if fault=="clock":
        prior.time_bounds.values[10,0]+=np.timedelta64(1,"h")
    if fault=="area":
        raw[V].attrs["spatial_semantics"]="cell_mean"
    if fault=="site":
        s=s.assign_coords(lat=s.lat+.0003);h=h.assign_coords(lat=h.lat+.0003)
    if fault=="untouched":
        raw[V].values[8,3,3]=expected[8]
        raw[V].values[8,2,2]=np.nan
    for i,d in enumerate([raw,s,prior,h]):
        d.to_netcdf(path/f"{i:02}.nc")
    scan,_=Scanner().scan(path)
    ids=[next(f"D{i}.F{j}" for j,z in enumerate(src["fields"],1) if z["name"]==V)
         for i,src in enumerate(scan["rows"],1)]
    nodes=[dict(id="recover",algorithm=A,parents=[ids[0]],parameters=MODES),
           dict(id="ratio",algorithm=B,parents=["recover"],parameters={})]
    opt=field_workflow_option(dict(graph=dict(nodes=nodes,output="ratio"),variable=V),
                    dict(id="exact-cubic",field_workflow_protocol=make_field_workflow_protocol(scan,dict(fields=ids),{},{})))
    return scan,opt,s,expected


def selected(path, **kw):
    scan,row,gauge,expected=edition(path,**kw)
    verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    got=selected_result(scan,row)
    info,=got["original_report"]
    assert [x["algorithm"] for x in info["executed_graph"]["nodes"]]==[A,B]
    assert info["output_read_back"] and "formal_acceptance" not in info
    q=next(x["outputs"]["field"]["metadata"]["report"] for x in info["trace"] if x["operation"]==B)
    assert q["training_pairs"]==366 and not q["reference_used"] and q["filled"]==2
    assert q["historical_replay"]["checked_cubic_grid_gap"]["application"]["recovered_model_cells"]==1
    assert q["historical_replay"]["checked_cubic_grid_gap"]["earlier"]["recovered_model_cells"]==3
    with xr.open_dataset(BytesIO(got["files"][0][1])) as ds:
        np.testing.assert_array_equal(ds.time_bounds,gauge.time_bounds)
        v=ds[V].values[:,0,0]
        target=gauge[V].values[:,0,0]
        good=np.isfinite(target)
        np.testing.assert_array_equal(v[good],target[good])
        np.testing.assert_allclose(v[~good],expected[~good]*(FACTOR+kw.get("prior_move",0.)),rtol=0,atol=1e-10)
        np.testing.assert_array_equal(np.flatnonzero(ds[V+"__recovered"]),[8,31])
    return v,expected


def test_true_cubic_gap_is_causal_and_earlier_site_is_independent(tmp_path):
    base,prior=selected(tmp_path/"normal")
    new,ww=selected(tmp_path/"A-only",move=4.)
    previous,_=selected(tmp_path/"earlier-gauge-only",prior_move=.2)
    effect=ww[8]-prior[8]
    assert .1<effect<4.
    assert np.flatnonzero(abs(new-base)>1e-9).tolist()==[8]
    assert new[8]-base[8]==pytest.approx(effect*FACTOR)
    assert np.flatnonzero(abs(previous-base)>1e-9).tolist()==[8,31]


@pytest.mark.parametrize("case,word",[
    ("edge","isolated interior"),("diagonal","diagonal neighbors"),("overshoot","estimate is negative"),("wide-gaps","gapped-plane work budget"),("fake-obs","declared measured provenance"),
    ("held","Missing checked earlier"),("clock","interval"),("area","modeled grid estimates"),
    ("site","one verified native model centre"),("untouched","gaps at the exact gauge centre"),
])
def test_rejects_altering_actual_grid_roles_or_bounded_scope(tmp_path,case,word):
    scan,row,_,_=edition(tmp_path/"refuse",fault=case)
    with pytest.raises(ValueError,match=word),ExitStack() as stack:
        context,graph,_=bind_workflow_inputs(scan,row["field_bindings"],row["graph"],stack,full=True,
            resources=row.get("resource_bindings"),variable=V,registry=REGISTRY,task_id=row["task"])
        UnifiedAlgorithmPipeline(REGISTRY).run_graph(context,graph,auto_bridge=False,allow_method_replanning=False)
