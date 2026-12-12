"""Exact actual prior-month half-day affine and bounded native raster clipping routes."""
from contextlib import ExitStack
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.desktop.field_workflows import selected_result, verify
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_inputs import bind_workflow_inputs
from test_batch026_station_grid_gap_nearest import V, daily, APP, OLD, REGISTRY
from test_batch027_station_semantic_day import native

SEMA="temporal.semantic_resample";CLIP="raster_task.nonnegative"
AFF="fusion.station_grid_affine";RATIO="fusion.station_grid_ratio"


def direct(path,mode,*,move=0.,prior_move=0.,fault=None):
    path.mkdir()
    n=len(APP)
    rainfall=(16.+np.arange(n)%12).astype(float);rainfall[[8,31]]=np.nan
    current=daily(APP,rainfall[:,None,None],site=True,role="observations")
    if mode=="sem":
        a,b=SEMA,AFF
        params=dict(target_time_frequency="1D")
        app=native(APP);old=native(OLD,role="historical_simulation")
        app[V].values[17,3,3]+=move
        expect=app[V].values[:,3,3].reshape(-1,2).sum(1)
        before=old[V].values[:,3,3].reshape(-1,2).sum(1)
        current[V].attrs["physical_definition"]="UTC daily accumulated precipitation depth"
        reference=daily(OLD,(1.61*before+2.7+prior_move)[:,None,None],site=True,role="training_reference")
        reference[V].attrs["physical_definition"]=current[V].attrs["physical_definition"]
        want=1.61*expect+2.7+prior_move
    else:
        a,b=CLIP,RATIO;params={}
        g=5.+np.arange(n,dtype=float)[:,None,None]%13+np.zeros((1,7,7))
        h=4.+np.arange(len(OLD),dtype=float)[:,None,None]%17+np.zeros((1,7,7))
        g[[8,31],3,3]=[-2.25+move,-4.]
        h[np.flatnonzero(OLD.day==10),3,3]=-2.8
        app=daily(APP,g)
        old=daily(OLD,h,role="historical_simulation")
        reference=daily(OLD,(np.clip(h[:,3:4,3:4],0,None)*(1.68+prior_move)),site=True,role="training_reference")
        want=np.clip(g[:,3,3],0,None)*(1.68+prior_move)
    if fault=="area":
        app[V].attrs["spatial_semantics"]="cell_mean"
    if fault=="past_grid":
        old=old.assign_coords(lat=old.lat+.01)
    if fault=="held":
        reference.attrs["split"]="final_test"
    if fault=="interval":
        old.time_bounds.values[9,0]+=np.timedelta64(1,"h")
    if fault=="station":
        reference.attrs["station_id"]="unrelated-native-site"
    if fault=="fake":
        app.attrs["source_role"]="measured"
    for i,d in enumerate([app,current,old,reference]):
        d.to_netcdf(path/f"{i:02}.nc")
    scan,_=Scanner().scan(path)
    fields=[next(f"D{i}.F{j}" for j,z in enumerate(src["fields"],1) if z["name"]==V)
           for i,src in enumerate(scan["rows"],1)]
    nodes=[dict(id="a",algorithm=a,parents=[fields[0]],parameters=params),
           dict(id="b",algorithm=b,parents=["a"],parameters={})]
    p=make_field_workflow_protocol(scan,dict(fields=fields),{},{})
    row=field_workflow_option(dict(graph=dict(nodes=nodes,output="b"),variable=V),
                  dict(id="verified-native-rain-then-independent-station",field_workflow_protocol=p))
    return scan,row,current,want,(a,b)


def selected(path,mode,**kw):
    scan,row,current,want,ops=direct(path,mode,**kw)
    verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    out=selected_result(scan,row)
    info,=out["original_report"]
    assert info["output_read_back"] and [r["algorithm"] for r in info["executed_graph"]["nodes"]]==list(ops)
    fit=next(r["outputs"]["field"]["metadata"]["report"] for r in info["trace"] if r["operation"]==ops[1])
    assert fit["training_pairs"]==366 and fit["filled"]==2 and not fit["reference_used"]
    assert fit["historical_replay"]["operations"]==[ops[0]]
    if mode=="raster":
        assert fit["historical_replay"]["native_daily_raster_clipping"]["not_measured_or_areal"]
    with xr.open_dataset(BytesIO(out["files"][0][1])) as product:
        v=product[V].values[:,0,0]
        retain=current[V].values[:,0,0]
        positions=np.isfinite(retain)
        np.testing.assert_array_equal(v[positions],retain[positions])
        np.testing.assert_allclose(v[~positions],want[~positions],rtol=0,atol=1e-9)
        np.testing.assert_array_equal(product.time_bounds,current.time_bounds)
        np.testing.assert_array_equal(np.flatnonzero(product[V+"__recovered"]),[8,31])
    return v


@pytest.mark.parametrize("mode,shift,change",[("sem",4.,6.44),("raster",6.25,6.72)])
def test_native_daily_routes_keep_raw_measured_values_and_actual_A_intervention(tmp_path,mode,shift,change):
    a=selected(tmp_path/"original",mode)
    b=selected(tmp_path/"A-only",mode,move=shift)
    c=selected(tmp_path/"earlier-independent-only",mode,move=shift,prior_move=.2)
    assert np.flatnonzero(abs(b-a)>1e-9).tolist()==[8]
    assert b[8]-a[8]==pytest.approx(change)
    assert np.flatnonzero(abs(c-b)>1e-9).tolist()==([8,31] if mode=="sem" else [8])


@pytest.mark.parametrize("mode,fault,reason",[
    ("sem","held","Missing checked earlier"),("sem","interval","contiguous complete"),("sem","station","different physical station"),
    ("raster","area","model-centre precipitation"),("raster","fake","declared original model"),("raster","past_grid","coordinates"),
])
def test_no_retrospective_time_measurement_or_spatial_substitution(tmp_path,mode,fault,reason):
    s,r,_,_,_=direct(tmp_path/"negative",mode,fault=fault)
    with pytest.raises(ValueError,match=reason),ExitStack() as st:
        c,g,_=bind_workflow_inputs(s,r["field_bindings"],r["graph"],st,full=True,
               resources=r.get("resource_bindings"),variable=V,registry=REGISTRY,task_id=r["task"])
        UnifiedAlgorithmPipeline(REGISTRY).run_graph(c,g,auto_bridge=False,allow_method_replanning=False)
