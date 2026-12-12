"""Two exact new station routes with unchanged observed originals and CF time support."""
from contextlib import ExitStack
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.desktop.field_workflows import selected_result, verify
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_inputs import bind_workflow_inputs
from test_batch026_station_grid_gap_nearest import APP, OLD, V, daily, REGISTRY
from test_batch028_station_grid_cubic_gap import x, y
from test_batch029_station_gap_affine import oracle

MONTHS=np.linspace(.70,2.10,12)


def setup(path,method,*,move=0.,older_obs_change=0.,bad=None):
    path.mkdir()
    b="fusion.station_grid_monthly_ratio" if method=="nearest" else "fusion.station_grid_ratio"
    a=f"reconstruction.grid_gap_{method}"
    coef,past_coef=(MONTHS[APP.month-1],MONTHS[OLD.month-1]) if method=="nearest" else (
        np.repeat(1.67,len(APP)),np.repeat(1.67,len(OLD)))
    def grid(n):
        return 4.+np.arange(n)[:,None,None]%17+(x-x.min())[None]*.000064+(y-y.min())[None]*.000081
    raw=grid(len(APP));old=grid(len(OLD))
    raw[8,2,3]+=move
    raw[8,3,3]=np.nan
    old[[19,157,225],3,3]=np.nan
    current=oracle(raw,method)[:,3,3]
    prior=oracle(old,method)[:,3,3]
    real=(24.+np.arange(len(APP))%19).astype(float)
    real[[8,31]]=np.nan
    g=daily(APP,raw)
    station=daily(APP,real[:,None,None],site=True,role="observations")
    archive=daily(OLD,old,role="historical_simulation")
    earlier=daily(OLD,(prior*(past_coef+older_obs_change))[:,None,None],site=True,role="training_reference")
    if bad=="partial":
        archive=archive.isel(time=slice(1,None));earlier=earlier.isel(time=slice(1,None))
    if bad=="held":
        earlier.attrs["split"]="final_test"
    if bad=="offsite":
        station=station.assign_coords(lon=station.lon+.003)
        earlier=earlier.assign_coords(lon=earlier.lon+.003)
    if bad=="area":
        g[V].attrs["spatial_semantics"]="cell_mean"
    if bad=="edge":
        g[V].values[1,0,0]=np.nan
    if bad=="clock":
        archive.time_bounds.values[8,0]+=np.timedelta64(1,"h")
    for i,d in enumerate((g,station,archive,earlier)):d.to_netcdf(path/f"{i:02}.nc")
    scan,_=Scanner().scan(path)
    fields=[next(f"D{i}.F{j}" for j,f in enumerate(row["fields"],1) if f["name"]==V)
            for i,row in enumerate(scan["rows"],1)]
    params=dict(grid_gap_recovery=True,**({"grid_gap_interior_only":True} if method=="linear" else {}))
    nodes=[dict(id="recover",algorithm=a,parents=[fields[0]],parameters=params),
           dict(id="fit",algorithm=b,parents=["recover"],parameters={})]
    option=field_workflow_option(dict(graph=dict(nodes=nodes,output="fit"),variable=V),
                      dict(id="native-first-and-independent-gauge",field_workflow_protocol=make_field_workflow_protocol(scan,dict(fields=fields),{},{})))
    return scan,option,station,current,coef,(a,b)


def selected(path,method,**options):
    s,r,measured,current,coef,truth=setup(path,method,**options)
    verify(s,[r])
    assert r["field_trial_passed"],r["field_trials"]
    f=selected_result(s,r)
    info,=f["original_report"]
    assert tuple(x["algorithm"] for x in info["executed_graph"]["nodes"])==truth and info["output_read_back"]
    fit=next(x["outputs"]["field"]["metadata"]["report"] for x in info["trace"] if x["operation"]==truth[1])
    assert fit["training_pairs"]==366 and fit["filled"]==2 and not fit["reference_used"]
    assert not fit["historical_replay"]["application_labels_used_for_fitting"]
    p=fit["historical_replay"][f"checked_{method}_grid_gap"]
    assert p["application"]["site_days"]==1 and p["earlier"]["site_days"]==3
    if method=="nearest":assert p["complete_earlier_utc_calendar_months"]
    else:assert p["application"]["boundary_nearest_cells"]==0
    with xr.open_dataset(BytesIO(f["files"][0][1])) as product:
        v=product[V].values[:,0,0]
        gauge=measured[V].values[:,0,0]
        original=np.isfinite(gauge)
        np.testing.assert_array_equal(v[original],gauge[original])
        np.testing.assert_allclose(v[~original],current[~original]*(coef[~original]+options.get("older_obs_change",0.)),rtol=0,atol=1e-9)
        np.testing.assert_array_equal(product.time_bounds,measured.time_bounds)
        np.testing.assert_array_equal(np.flatnonzero(product[V+"__recovered"]),[8,31])
    return v,current,coef


@pytest.mark.parametrize("method",["nearest","linear"])
def test_whole_numeric_and_earlier_independent_fit(tmp_path,method):
    a,x,m=selected(tmp_path/"base",method)
    b,y,_=selected(tmp_path/"A-only",method,move=4.)
    c,_,_=selected(tmp_path/"earlier-only",method,older_obs_change=.17)
    assert np.flatnonzero(abs(b-a)>1e-9).tolist()==[8]
    assert b[8]-a[8]==pytest.approx((y[8]-x[8])*m[8])
    assert np.flatnonzero(abs(c-a)>1e-9).tolist()==[8,31]


@pytest.mark.parametrize("method,bad,why",[
    ("nearest","partial","complete earlier UTC calendar months"),("nearest","held","Missing checked earlier"),
    ("nearest","offsite","native model centre"),("linear","area","modeled grid estimates"),
    ("linear","edge","isolated interior"),("linear","clock","interval"),
])
def test_no_held_dates_wrong_footprints_or_incomplete_native_months(tmp_path,method,bad,why):
    s,r,_,_,_,_=setup(tmp_path/"illegal",method,bad=bad)
    with pytest.raises(ValueError,match=why),ExitStack() as stack:
        c,g,_=bind_workflow_inputs(s,r["field_bindings"],r["graph"],stack,full=True,
               resources=r.get("resource_bindings"),variable=V,registry=REGISTRY,task_id=r["task"])
        UnifiedAlgorithmPipeline(REGISTRY).run_graph(c,g,auto_bridge=False,allow_method_replanning=False)
