"""Original model nonnegative recovery, replay on independent gauge history, and real NetCDF."""
from io import BytesIO
import hashlib,json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop.field_workflows import selected_result,verify
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_workflow_station_grid_pairs import _write

V="precip"
A="constraint.series_nonnegative"
B="fusion.station_grid_affine"

def scenario(folder,*,alt=False,change=0.,obs_change=0.,fault=None,bypass=False):
    folder.mkdir()
    history_start="2020-01-01" if alt else "2019-01-01"
    app_start="2024-05-11" if alt else "2025-06-03"
    n=366 if alt else 365
    app_days=54
    u=np.arange(n)
    h=(5.+.47*(u%17)+.31*np.cos(.34*u))[:,None,None]
    j=np.arange(app_days)
    g=(4.+.78*(j%11)+.33*np.sin(.62*j))[:,None,None]
    h[np.arange(4,n,17),0,0]=-1.67
    g[7,0,0]=-2.2 + change
    model="raw-independent-grid-A50";gauge="checked-original-gauge-B72"
    live=_write(folder,"a-grid.nc",model,app_start,app_days,values=g,right=alt)
    past=_write(folder,"c-older-grid.nc",model,history_start,n,role="historical_simulation",link=model,
                values=h,right=alt)
    observed=_write(folder,"b-gauge-app.nc",gauge,app_start,app_days,station=True,station_id=gauge,
                   role="observations",link=model,holes=(7,21,42),right=alt)
    past_o=_write(folder,"d-gauge-history.nc",gauge,history_start,n,station=True,station_id=gauge,
                   role="training_reference",link=gauge,values=1.67*np.maximum(h,0.)+.85+obs_change,right=alt)
    for d in (live,past):d.attrs["source_role"]="simulation"
    if fault=="unknown-model":live.attrs["source_role"]="measured"
    if fault=="held-history":past_o.attrs["split"]="holdout"
    if fault=="shifted-clock":past_o.time_bounds.values[10,0]+=np.timedelta64(1,"h")
    if fault=="no-bounds":live=live.drop_vars("time_bounds")
    if fault=="offsite":past_o=past_o.assign_coords(lon=past_o.lon+.02)
    if fault=="role-reuse":past_o.attrs["source_id"]=model
    for name,d in (("a-grid.nc",live),("b-gauge-app.nc",observed),("c-older-grid.nc",past),("d-gauge-history.nc",past_o)):
        d.to_netcdf(folder/name)
    scan,_=Scanner().scan(folder)
    ids={r["name"]:next(f"D{i}.F{k}" for k,f in enumerate(r["fields"],1) if f["name"]==V)
         for i,r in enumerate(scan["rows"],1)}
    proto=make_field_workflow_protocol(scan,{"fields":list(ids.values())},{},{})
    nodes=([dict(id="B",algorithm=B,parents=[ids["a-grid.nc"]],parameters={})] if bypass else
           [dict(id="A",algorithm=A,parents=[ids["a-grid.nc"]],parameters={}),
            dict(id="B",algorithm=B,parents=["A"],parameters={})])
    workflow=field_workflow_option(dict(graph=dict(nodes=nodes,output="B")),
                                  dict(id="native-rain-projection-and-independent-training",field_workflow_protocol=proto))
    return scan,workflow,observed,1.67*np.maximum(g[:,0,0],0.)+.85+obs_change

def selected(path,**kw):
    sc,w,g,expected=scenario(path,**kw)
    verify(sc,[w])
    assert w["field_trial_passed"],w["field_trials"]
    result=selected_result(sc,w)
    info,=result["original_report"]
    assert info["output_read_back"] and not info.get("formal_acceptance")
    assert [n["algorithm"] for n in info["executed_graph"]["nodes"]]==[A,B]
    assert w["automatic_connections"][0]["role"]=="daily_measured_station_parent"
    out=info["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    assert not out["reference_used"] and out["historical_replay"]["application_labels_used_for_fitting"] is False
    assert out["historical_replay"]["operations"]==[A]
    assert out["training_pairs"]==(366 if kw.get("alt") else 365)
    with xr.open_dataset(BytesIO(result["files"][0][1])) as saved:
        v=saved[V].values[:,0,0].copy()
        p=g[V].values[:,0,0]
        good=np.isfinite(p)
        np.testing.assert_array_equal(v[good],p[good])
        np.testing.assert_allclose(v[~good],expected[~good],rtol=0.,atol=1e-9)
        np.testing.assert_array_equal(np.flatnonzero(saved[V+"__recovered"]),[7,21,42])
        np.testing.assert_array_equal(saved.time_bounds,g.time_bounds)
    return v

@pytest.mark.parametrize("alt",[False,True])
def test_native_model_range_projection_stays_in_same_utc_independent_station_fit(tmp_path,alt):
    x=selected(tmp_path/"base",alt=alt)
    changed=selected(tmp_path/"only-a-actual-native",alt=alt,change=4.5)
    measure=selected(tmp_path/"only-earlier-b-station",alt=alt,obs_change=.66)
    assert changed[7]-x[7]==pytest.approx(2.3*1.67)
    np.testing.assert_array_equal(np.flatnonzero(abs(changed-x)>1.e-9),[7])
    np.testing.assert_array_equal(np.flatnonzero(abs(measure-x)>1.e-9),[7,21,42])
    s,w,*_=scenario(tmp_path/"raw-bypass",alt=alt,bypass=True)
    verify(s,[w]);assert not w["field_trial_passed"]
    assert "Invalid daily precipitation input" in w["field_trials"][-1]["failure"]["reason"]
    print(json.dumps(dict(original_id="03-088",alternate=alt,only_A_new_day_mm_day=float(changed[7]-x[7]),
                      B_separate_fit_only_mm_day=float(measure[7]-x[7]),complete_earlier_actual_day_pairs=366 if alt else 365,
                      raw_model_without_A_refused=True,raw_station_measured_unchanged=True,NC=True)))

@pytest.mark.parametrize("fault,why",[
  ("unknown-model","original model provenance"),("held-history","Missing checked earlier"),("shifted-clock","interval"),
  ("no-bounds","interval bounds"),("offsite","geometry differs"),("role-reuse","Historical station identity"),
])
def test_nonnegative_cannot_manufacture_same_site_clock_or_measured_role(tmp_path,fault,why):
    s,w,*_=scenario(tmp_path/"not",fault=fault)
    verify(s,[w])
    assert not w["field_trial_passed"]
    reason=w["field_trials"][-1]["failure"]["reason"]
    assert why in reason or fault=="role-reuse" and "historical station identity" in reason,reason
