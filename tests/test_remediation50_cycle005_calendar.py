"""Native calendar selection may fix coverage without numerically modifying a pixel."""
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop.field_workflows import verify,selected_result
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_workflow_station_grid_pairs import _write

V="precip"
A="bridge.select_time"
RATIO="fusion.station_grid_ratio"
MONTHLY="fusion.station_grid_monthly_ratio"


def file_plan(folder,algorithm,*,alt=False,model_change=0.,prior_change=0.,unused_change=0.,fault=None,bypass=False):
    folder.mkdir()
    app_start=pd.Timestamp("2024-06-19" if alt else "2025-05-21")
    old_start=pd.Timestamp("2020-01-01" if alt else "2019-01-01")
    days=42; n=366 if alt else 365
    model="earlier-and-live-original-grid"; station="original-independent-retained-gauge"
    g0=np.arange(days+8,dtype=float)
    gh=np.arange(n+6,dtype=float)
    current=(5.2+.21*(g0%9)+.14*np.sin(.39*g0))[:,None,None]
    history=(4.2+.28*(gh%14)+.11*np.sin(.47*gh))[:,None,None]
    current[9,0,0]+=model_change
    current[0,0,0]+=unused_change
    app=_write(folder,"a-app-grid.nc",model,app_start-pd.Timedelta(days=3),len(g0),values=current,right=alt)
    prior=_write(folder,"c-earlier-grid.nc",model,old_start-pd.Timedelta(days=3),len(gh),values=history,
                 role="historical_simulation",link=model,right=alt)
    hold=_write(folder,"b-live-gauge.nc",station,app_start,days,station=True,station_id=station,
        role="observations",link=model,holes=(6,21,33),right=alt)
    train=_write(folder,"d-older-gauge.nc",station,old_start,n,station=True,station_id=station,
         role="training_reference",link=station,values=(1.60+prior_change)*history[3:n+3],right=alt)
    for d in (app,prior):
         d.attrs["source_role"]="simulation"
         d[V].attrs["spatial_semantics"]="grid_estimate"
    if fault=="held":train.attrs["split"]="holdout"
    if fault=="wrong-role":app.attrs["source_role"]="measured"
    if fault=="wrong-time":train.time_bounds.values[20,1]+=np.timedelta64(1,"h")
    if fault=="short-month":
        train=train.isel(time=slice(5,None))
    if fault=="bad-nativity":app.time.attrs["time_basis"]="local-time"
    for name,d in (("a-app-grid.nc",app),("b-live-gauge.nc",hold),("c-earlier-grid.nc",prior),("d-older-gauge.nc",train)):
        d.to_netcdf(folder/name)
    if bypass:
        # No A baseline with the exact same declared raw application and
        # independently selected older intervals as ordinary training inputs.
        app.isel(time=slice(3,3+days)).to_netcdf(folder/"a-app-grid.nc")
        prior.isel(time=slice(3,3+n)).to_netcdf(folder/"c-earlier-grid.nc")
    scan,_=Scanner().scan(folder)
    ids={d["name"]:next(f"D{k}.F{i}" for i,f in enumerate(d["fields"],1) if f["name"]==V)
         for k,d in enumerate(scan["rows"],1)}
    protocol=make_field_workflow_protocol(scan,{"fields":list(ids.values())},{},{})
    stamps=list(hold.time.values)
    if fault=="unselected":stamps.pop(7)
    if fault=="wrong-app":stamps[0]-=np.timedelta64(1,"D")
    b=dict(id="B",algorithm=algorithm,parents=[ids["a-app-grid.nc"] if bypass else "A"],parameters={})
    nodes=[b] if bypass else [dict(id="A",algorithm=A,parents=[ids["a-app-grid.nc"]],
                   parameters={"timestamps":[pd.Timestamp(t).isoformat() for t in stamps]}),b]
    return scan,field_workflow_option(dict(graph=dict(nodes=nodes,output="B")),
              dict(id="daily-true-phase-specific-native-UTC-selection",field_workflow_protocol=protocol)),hold


def selected(folder,algorithm,**kw):
    s,row,raw=file_plan(folder,algorithm,**kw)
    verify(s,[row])
    assert row["field_trial_passed"],row["field_trials"][-1]["failure"]
    result=selected_result(s,row)
    report,=result["original_report"]
    assert report["output_read_back"] and not report.get("formal_acceptance")
    b=report["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    assert b["training_pairs"]==(366 if kw.get("alt") else 365)
    if not kw.get("bypass"):
        receipt=b["historical_replay"]["verified_native_daily_exact_selection"]
        assert receipt["earlier_native_days"]>receipt["earlier_selected_days"]>=365
        assert receipt["application_native_days"]==50 and receipt["application_selected_days"]==42
        assert receipt["unchanged_selected_values_and_UTC_bounds"]
        assert receipt["application_clock_not_reused_for_training"]
    with xr.open_dataset(BytesIO(result["files"][0][1])) as combined:
        y=combined[V].values[:,0,0].copy()
        source=raw[V].values[:,0,0]
        np.testing.assert_array_equal(y[np.isfinite(source)],source[np.isfinite(source)])
        np.testing.assert_array_equal(combined.time_bounds,raw.time_bounds)
        np.testing.assert_array_equal(np.flatnonzero(combined[V+"__recovered"]),[6,21,33])
    return y


@pytest.mark.parametrize("ident,method",[("05-028",RATIO),("05-038",MONTHLY)])
@pytest.mark.parametrize("alt",[False,True])
def test_real_native_model_subset_and_separate_earlier_subset_are_calendar_not_new_values(tmp_path,ident,method,alt):
    base=selected(tmp_path/"normal",method,alt=alt)
    included=selected(tmp_path/"change-an-actual-source-value-A-passes",method,alt=alt,model_change=.63)
    ignored=selected(tmp_path/"change-an-excluded-value",method,alt=alt,unused_change=6.4)
    independent=selected(tmp_path/"change-independent-earlier-measurements",method,alt=alt,prior_change=.11)
    bypass=selected(tmp_path/"no-A-but-provide-exact-matching-raw-coverage",method,alt=alt,bypass=True)
    np.testing.assert_array_equal(np.flatnonzero(abs(included-base)>1.e-8),[6])
    np.testing.assert_array_equal(np.flatnonzero(abs(independent-base)>1.e-8),[6,21,33])
    np.testing.assert_allclose(ignored,base,atol=1.e-10,rtol=0)
    np.testing.assert_allclose(bypass,base,atol=1.e-10,rtol=0)
    print(json.dumps(dict(original_id=ident,alt=alt,selected_model_value_reaches_B=float(abs(included-base).max()),
          independent_B_only=float(abs(independent-base).max()),A_label_selection_changes_no_values=True,
          same_raw_subset_bypasses_exactly=True,A_excluded_outside_effect=0.,NC=True,desktop=True)))


@pytest.mark.parametrize("fault,expected",[
    ("unselected","actual application station"),("wrong-app","actual application station"),
    ("held","Missing checked earlier"),("wrong-time","interval"),
    ("short-month","complete earlier UTC calendar"),("wrong-role","original finite modeled"),
    ("bad-nativity","time_basis"),
])
def test_explicit_selection_never_creates_times_held_values_model_role_or_partial_month(tmp_path,fault,expected):
    s,row,_=file_plan(tmp_path/"bad",MONTHLY,fault=fault)
    verify(s,[row])
    assert not row["field_trial_passed"] and expected in row["field_trials"][-1]["failure"]["reason"],row["field_trials"][-1]
