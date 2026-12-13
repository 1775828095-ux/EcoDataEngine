"""Daily range repair uses the original approved unit and both distinct gauge files."""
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
A="constraint.declared_range_projection"
MONTHLY="fusion.station_grid_monthly_ratio"
AFFINE="fusion.station_grid_affine"
CAP=34.


def scenario(folder,algo,*,alt=False,only_a=0.,only_prior=0.,fault=None,bypass=False,declared_cap=CAP):
    folder.mkdir()
    earlier="2020-01-01" if alt else "2019-01-01"
    present="2024-05-11" if alt else "2025-06-03"
    n=366 if alt else 365
    days=54
    u=np.arange(n)
    h=(5.1+.04*(u%43)+.9*np.cos(.24*u))[:,None,None]
    h[np.arange(4,n,17),0,0]+=40.
    h[np.arange(12,n,17),0,0]+=26.3
    j=np.arange(days)
    a=(4.3+.2*(j%9)+.38*np.sin(.3*j))[:,None,None]
    a[7,0,0]=39. + only_a
    a[42,0,0]=36.2
    a[21,0,0]=31.7
    model="original-modeled-certified-range"; gauge="separate-original-gauge"
    app=_write(folder,"a-grid.nc",model,present,days,values=a,right=alt)
    past=_write(folder,"c-older-grid.nc",model,earlier,n,role="historical_simulation",link=model,values=h,right=alt)
    measured=_write(folder,"b-current-gauge.nc",gauge,present,days,station=True,station_id=gauge,
                   role="observations",link=model,holes=(7,21,42),right=alt)
    month=pd.date_range(earlier,periods=n).month.values
    gains=1.28+.03*month if algo==MONTHLY else 1.45
    earlier_y=(np.clip(h[:,0,0],0.,CAP)*gains+(0. if algo==MONTHLY else 1.35))*(1.+only_prior)
    truth=_write(folder,"d-earlier-gauge.nc",gauge,earlier,n,station=True,station_id=gauge,
                 role="training_reference",link=gauge,values=earlier_y[:,None,None],right=alt)
    for d in (app,past):
        d.attrs["source_role"]="simulation"
        d[V].attrs.update(spatial_semantics="grid_estimate",model_projection_min=0.,model_projection_max=declared_cap,model_projection_basis="physical task model admissibility declared before either sample")
    if fault=="not-matching-range":past[V].attrs["model_projection_max"]=40.
    if fault=="not-matching-basis":past[V].attrs["model_projection_basis"]="different scientific basis"
    if fault=="held-history":truth.attrs["split"]="holdout"
    if fault=="clock":truth.time_bounds.values[15,0]+=np.timedelta64(1,"h")
    if fault=="unapproved-limit":app[V].attrs.pop("model_projection_max")
    if fault=="measured-input":app.attrs["source_role"]="measured"
    if fault=="shifted-location":truth=truth.assign_coords(lon=truth.lon+.02)
    if fault=="same-source":truth.attrs["source_id"]=model
    for name,d in (("a-grid.nc",app),("b-current-gauge.nc",measured),("c-older-grid.nc",past),("d-earlier-gauge.nc",truth)):
        d.to_netcdf(folder/name)
    sc,_=Scanner().scan(folder)
    ids={d["name"]:next(f"D{k}.F{i}" for i,f in enumerate(d["fields"],1) if f["name"]==V)
         for k,d in enumerate(sc["rows"],1)}
    pro=make_field_workflow_protocol(sc,{"fields":list(ids.values())},{},{})
    b=dict(id="B",algorithm=algo,parents=[ids["a-grid.nc"] if bypass else "A"],parameters={})
    nodes=[b] if bypass else [dict(id="A",algorithm=A,parents=[ids["a-grid.nc"]],
                parameters=dict(target_valid_range=[0.,declared_cap])),b]
    row=field_workflow_option(dict(graph=dict(nodes=nodes,output="B")),
                dict(id="verified-station-range-only-live-prefix",field_workflow_protocol=pro))
    before=hashlib.sha256((folder/"b-current-gauge.nc").read_bytes()).hexdigest()
    return sc,row,measured,before


def execute(folder,algo,**params):
    scan,row,observed,digest=scenario(folder,algo,**params)
    verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"][-1]["failure"]
    output=selected_result(scan,row)
    report,=output["original_report"]
    assert report["output_read_back"] and not report.get("formal_acceptance")
    native=report["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    assert native["training_pairs"] in (365,366) and native["filled"]==3
    assert native["historical_replay"]["application_labels_used_for_fitting"] is False
    if not params.get("bypass"):
        assert native["historical_replay"]["operations"]==[A]
        proof=native["historical_replay"]["checked_native_daily_physical_range_projection"]
        changed_days=3 if params.get("declared_cap")==30. else 1 if params.get("only_a") else 2
        assert proof["application"]["changed_station_days"]==changed_days and proof["earlier"]["changed_station_days"]>10
        assert proof["declared_range_mm_day"]==[0.,params.get("declared_cap",CAP)]
    with xr.open_dataset(BytesIO(output["files"][0][1])) as nc:
        v=nc[V].values[:,0,0].copy(); y=observed[V].values[:,0,0]
        np.testing.assert_array_equal(v[np.isfinite(y)],y[np.isfinite(y)])
        np.testing.assert_array_equal(nc.time_bounds,observed.time_bounds)
        np.testing.assert_array_equal(np.flatnonzero(nc[V+"__recovered"]),[7,21,42])
    assert digest==hashlib.sha256((folder/"b-current-gauge.nc").read_bytes()).hexdigest()
    return v,native


@pytest.mark.parametrize("ident,algo",[("05-003",MONTHLY),("05-013",AFFINE)])
@pytest.mark.parametrize("alt",[False,True])
def test_today_and_earlier_run_same_approved_clip_with_independent_gauge(tmp_path,ident,algo,alt):
    original,proof=execute(tmp_path/"original",algo,alt=alt)
    moved,_=execute(tmp_path/"only-app-A",algo,alt=alt,only_a=-9.)
    gauge,_=execute(tmp_path/"only-earlier-station",algo,alt=alt,only_prior=.07)
    bypass,_=execute(tmp_path/"skip-A",algo,alt=alt,bypass=True)
    changed_cap,_=execute(tmp_path/"only-declared-A-range",algo,alt=alt,declared_cap=30.)
    cap_delta=float(abs(changed_cap-original).max())
    assert cap_delta>.15
    changed=float(abs(moved[7]-original[7])); db=float(abs(bypass[7]-original[7]))
    assert changed>1 and db>.2 and abs(gauge[7]-original[7])>1
    np.testing.assert_array_equal(np.flatnonzero(abs(moved-original)>1.e-8),[7])
    np.testing.assert_array_equal(np.flatnonzero(abs(gauge-original)>1.e-8),[7,21,42])
    print(json.dumps(dict(original_id=ident,alt=alt,A_only=changed,B_only=float(abs(gauge[7]-original[7])),
          changed_without_A=db,only_A_range_changes_new_B=cap_delta,previous_daily_pairs=proof["training_pairs"],NC=True,desktop=True)))


@pytest.mark.parametrize("fault,why",[
    ("not-matching-range","identical approved physical validity range"),("held-history","Missing checked earlier"),
    ("not-matching-basis","same physical validity basis"),
    ("clock","interval"),("unapproved-limit","identical approved physical validity range"),
    ("measured-input","original model provenance"),("shifted-location","geometry differs|unique model centre"),
    ("same-source","[Hh]istorical station identity")
])
def test_wrong_range_provenance_clock_or_protected_gauge_cannot_pass(tmp_path,fault,why):
    s,r,*_=scenario(tmp_path/"bad",AFFINE,fault=fault)
    verify(s,[r])
    assert not r["field_trial_passed"]
    assert __import__('re').search(why,r["field_trials"][-1]["failure"]["reason"]),r["field_trials"][-1]
