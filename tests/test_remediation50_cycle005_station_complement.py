"""A measured forward/fallback branch and an independent gap-only station predictor."""
from copy import deepcopy
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop.field_workflows import execute,verify,selected_result
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_workflow_station_grid_pairs import _write
import test_remediation50_cycle004_station_cascade as fallback_examples

V="precip"; A="reconstruction.daily_ffill"
AFFINE="fusion.station_grid_affine"; MONTHLY="fusion.station_grid_monthly_ratio"


def make(temp,algorithm,*,alt=False,only_a=0.,only_b=0.,complete=False,bad=None):
    temp.mkdir()
    n=366 if alt else 365
    prior="2020-01-01" if alt else "2019-01-01"
    today="2024-06-03" if alt else "2025-05-14"
    model="same-verified-native-model"; station="actual-surveyed-gauge"
    t=np.arange(52.);p=np.arange(n,dtype=float)
    obs=6.5+.15*(t%9)+.23*np.cos(.27*t)
    x=5.0+.11*(t%13)+.17*np.sin(.2*t)
    px=4.0+.12*(p%16)+.45*np.cos(.28*p)
    py=px*(1.12+.031*pd.date_range(prior,periods=n).month.values) if algorithm==MONTHLY else 1.66*px+.87
    obs[6]+=only_a; x[0]+=only_b
    def pack(y):return y[:,None,None]
    d=_write(temp,"00-model.nc",model,today,len(t),values=pack(x),right=alt)
    o=_write(temp,"01-gauge.nc",station,today,len(t),values=pack(obs),right=alt,station=True,station_id=station,
             role="observations",link=model,holes=((7,31) if complete else (0,7,31)))
    j=_write(temp,"02-older-model.nc",model,prior,n,values=pack(px),right=alt,
             role="historical_simulation",link=model)
    g=_write(temp,"03-older-gauge.nc",station,prior,n,values=pack(py),right=alt,station=True,station_id=station,
             role="training_reference",link=station)
    for model_array in (d,j):model_array.attrs["source_role"]="simulation"
    if bad=="wrong-geometry":j=j.assign_coords(lon=j.lon+.03)
    if bad=="held":g.attrs["split"]="holdout"
    if bad=="wrong-utc":g.time_bounds.values[4,1]+=np.timedelta64(1,"h")
    if bad=="modeled-measurement":o.attrs["source_role"]="simulation"
    for name,obj in (("00-model.nc",d),("01-gauge.nc",o),("02-older-model.nc",j),("03-older-gauge.nc",g)):
        obj.to_netcdf(temp/name)
    s,_=Scanner().scan(temp)
    ids={d["name"]:next(f"D{k}.F{i}" for i,f in enumerate(d["fields"],1) if f["name"]==V)
         for k,d in enumerate(s["rows"],1)}
    protocol=make_field_workflow_protocol(s,{"fields":list(ids.values())},{},{})
    chain=dict(nodes=[dict(id="A",algorithm=A,parents=[ids["01-gauge.nc"]],parameters={"max_gap_days":1}),
                      dict(id="B",algorithm=algorithm,parents=["A"],parameters={})],output="B")
    row=field_workflow_option(dict(graph=chain),
                         dict(id="partial-forward-and-independent-native-grid",field_workflow_protocol=protocol))
    return s,row,o


def selected(path,method,**kw):
    s,row,o=make(path,method,**kw); verify(s,[row])
    assert row["field_trial_passed"],row["field_trials"]
    saved=selected_result(s,row)
    rep,=saved["original_report"]
    assert rep["output_read_back"] and not rep.get("formal_acceptance")
    r=[item["outputs"]["field"]["metadata"]["report"] for item in rep["trace"] if item["operation"] in (A,method)]
    assert len(r)==2 and r[0]["remaining_missing"]==1 and r[1]["filled"]==1
    assert r[1]["historical_replay"]["application_labels_used_for_fitting"] is False
    with xr.open_dataset(BytesIO(saved["files"][0][1])) as nc:
        y=nc[V].values[:,0,0].copy()
        original=o[V].values[:,0,0]
        np.testing.assert_array_equal(y[np.isfinite(original)],original[np.isfinite(original)])
        np.testing.assert_array_equal(nc.time_bounds,o.time_bounds)
        np.testing.assert_array_equal(np.flatnonzero(nc[V+"__recovered"]),[0,7,31])
        assert y[7]==original[6] and y[31]==original[30]
    return y


@pytest.mark.parametrize("ident,method",[("05-068",AFFINE),("05-098",MONTHLY)])
@pytest.mark.parametrize("alt",[False,True])
def test_forward_causal_own_dates_and_b_fills_distinct_remaining_leading_day(tmp_path,ident,method,alt):
    x=selected(tmp_path/"whole",method,alt=alt)
    earlier_donor=selected(tmp_path/"only-A-donor",method,alt=alt,only_a=.77)
    bsource=selected(tmp_path/"only-B-live-grid",method,alt=alt,only_b=.71)
    assert np.flatnonzero(abs(x-earlier_donor)>1.e-9).tolist()==[6,7]
    assert np.flatnonzero(abs(x-bsource)>1.e-9).tolist()==[0]
    s,row,_=make(tmp_path/"all-gap-covered-by-A",method,alt=alt,complete=True)
    verify(s,[row])
    assert row["execution_release"]["status"]=="no_operation_needed"
    assert row["field_trials"][-1]["failure"]["no_operation"]["executed"] is False
    print(json.dumps(dict(original_id=ident,alt=alt,A_only_retained_estimate=float(abs(x[7]-earlier_donor[7])),
                          B_new_leading_gap_from_A=0.,B_independent_new_gap=float(abs(x[0]-bsource[0])),
                          no_op_when_complete=True,NC=True,desktop=True)))


@pytest.mark.parametrize("bad,reason",[
    ("wrong-geometry","coordinates"),("held","Missing checked earlier"),
    ("wrong-utc","interval"),("modeled-measurement","measured provenance"),
])
def test_forward_branch_rejects_wrong_grid_holdout_or_model_as_gauge(tmp_path,bad,reason):
    s,row,_=make(tmp_path/"invalid",AFFINE,bad=bad);verify(s,[row])
    assert not row["field_trial_passed"] and reason in row["field_trials"][-1]["failure"]["reason"], row["field_trials"][-1]


@pytest.mark.parametrize("alt",[False,True])
def test_fallback_then_affine_separates_both_A_actual_measured_days_from_B_estimated_day(tmp_path,monkeypatch,alt):
    monkeypatch.setattr(fallback_examples,"MONTHLY",AFFINE)
    base,*_=fallback_examples.selected(tmp_path/"partly", "04-063",alt=alt,partial=True)
    a_move,*_=fallback_examples.selected(tmp_path/"A-only-backup-label", "04-063",alt=alt,partial=True,delta=.83)
    b_move,*_=fallback_examples.selected(tmp_path/"B-only-estimate", "04-063",alt=alt,partial=True,only_b=.71)
    assert np.flatnonzero(abs(a_move-base)>1.e-9).tolist()==[7]
    assert np.flatnonzero(abs(b_move-base)>1.e-9).tolist()==[21]
    s,r,_=fallback_examples.make_files(tmp_path/"covered", "04-063",alt=alt)
    verify(s,[r])
    assert r["execution_release"]["status"]=="no_operation_needed"
    print(json.dumps(dict(original_id="06-008",alt=alt,actual_retained_A_day=float(abs(a_move[7]-base[7])),
      B_only_new_day=float(abs(b_move[21]-base[21])),B_new_day_effect_from_A=0.,separate_provenance=True,
      no_op_when_complete=True,NC=True,desktop=True)))


@pytest.mark.parametrize("alt",[False,True])
def test_fallback_affine_cannot_relabel_other_station_same_geometry(tmp_path,monkeypatch,alt):
    monkeypatch.setattr(fallback_examples,"MONTHLY",AFFINE)
    s,r,_=fallback_examples.make_files(tmp_path/"invalid", "04-063",alt=alt,partial=True,fault="wrong-site")
    verify(s,[r])
    assert not r["field_trial_passed"] and "same station" in r["field_trials"][-1]["failure"]["reason"],r["field_trials"]
