"""Same native daily climate replay on distinct earlier measured support, not held."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch026_extreme_native_daily_history import build,closure,station,rate
import json

def log(**values):
    print("B56_HISTORY "+json.dumps(values,ensure_ascii=False))

A=("A","reconstruction.daily_month_mean",["source:0"],{})
B=("B","bias.xsdba_dqm",["A"],dict(nquantiles=10))

def fixture():
    c,app,hist,obs,_=build(has_gaps=False)
    app=app.copy(deep=True);hist=hist.copy(deep=True);v=c.variable
    # Change climate for only this application month: none of the older A
    # recovery cells is in it, hence the material replay is unchanged.
    appclock=pd.DatetimeIndex(app.time.values)
    ht=pd.DatetimeIndex(hist.time.values)
    j=int(np.flatnonzero(appclock.month==2)[7])
    h=np.flatnonzero(ht.month==6)[[8,21,34]]
    app[v].values[j]=np.nan;hist[v].values[h]=np.nan
    earliest=rate(station(1.65+.14*np.sin(.11*np.arange(365)),"2018-01-01","independently-measured-oldest-daily-station-B56",
                          role="measured",split="train"))
    sid=app.attrs["source_id"]
    def attach(ds,role):
        return ds.assign_attrs(ecodata_resource_role=role,ecodata_resource_for=sid,ecodata_resource_variable=v)
    files={"monthly_climate_reference":attach(earliest,"monthly_climate_reference"),
        "historical_simulation":attach(hist,"historical_simulation"),"training_reference":attach(obs,"training_reference")}
    ctx=replace(c,sources=(EcoDataBundle(app),),parameters=dict(c.parameters,prior_resources=files))
    assert c.sources[0].dataset.time.values[0]==app.time.values[0]
    return ctx,app,j,h

def add_file(c,k,ds):
    return replace(c,parameters=dict(c.parameters,prior_resources={**c.parameters["prior_resources"],k:ds}))

def test_064_replays_same_actual_native_daily_month_fill_before_receiving_dqm():
    c,app,j,h=fixture();v=c.variable;res=c.parameters["prior_resources"]
    q=run(c,graph(A,B));out=q.data.dataset
    receipt=q.report["resource_preparation"]["native_monthly_dqm"]
    assert receipt["training_records"]==1460 and not receipt["used_application_values_for_fitting"]
    assert receipt["separate_earliest_measured_climate"]
    assert backend_report(q,B[1])["verified_monthly_daily_prior_and_application"]
    assert int(out[v+"__recovered"].sum())==1 and int(np.flatnonzero(out[v+"__recovered"])[0])==j
    ref=res["monthly_climate_reference"].copy(deep=True)
    ref[v].values[ref.time.dt.month==2]+=.57
    assert np.all(res["historical_simulation"].time.dt.month[h]==6)
    changed=run(add_file(c,"monthly_climate_reference",ref),graph(A,B)).data.dataset
    d=float(abs(changed[v]-out[v]).values[j]);assert d>.3
    obs=res["training_reference"].copy(deep=True);obs[v].values[:]+=.36
    bn=run(add_file(c,"training_reference",obs),graph(A,B)).data.dataset
    b=float(abs(bn[v]-out[v]).values[j]);assert b>.2
    assert len(app.time)==390
    sha=closure(out,app)
    log(case=64,verdict="N",three_independent_dated_roles=True,earliest_climate_days=365,
        earlier_A_same_recipe_days=1460,later_application_days=390,
        A_only_at_new_B_cell_mm_day=d,B_earlier_measured_only_mm_day=b,target_UTC=str(app.time.values[j]),
        no_protected_values_in_fit=True,NC_value_sha=sha)


@pytest.mark.parametrize("bad,reason",[
 ("missing","separate earliest"),("held","Protected"),("interval","corresponding true UTC"),
 ("raw-pair","separate earliest"),("future","must end before the original application")])
def test_064_wrong_older_support_or_prior_pair_cannot_bypass_live_DQM(bad,reason):
    c,_,_,_=fixture()
    res=dict(c.parameters["prior_resources"]);v=c.variable
    if bad=="missing":
        res.pop("monthly_climate_reference")
    if bad=="held":
        res["monthly_climate_reference"]=res["monthly_climate_reference"].assign_attrs(split="holdout")
    if bad in {"interval","future"}:
        payload=res["training_reference"]
        ix=np.timedelta64(1 if bad=="interval" else 4000,"D")
        moved=payload.assign_coords(time=payload.time+ix)
        moved.time.attrs.update(payload.time.attrs)
        moved["time_bounds"]=(payload.time_bounds.dims,payload.time_bounds.values+ix)
        res["training_reference"]=moved
    p=dict(c.parameters,prior_resources=res)
    if bad=="raw-pair":
        p.update(training_reference=res.pop("training_reference")[v],
                 historical_simulation=res.pop("historical_simulation")[v])
    with pytest.raises(ValueError,match=reason):run(replace(c,parameters=p),graph(A,B))
