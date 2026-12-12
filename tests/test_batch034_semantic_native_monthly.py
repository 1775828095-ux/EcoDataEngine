"""Live semantic resampling and monthly station priors on complete earlier years."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch030_half_day_station_prior_ratio import source, context, VAR

A="temporal.semantic"
B="bias.prior_series_monthly_ratio"

@pytest.fixture(params=["temporal.semantic","temporal.semantic_resample"],autouse=True)
def approved_alias(request, monkeypatch):
    import sys
    monkeypatch.setattr(sys.modules[__name__],"A",request.param)
    return request.param

F=np.linspace(.84,1.73,12)

def case():
    app=source("2025-06-10",80,"application")
    h=source("2021-12-20",395,"historical_simulation")
    o=source("2021-12-20",395,"training_reference")
    # A separately stored prior gauge records actual nonnegative half-day depths
    # in both dry and wet seasons, not any trial or holdout values.
    j=np.arange(len(o.time),dtype=float)
    o[VAR].values[:]=4.73+.88*np.sin(j*.29)+.13*np.cos(j*.014)+.002*j
    o[VAR].values[:]*=F[o.time.dt.month.values-1]
    return app,h,o

def route(root="source:0",replay=True):
    return graph(("day",A,[root],dict(target_time_frequency="1D")),
                 ("monthly",B,["day"],dict(replay_training_prefix=True) if replay else {}))

def factors(h,o):
    # Compute physical independent sums without invoking production groupby.
    t=h.time.dt
    m=t.month.values; good=t.year.values==2022
    return np.array([o[VAR].values[(m==k)&good].sum()/h[VAR].values[(m==k)&good].sum()
                     for k in range(1,13)])

def test_029_registered_actual_a_temporal_totals_fit_no_partial_prior_month(approved_alias):
    app,h,o=case()
    c=context(app,h,o)
    path=route()
    output=run(c,path)
    receipt=output.report["resource_preparation"]["prior_graph_replay"]
    y=output.data.dataset
    k=factors(h,o)
    assert receipt["complete_earlier_utc_calendar_years"]==[2022] and receipt["operations"]==[approved_alias]
    assert receipt["training_records"]==365 and receipt["historical_input_records"]==790
    assert receipt["historical_source_id"]!=receipt["observed_source_id"]
    assert receipt["replayed_both_independent_inputs"] and not receipt["used_application_values_for_fitting"]
    assert y[VAR].attrs["spatial_semantics"]=="point_estimate" and y[VAR].attrs["units"]=="mm"
    assert y.lat.item()==app.lat.item() and y.lon.item()==app.lon.item()
    np.testing.assert_allclose(receipt["monthly_ratio"],k,rtol=0,atol=2e-12)
    first=run(context(app),dict(nodes=path["nodes"][:1],output="day")).data.dataset
    month=first.time.dt.month.values
    np.testing.assert_allclose(y[VAR],first[VAR].values*k[month-1],rtol=0,atol=2e-12)
    np.testing.assert_array_equal(y.time_bounds,first.time_bounds)
    changed=app.copy(deep=True);changed[VAR].values[61]+=.77
    moved=run(replace(c,sources=(EcoDataBundle(changed),)),path).data.dataset
    delta=(moved[VAR]-y[VAR]).values
    np.testing.assert_allclose(delta,np.eye(len(month))[30]*.77*k[month[30]-1],rtol=0,atol=2e-12)
    historical=o.copy(deep=True); historical[VAR].values[(o.time.dt.year==2022)&(o.time.dt.month==7)]*=1.13
    adjusted=run(context(app,h,historical),path).data.dataset
    np.testing.assert_allclose(adjusted[VAR]-y[VAR],np.where(month==7,y[VAR]*.13,0),rtol=0,atol=2e-12)
    assert o.attrs["source_id"]!=h.attrs["source_id"]
    netcdf(y,VAR)
    print(json.dumps(dict(case=14 if approved_alias=="temporal.semantic_resample" else 29,application_days=len(month),withheld_prior_partial_days=30,
        earlier_fitted_days=365,only_A_move_mm=float(delta[30]),independent_measured_history=True,netcdf=True)))

@pytest.mark.parametrize("fault,reason", [("partial_year","one complete earlier UTC calendar year"),
    ("partial_day","complete pairs"),("held","Protected|train"),("site","same station|different physical station"),
    ("zero_month","positive finite"),("wrong_frequency","explicit daily semantic amount")])
def test_029_negative_prior_scopes(fault,reason):
    app,h,o=case(); route_spec=route()
    if fault=="partial_year":
        h,o=(d.sel(time=slice("2022-01-02","2022-12-30")) for d in (h,o))
    if fault=="partial_day":h=h.isel(time=slice(1,None))
    if fault=="held":o=o.assign_attrs(split="holdout")
    if fault=="site":o=o.assign_coords(lat=o.lat+.001)
    if fault=="zero_month":o[VAR].values[o.time.dt.month==7]=0
    if fault=="wrong_frequency":route_spec["nodes"][0]["parameters"]["target_time_frequency"]="MS"
    with pytest.raises(ValueError,match=reason):
        run(context(app,h,o),route_spec)

def test_029_checked_scanner_automatic_and_locked_formal_readback(tmp_path):
    from ecodata.desktop import field_workflows
    from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources

    app,h,o=case()
    withheld=source("2025-06-10",80,"holdout")
    g=route();held=run(context(withheld),dict(nodes=g["nodes"][:1],output="day")).data.dataset
    held=held.assign_coords(lat=withheld.lat,lon=withheld.lon)
    held[VAR].attrs["physical_definition"]="Precipitation depth over one complete UTC calendar day at the verified station"
    held.attrs.update(source_role="independent_validation",split="holdout",ecodata_resource_provenance="measured")
    held.time.encoding["units"]=held.time_bounds.encoding["units"]="hours since 2000-01-01"
    for name,ds in {"app":app,"prior-model":h,"prior-measured":o,"holdout":held}.items():
        ds.to_netcdf(tmp_path/(name+".nc"))
    scan,_=Scanner().scan(tmp_path)
    ids,checked={},{}
    for i,row in enumerate(scan["rows"],1):
        j,f=next((j,f) for j,f in enumerate(row["fields"],1) if f["name"]==VAR)
        fid=f"D{i}.F{j}";ids[row["name"]]=fid
        checked[fid]=dict(variable_name=VAR,header=f.get("original_header",VAR))
    protocol=make_field_workflow_protocol(scan,{"fields":[ids["app.nc"],ids["holdout.nc"]]},
                                             {"target_unit":"mm","target_time_frequency":"1D"},checked)
    include_training_resources(scan,protocol,checked)
    row=field_workflow_option(dict(graph=route(ids["app.nc"],False)),
             dict(id="B34-current-forecast-day-with-earlier-gauge-seasonal-fit",field_workflow_protocol=protocol))
    assert row["automatic_connections"][-1]["fields"]=={
        "historical_simulation":ids["prior-model.nc"],"training_reference":ids["prior-measured.nc"]}
    field_workflows.verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    selected=field_workflows.selected_result(scan,row)
    meta=selected["original_report"][0];receipt=meta["resources"]["prior_graph_replay"]
    assert receipt["observed_source_id"]==o.attrs["source_id"]!=held.attrs["source_id"]
    assert not receipt["used_application_values_for_fitting"]
    assert meta["formal_acceptance"]["score"]["status"]=="scored"
    assert meta["formal_acceptance"]["score"]["pairs"]==len(lock.days)
    direct=run(context(app,h,o),route()).data.dataset
    with xr.open_dataset(BytesIO(selected["files"][0][1])) as reopened:
        np.testing.assert_allclose(reopened[VAR],direct[VAR],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(reopened.time_bounds,direct.time_bounds)
