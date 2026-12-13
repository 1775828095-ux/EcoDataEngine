"""C13 actual xclim complete month to independently measured Cressman residual."""
from dataclasses import replace
import os
import numpy as np
import pandas as pd
import pytest
from ecodata.algorithms.barnes_verified_calendar_residual import RESOURCE
CRESSMAN="station.metpy_cressman"
from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import SchemaError
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_remediation010_station_routes import month,V,disk,emit

BASE=os.getenv("C013_BASE")=="1"

def input_month(k):
    c,d,m,g,A,b=month(k)
    m.attrs["ecodata_resource_provenance"]="measured"
    from ecodata.algorithms.barnes_verified_calendar_residual import RESOURCE
    c=replace(c,parameters={**c.parameters,RESOURCE:m})
    return c,d,m,g,A,("B",CRESSMAN,["A"],dict(search_radius=65000,minimum_neighbors=3))

@pytest.mark.parametrize("k",[0,1])
def test_same_complete_utc_month_uses_official_cressman_and_independent_residual(k):
    c,d,m,g,A,B=input_month(k);edge=graph(A,B)
    if BASE:
        native=disk(run(replace(c,parameters={k:v for k,v in c.parameters.items() if k!=RESOURCE}),graph(A)).data.dataset)
        np.testing.assert_allclose(native[V].isel(time=0),d[V].mean("time"),atol=1e-9)
        with pytest.raises((ValueError,SchemaError),match="Calendar Barnes") as ex:run(c,edge)
        emit("C013_TRAIN",phase="old",id="12-045",k=k,refusal=str(ex.value),days=len(d.time),NC=True)
        return
    result=run(c,edge);o=disk(result.data.dataset);q=backend_report(result,CRESSMAN)
    assert q["actual_matched_daily_intervals"]==len(d.time)
    assert q["parent_input_role"]=="live_xclim_monthly_background" and q["parent_numeric_values_used"]
    assert q["independent_original_measured_cohort"] and not q["invented_instant"]
    assert o.attrs["verified_monthly_residual"] and o[V].attrs["temporal_semantics"]=="interval_mean"
    np.testing.assert_array_equal(o.time_bounds.values,[[d.time_bounds.values[0,0],d.time_bounds.values[-1,1]]])
    np.testing.assert_allclose(o.cressman_calendar_live_background.isel(time=0),
                              d[V].mean("time").interp(lat=g.lat,lon=g.lon),atol=1e-9)
    np.testing.assert_allclose(o[V],o.cressman_calendar_live_background+o.cressman_calendar_measured_residual,atol=1e-9)
    just_a=d.copy(deep=True);just_a[V].values[:,3:5,3:5]+=1.94
    a=run(replace(c,sources=(EcoDataBundle(just_a),)),edge).data.dataset
    measured=m.copy(deep=True);measured.loc[measured.index.to_series().mod(16).between(3,9),"value"]+=.82
    b=run(replace(c,parameters={**c.parameters,RESOURCE:measured}),edge).data.dataset
    changes=[float(abs(z[V]-o[V]).max()) for z in (a,b)]
    assert min(changes)>.065
    assert float(abs(o[V]-o.cressman_calendar_live_background).max())>.1
    # B does not consume a fake observation timestamp or A as truth.
    assert q["verified_observation_epoch"] is None
    emit("C013_TRAIN",phase="new",id="12-045",k=k,A=changes[0],B=changes[1],NC=True,days=len(d.time))

@pytest.mark.parametrize("fault,why",[("hour","24-hour interval"),("missing","every actual UTC day"),
                 ("holdout","held"),("modeled","independently measured"),("units","independently measured"),("detached","actual original")])
def test_monthly_cressman_never_turns_instant_model_or_holdout_into_real_monthly_observations(fault,why):
    c,d,m,g,A,B=input_month(0);edge=graph(A,B)
    if fault=="hour":m.time_end+=pd.Timedelta(hours=1)
    if fault=="missing":m=m.iloc[1:].copy()
    if fault=="holdout":m.loc[m.index[0],"split"]="holdout"
    if fault=="modeled":m.attrs["source_role"]="model_estimate"
    if fault=="units":m["unit"]="degC"
    if fault=="detached":
        old=disk(run(replace(c,parameters={k:v for k,v in c.parameters.items() if k!=RESOURCE}),graph(A)).data.dataset)
        c=replace(c,sources=(EcoDataBundle(old),));edge=graph(("B",CRESSMAN,["source:0"],B[3]))
    with pytest.raises((ValueError,SchemaError),match=why):
        run(replace(c,parameters={**c.parameters,RESOURCE:m}),edge)

def test_ordinary_desktop_reads_actual_daily_measurement_boundaries(tmp_path):
    import xarray as xr
    from ecodata.io.structures import table_dataset
    from test_remediation009_train_desktop import scan_graph
    from test_remediation010_train_desktop import check_result

    c,d,q,g,A,B=input_month(1)
    observed=q.copy(deep=True)
    for k in ("time","time_end"):
        observed[k]=pd.to_datetime(observed[k],utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    t=table_dataset(observed,crs="EPSG:4326").assign_attrs({**q.attrs,
        "ecodata_resource_role":"observations","ecodata_resource_provenance":"measured",
        "ecodata_resource_for":d.attrs["source_id"],"ecodata_resource_variable":V})
    geo=g.assign(centre=(("lat","lon"),np.zeros((g.lat.size,g.lon.size)),dict(units="1"))).assign_attrs(
        ecodata_resource_role="target_grid",ecodata_resource_provenance="geometry",
        ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=V)
    files={"current.nc":(d,V),"measured.nc":(t,"value"),"target.nc":(geo,"centre")}
    scan,row=scan_graph(tmp_path,files,graph(A,B)["nodes"],unit="K")
    assert set(row["resource_bindings"])=={"target_grid","observations"}
    actual=run(c,graph(A,B)).data.dataset
    check_result(scan,row,V,actual,"12-045")
