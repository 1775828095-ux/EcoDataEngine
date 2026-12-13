"""Exercise actual fallback and station-chain custody without counting pass-through as B influence."""
from copy import deepcopy
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop.field_workflows import execute as direct,verify,selected_result
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_workflow_station_grid_pairs import _write

V="precip"
MONTHLY="fusion.station_grid_monthly_ratio"
AFFINE="fusion.station_grid_affine"
FALLBACK="fusion.series_missing_fallback"


def make_files(path,ident,*,alt=False,partial=False,delta=0.,only_b=0.,fault=None):
    path.mkdir()
    n=366 if alt else 365
    before="2020-01-01" if alt else "2019-01-01"
    today="2024-05-11" if alt else "2025-06-03"
    r=np.arange(n); j=np.arange(52.)
    g0=4.4 + .11*(j%7)+.15*np.sin(.3*j)
    g1=7.3 + .13*(j%13)+.41*np.sin(.2*j)
    h0=4.3 + .13*(r%9)+.17*np.sin(.37*r)
    h1=6.3 + .15*(r%11)+.27*np.cos(.27*r)
    if ident=="04-058":g0[7]+=delta
    if partial and ident=="04-058":
        g0[21]=np.nan
        g1[21]+=only_b
    if ident=="04-063":g0[21]+=only_b
    first="first-model-native-daily"; reserve="second-model-native-daily"; primary="verified-raw-gauge-18"; sibling="verified-sibling-gauge-22"
    dx=lambda vec:vec[:,None,None]
    data={"a-model.nc":_write(path,"a-model.nc",first,today,len(j),values=dx(g0),right=alt),
          "b-gauge.nc":_write(path,"b-gauge.nc",primary,today,len(j),station=True,
                role=None,station_id="real-station-160",holes=(7,21,31),right=alt),
          "c-history-main.nc":_write(path,"c-history-main.nc",first,before,n,values=dx(h0),right=alt,
                role="historical_simulation",link=first),
          "d-history-gauge.nc":_write(path,"d-history-gauge.nc",primary,before,n,station=True,
                values=dx(9.6 + .29*(r%11)+.31*np.cos(.27*r)),right=alt,
                role="training_reference",link=primary,station_id="real-station-160")}
    if ident=="04-058" and partial:
        data.update({"e-model-2.nc":_write(path,"e-model-2.nc",reserve,today,len(j),values=dx(g1),right=alt),
          "f-history-2.nc":_write(path,"f-history-2.nc",reserve,before,n,values=dx(h1),right=alt,
                role="historical_simulation",link=reserve)})
    if ident=="04-063":
        backup=g1.copy();backup[7]+=delta
        data["e-gauge-backup.nc"]=_write(path,"e-gauge-backup.nc",sibling,today,len(j),station=True,
                values=dx(backup),holes=((21,) if partial else ()),right=alt,
                station_id="wrong-station" if fault=="wrong-site" else "real-station-160")
    for name,d in data.items():
        if d.attrs.get("station_id"):d.attrs["entity_id"]=d.attrs["station_id"]
        if name=="b-gauge.nc":d.attrs.update(ecodata_resource_role="observations",ecodata_resource_variable=V)
        if "model" in name or "history-main" in name or "history-2" in name:
            d.attrs["source_role"]="simulation"
        d.to_netcdf(path/name)
    scan,_=Scanner().scan(path)
    ids={d["name"]:next(f"D{k}.F{i}" for i,f in enumerate(d["fields"],1) if f["name"]==V)
         for k,d in enumerate(scan["rows"],1)}
    protocol=make_field_workflow_protocol(scan,{"fields":list(ids.values())},{},{})
    if ident=="04-058":
        a=dict(id="A",algorithm=MONTHLY,parents=[ids["a-model.nc"],ids["b-gauge.nc"]],parameters={})
        tail=[ids["e-model-2.nc"],"A"] if partial else ["A"]
    else:
        a=dict(id="A",algorithm=FALLBACK,parents=[ids["b-gauge.nc"],ids["e-gauge-backup.nc"]],parameters={"primary_index":0})
        tail=["A"]
    b=dict(id="B",algorithm=AFFINE if ident=="04-058" else MONTHLY,parents=tail,parameters={})
    return scan,field_workflow_option(dict(graph=dict(nodes=[a,b],output="B")),
                         dict(id="actually-preserve-gauge-and-decide-if-B-needed",field_workflow_protocol=protocol)),data


def selected(path,ident,**kwargs):
    scan,row,data=make_files(path,ident,**kwargs)
    verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"][-1]
    o=selected_result(scan,row)
    report,=o["original_report"]
    assert report["output_read_back"] and not report.get("formal_acceptance")
    panels=report["trace"]
    a,b=(panels[-2]["outputs"]["field"]["metadata"]["report"],
         panels[-1]["outputs"]["field"]["metadata"]["report"])
    with xr.open_dataset(BytesIO(o["files"][0][1])) as nc:
        y=nc[V].values[:,0,0].copy()
        real=data["b-gauge.nc"][V].values[:,0,0]
        np.testing.assert_array_equal(y[np.isfinite(real)],real[np.isfinite(real)])
        np.testing.assert_array_equal(nc.time_bounds,data["b-gauge.nc"].time_bounds)
        if ident=="04-063":
            assert b["historical_replay"]["verified_native_observed_station_fallback"]["retained_independent_record_count"]==2
            backup=nc[V+"__retained_independent_fallback_measurement"]
            np.testing.assert_array_equal(np.flatnonzero(backup),[7,31])
            np.testing.assert_array_equal(np.flatnonzero(nc[V+"__recovered"]),[21])
            assert nc[V].attrs["source_role"]=="mixed_station_observations_and_model_estimates"

    return y,a,b


@pytest.mark.parametrize("ident",["04-058","04-063"])
@pytest.mark.parametrize("alt",[False,True])
def test_complete_recovered_series_does_not_run_redundant_station_fusion(tmp_path,ident,alt):
    scan,row,data=make_files(tmp_path/"all",ident,alt=alt)
    verify(scan,[row])
    assert row["execution_release"]["status"]=="no_operation_needed" and not row["field_trial_passed"]
    check,=row["execution_release"]["checks"]
    assert check["category"]=="no_new_information" and check["no_operation"]["executed"] is False
    with pytest.raises(ValueError,match="无需再跑"):
        selected_result(scan,row)
    prefix=deepcopy(row)
    prefix["graph"] = dict(nodes=prefix["graph"]["nodes"][:1],output="A")
    prefix.pop("execution_release")
    artifact,_,_=direct(scan,prefix,full=True)
    with xr.open_dataset(BytesIO(artifact[1])) as out:
        y=out[V].values[:,0,0]
        actual=data["b-gauge.nc"][V].values[:,0,0]
        assert np.isfinite(y).all()
        np.testing.assert_array_equal(y[np.isfinite(actual)],actual[np.isfinite(actual)])
    print(json.dumps(dict(original_id=ident,alt=alt,no_op=True,NC=True,A_filled=3,
                          B_executed=False,B_reason=check["reason"])))



@pytest.mark.parametrize("ident",["04-058","04-063"])
@pytest.mark.parametrize("alt",[False,True])
def test_complementary_remaining_gap_is_new_but_not_driven_by_a_estimate(tmp_path,ident,alt):
    y,a,b=selected(tmp_path/"partial",ident,alt=alt,partial=True)
    moved,_,after=selected(tmp_path/"only-A-retained-day",ident,alt=alt,partial=True,delta=.83)
    b_moved,*_=selected(tmp_path/"only-B-own-gap",ident,alt=alt,partial=True,only_b=.71)
    assert np.isfinite(y).all() and a["filled"]==2 and b["filled"]==after["filled"]==1
    assert np.flatnonzero(abs(b_moved-y)>1.e-8).tolist()==[21]
    assert np.flatnonzero(abs(moved-y)>1.e-8).tolist()==[7]
    assert y[21]==pytest.approx(moved[21],abs=1.e-10)
    print(json.dumps(dict(original_id=ident,alt=alt,complementary=True,A_filled=2,B_filled=1,
            A_only_on_retained_day=float(abs(y[7]-moved[7])),B_only_on_own_new_day=float(abs(y[21]-b_moved[21])),
            B_new_day_effect_from_A=0.,NC=True)))


@pytest.mark.parametrize("alt",[False,True])
def test_distinct_actual_station_identity_not_just_matching_coordinates(tmp_path,alt):
    scan,row,_=make_files(tmp_path/"wrong-station", "04-063",alt=alt,partial=True,fault="wrong-site")
    verify(scan,[row])
    failure=row["field_trials"][-1].get("failure")
    assert not row["field_trial_passed"] and any(term in failure["reason"].casefold() for term in (
        "same station","station/entity","location","physical station")),failure
