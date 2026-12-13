"""No invented station observations; let a fitted B recover only A's remaining days."""
from io import BytesIO
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.desktop.field_workflows import selected_result, verify
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_workflow_station_grid_pairs import _write

LINEAR="reconstruction.daily_linear"
MONTHLY="fusion.station_grid_monthly_ratio"
AFFINE="fusion.station_grid_affine"
RATIO="fusion.station_grid_ratio"
V="precip"


def fixture(path,B,*,alt=False,move_gauge=0.,move_model=0.,past_shift=0.,mode=None):
    path.mkdir()
    # Two whole and non-overlapping model archives / measured histories.
    earlier="2020-01-01" if alt else "2018-01-01"
    current="2024-05-19" if alt else "2022-03-12"
    nh,nd=(366 if alt else 365),56
    model_now=(4.+(np.arange(nd)%13)*.49+.21*np.sin(np.arange(nd)*.8))[:,None,None]
    model_old=(3.+(np.arange(nh)%17)*.51+.32*np.cos(np.arange(nh)*.11))[:,None,None]
    raw_gauge=14.+.7*np.sin(np.arange(nd)*.6)+np.arange(nd)%4
    raw_gauge[7]+=move_gauge
    original=raw_gauge.copy(); original[[8,21,22]]=np.nan
    model_now[21]+=move_model
    old_y = ((model_old*1.52+2.4+past_shift) if B==AFFINE else (model_old*(1.73+past_shift)))
    _write(path,"a-app-grid.nc","distinct-raw-modeled-grid",current,nd,values=model_now,right=alt)
    gauge=_write(path,"b-app-measure.nc","checked-gauge-50",current,nd,station=True,station_id="verified-site-50",
        role="observations",link="distinct-raw-modeled-grid",values=raw_gauge[:,None,None],holes=(8,21,22),right=alt)
    _write(path,"c-hist-grid.nc","distinct-raw-modeled-grid",earlier,nh,role="historical_simulation",
           link="distinct-raw-modeled-grid",values=model_old,right=alt)
    prior=_write(path,"d-earlier-measure.nc","checked-gauge-50",earlier,nh,station=True,station_id="verified-site-50",
           role="training_reference",link="checked-gauge-50",values=old_y,right=alt)
    gauge.attrs["entity_id"]=prior.attrs["entity_id"]="verified-site-50"
    gauge.to_netcdf(path/"b-app-measure.nc")
    prior.to_netcdf(path/"d-earlier-measure.nc")
    if mode=="held":
        prior.attrs["split"]="holdout";prior.to_netcdf(path/"d-earlier-measure.nc")
    if mode=="wrong-site":
        prior.attrs.update(station_id="not-same-physical-gauge",entity_id="not-same-physical-gauge");prior.to_netcdf(path/"d-earlier-measure.nc")
    if mode=="wrong-time":
        prior.time_bounds.values[9,0]+=np.timedelta64(1,"h");prior.to_netcdf(path/"d-earlier-measure.nc")
    scan,_=Scanner().scan(path)
    ids={r["name"]:next(f"D{i}.F{j}" for j,x in enumerate(r["fields"],1) if x["name"]==V)
         for i,r in enumerate(scan["rows"],1)}
    protocol=make_field_workflow_protocol(scan,{"fields":list(ids.values())},{},{})
    first=(dict(id="a",algorithm=MONTHLY,parents=[ids["a-app-grid.nc"]],parameters={}) if mode=="no-op"
           else dict(id="a",algorithm=LINEAR,parents=[ids["b-app-measure.nc"]],parameters=dict(max_gap_days=1)))
    nodes=[first]
    if mode=="only-B":
        nodes=[dict(id="b",algorithm=B,parents=[ids["a-app-grid.nc"]],parameters={})]
    elif mode!="only-A":
        nodes.append(dict(id="b",algorithm=B,parents=["a"],parameters={}))
    row=field_workflow_option(dict(graph=dict(nodes=nodes,output=nodes[-1]["id"])),
                              dict(id="50-bounded-gauge-gap",field_workflow_protocol=protocol))
    expected=original.copy()
    expected[8]=(raw_gauge[7]+raw_gauge[9])/2.
    expected[[21,22]]=old_y[0,0,0]+(model_now[[21,22],0,0]-model_old[0,0,0]) * (1.52 if B==AFFINE else 1.73+past_shift)
    return scan,row,gauge,expected


def run(path,B,**options):
    scan,row,gauge,expected=fixture(path,B,**options)
    note=next(s for s in row["automatic_connections"] if s["role"]=="daily_grid_background")
    assert note["node"]=="b"
    verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    report=selected_result(scan,row)
    info,=report["original_report"]
    assert info["output_read_back"] and not info.get("formal_acceptance")
    assert [x["algorithm"] for x in info["executed_graph"]["nodes"]]==[LINEAR,B]
    ar,br=[next(x["outputs"]["field"]["metadata"]["report"] for x in info["trace"] if x["operation"]==key)
           for key in (LINEAR,B)]
    assert ar["filled"]==1 and ar["remaining_missing"]==2 and ar["max_gap_days"]==1
    assert br["filled"]==2 and br["historical_replay"]["operations"]==[] and not br["reference_used"]
    assert br["training_pairs"]==(366 if options.get("alt") else 365)
    assert br["historical_replay"]["application_labels_used_for_fitting"] is False
    with xr.open_dataset(BytesIO(report["files"][0][1])) as product:
        v=product[V].values[:,0,0].copy()
        good=np.isfinite(gauge[V].values[:,0,0])
        np.testing.assert_array_equal(v[good],gauge[V].values[:,0,0][good])
        np.testing.assert_allclose(v,expected,rtol=0,atol=1e-9)
        np.testing.assert_array_equal(product.time_bounds,gauge.time_bounds)
        np.testing.assert_array_equal(np.flatnonzero(product[V+"__recovered"]),[8,21,22])
    return v


@pytest.mark.parametrize("ident,B",[("02-023",AFFINE),("02-053",RATIO)])
@pytest.mark.parametrize("alt",[False,True])
def test_actual_short_gap_a_retained_while_b_fills_distinct_long_gaps(tmp_path,ident,B,alt):
    native=run(tmp_path/"base",B,alt=alt)
    altered=run(tmp_path/"A-neighbor-only",B,alt=alt,move_gauge=2.)
    independent=run(tmp_path/"B-background-only",B,alt=alt,move_model=1.4)
    past=run(tmp_path/"B-training-only",B,alt=alt,past_shift=.24)
    scan,bb,*_=fixture(tmp_path/"same-complete-model-and-gauge-but-without-A",B,alt=alt,mode="only-B")
    verify(scan,[bb]);assert bb["field_trial_passed"],bb["field_trials"]
    just_b=selected_result(scan,bb)
    with xr.open_dataset(BytesIO(just_b["files"][0][1])) as ds:
        alone=ds[V].values[:,0,0].copy()
    # B sees the actual value that A reconstructed: without A it predicts
    # this third day from its own independently fitted grid instead.
    np.testing.assert_array_equal(np.flatnonzero(abs(alone-native)>1e-9),[8])
    assert abs(alone[8]-native[8])>.5
    assert altered[8]-native[8]==pytest.approx(1.)
    np.testing.assert_array_equal(np.flatnonzero(abs(altered-native)>1e-9),[7,8])
    np.testing.assert_array_equal(np.flatnonzero(abs(independent-native)>1e-9),[21])
    np.testing.assert_array_equal(np.flatnonzero(abs(past-native)>1e-9),[21,22])
    print(json.dumps(dict(original_id=ident,alternate=alt,A_change=float(altered[8]-native[8]),
        new_B_only=float(independent[21]-native[21]),B_remaining_days_unaffected_by_A=[21,22],
        retained_A_reconstructed_values=[8],without_A_changes_both_fill_scope_and_value=float(alone[8]-native[8]),NC=True)))


@pytest.mark.parametrize("B",[AFFINE,RATIO])
@pytest.mark.parametrize("bad,why",[("held","Missing checked earlier"),("wrong-site","different physical station"),("wrong-time","interval")])
def test_b_can_never_use_wrong_or_protected_past_to_satisfy_gaps(tmp_path,B,bad,why):
    scan,row,*_=fixture(tmp_path/"illegal",B,mode=bad)
    verify(scan,[row]);assert not row["field_trial_passed"]
    assert why in row["field_trials"][-1]["failure"]["reason"],row["field_trials"][-1]


@pytest.mark.parametrize("alt",[False,True])
def test_monthly_fusion_to_ratio_correctly_skips_complete_output_while_other_inputs_exist(tmp_path,alt):
    scan,row,*_=fixture(tmp_path/"repeat",RATIO,mode="no-op",alt=alt)
    expected_nodes=row["graph"]["nodes"]
    assert [n["algorithm"] for n in expected_nodes]==[MONTHLY,RATIO]
    verify(scan,[row])
    assert row["execution_release"]["status"]=="no_operation_needed",row["field_trials"]
    assert row["field_trials"][-1]["failure"]["no_operation"]["executed"] is False
    scan2,a,_,_=fixture(tmp_path/"upstream",RATIO,mode="no-op",alt=alt)
    a["graph"]["nodes"]=a["graph"]["nodes"][:1]
    a["graph"]["output"]="a"
    verify(scan2,[a]);assert a["field_trial_passed"],a["field_trials"]
    report=selected_result(scan2,a)
    with xr.open_dataset(BytesIO(report["files"][0][1])) as product:
        assert bool(np.isfinite(product[V]).all())
        np.testing.assert_array_equal(np.flatnonzero(product[V+"__recovered"]),[8,21,22])
    print(json.dumps(dict(original_id="02-003",alternate=alt,upstream_NC=True,B_executed=False,no_op=True)))
