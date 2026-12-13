"""One earlier state is automatically assigned to the original A, not both peers."""
from io import BytesIO
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.desktop.field_workflows import verify,selected_result
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_remediation50_cycle005_area_repeat import preread,PRIOR,W,prior

V=prior.V


def prepare(folder,*,alt=False,a_change=0.,b_change=0.,fault=None):
    raw,state=preread(folder,alt,delta=a_change)
    peer=raw.copy(deep=True)
    u,y,x=np.indices(raw[V].shape)
    peer[V].values[:]=raw[V].values*.97+.45+.16*np.cos(.24*u+.16*y+.3*x)
    peer[V].values[8,1,1]+=b_change
    peer.attrs.update(source_id="real-independent-second-model",entity_id="real-independent-second-model")
    if fault=="same-source":peer.attrs["source_id"]=raw.attrs["source_id"]
    if fault=="fake-state":state.affine_slope.values[...] +=.2
    if fault=="held-reference":state.area_affine_independent_reference.attrs["split"]="holdout"
    if fault=="bad-epoch":peer.time_bounds.values[8,1]+=np.timedelta64(1,"h")
    if fault=="outside-bounds":peer.lat_bounds.values[0,0]-=.015
    if fault=="wrong-model-role":peer.attrs["source_role"]="measured"
    peer.to_netcdf(folder/"z-peer.nc")
    state.to_netcdf(folder/"e-scoped-fixed-state.nc")
    scan,_=Scanner().scan(folder)
    chosen={"a-app-model.nc":V,"z-peer.nc":V,"e-scoped-fixed-state.nc":"affine_slope"}
    ids={p["name"]:next(f"D{k}.F{i}" for i,f in enumerate(p["fields"],1) if f["name"]==chosen[p["name"]])
         for k,p in enumerate(scan["rows"],1) if p["name"] in chosen}
    # Approve all columns of the actual earlier paired-state archive; its
    # affine_slope field is the unique automatic resource handle.
    approved=list(ids.values())
    for k,row in enumerate(scan["rows"],1):
        if row["name"]=="e-scoped-fixed-state.nc":
            approved.extend(f"D{k}.F{i}" for i,f in enumerate(row["fields"],1) if f["name"]!="affine_slope")
    protocol=make_field_workflow_protocol(scan,{"fields":approved},{},{})
    chain=dict(nodes=[
       dict(id="A",algorithm=PRIOR,parents=[ids["a-app-model.nc"]],parameters={}),
       dict(id="B",algorithm=W,parents=["A",ids["z-peer.nc"]],parameters={"primary_share":.67,"primary_index":0})],output="B")
    work=field_workflow_option(dict(graph=chain),dict(id="earlier-affine-only-owned-model-then-independent-peer",
                                 field_workflow_protocol=protocol))
    return scan,work,raw,peer,state


def selected(folder,**args):
    sc,row,raw,peer,state=prepare(folder,**args)
    verify(sc,[row])
    assert row["field_trial_passed"],row["field_trials"][-1]["failure"]
    assert any(a["role"]=="earlier_fixed_areal_affine_for_modeled_blend" for a in row["automatic_connections"])
    r=selected_result(sc,row)
    original,=r["original_report"]
    assert original["output_read_back"]
    with xr.open_dataset(BytesIO(r["files"][0][1])) as d:
        np.testing.assert_allclose(d[V],.67*(float(state.affine_slope)*raw[V]+float(state.affine_intercept))+.33*peer[V],atol=1.e-10,rtol=0.)
        np.testing.assert_array_equal(d.time_bounds,raw.time_bounds)
        y=d[V].values.copy()
    fin=original.get("formal_acceptance") or {}
    assert not fin or fin["score"]["status"]=="not_scored"
    return y, bool(fin)


@pytest.mark.parametrize("alt",[False,True])
def test_earlier_area_state_bound_only_to_A_not_to_independent_weighted_peer(tmp_path,alt):
    base,lock=selected(tmp_path/"current",alt=alt)
    actual_A,_=selected(tmp_path/"only-A-fit",alt=alt,a_change=.23)
    actual_B,_=selected(tmp_path/"only-B-peer",alt=alt,b_change=.74)
    a=float(abs(actual_A-base).max());b=float(abs(actual_B-base).max())
    assert a>1. and b==pytest.approx(.33*.74)
    assert np.argwhere(abs(actual_B-base)>1.e-8).tolist()==[[8,1,1]]
    print(json.dumps(dict(original_id="05-058",alt=alt,desktop=True,automatic_state_binding=True,NC=True,
                          A_only=a,B_only=b,disjoint_formal_calendar_window=lock,scored=False)))


@pytest.mark.parametrize("fault,why",[
    ("same-source","distinct"),("fake-state","coefficients"),("held-reference","distinct unprotected roles|uniquely bound original areal fit"),
    ("bad-epoch","interval|time_basis"),("outside-bounds","(?i)footprint|bounds"),("wrong-model-role","original model grids"),
])
def test_only_distinct_unprotected_modeled_peers_and_actual_earlier_state(tmp_path,fault,why):
    s,r,*_=prepare(tmp_path/"not",fault=fault)
    verify(s,[r])
    assert not r["field_trial_passed"] and __import__('re').search(why,r["field_trials"][-1]["failure"]["reason"]),r["field_trials"]
