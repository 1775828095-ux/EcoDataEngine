"""Grounded tests for original fine/coarse Visible onto one independently measured RF hour."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, run, netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_followup_multiepoch_joint_rf_visible import scene,V
from test_batch049_live_station_forest_numeric_roles import measured

A=("actual_original_visible","fusion.visible_anchor_residual",["source:0","source:1"],
   {"fine_index":0,"residual_strength":.73})
B=("actual_forecast_joint","fusion.station_rf_joint",["pick_the_exact_real_hour"],{})


def case():
    c,_,epochs,targets=scene()
    selected=targets[2]
    fine=c.sources[0].dataset
    native=fine.isel(time=0,drop=False).assign_coords(time=selected.to_datetime64())
    native.time.attrs.update(timezone="UTC",time_basis="UTC")
    s=measured(native)
    s["value"]+=3.4
    wx=c.auxiliaries[0].isel(time=0,drop=False).assign_coords(time=selected.to_datetime64())
    wx.time.attrs.update(timezone="UTC",time_basis="UTC")
    c=replace(c,observations=s,auxiliaries=(wx,),parameters={**c.parameters,
        "feature_groups":{"weather":list(wx.data_vars)}})
    pick=("pick_the_exact_real_hour","bridge.select_time",[A[0]],{"timestamps":[str(selected)]})
    return c,graph(A,pick,B),selected


def test_real_visible_values_and_distinct_original_station_values_both_change_joint_at_the_selected_utc():
    c,g,t=case()
    whole=run(c,g)
    final=whole.data.dataset
    assert backend_report(whole,B[1])["model_feature_parent"]==A[1]
    assert final.time.values==t.to_datetime64()
    m=c.sources[0].dataset.copy(deep=True);m[V].values[1,2:5,2:5]+=1.7
    b=c.observations.copy(deep=True);b.loc[b.index[5:11],"value"]+=.9
    changed_a=run(replace(c,sources=(EcoDataBundle(m),c.sources[1])),g).data.dataset
    changed_b=run(replace(c,observations=b),g).data.dataset
    assert float(abs(changed_a[V]-final[V]).max())>.04
    assert float(abs(changed_b[V]-final[V]).max())>.3
    assert final[V].attrs["areal_support_status"]=="unverified_centre_estimate"
    netcdf(final,V)


@pytest.mark.parametrize("wrong,message",[
    ("held_coarse","protected data"),
    ("wrong_coarse_UTC","actual aligned native UTC brackets"),
    ("station_UTC","times differ"),
    ("held_station","independent original station"),
    ("station_alias","cannot reuse either original coarse or fine source"),
    ("weather_alias","cannot reuse either original coarse or fine source"),
    ("coarse_center_masquerade","coarse measured area support"),
])
def test_live_visible_to_forest_does_not_swap_protected_or_wrong_clock_inputs(wrong,message):
    c,g,t=case()
    fine,coarse=c.sources
    src=coarse.dataset.copy(deep=True)
    if wrong=="held_coarse":
        src.attrs["split"]="holdout"
    if wrong=="wrong_coarse_UTC":
        src=src.assign_coords(time=src.time.values+np.timedelta64(24,"h"))
        src.time.attrs.update(timezone="UTC",time_basis="UTC")
    if wrong=="coarse_center_masquerade":
        src[V].attrs["spatial_semantics"]="grid_estimate"
    if wrong in {"held_coarse","wrong_coarse_UTC","coarse_center_masquerade"}:
        c=replace(c,sources=(fine,EcoDataBundle(src)))
    elif wrong=="weather_alias":
        c=replace(c,auxiliaries=(c.auxiliaries[0].assign_attrs(source_id=src.attrs["source_id"]),))
    else:
        rows=c.observations.copy(deep=True)
        if wrong=="station_alias":rows.attrs["source_id"]=src.attrs["source_id"].upper()
        if wrong=="held_station":rows.loc[rows.index[0],"partition"]="holdout"
        if wrong=="station_UTC":rows.time+=pd.Timedelta(minutes=17)
        c=replace(c,observations=rows)
    with pytest.raises(ValueError,match=message):
        run(c,g)
