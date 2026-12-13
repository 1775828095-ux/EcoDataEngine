"""Actual one-time recovered background, not reshaping a fake interval for GP."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_gp_residual import case

A=dict(id="gap",algorithm="reconstruction.grid_gap_cubic",parents=["source:0"],parameters={"grid_gap_recovery":True})
B=dict(id="gp",algorithm="fusion.gp_residual",parents=["gap"],parameters={})


def run(c,*nodes):
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,
        dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False).data.dataset


def exact(incomplete=True):
    original=case()
    d=original.sources[0].dataset.expand_dims(time=[np.datetime64("2020-01-01")]).copy(deep=True)
    d.attrs.update(source_id="my-surface-model",source_role="model_estimate",time_basis="UTC")
    d.time.attrs.update(timezone="UTC",time_basis="UTC")
    d.v.attrs.update(temporal_semantics="instantaneous",time_basis="UTC",spatial_semantics="grid_estimate")
    yy,xx=np.indices((5,5));d.v.values[:]=9+.17*yy+.33*xx+.06*yy*xx
    if incomplete:d.v.values[0,3,3]=np.nan
    m=original.observations.copy()
    m.attrs.update(source_id="my-distinct-training-cohort",source_role="measured",
        time_basis="UTC",crs="EPSG:4326",temporal_semantics="instantaneous")
    return replace(original,sources=(EcoDataBundle(d),),observations=m),d


def test_actual_single_utc_cubic_repair_affects_gp_value_and_keeps_same_clock():
    context,d=exact()
    a=run(context,A)
    out=run(context,A,B)
    assert a.v.dims==("time","lat","lon") and np.isfinite(a.v).all()
    np.testing.assert_array_equal(out.background_value,a.v.isel(time=0))
    changed=d.copy(deep=True);changed.v.values[0,3,4]+=.91
    moved=run(replace(context,sources=(EcoDataBundle(changed),)),A,B)
    assert abs(moved.v.values[3,3]-out.v.values[3,3])>.15
    stations=context.observations.copy(deep=True)
    stations.loc[0,"value"]+=.73
    independent=run(replace(context,observations=stations),A,B)
    assert float(abs(independent.v-out.v).max())>.1
    file,_=artifact(out,"actual-single-epoch-cubic-repair-gp.nc","v")
    with xr.open_dataset(BytesIO(file[1])) as read:
        np.testing.assert_array_equal(out.v,read.v)
        assert read.time.values==d.time.values[0] and read.time.ndim==0


@pytest.mark.parametrize("broken,reason",[
    ("interval","not an interval or layer"),("bounds","not an interval or layer"),
    ("localclock","verified instantaneous UTC"),("wrong_observation_time","verified observation time"),
    ("model_observations","separately identified measured"),("same_id","separately identified measured"),
    ("complete","actual interior recovery"),("fake","finite single 2D background"),
    ("edge","actual interior recovery"),
])
def test_no_clock_layer_provenance_or_edge_bypass(broken,reason):
    c,d=exact(incomplete=broken!="complete")
    nodes=[A,B]
    if broken=="interval":d.v.attrs["temporal_semantics"]="interval_mean"
    if broken=="bounds":
        d["time_bounds"]=(("time","bnds"),np.column_stack([d.time.values,d.time.values+np.timedelta64(1,"h")]))
        d.time.attrs["bounds"]="time_bounds"
    if broken=="localclock":d.time.attrs["timezone"]="UTC+08:00"
    if broken=="wrong_observation_time":
        c.observations.loc[:,"time"]=pd.Timestamp("2020-01-01T00:01")
    if broken=="model_observations":c.observations.attrs["source_role"]="model_estimate"
    if broken=="same_id":c.observations.attrs["source_id"]=d.attrs["source_id"]
    if broken=="fake":
        d=run(c,A)
        nodes=[dict(B,parents=["source:0"])]
    if broken=="edge":d.v.values[0,0,0]=np.nan
    c=replace(c,sources=(EcoDataBundle(d),))
    with pytest.raises(ValueError,match=reason):
        run(c,*nodes)
