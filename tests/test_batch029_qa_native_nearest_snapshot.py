"""Nearest gap actual current instant support, no fake daily means or edge fill."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from test_workflow_quality_observation_evidence import example, EPOCH

A=dict(id="recover",algorithm="reconstruction.grid_gap_nearest",parents=["source:0"],parameters={"grid_gap_recovery":True})
B=dict(id="qa",algorithm="fusion.quality_aware",parents=["recover","source:1"],parameters={})
W=dict(id="weighted",algorithm="fusion.uncertainty_weighted",parents=["source:0","source:1"],parameters={})


def run(ctx,*nodes):
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(ctx,
        dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False).data.dataset


def fixture():
    old=example()
    inputs=[]
    for i,v in enumerate(old.sources):
        d=v.dataset
        new=d.interp(lat=np.linspace(d.lat.values.min(),d.lat.values.max(),8),lon=np.linspace(d.lon.values.min(),d.lon.values.max(),8))
        new.attrs.update(source_id=f"separately-declared-qa-model-{i}")
        new.pm25.attrs.update(spatial_semantics="grid_estimate",physical_variable="pm25",
            temporal_semantics="instantaneous",time_basis="UTC")
        inputs.append(new)
    measured=old.observations[old.observations.split!="test"].copy()
    measured.attrs.update(source_id="separate-instantaneous-gauge-fit",source_role="measured")
    measured["station_id"]=[f"actual-location-{i}" for i in range(len(measured))]
    measured["variable"]="pm25"
    return replace(old,sources=tuple(EcoDataBundle(d) for d in inputs),observations=measured,
        parameters={**old.parameters,"require_verified_quality_observations":True})


def missing(c):
    raw=c.sources[0].dataset.expand_dims(time=[EPOCH.tz_localize(None).to_datetime64()]).copy(deep=True)
    raw.time.attrs.update(timezone="UTC")
    raw.pm25.values[0,5,5]=np.nan
    return raw


def test_actual_nearest_recovered_grid_estimate_one_utc_instant_drives_qa():
    c=fixture();raw=missing(c)
    base=replace(c,sources=(EcoDataBundle(raw),c.sources[1]))
    out=run(base,A,B)
    changed=raw.copy(deep=True)
    changed.pm25.values[0,[4,5,5,6],[5,4,6,5]]+=.76
    selected=run(replace(base,sources=(EcoDataBundle(changed),base.sources[1])),A,B)
    assert out.time.ndim==0 and out.time.values==EPOCH.tz_localize(None).to_datetime64()
    assert float(abs(selected.pm25-out.pm25).max())>.1


@pytest.mark.parametrize("bad", ["edge", "interval", "areal", "unverified"])
def test_qa_does_not_make_fake_scalar_coverage(bad):
    c=fixture();raw=missing(c)
    if bad=="edge":raw.pm25.values[0,0,0]=np.nan
    if bad=="interval":
        raw.pm25.attrs["temporal_semantics"]="interval_mean"
        raw["time_bounds"]=(("time","bnds"),np.column_stack([raw.time.values,raw.time.values+np.timedelta64(1,"h")]))
        raw.time.attrs["bounds"]="time_bounds"
    if bad=="areal":raw.pm25.attrs["spatial_semantics"]="cell_mean"
    if bad=="unverified":raw.time.attrs["timezone"]="unknown"
    with pytest.raises(ValueError,match="actual interior repaired instantaneous UTC"):
        run(replace(c,sources=(EcoDataBundle(raw),c.sources[1])),A,B)


def test_verified_quality_rejects_reusing_actual_second_inverse_variance_source():
    c=fixture()
    one,two=(b.dataset.copy(deep=True) for b in c.sources)
    # Raw parents match by measure, coordinates and actual UTC instant.
    two=two.interp(lat=one.lat,lon=one.lon)
    for d in (one,two):
        d["uncertainty"]=xr.full_like(d.pm25,1.)
        d.uncertainty.attrs.update(units=d.pm25.attrs["units"],uncertainty_kind="standard_deviation")
    third=two.drop_vars("uncertainty").copy(deep=True)
    context=replace(c,sources=(EcoDataBundle(one),EcoDataBundle(two),EcoDataBundle(third)))
    qa=dict(B,parents=["weighted","source:2"])
    with pytest.raises(ValueError,match="cannot reuse an actual inverse-variance contributor"):
        run(context,W,qa)
