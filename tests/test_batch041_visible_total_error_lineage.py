"""A transformed Visible result needs prior errors for that executed two-model recipe."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from test_batch035_two_source_verified_visible_time import fixture
from test_raster_pchip_scoped_interval import VAR,pipe

A="fusion.visible_anchor_residual"
B="fusion.uncertainty_weighted"


def run(c,*nodes):
    return pipe().run_graph(c,dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False)


def design():
    c,_,t=fixture(False)
    sel=dict(id="fine_native",algorithm="bridge.select_time",parents=["source:0"],
             parameters={"timestamps":list(map(str,c.sources[0].dataset.time.values))})
    visible=dict(id="vis",algorithm=A,parents=["fine_native","source:1"],
                 parameters={"fine_index":0,"residual_strength":.72})
    recipient=dict(id="weighted",algorithm=B,parents=["vis","source:2"],parameters={})
    base=run(c,sel,visible)
    ds=base.data.dataset
    fingerprint=base.report["trace"][-1]["outputs"]["field"]["metadata"]["report"]["uncertainty_recipe_fingerprint"]
    first,coarse=(s.dataset for s in c.sources)
    truth=ds[VAR].values
    rng=np.random.default_rng(78041)
    rr=[]
    for i in range(12):
        delta=np.timedelta64(-21-i,"D")
        ff=first.assign_coords(time=first.time.values+delta).copy(deep=True)
        cc=coarse.assign_coords(time=coarse.time.values+delta).copy(deep=True)
        for model,std in [(ff,.21),(cc,.32)]:
            model.time.attrs.update(time_basis="UTC",timezone="UTC")
            model[VAR].values[:]+=rng.normal(0,std,model[VAR].shape)
        cand=replace(c,sources=(EcoDataBundle(ff),EcoDataBundle(cc)),
                     parameters={"raster_target_times":list(map(str,t+delta))})
        schedule=dict(sel,parameters={"timestamps":list(map(str,ff.time.values))})
        replay=run(cand,schedule,visible)
        assert replay.report["trace"][-1]["outputs"]["field"]["metadata"]["report"]["uncertainty_recipe_fingerprint"]==fingerprint
        rr.append(replay.data.dataset[VAR].values-truth)
    sig=np.std(rr,axis=0,ddof=1);assert sig.min()>0
    side=ds.rename({VAR:"uncertainty"}).copy(deep=True)
    side.uncertainty.values[:]=sig
    side.uncertainty.attrs.update(uncertainty_kind="standard_deviation")
    side.attrs.update(ecodata_resource_role="output_uncertainty",ecodata_resource_variable=VAR,
        ecodata_resource_for=ds.attrs["source_id"],ecodata_resource_provenance="independent_calibration",
        uncertainty_for_algorithm=A,uncertainty_recipe_fingerprint=fingerprint,
        uncertainty_method="12 independent earlier actual procedure replays against closed calibrated latent reference",
        calibration_end=str(t[-1]-np.timedelta64(21,"D")))
    idx=np.indices(truth.shape)
    other=ds.copy(deep=True).assign_attrs(source_id="third independent raw model")
    sb=.37+.011*idx[1]+.018*idx[2]
    other[VAR].values[:]=truth+rng.normal(0,sb)
    other["uncertainty"]=(other[VAR].dims,sb,
        {"units":ds[VAR].attrs["units"],"uncertainty_kind":"standard_deviation"})
    fit=replace(c,sources=(*c.sources,EcoDataBundle(other)),parameters={**c.parameters,
           "workflow_uncertainty_candidates":[side],"workflow_application_start":str(first.time.values[0])})
    return fit,sel,visible,recipient,ds,other,sig,sb,side


def test_visible_uses_actual_recipe_sigma_and_does_not_reuse_its_coarse_branch():
    c,s,a,b,d,other,sa,sb,side=design()
    final=run(c,s,a,b).data.dataset
    np.testing.assert_allclose(final[VAR],(d[VAR]/sa**2+other[VAR]/sb**2)/(sa**-2+sb**-2),rtol=0,atol=1e-10)
    np.testing.assert_allclose(final.uncertainty,np.sqrt(1/(sa**-2+sb**-2)),rtol=0,atol=1e-10)
    alternate=c.sources[0].dataset.copy(deep=True);alternate[VAR].values[1,2,2]+=.87
    shift=run(replace(c,sources=(EcoDataBundle(alternate),*c.sources[1:])),s,a,b).data.dataset
    assert float(abs(shift[VAR]-final[VAR]).max())>.05
    raw,_,_=export_dataset_as(final,"two-model-visible-after-calibrated-total-error","NetCDF",VAR)
    with xr.open_dataset(BytesIO(raw)) as dec:
        np.testing.assert_array_equal(dec[VAR],final[VAR])
        np.testing.assert_array_equal(dec["uncertainty"],final["uncertainty"])
    repeat=other.assign_attrs(source_id=c.sources[1].dataset.attrs["source_id"].upper())
    with pytest.raises(ValueError,match="same source"):
        run(replace(c,sources=(*c.sources[:2],EcoDataBundle(repeat))),s,a,b)
    wrong=dict(a,parameters=dict(a["parameters"],residual_strength=.6))
    with pytest.raises(ValueError,match="recipe fingerprint"):
        run(c,s,wrong,b)
    for candidate,diagnosis in (
            (side.assign_attrs(calibration_end=str(d.time.values[0])),"calibration must precede"),
            (side.assign_attrs(ecodata_resource_provenance="physics_propagation"),"separately calibrated"),
            (None,"Missing evidenced output uncertainty")):
        local=replace(c,parameters={**c.parameters,"workflow_uncertainty_candidates":[candidate] if candidate is not None else []})
        with pytest.raises(ValueError,match=diagnosis):
            run(local,s,a,b)
