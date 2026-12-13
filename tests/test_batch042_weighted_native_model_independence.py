"""Duplicate explicitly identified native model estimates aren't independent errors."""
from dataclasses import replace
import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from test_batch003_forest_skip import scientific_case


def test_weighted_native_timed_models_reject_joint_origin_and_forest_does_not_reuse_sigma():
    c,_=scientific_case();v=c.variable
    first=c.sources[0].dataset.copy(deep=True).assign_attrs(source_role="model_estimate")
    first[v].attrs.update(spatial_semantics="grid_estimate")
    usable=np.isfinite(first[v].values)
    second=first.copy(deep=True).assign_attrs(source_id="other sensor-native vegetation model")
    j,k=np.indices(usable.shape[-2:]);s1=.023+.0002*j+.0011*k;s2=.042+.0003*j+.0002*k
    rng=np.random.default_rng(43042)
    truth=first[v].values.copy()
    first[v].values[:]=truth+rng.normal(0,s1,truth.shape)
    second[v].values[:]=truth+rng.normal(0,s2,truth.shape)
    for ds,sigma in ((first,s1),(second,s2)):
        ds["uncertainty"]=xr.full_like(ds[v],0.0)
        ds.uncertainty.values[:]=np.where(usable,sigma,np.nan)
        ds.uncertainty.attrs.update(units="1",uncertainty_kind="standard_deviation",uncertainty_for_variable=v)
    c=replace(c,sources=(EcoDataBundle(first),EcoDataBundle(second)))
    graph=dict(nodes=[dict(id="a",algorithm="fusion.uncertainty_weighted",parents=["source:0","source:1"],parameters={}),
          dict(id="b",algorithm="reconstruction.prior_grid_forest",parents=["a"],parameters=dict(grid_predictor_features=["lai","rain"]))],output="b")
    def run(ctx):
        return UnifiedAlgorithmPipeline(platform_registry()).run_graph(ctx,graph,auto_bridge=False,allow_method_replanning=False).data.dataset
    out=run(c)
    expect=(first[v].values/s1**2+second[v].values/s2**2)/(s1**-2+s2**-2)
    np.testing.assert_allclose(out[v].values[usable],expect[usable],rtol=0,atol=1e-13)
    assert np.isfinite(out[v]).all()
    np.testing.assert_array_equal(out.prior_grid_forest_recovered,~usable)
    assert np.isnan(out.uncertainty.values[~usable]).all()
    duplicate=second.assign_attrs(source_id="  "+first.attrs["source_id"].upper()+" ")
    with pytest.raises(ValueError,match="same source cannot be counted twice"):
        run(replace(c,sources=(c.sources[0],EcoDataBundle(duplicate))))
