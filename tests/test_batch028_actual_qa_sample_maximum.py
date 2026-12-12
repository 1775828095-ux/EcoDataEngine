"""A declared modeled centre maximum is not a destination areal maximum."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import xarray as xr
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_workflow_quality_observation_evidence import example,EPOCH


def test_actual_qa_model_grid_then_max_is_a_sample_statistic_with_values_and_utc():
    c=example();v="pm25"
    first,peer=[a.dataset.copy(deep=True) for a in c.sources]
    for d in (first,peer):
        d[v].attrs.update(spatial_semantics="grid_estimate",source_role="model_estimate",temporal_semantics="instantaneous")
    observed=c.observations.loc[c.observations.split!="test"].copy()
    observed.attrs.update(c.observations.attrs)
    c=replace(c,sources=(EcoDataBundle(first),EcoDataBundle(peer)),observations=observed,
        target_lat=tuple(first.lat.values.reshape(4,2).mean(axis=1)),
        target_lon=tuple(first.lon.values.reshape(4,2).mean(axis=1)),
        parameters={"require_verified_quality_observations":True})
    a=dict(id="a",algorithm="fusion.quality_aware",parents=["source:0","source:1"],parameters={})
    b=dict(id="b",algorithm="spatial.xarray_max",parents=["a"],parameters={})
    p=UnifiedAlgorithmPipeline(platform_registry())
    def run(k,*nodes):
        return p.run_graph(k,dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False).data.dataset
    upstream=run(c,a)
    out=run(c,a,b)
    truth=upstream[v].values.reshape(4,2,4,2).max(axis=(1,3))
    np.testing.assert_allclose(out[v],truth,atol=1e-8)
    assert out[v].attrs["spatial_semantics"]=="grid_estimate"
    assert out[v].attrs["spatial_statistic"]=="sample_max"
    assert out.time.values==EPOCH.tz_localize(None).to_datetime64()
    edited=first.copy(deep=True);edited[v].values[7,7]+=4.
    changed=run(replace(c,sources=(EcoDataBundle(edited),EcoDataBundle(peer))),a,b)
    diff=(changed[v]-out[v]).values
    assert np.argwhere(abs(diff)>1e-6).tolist()==[[3,3]] and diff[3,3]>.1
    payload,_=artifact(out,"credible-sample-maximum.nc",v)
    with xr.open_dataset(BytesIO(payload[1])) as reopened:
        xr.testing.assert_allclose(reopened[v],out[v])
        assert reopened[v].attrs["spatial_statistic"]=="sample_max"
        assert reopened.time.values==out.time.values
