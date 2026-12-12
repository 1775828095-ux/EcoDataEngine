"""Output uncertainty must follow the actual point sampling kernel and native physical grid."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.core.schemas import EcoDataBundle

A="bridge.grid_to_points"
B="fusion.uncertainty_weighted"
V="temperature"
UTC=np.datetime64("2025-07-03T09:00","ns")


def nodes(*, method="linear", first_only=False):
    a=dict(id="a",algorithm=A,parents=["source:0","source:1"],parameters={"method":method})
    b=dict(id="b",algorithm=B,parents=["a","source:2"],parameters={})
    return dict(nodes=[a] if first_only else [a,b],output="a" if first_only else "b")


def fixture():
    y=np.array([36.7,36.8,36.9,37.0])
    x=np.array([115.1,115.2,115.3,115.4])
    dy,dx=np.indices((4,4))
    meta=dict(units="K",physical_variable="air_temperature",physical_definition="model point-centre temperature",
              spatial_semantics="point_estimate",temporal_semantics="instantaneous",time_basis="UTC")
    ds=xr.Dataset({V:(("lat","lon"),279.7+.22*dy+.42*dx+.06*dy*dx,meta)},
        coords=dict(lat=y,lon=x,time=xr.DataArray(UTC,attrs={"time_basis":"UTC"})),
        attrs=dict(crs="EPSG:4326",source_id="measured-position model grid",time_basis="UTC"))
    p=xr.Dataset(coords=dict(point=[0,1],lat=("point",[36.76,36.93]),lon=("point",[115.17,115.26])),
                 attrs=dict(crs="EPSG:4326"))
    ctx=AlgorithmContext(tuple(EcoDataBundle(w) for w in (ds,p)),V,"continuous")
    a,tr=execute_field_graph(nodes(first_only=True),platform_registry(),ctx)
    receipt=tr[-1]["outputs"]["field"]["metadata"]["report"]
    fingerprint=receipt["uncertainty_recipe_fingerprint"]
    peer=a.copy(deep=True).assign_attrs(source_id="independent point forecast")
    peer[V].values+=.42
    peer["uncertainty"]=("point",[.17,.21],dict(units="K",uncertainty_kind="standard_deviation"))
    s=xr.Dataset({"uncertainty":("point",[.11,.13],dict(meta,uncertainty_kind="standard_deviation"))},
        coords=a.coords,attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="independent earlier sampled model residuals",
        ecodata_resource_role="output_uncertainty",ecodata_resource_for=ds.attrs["source_id"],
        ecodata_resource_variable=V,uncertainty_for_algorithm=A,
        ecodata_resource_provenance="independent_calibration",calibration_end="2024-09-25",
        uncertainty_recipe_fingerprint=fingerprint))
    return ctx,a,peer,s


def result(c,peer,s,*,raw=None,method="linear"):
    src=c.sources[0] if raw is None else EcoDataBundle(raw)
    q=replace(c,sources=(src,c.sources[1],EcoDataBundle(peer)),
              parameters={"workflow_uncertainty_candidates":(s,) if s is not None else ()})
    return execute_field_graph(nodes(method=method),platform_registry(),q)[0]


def test_exact_sampled_grid_recipe_allows_independently_calibrated_output_sigma():
    c,a,p,s=fixture()
    out=result(c,p,s)
    sa,sb=s.uncertainty.values,p.uncertainty.values
    expected=(a[V].values/sa**2+p[V].values/sb**2)/(sa**-2+sb**-2)
    np.testing.assert_allclose(out[V],expected)
    raw=c.sources[0].dataset.copy(deep=True)
    raw[V].values[1,1]+=.8
    changed=result(c,p,s,raw=raw)
    assert np.max(np.abs(changed[V]-out[V]))>.15


@pytest.mark.parametrize(("fault","msg"), [("no","requires a recipe fingerprint"),("method","does not match the actual recipe"),
    ("grid","does not match the actual recipe"),("absent","Missing evidenced output uncertainty")])
def test_same_point_output_support_does_not_prove_same_uncertainty_recipe(fault,msg):
    c,_,p,s=fixture()
    raw=None
    method="linear"
    if fault=="no":
        s=s.assign_attrs(uncertainty_recipe_fingerprint="")
    if fault=="absent":
        s=None
    if fault=="method":
        method="nearest"
    if fault=="grid":
        ds=c.sources[0].dataset
        raw=ds.assign_coords(lon=ds.lon+.001)
    with pytest.raises(ValueError,match=msg):
        result(c,p,s,raw=raw,method=method)
