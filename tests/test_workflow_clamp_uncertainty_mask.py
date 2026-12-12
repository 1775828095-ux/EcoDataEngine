"""Clipping changes the value model, not just the apparent accuracy metadata."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.core.schemas import EcoDataBundle

REG=platform_registry()
CLIP="constraint.series_nonnegative"
FUSION="fusion.uncertainty_weighted"


def fixture(*, no_negative=False):
    for name,offset in [("source-a",0.),("source-b",.23)]:
        values=np.arange(6.,dtype=float)+2.+offset
        if not no_negative:
            values[1:3]-=6.
        dims=("time","lat","lon")
        out=xr.Dataset({"rain":(dims,values.reshape(-1,1,1)),"uncertainty":(dims,
            (.3+.04*np.arange(6)).reshape(-1,1,1))},
            coords={"time":pd.date_range("2025-06-01",periods=6),"lat":[42.],"lon":[112.]},
            attrs={"source_id":name,"crs":"EPSG:4326"})
        out.rain.attrs.update(units="mm",spatial_semantics="cell_mean",
                              temporal_semantics="instantaneous",physical_variable="precipitation_amount")
        out.uncertainty.attrs.update(units="mm",uncertainty_kind="standard_deviation")
        yield EcoDataBundle(out)


def go(data, first, second, reverse=False):
    nodes=[dict(id="a",algorithm=first,parameters={},parents=["source:0"] if reverse else ["source:0","source:1"]),
           dict(id="b",algorithm=second,parameters={},parents=["a","source:1"] if reverse else ["a"])]
    ctx=AlgorithmContext(data,"rain","continuous",model_constraints={"nonnegative":True})
    return execute_field_graph(dict(nodes=nodes, output="b"),REG,ctx)


def test_active_projection_clears_only_stale_sigma_on_changed_values():
    data=tuple(fixture())
    out,trace=go(data,FUSION,CLIP)
    report=trace[-1]["outputs"]["field"]["metadata"]["report"]
    assert report["clipped_values"]==2 and report["stale_sigma_cleared"]==2
    np.testing.assert_array_equal(out.rain.values[1:3],0)
    assert np.isnan(out.uncertainty.values[1:3]).all()
    valid=[0,3,4,5]
    np.testing.assert_allclose(out.uncertainty.values[valid],data[0].dataset.uncertainty.values[valid]/np.sqrt(2.))
    assert "unmodified values" in out.uncertainty.attrs["uncertainty_scope"]
    assert np.isfinite(data[0].dataset.uncertainty).all()


def test_actual_nonnegative_output_cannot_reuse_stale_pre_projection_native_sigma():
    data=tuple(fixture())
    with pytest.raises(ValueError,match="Missing evidenced output uncertainty for constraint.series_nonnegative"):
        go(data,CLIP,FUSION,reverse=True)


def test_no_clamps_no_confidence_suppression():
    data=tuple(fixture(no_negative=True))
    out,trace=go(data,FUSION,CLIP)
    assert trace[-1]["outputs"]["field"]["metadata"]["report"]["clipped_values"]==0
    assert "uncertainty_scope" not in out.uncertainty.attrs
    np.testing.assert_allclose(out.uncertainty,data[0].dataset.uncertainty/np.sqrt(2.))
