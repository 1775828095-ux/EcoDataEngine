"""Explicit CF time-bounds references survive actual temporal graph exports."""
from io import BytesIO
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact


@pytest.mark.parametrize("method", ["temporal.semantic", "temporal.semantic_resample"])
@pytest.mark.parametrize("cadence, n", [("1h", 12), ("6h", 2)])
@pytest.mark.parametrize("semantics", ["interval_mean","accumulation"])
def test_true_output_intervals_are_cf_linked_without_reinventing_a_clock(method,cadence,n,semantics):
    edges=np.datetime64("2025-04-19","ns")+np.arange(13)*np.timedelta64(1,"h")
    bounds=np.column_stack((edges[:-1],edges[1:]))
    d=xr.Dataset({"v":("time",np.arange(12.)+1,{"units":"K" if semantics=="interval_mean" else "mm",
        "temporal_semantics":semantics,"data_kind":"continuous"}),"time_bounds":(("time","bounds"),bounds)},
        coords={"time":edges[1:]})
    d.time.attrs.update(bounds="time_bounds",standard_name="time",axis="T",time_basis="UTC")
    node=dict(id="a",algorithm=method,parents=["source:0"],parameters={"target_time_frequency":cadence})
    context=AlgorithmContext((EcoDataBundle(d),),"v","continuous")
    out,_=execute_field_graph(dict(nodes=[node],output="a"),platform_registry(),context)
    assert out.time.attrs["bounds"]=="time_bounds"
    assert out.time.attrs["time_basis"]=="UTC" and out.time.attrs["axis"]=="T"
    assert out.sizes["time"]==n
    (_,payload),_=artifact(out,"resampled.nc","v")
    with xr.open_dataset(BytesIO(payload)) as read:
        np.testing.assert_array_equal(read.time_bounds,out.time_bounds)
        assert read.time.attrs["bounds"]=="time_bounds"
        assert read.time.attrs["time_basis"]=="UTC"
        assert "uncertainty" not in read
