"""Declared pressure support is a physical axis, not just numeric labels."""
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact

LEVELS = [925.0, 775.0]
UTC = np.datetime64("2025-04-11T15:00:00", "ns")
V = "temperature"
A = "vertical.metpy"
B = "fusion.uncertainty_weighted"
NODES = [
    dict(id="downscaled", algorithm=A, parents=["source:0"],
         parameters=dict(vertical_coordinate="pressure", target_levels=LEVELS,
                         target_vertical_unit="hPa", log_vertical=True)),
    dict(id="merged", algorithm=B, parents=["downscaled", "source:1"], parameters={}),
]


def data(levels, unit, name):
    n = len(levels)
    y, x = np.indices((2, 3))
    vals = 274. + .19*y + .24*x + 17.4*np.log(np.asarray(levels)[:, None, None] /
                                              (100000 if unit == "Pa" else 1000))
    coords = {"pressure": ("pressure", levels, dict(standard_name="air_pressure", units=unit)),
              "lat": [28.2, 28.3], "lon": [114.2, 114.3, 114.4], "time": UTC}
    return xr.Dataset({V: (("pressure", "lat", "lon"), vals, dict(
        units="K", physical_variable="air_temperature", spatial_semantics="point_estimate",
        temporal_semantics="instantaneous", time_basis="UTC"))},
        coords=coords, attrs=dict(crs="EPSG:4326", source_id=name, time_basis="UTC"))


def sigma(ds, multiplier=.5):
    k = np.arange(ds[V].size, dtype=float).reshape(ds[V].shape)
    return ds[V].copy(data=.18+multiplier*.019*k).assign_attrs(uncertainty_kind="standard_deviation")


def context(a, b=None, cal=None):
    return AlgorithmContext(tuple(EcoDataBundle(d) for d in (a, b) if d is not None), V, "continuous",
        parameters={"workflow_uncertainty_candidates": (cal,) if cal is not None else ()})


@pytest.fixture
def inputs():
    a = data([100000, 85000, 70000], "Pa", "sounding instrument")
    peer = data(LEVELS, "hPa", "independent target profile")
    peer[V] += .8
    peer["uncertainty"] = sigma(peer)
    out, _ = execute_field_graph(dict(nodes=NODES[:1], output="downscaled"), platform_registry(), context(a))
    cal = xr.Dataset({"uncertainty": sigma(out, 1.)}, attrs=dict(
        out.attrs, source_id="independent earlier residual study", ecodata_resource_role="output_uncertainty",
        ecodata_resource_for="sounding instrument", ecodata_resource_variable=V, uncertainty_for_algorithm=A,
        ecodata_resource_provenance="independent_calibration", calibration_end="2025-03-11T12:00:00+00:00"))
    return a, peer, out, cal


def run(a, peer, cal):
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(
        context(a, peer, cal), dict(nodes=NODES, output="merged"), auto_bridge=False)


def test_pressure_aligned_weighted_output_round_trips_and_uses_A(inputs):
    a, peer, inter, cal = inputs
    ss = (cal.uncertainty.values**-2 + peer.uncertainty.values**-2)**-.5
    w = (ss / cal.uncertainty.values)**2
    expect = w*inter[V] + (1-w)*peer[V]
    result = run(a, peer, cal)
    assert result.report["connection"]["status"]=="QUALITY_ACCEPTED"
    q = result.data.dataset
    (_, payload), _ = artifact(q, "pressure-product.nc", V)
    with xr.open_dataset(BytesIO(payload)) as read:
        assert read.pressure.attrs["units"]=="hPa" and read.time.values==UTC
        np.testing.assert_array_equal(read.pressure, LEVELS)
        np.testing.assert_allclose(read[V], expect)
        np.testing.assert_allclose(read.uncertainty, ss)
    shifted = a.copy(deep=True)
    shifted[V].values[0,0,0] += .8
    delta = run(shifted, peer, cal).data.dataset[V].values-q[V].values
    assert delta[0,0,0]>.1 and np.count_nonzero(np.abs(delta)>1e-12)==1
    equivalent = peer.assign_coords(pressure=peer.pressure.assign_attrs(units="mbar"))
    np.testing.assert_array_equal(run(a,equivalent,cal).data.dataset[V],q[V])


@pytest.mark.parametrize("axis_unit,change", [("Pa","peer"), ("Pa","calibration"), ("","calibration"), ("m","calibration")])
def test_pressure_axis_equal_numbers_do_not_prove_equal_physical_support(inputs,axis_unit,change):
    a, peer, _, cal = inputs
    if change == "peer":
        peer = peer.assign_coords(pressure=peer.pressure.assign_attrs(units=axis_unit))
    else:
        cal = cal.assign_coords(pressure=cal.pressure.assign_attrs(units=axis_unit))
    with pytest.raises(ValueError, match="pressure coordinate"):
        execute_field_graph(dict(nodes=NODES, output="merged"), platform_registry(), context(a, peer, cal))
