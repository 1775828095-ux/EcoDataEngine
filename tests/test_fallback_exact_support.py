"""Aligned fallback must not broadcast or fill an unrelated time/site."""
from dataclasses import replace
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle


REG = platform_registry()
CLOCK = np.datetime64("2025-05-01T00:00:00","ns")
T = CLOCK + np.arange(3).astype("timedelta64[D]")
META = dict(units="K",physical_variable="air_temperature",
            spatial_semantics="point_estimate",temporal_semantics="instantaneous")
A, B = np.array([[np.nan,285.],[286.,287.]]), np.array([[281.,280.],[282.,283.]])


def labelled(name, values, dims=("lat","lon"), **coords):
    base = dict(crs="EPSG:4326",time_basis="UTC",source_id=name)
    coords = {k:v for k,v in {"lat":[36.,37.],"lon":[-104.,-103.],**coords}.items() if v is not None}
    return xr.Dataset({"t": (dims,values,META)},coords=coords,attrs=base)


def run(a, b):
    graph={"nodes":[{"id":"fill","algorithm":"fusion.series_missing_fallback",
        "parents":["source:0","source:1"],"parameters":{"primary_index":0}}],"output":"fill"}
    c=AlgorithmContext((EcoDataBundle(a),EcoDataBundle(b)),"t","continuous")
    return execute_field_graph(graph,REG,c,auto_bridge=False)[0]


def test_scalar_temporal_fallback_will_not_use_wrong_epoch_or_broadcast_support():
    left,right=labelled("target",A,time=CLOCK), labelled("independent",B,time=CLOCK)
    d=run(left,right)
    np.testing.assert_allclose(d.t, np.where(np.isfinite(A),A,B))
    assert d.time.values == CLOCK
    with pytest.raises(DAGError,match="same actual scalar time"):
        run(left,right.assign_coords(time=CLOCK+np.timedelta64(1,"h")))
    with pytest.raises(DAGError,match="same actual scalar time"):
        run(left,right.drop_vars("time"))
    with pytest.raises(DAGError,match="incompatible named axes"):
        run(left,right.isel(lon=0,drop=True))
    with pytest.raises(DAGError,match="incompatible CRS"):
        run(left,right.assign_attrs(crs="EPSG:3857"))


def test_one_station_fallback_does_not_use_another_station_or_shift_daily_intervals():
    def point(name, data):
        d=labelled(name,np.asarray(data),("time",),time=T,lat=36.,lon=-104.)
        d.t.attrs.update(spatial_semantics="point", temporal_semantics="interval_mean")
        d.time.attrs["bounds"]="time_bounds"
        d["time_bounds"]=(("time","bnds"),np.column_stack([T,T+np.timedelta64(1,"D")]))
        return d
    left, right=point("target",[280.,np.nan,291.]),point("matched station record",[285.,287.,284.])
    value=run(left,right)
    np.testing.assert_allclose(value.t,[280.,287.,291.])
    xr.testing.assert_equal(value.time_bounds,left.time_bounds)
    with pytest.raises(DAGError,match="same actual scalar coordinates"):
        run(left,right.assign_coords(lat=35.9))
    shifted=right.assign(time_bounds=right.time_bounds-np.timedelta64(8,"h"))
    with pytest.raises(DAGError,match="same declared time interval"):
        run(left,shifted)
    with pytest.raises(DAGError,match="same declared time interval"):
        run(left,right.drop_vars("time_bounds"))
