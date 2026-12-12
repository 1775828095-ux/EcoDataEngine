"""A gridded result of station interpolation is still a point estimate."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle

pytest.importorskip("metpy")


def test_natural_neighbor_cannot_inherit_areal_support_from_its_target_geometry():
    lat, lon = 30 + .25 * np.arange(6), 110 + .25 * np.arange(6)
    opts = dict(units="K", physical_variable="air_temperature", physical_definition="near-surface air temperature",
                spatial_semantics="cell_mean", temporal_semantics="instantaneous", data_kind="continuous")
    grid = xr.Dataset({"temperature": (("lat","lon"), np.add.outer(np.arange(6),np.arange(6))*.2+280., opts)},
        coords={"lat":lat,"lon":lon},
        attrs={"crs":"EPSG:4326","source_id":"original-cell-average-grid","spatial_semantics":"cell_mean"})
    xx, yy = np.meshgrid(np.linspace(109.9,111.35,5),np.linspace(29.9,31.35,5))
    n = np.arange(25)
    obs = pd.DataFrame(dict(longitude=xx.ravel()+.007*np.cos(n),latitude=yy.ravel()+.007*np.sin(n),
                            value=284.+.2*n+.1*np.sin(n),unit="K",split="train",qc_flag="VALID"))
    obs.attrs.update(source_id="independent-station-campaign",source_role="measured")
    c=AlgorithmContext((EcoDataBundle(grid),),"temperature","continuous",
        target_lat=tuple(lat[::2]+.125),target_lon=tuple(lon[::2]+.125),observations=obs,
        model_constraints={"unit":"K"},parameters={"observation_crs":"EPSG:4326"})
    pipeline = UnifiedAlgorithmPipeline(platform_registry())
    a = dict(id="PointA",algorithm="station.metpy_natural_neighbor",parents=["source:0"],parameters={})
    b = dict(id="AreaB",algorithm="spatial.regrid.conservative",parents=["PointA"],parameters={})

    def run(context, *steps):
        graph=dict(nodes=list(steps),output=steps[-1]["id"])
        result=pipeline.run_graph(context,graph,auto_bridge=False,allow_method_replanning=False)
        assert result.report["connection"]["status"]=="QUALITY_ACCEPTED"
        return result.data.dataset

    estimates=run(c,a)
    assert np.isfinite(estimates.temperature).all()
    assert estimates.temperature.attrs["spatial_semantics"]=="point_estimate"
    assert estimates.attrs["spatial_semantics"]=="point_estimate"
    # The target coordinates are real cell geometry, but their value and areal
    # semantics are not measured station inputs and cannot alter the estimate.
    changed = grid.copy(deep=True)
    changed.temperature.values[:]+=10.
    changed.temperature.attrs["spatial_semantics"]="grid_estimate"
    changed.attrs["spatial_semantics"]="grid_estimate"
    xr.testing.assert_identical(run(replace(c,sources=(EcoDataBundle(changed),)),a).temperature,
                                estimates.temperature)
    with pytest.raises(DAGError,match="Conservative regridding requires cell_mean or flux spatial semantics"):
        run(c,a,b)
    alone = dict(b,parents=["source:0"])
    disjoint = replace(c,sources=(EcoDataBundle(estimates),),target_lat=(30.175,30.725),target_lon=(110.20,110.75))
    with pytest.raises(DAGError,match="Conservative regridding requires cell_mean or flux spatial semantics"):
        run(disjoint,alone)
    # A real independent cell-average input still supports the conservative operation.
    genuine=run(replace(c,observations=None),alone)
    assert np.isfinite(genuine.temperature).all()
    assert genuine.temperature.attrs["spatial_semantics"]=="cell_mean"
