"""A real spatial reconstruction contributes with genuine interval overlap only."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import VAR,ctx,hour,pipe


def test_independent_temporal_intervals_preserve_actual_spatial_recovery_ancestry():
    raw=hour(6)
    raw[VAR].attrs["spatial_semantics"]="cell_mean"
    raw[VAR].values[2,2,2]=np.nan
    c=ctx(raw)
    a=dict(id="A",algorithm="reconstruction.grid_gap_nearest",parents=["source:0"],parameters={"grid_gap_recovery":True})
    b=dict(id="B",algorithm="temporal.semantic",parents=["A"],parameters={"target_time_frequency":"3h"})
    p=pipe()
    def run(c,*nodes):
        return p.run_graph(c,dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False).data.dataset
    actual_a=run(c,a)
    product=run(c,a,b)
    assert product[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
    np.testing.assert_allclose(product[VAR],actual_a[VAR].values.reshape(2,3,6,6).mean(axis=1),atol=1e-10)
    assert product.interval_spatial_recovered_cell_contribution.sum().item()==1
    assert product.interval_spatial_recovered_cell_contribution[0,2,2].item()
    assert product.spatial_gap_recovery_input_cells[2,2,2].item()
    assert product.spatial_recovery_input_time.attrs["bounds"]=="spatial_recovery_input_time_bounds"
    np.testing.assert_array_equal(product.spatial_recovery_input_time_bounds,raw.time_bounds)
    np.testing.assert_array_equal(product.time_bounds.values[:,0],raw.time.values[[0,3]])
