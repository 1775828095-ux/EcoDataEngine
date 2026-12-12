"""A verified UTC interval survives but unauthorised coarse geometry does not."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_qp_prior_affine_fixed_original_coarse import prepared,operator,V


def test_actual_legacy_qp_equality_is_block_mean_not_approved_spherical_child_support():
    c=prepared("2025-06-01",4)
    d=c.sources[0].dataset
    out=run(c,graph(("A","downscale.qp",["source:0"],{}))).data.dataset
    actual=out[V].values.reshape(len(out.time),2,2,2,2).mean(axis=(2,4))
    np.testing.assert_allclose(actual,d[V],rtol=0,atol=1.e-7)
    shape=out[V].values.reshape(len(out.time),-1).T
    same_sphere=operator(c.parameters["target_grid"],d)@shape
    assert np.max(np.abs(same_sphere-d[V].values.reshape(len(out.time),-1).T))>1.e-7
    assert out.attrs.get("coarse_consistency_operator")!="verified_spherical_cell_area"
    for axis in ("lat","lon"):
        assert "bounds" not in out[axis].attrs and "bounds" not in out[axis].encoding
    np.testing.assert_array_equal(out.time_bounds,d.time_bounds)
    f,_=artifact(out,"legacy-native-QP-not-verified-spherical-area.nc",V)
    with xr.open_dataset(BytesIO(f[1])) as file:
        assert "bounds" not in file.lat.attrs and "bounds" not in file.lon.attrs
        np.testing.assert_array_equal(file.time_bounds,d.time_bounds)
        np.testing.assert_array_equal(file[V],out[V])
