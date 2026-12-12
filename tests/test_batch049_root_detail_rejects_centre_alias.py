"""A valid estimated centre need not be a valid newly observed area mean."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.spatiotemporal_detail import Reconstruction
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch047_root_physical_pairs import VAR,log
from test_batch049_root_detail_with_safe_nearest_clock import sample,A


def test_081_repaired_native_centre_does_not_supply_unobserved_area_child():
    c,raw,_=sample()
    original_recipe=c.parameters["reconstruction"]
    real=run(c,graph(A)).data.dataset
    np.testing.assert_allclose(original_recipe.aggregate(real[VAR].values),original_recipe.coarse_values,rtol=0,atol=1e-9)
    requested=raw.copy(deep=True);requested[VAR].values[2,3,3]=np.nan
    candidate=replace(c,sources=(EcoDataBundle(requested),c.sources[1]))
    repair=("native_grid_centre_repair","reconstruction.grid_gap_linear",["source:0"],
            {"grid_gap_recovery":True,"grid_gap_interior_only":True})
    artificial=run(candidate,graph(repair)).data.dataset
    assert artificial[VAR].attrs["spatial_semantics"]=="cell_mean"
    assert "unverified_centre_estimate"==artificial[VAR].attrs["areal_support_status"]
    assert artificial.grid_gap_recovered.sum().item()==1
    sampler=(A[0],A[1],["native_grid_centre_repair","source:1"],A[3])
    with pytest.raises(ValueError,match="not centre-derived estimates"):
        run(candidate,graph(repair,sampler))
    f,_=artifact(artificial,"centres-not-physical-support.nc",VAR)
    with xr.open_dataset(BytesIO(f[1])) as nc:
        reopened=nc.load()
    with pytest.raises(ValueError,match="not centre-derived estimates"):
        run(replace(c,sources=(EcoDataBundle(reopened),c.sources[1])),graph(A))
    forged=original_recipe.fine.copy(deep=True)
    forged[VAR].attrs["areal_support_status"]="unverified_centre_estimate"
    with pytest.raises(ValueError,match="not centre-derived estimates"):
        Reconstruction(forged,original_recipe.coarse,original_recipe.request)
    netcdf(real,VAR)
    log(case=81,guarded=True,live_centre_refused=True,reopened_centre_refused=True,
        genuine_area_control_passed=True,netcdf=True)
