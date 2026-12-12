"""A Background RF surface can predict onto a genuinely different verified grid."""
from dataclasses import replace

import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_actual_station_rf_and_gap_roles import V,T
from test_batch058_station_rf_role_positive import native

A=("A","fusion.station_rf_background",["source:0"],{})

@pytest.mark.parametrize("method",["raster_task.station.metpy_linear","raster_task.station.pykrige_ordinary"])
def test_real_new_background_centres_metpy_or_ordinary_not_measurements(method):
    c,ctx,raw,original,g=native("background")
    b=("B",method,["A"],{})
    forest=run(c,graph(A)).data.dataset
    r=run(ctx,graph(A,b));out=r.data.dataset
    assert backend_report(r,A[1])["kept_RF_native_for_new_centre_operation"]==method
    assert backend_report(r,method)["boundary_extended_pixels"]==0
    assert out.time.values==T and out[V].attrs["spatial_semantics"]=="grid_estimate"
    assert out[V].attrs["source_role"]=="model_estimate"
    direct=("B",method,["source:0"],{})
    xr.testing.assert_allclose(run(replace(ctx,sources=(EcoDataBundle(forest),)),graph(direct)).data.dataset[V],out[V])
    changed=original.copy(deep=True);changed.loc[6:10,"value"]+=.83
    assert abs(run(replace(ctx,observations=changed),graph(A,b)).data.dataset[V]-out[V]).max().item()>.45
    outside=g.assign_coords(lat=g.lat-.07)
    with pytest.raises(ValueError,match="inside the actual native grid"):
        run(replace(ctx,target_lat=tuple(outside.lat.values),parameters={**ctx.parameters,"target_grid":outside}),graph(A,b))
    netcdf(out,V)
