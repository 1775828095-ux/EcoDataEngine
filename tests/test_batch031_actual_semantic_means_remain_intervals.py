"""Authentic semantic-reducer output is not an instantaneous clock."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.desktop.format_export import export_dataset_as
from test_batch031_actual_projection_and_scaling_utc import step,run
from test_batch027_affine_and_eqm_physical_routes import physical_grid
from test_raster_pchip_scoped_interval import ctx,VAR


@pytest.mark.parametrize("semantic",["temporal.semantic","temporal.semantic_resample"])
def test_actual_grid_mean_reducer_can_select_exact_periods_but_not_interpolate_instant(semantic):
    source=physical_grid("2025-07-01",8)
    a=step("real_2h",semantic,"source:0",target_time_frequency="2h")
    b=step("invalid_subtime","temporal.raster_linear","real_2h")
    z=replace(ctx(source),parameters={"raster_target_times":[str(source.time.values[0]+np.timedelta64(45,"m")),
                                                            str(source.time.values[3]+np.timedelta64(10,"m"))]})
    first=run(z,a)
    assert first[VAR].attrs["temporal_semantics"]=="interval_mean"
    np.testing.assert_allclose(first[VAR],source[VAR].values.reshape(4,2,6,6).mean(1),rtol=0,atol=1e-9)
    expected=source.time_bounds.values.reshape(4,2,2)
    np.testing.assert_array_equal(first.time_bounds,np.column_stack([expected[:,0,0],expected[:,-1,1]]))
    with pytest.raises(DAGError,match="cannot interpolate an actual UTC mean or total"):
        run(z,a,b)
    real=step("exact","bridge.select_time","real_2h",timestamps=[str(first.time.values[0]),str(first.time.values[2])])
    selected=run(z,a,real)
    np.testing.assert_array_equal(selected.time_bounds,first.time_bounds.isel(time=[0,2]))
    bytes_out,_,_=export_dataset_as(selected,"actual_2h_mean_scope","NetCDF",VAR)
    with xr.open_dataset(BytesIO(bytes_out)) as back:
        xr.testing.assert_equal(back[VAR],selected[VAR])
        assert back.time.attrs['bounds']=="time_bounds"


def test_genuine_instantaneous_semantic_parent_is_not_denied():
    source=physical_grid("2025-07-01",8,instantaneous=True)
    a=step("actual_2h_instants","temporal.semantic_resample","source:0",target_time_frequency="2h")
    b=step("inside_instants","temporal.raster_linear","actual_2h_instants")
    want=source.time.values[[1,3,5]]
    z=replace(ctx(source),parameters={"raster_target_times":[str(t) for t in want]})
    first=run(z,a);result=run(z,a,b)
    np.testing.assert_allclose(result[VAR],.5*(first[VAR].values[:-1]+first[VAR].values[1:]),rtol=0,atol=1e-9)
    assert result[VAR].attrs["temporal_semantics"]=="instantaneous"
    np.testing.assert_array_equal(result.time,want)
