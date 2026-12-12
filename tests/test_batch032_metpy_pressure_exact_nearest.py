"""A true selected MetPy pressure may yield exact native records; never moved periods."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from test_batch029_single_pressure_timed_linear_gap import scene,VAR
from test_raster_pchip_scoped_interval import ctx
from test_batch031_actual_projection_and_scaling_utc import step,run

A=step("metpy","vertical.metpy","source:0",target_levels=[875.],vertical_coordinate="pressure")
B=step("native_subset","temporal.raster_nearest","metpy")


def case(kind):
    s=scene()
    s[VAR].values[1,1,3,3]=s[VAR].values[1,0,3,3]-2.4
    if kind=="instant":
        s=s.drop_vars("time_bounds");s.time.attrs.pop("bounds",None)
        s[VAR].attrs["temporal_semantics"]="instantaneous"
    wanted=s.time.values[[0,2]]
    if kind=="wrong_time":
        wanted=wanted+np.timedelta64(30,"m")
    if kind=="bad_interval":
        s.time_bounds.values[2,1]=s.time_bounds.values[2,0]-np.timedelta64(1,"h")
    return s,replace(ctx(s),parameters={"raster_target_times":[str(x) for x in wanted]})


@pytest.mark.parametrize("kind",["interval","instant"])
def test_exact_native_pressure_time_subset_no_temporal_relabeling(kind):
    s,c=case(kind)
    actual=run(c,A,B); separate=run(c,A)
    xr.testing.assert_equal(actual[VAR],separate[VAR].isel(time=[0,2],pressure=0,drop=False))
    assert actual.pressure.dims==() and actual.pressure.item()==875. and actual.pressure.attrs["units"]=="hPa"
    np.testing.assert_array_equal(actual.time,s.time.isel(time=[0,2]))
    if kind=="interval":
        np.testing.assert_array_equal(actual.time_bounds,s.time_bounds.isel(time=[0,2]))
    else:
        assert "time_bounds" not in actual
    copied=s.copy(deep=True);copied[VAR].values[2,1,2,2]+=1.8
    y=run(replace(c,sources=(EcoDataBundle(copied),)),A,B)
    expected=np.zeros_like(actual[VAR].values);expected[1,2,2]=1.35
    np.testing.assert_allclose((y[VAR]-actual[VAR]),expected,rtol=0,atol=1e-9)
    data,_,_=export_dataset_as(actual,"exact_pressure_time_subset","NetCDF",VAR)
    with xr.open_dataset(BytesIO(data)) as readback:
        xr.testing.assert_equal(readback[VAR],actual[VAR])
        assert readback.pressure.item()==875. and readback.time.attrs["timezone"]=="UTC"


def test_no_unselected_pressure_or_new_clock_or_bad_bounds():
    _,c=case("wrong_time")
    with pytest.raises(DAGError,match="only select originally present UTC labels"):
        run(c,A,B)
    _,c=case("interval")
    with pytest.raises(DAGError,match="actually selected MetPy pressure"):
        run(c,dict(A,parameters={**A["parameters"],"target_levels":[875.,925.]}),B)
    _,c=case("bad_interval")
    with pytest.raises(DAGError,match="interval bounds"):
        run(c,A,B)


def test_detached_mislabeled_source_not_authorized_as_live_metpy():
    _,c=case("interval")
    src=run(c,A)
    data,_,_=export_dataset_as(src,"old_import_not_live_pressure","NetCDF",VAR)
    with xr.open_dataset(BytesIO(data)) as reuse:
        with pytest.raises(DAGError,match="actual local MetPy execution receipt"):
            run(replace(c,sources=(EcoDataBundle(reuse.load()),)),dict(B,parents=["source:0"]))
