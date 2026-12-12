"""Natural native intervals survive ordinary model kriging and monthly depth."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_batch035_native_daily_station_successors import model, node, run, V, NE
from test_batch032_raster_nearest_daily_station import fixture as raster_fixture, V as RAIN, TAKE


def test_daily_nearest_to_calendar_depth_reports_only_actual_live_recovered_days():
    d,c=model()
    a=node("a",NE,"source:0")
    b=node("b","temporal.semantic","a",target_time_frequency="MS")
    model_c=replace(c,model_constraints={"output_unit":"mm"})
    result=run(model_c,a,b)
    aa=run(c,a)
    assert result[V].attrs["units"]=="mm" and result[V].attrs["source_role"]=="model_estimate"
    assert result[V].attrs["monthly_estimated_day_count"]=="daily_nearest_estimated_day_count"
    assert "recovery_mask" not in result[V].attrs
    assert result[V].item()==pytest.approx(aa[V].sum().item())
    assert result.daily_nearest_estimated_day_count.item()==1 and result.daily_nearest_retained_day_count.item()==28
    shifted=d.copy(deep=True);shifted[V].values[6]+=.7
    out=run(replace(model_c,sources=(EcoDataBundle(shifted),)),a,b)
    assert out[V].item()-result[V].item()==pytest.approx(1.4)
    with xr.open_dataset(BytesIO(result.to_netcdf())) as back:
        np.testing.assert_array_equal(back.daily_nearest_filled_utc_day,result.daily_nearest_filled_utc_day)
        np.testing.assert_array_equal(back.time_bounds,result.time_bounds)
    incomplete=d.isel(time=slice(1,None))
    with pytest.raises(DAGError,match="complete original bounded UTC calendar months"):
        run(replace(model_c,sources=(EcoDataBundle(incomplete),)),a,b)


@pytest.mark.parametrize("calendar",["00:00","12:00"])
def test_daily_ordinary_uses_real_interior_centres_without_replacing_absent_day(calendar):
    d,c=raster_fixture(calendar)
    d[RAIN].values[0]=0. # An actual complete known constant day requires no singular variogram.
    a=node("a","raster_task.station.pykrige_ordinary","source:0")
    x=node("site",TAKE,"a",series_kind="daily_precipitation")
    b=node("b",NE,"site")
    aa=run(c,a)
    assert aa[RAIN].attrs["source_role"]=="model_estimate" and "ordinary Kriging" in aa[RAIN].attrs["spatial_support_basis"]
    assert aa[RAIN].isel(time=2).isnull().all().item() and (aa[RAIN].isel(time=0)==0).all().item()
    np.testing.assert_array_equal(aa.time_bounds,d.time_bounds)
    out=run(c,a,x,b)
    assert out[RAIN].attrs["spatial_semantics"]=="point_estimate" and out[RAIN+"__recovered"].sum().item()==1
    by=run(c,dict(x,parents=["source:0"]),b)[RAIN].isel(time=2).item()
    changed=d.copy(deep=True);changed[RAIN].values[1,2,1]+=.7
    p=replace(c,sources=(EcoDataBundle(changed),))
    newly=run(p,a,x,b)[RAIN].isel(time=2).item()
    assert abs(newly-out[RAIN].isel(time=2).item())>.03
    assert run(p,dict(x,parents=["source:0"]),b)[RAIN].isel(time=2).item()==pytest.approx(by)
    with xr.open_dataset(BytesIO(out.to_netcdf())) as reopened:
        np.testing.assert_allclose(reopened[RAIN],out[RAIN])
    d[RAIN].values[1,2,2]=np.nan
    with pytest.raises(DAGError,match="not partial"):
        run(c,a,x,b)


def test_daily_ordinary_does_not_run_singular_fitting_for_all_constant_domains():
    d,c=raster_fixture("12:00")
    d[RAIN].values[:]=1.
    a=node("a","raster_task.station.pykrige_ordinary","source:0")
    with pytest.raises(DAGError,match="at least one nonconstant original plane"):
        run(c,a)


def test_scoped_ordinary_rejects_large_target_before_allocating_a_result():
    d,c=raster_fixture("12:00")
    future=replace(c,target_lat=tuple(np.linspace(d.lat.values[0],d.lat.values[-1],65)),
                   target_lon=tuple(np.linspace(d.lon.values[0],d.lon.values[-1],65)))
    with pytest.raises(DAGError,match="source/target tile or total native work budget"):
        run(future,node("a","raster_task.station.pykrige_ordinary","source:0"))
