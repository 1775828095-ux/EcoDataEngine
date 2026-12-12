"""Exact B41 registered endpoints with finite native spatial and temporal supports."""
from dataclasses import replace
from io import BytesIO
import json
import numpy as np
import pytest
import xarray as xr
from scipy.ndimage import median_filter
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch027_affine_and_eqm_physical_routes import physical_grid
from test_batch035_median_gp_quality_time import known_day,ctx,VAR


def use(c, raw):
    return replace(c,sources=(EcoDataBundle(raw),))


def genuine_spatial_bounds(d):
    for axis in ("lat","lon"):
        centers=d[axis].values
        step=centers[1]-centers[0]
        assert np.allclose(np.diff(centers),step)
        key=axis+"_bounds"
        d[key]=((axis,"edge"),centers[:,None]+step*np.array([-.5,.5]))
        d[axis].attrs["bounds"]=key
    return d


def disk_clock(output):
    content,_=artifact(output,"verified-batch041-time.nc",VAR)
    with xr.open_dataset(BytesIO(content[1]),engine="h5netcdf",decode_times=False) as raw:
        t=raw.time
        b=raw[t.attrs["bounds"]]
        units=t.attrs.get("units")
        calendar=t.attrs.get("calendar")
        return units==b.attrs.get("units",units),calendar==b.attrs.get("calendar",calendar)


def test_021_native_spatial_only_median_to_new_true_nearest_query():
    raw=physical_grid("2025-03-12T04",7,instantaneous=True)
    anchors=raw.time.values[0]+np.arange(7)*np.timedelta64(2,"h")
    raw=raw.assign_coords(time=anchors)
    raw.time.attrs.update(timezone="UTC",time_basis="UTC")
    raw[VAR].values[:,3,3]+=.41
    raw=genuine_spatial_bounds(raw)
    targets=anchors[[1,3,4]]+np.timedelta64(45,"m")
    targets[1]=anchors[3]+np.timedelta64(60,"m")  # two equal donors; choose the earlier one
    c=replace(ctx(raw),parameters={"raster_target_times":list(map(str,targets))})
    a=("A","spatial.median_filter",["source:0"],{})
    b=("B","temporal.raster_nearest",["A"],{})
    before=run(c,graph(a)).data.dataset
    np.testing.assert_allclose(before[VAR],median_filter(raw[VAR],size=(1,3,3),mode="reflect"),atol=1.e-10,rtol=0)
    out=run(c,graph(a,b)).data.dataset
    np.testing.assert_allclose(out[VAR],before[VAR].values[[1,3,4]],atol=1.e-10,rtol=0)
    np.testing.assert_array_equal(out.time,targets)
    mark=raw.copy(deep=True);mark[VAR].values[3]+=.68
    y=run(use(c,mark),graph(a,b)).data.dataset
    assert np.allclose((y[VAR]-out[VAR]).values[1],.68) and np.array_equal(y[VAR].values[[0,2]],out[VAR].values[[0,2]])
    bad=replace(c,parameters={"raster_target_times":[str(anchors[0]-np.timedelta64(1,"m")),*map(str,targets)]})
    with pytest.raises(ValueError):
        run(bad,graph(a,b))
    for axis in ("lat","lon"):
        np.testing.assert_array_equal(out[axis+"_bounds"],raw[axis+"_bounds"])
    netcdf(out,VAR)
    print(json.dumps(dict(case=21,real_UTC_instant_donors=3,upstream_only_K=.68,
                         tie_earlier_actual=True, arbitrary_extrapolation_rejected=True,netcdf=True)))


def test_026_complete_leap_months_to_actual_calendar_quarter_mean():
    raw=known_day("2024-01-01",91)
    raw[VAR].attrs.update(physical_definition="native complete UTC calendar-day air-temperature mean")
    bounds=np.array([["2024-01-01","2024-04-01"]],dtype="datetime64[ns]")
    a=("A","temporal.xclim_statistics",["source:0"],dict(target_frequency="MS",statistic="mean",ape_complete_periods=True))
    b=("B","temporal.semantic_resample",["A"],{"target_time_frequency":"QS"})
    c=ctx(raw)
    month=run(c,graph(a)).data.dataset
    y=run(c,graph(a,b)).data.dataset
    assert month.sizes["time"]==3
    np.testing.assert_allclose(y[VAR].values[0],np.average(month[VAR].values,axis=0,weights=[31,29,31]),atol=1.e-10,rtol=0)
    np.testing.assert_array_equal(y.time_bounds,bounds)
    marker=raw.copy(deep=True);marker[VAR].values[59,2,3]+=4.55
    z=run(use(c,marker),graph(a,b)).data.dataset
    delta=(z[VAR]-y[VAR]).values
    assert np.argwhere(abs(delta)>1.e-9).tolist()==[[0,2,3]] and delta[0,2,3]==pytest.approx(.05)
    with pytest.raises(ValueError):
        run(use(c,raw.isel(time=slice(None,-1))),graph(a,b))
    assert disk_clock(y)==(True,True)
    netcdf(y,VAR)
    print(json.dumps(dict(case=26,actual_feb_leap_days=29,actual_weighted_quarter_days=91,upstream_only_one_grid_K=.05,
                         incomplete_quarter_rejected=True,same_raw_netcdf_CF_time_encoding=True,netcdf=True)))


def test_071_existing_native_hour_means_then_valid_complete_days():
    raw=physical_grid("2025-03-11T00",72)
    raw.time.attrs.update(timezone="UTC",time_basis="UTC")
    raw[VAR].attrs.update(temporal_semantics="interval_mean",
                         physical_definition="original temperature means over complete UTC hours")
    c=replace(ctx(raw),parameters={"raster_target_times":list(map(str,raw.time.values[24:]))})
    a=("A","temporal.raster_nearest",["source:0"],{})
    b=("B","temporal.semantic_resample",["A"],{"target_time_frequency":"1D"})
    before=run(c,graph(a)).data.dataset
    y=run(c,graph(a,b)).data.dataset
    np.testing.assert_array_equal(before.time_bounds,raw.time_bounds.values[24:])
    np.testing.assert_allclose(y[VAR],raw[VAR].values[24:].reshape((2,24,*raw[VAR].shape[1:])).mean(axis=1),atol=1.e-10,rtol=0)
    np.testing.assert_array_equal(y.time_bounds,np.asarray([["2025-03-12","2025-03-13"],["2025-03-13","2025-03-14"]],dtype="datetime64[ns]"))
    m=raw.copy(deep=True);m[VAR].values[36,1,2]+=3.6
    z=run(use(c,m),graph(a,b)).data.dataset
    diff=(z[VAR]-y[VAR]).values
    assert np.argwhere(abs(diff)>1.e-9).tolist()==[[0,1,2]] and diff[0,1,2]==pytest.approx(.15)
    for wants in (raw.time.values[24:]+np.timedelta64(1,"m"),np.delete(raw.time.values[24:],12)):
        wrong=replace(c,parameters={"raster_target_times":list(map(str,wants))})
        with pytest.raises(ValueError):
            run(wrong,graph(a,b))
    assert disk_clock(y)==(True,True)
    netcdf(y,VAR)
    print(json.dumps(dict(case=71,source_exact_utc_hours=48,actual_daily_total_hours=24,upstream_only_one_grid_K=.15,
                         saved_actual_original_daily_bounds=True,refuses_window_relabel_and_gap=True,netcdf=True)))
