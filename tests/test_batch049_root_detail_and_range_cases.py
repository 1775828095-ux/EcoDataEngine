"""Actual distinct physical grids and exact original-clock evidence."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr
from pyproj import CRS,Transformer
from scipy.interpolate import LinearNDInterpolator

from ecodata.algorithms.raster_reconstruction_task import edges,grid_edges,overlap_weights
from ecodata.algorithms.registered_graph import failure_feedback
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch047_root_physical_pairs import VAR,log
from test_batch048_actual_station_rf_and_gap_roles import rf,RFA,V
from test_batch049_root_detail_with_safe_nearest_clock import A,sample


def after_area(c,d,ny,nx):
    y=np.linspace(d.lat.values[1]+.025,d.lat.values[-2]-.018,ny)
    x=np.linspace(d.lon.values[1]+.013,d.lon.values[-2]-.018,nx)
    t=xr.Dataset(coords=dict(lat=y,lon=x),attrs=dict(crs="EPSG:4326",source_id="approved separate actual destination"))
    return replace(c,target_lat=tuple(y),target_lon=tuple(x),parameters={**c.parameters,"target_grid":t}),t


def change_one(c,d):
    a=d.copy(deep=True);a[VAR].values[2,2,2]+=.98
    return replace(c,sources=(EcoDataBundle(a),c.sources[1]))


def test_008_native_detail_then_actual_distinct_conservative_receiver():
    c,d,t=sample()
    q,approved=after_area(c,d,3,3)
    b=("B","spatial.conservative",["detail"],{})
    x=run(c,graph(A)).data.dataset
    w=run(q,graph(A,b)).data.dataset
    weighted_y=overlap_weights(grid_edges(x,"lat"),edges(approved.lat.values),True)
    weighted_x=overlap_weights(grid_edges(x,"lon"),edges(approved.lon.values))
    desired=np.stack([(weighted_y@z)@weighted_x.T for z in x[VAR].values])
    np.testing.assert_allclose(w[VAR],desired,atol=.004,rtol=0)
    np.testing.assert_array_equal(w.time,t)
    shifted=(run(change_one(q,d),graph(A,b)).data.dataset[VAR]-w[VAR]).values
    e=float(abs(shifted).max());assert e>.025
    np.testing.assert_array_equal(shifted[[0,1,3,4,5]],0.)
    with pytest.raises(ValueError,match="target-grid parents"):
        run(q,graph(A))
    netcdf(w,VAR)
    log(case=8,numeric=True,A_only_B_conservative_new_physical_delta_K=e,
        numeric_spherical_oracle_error_K=float(abs(w[VAR].values-desired).max()),netcdf=True)


def test_037_station_weather_rf_then_actual_explicit_task_clipping_only():
    original,_,obs,_,_=rf()
    rfbase=run(original,graph(RFA)).data.dataset
    # Range is an experimental output contract for this controlled scenario,
    # not an ambient concentration limit or universal physical constraint.
    limits=[0.,12.3]
    c=replace(original,parameters={**original.parameters,"target_valid_range":limits})
    b=("declared_output_range","constraint.declared_range_projection",[RFA[0]],{})
    z=run(c,graph(RFA,b)).data.dataset
    expected=np.clip(rfbase[V].values,*limits)
    np.testing.assert_allclose(z[V],expected,atol=1e-11,rtol=0)
    applied=int((expected!=rfbase[V].values).sum());assert 0<applied<expected.size
    edited=obs.copy(deep=True);edited["value"]+=.33
    y=run(replace(c,observations=edited),graph(RFA,b)).data.dataset
    delta=float(abs(y[V]-z[V]).max());assert delta>.1
    with pytest.raises(ValueError,match="finite physical range"):
        run(replace(c,parameters={**c.parameters,"target_valid_range":[12.3,0.]}),graph(RFA,b))
    netcdf(z,V)
    log(case=37,numeric=True,A_only_B_declared_range_delta=delta,actual_clipped_cells=applied,netcdf=True)


def test_065_native_detail_then_exact_real_clock_then_distinct_metpy_centres():
    c,d,t=sample()
    q,approved=after_area(c,d,4,5)
    exact=("actual_native_epoch","bridge.select_time",["detail"],{"timestamps":[str(t[2])]})
    b=("B","raster_task.station.metpy_linear",[exact[0]],{})
    direct=run(q,graph(A,exact,b))
    y=direct.data.dataset
    basis=run(c,graph(A,exact)).data.dataset
    xs,ys=np.meshgrid(d.lon.values,d.lat.values)
    xd,yd=np.meshgrid(approved.lon.values,approved.lat.values)
    dest=CRS.from_proj4(f"+proj=aeqd +lat_0={float(yd.mean())} +lon_0={float(xd.mean())} +datum=WGS84 +units=m")
    trans=Transformer.from_crs("EPSG:4326",dest,always_xy=True)
    X,Y=trans.transform(xs.ravel(),ys.ravel())
    xe,ye=trans.transform(xd,yd)
    expected=LinearNDInterpolator(np.c_[X,Y],basis[VAR].values.reshape(-1))(xe,ye)
    np.testing.assert_allclose(y[VAR],expected,rtol=0,atol=1e-8)
    only_a=run(change_one(q,d),graph(A,exact,b)).data.dataset
    delta=float(abs(only_a[VAR]-y[VAR]).max());assert delta>.1
    assert y.time.values==t[2] and y.time.ndim==0 and y[VAR].shape==(4,5)
    with pytest.raises(ValueError):
        run(q,graph(A,(exact[0],exact[1],exact[2],{"timestamps":[str(t[2]+np.timedelta64(1,"m"))]}),b))
    netcdf(y,VAR)
    log(case=65,numeric=True,A_only_B_MetPy_distinct_centre_delta_K=delta,netcdf=True)


def test_097_actual_complete_native_detail_does_not_execute_forward_fill_again():
    c,d,t=sample()
    base=run(c,graph(A)).data.dataset
    for axis in ("lat","lon"):
        np.testing.assert_array_equal(base[axis+"_bounds"],d[axis+"_bounds"])
    np.testing.assert_array_equal(base.time,t)
    with pytest.raises(ValueError) as fail:
        run(c,graph(A,("B","baseline.temporal_ffill",["detail"],{})))
    why=failure_feedback(fail.value)["no_operation"]
    assert why["reason_code"]=="EXACT_NATIVE_HOURLY_GRID_COMPLETE" and why["executed"] is False
    assert why["retained_values"]==base[VAR].size
    netcdf(base,VAR)
    log(case=97,verified_noop=True,retained_values=base[VAR].size,netcdf=True)


def test_099_prior_station_affine_fills_remaining_days_but_not_from_A_numeric_estimates():
    from test_station_grid_fusion import fixture
    import pandas as pd

    c,_=fixture("affine",rectilinear=True)
    d,g=(x.dataset for x in c.sources)
    prior=c.parameters["prior_resources"]
    for x in (d,g,prior["training_reference"],prior["historical_simulation"]):
        x.attrs.update(time_basis="UTC")
        x.time.attrs.update(timezone="UTC",bounds="time_bounds")
        x.time.encoding["units"]=x.time_bounds.encoding["units"]="days since 1970-01-01"
    d.attrs.update(station_id="station-established-original",source_role="measured")
    g.attrs.update(source_role="simulation")
    old=pd.date_range("1998-01-01","1998-12-31")
    values=5.1+.63*np.sin(np.arange(len(old))*.14)+.35*np.cos(np.arange(len(old))*.41)
    means=np.array([values[old.month==k].mean() for k in range(1,13)])
    learned=xr.Dataset({"month_mean":("month",means)},coords={"month":np.arange(1,13)},
        attrs=dict(calibration_source_id=d.attrs["source_id"],training_end="1998-12-31T23:59Z"))
    c=replace(c,parameters={**c.parameters,"fitted_state":learned})
    a=("filled_short_monthly_gaps","reconstruction.daily_month_mean",["source:0"],{"max_gap_days":3})
    b=("independent_grid_fit","fusion.station_grid_affine",[a[0],"source:1"],{})
    pre=run(c,graph(a)).data.dataset
    mask=pre.precipitation__recovered.values.astype(bool); missing=np.isnan(pre.precipitation.values)
    assert mask.sum()==3 and missing.sum()==14
    full=run(c,graph(a,b)).data.dataset
    assert np.isfinite(full.precipitation).all()
    alt=learned.copy(deep=True);alt.month_mean.values[0]+=.8
    moved=run(replace(c,parameters={**c.parameters,"fitted_state":alt}),graph(a,b)).data.dataset
    delta=(moved.precipitation-full.precipitation).values
    np.testing.assert_allclose(delta[mask],.8,atol=1e-10,rtol=0)
    np.testing.assert_array_equal(delta[missing],0.)
    newg=g.copy(deep=True);newg.precipitation.values[190:204]+=1.1
    moved_grid=run(replace(c,sources=(c.sources[0],EcoDataBundle(newg))),graph(a,b)).data.dataset
    peer=(moved_grid.precipitation-full.precipitation).values
    np.testing.assert_allclose(peer[missing],2.2,atol=1e-10,rtol=0)
    assert full.time.size==d.time.size
    netcdf(full,"precipitation")
    log(case=99,retained_A_only=.8,B_new_days=14,A_numeric_effect_on_B_new_days=0.,
        B_actual_independent_model_delta=2.2,netcdf=True)
