"""Audited D050 non-physical sample statistics and live joint exact no-ops."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.spatial.regridding import uses_unverified_centre_support
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch047_root_physical_pairs import VAR,log
from test_batch048_actual_station_rf_and_gap_roles import V,rf
from test_batch050_verified_detail_targets_and_background_noops import A,detail_setup,scope

JOINT=("joint","fusion.station_rf_joint",["source:0"],{})

def setup():
    c,raw,o,_,_=rf()
    return replace(c,parameters={**c.parameters,"feature_groups":{"joint":["wind","temperature"]}}),raw,o

def grid(d):
    return xr.Dataset(coords={k:d[k].values.reshape(3,2).mean(1) for k in ("lat","lon")},
                      attrs=dict(crs="EPSG:4326",source_id="separately approved sample statistic geometry"))

def test_086_joint_rf_sample_median_is_not_a_face_statistic():
    c,d,o=setup()
    b=("B","spatial.xarray_median",[JOINT[0]],{})
    q=replace(c,parameters={**c.parameters,"target_grid":grid(d)})
    a=run(c,graph(JOINT)).data.dataset
    z=run(q,graph(JOINT,b)).data.dataset
    oracle=np.median(a[V].values.reshape(3,2,3,2),axis=(1,3))
    np.testing.assert_allclose(z[V],oracle,atol=1e-10)
    np.testing.assert_array_equal(z.time,a.time)
    m=run(replace(q,observations=o.assign(value=o.value+.73)),graph(JOINT,b)).data.dataset
    delta=float(abs(m[V]-z[V]).max());assert delta>.5
    assert uses_unverified_centre_support(z,V) and z[V].attrs["spatial_statistic"]=="sample_median"
    assert z[V].attrs["spatial_semantics"]=="grid_estimate"
    netcdf(z,V);log(case=86,A_only_B_delta_ug_m3=delta,true_sample_median=True,netcdf=True)

def test_098_detail_true_area_means_can_supply_samples_but_not_a_new_area_minimum():
    c,d,t=detail_setup()
    b=("B","spatial.xarray_min",["detail"],{})
    q=replace(c,parameters={**c.parameters,"target_grid":grid(d)})
    a=run(c,graph(A)).data.dataset
    z=run(q,graph(A,b)).data.dataset
    oracle=a[VAR].values.reshape(len(t),3,2,3,2).min((2,4))
    np.testing.assert_allclose(z[VAR],oracle,atol=1e-10)
    np.testing.assert_array_equal(z.time,t)
    dense=d.copy(deep=True);dense[VAR].values[2,2,2]-=2.2
    m=run(replace(q,sources=(EcoDataBundle(dense),q.sources[1])),graph(A,b)).data.dataset
    delta=float(abs(m[VAR]-z[VAR]).max());assert delta>.3
    assert z[VAR].attrs["spatial_statistic"]=="sample_min" and uses_unverified_centre_support(z,VAR)
    assert z[VAR].attrs["spatial_semantics"]=="grid_estimate"
    netcdf(z,VAR);log(case=98,A_only_B_delta_K=delta,true_sample_min=True,netcdf=True)

@pytest.mark.parametrize("i,method",[(80,"linear"),(92,"nearest")])
def test_joint_live_same_real_geometry_and_time_only_can_skip_complete_gap(i,method):
    c,raw,_=setup()
    b=("B","reconstruction.grid_gap_"+method,[JOINT[0]],{"grid_gap_recovery":True})
    a=run(c,graph(JOINT)).data.dataset
    label=str(a.time.values)
    clock=xr.DataArray(a.time.values,attrs={"time_basis":"UTC"})
    approved=xr.Dataset(coords=dict(lat=a.lat,lon=a.lon,time=clock),attrs=dict(crs="EPSG:4326"))
    q=replace(c,parameters={**c.parameters,"raster_target_times":[label],"target_grid":approved})
    why=scope(q,JOINT,b)["no_operation"]
    assert why["executed"] is False and why["kept_values"]==a[V].size==36
    for which in (approved.assign_coords(lat=approved.lat+.005),approved.assign_attrs(crs="EPSG:3857"),
                  approved.assign_coords(time=xr.DataArray(a.time.values+np.timedelta64(5,"m"),attrs=clock.attrs))):
        bad=replace(q,parameters={**q.parameters,"target_grid":which})
        assert scope(bad,JOINT,b)["category"]!="no_new_information"
    shifted=replace(q,parameters={**q.parameters,"raster_target_times":[str(a.time.values+np.timedelta64(10,"m"))]})
    assert scope(shifted,JOINT,b)["category"]!="no_new_information"
    detached=replace(q,sources=(EcoDataBundle(a),))
    assert scope(detached,(b[0],b[1],["source:0"],b[3]))["category"]!="no_new_information"
    netcdf(a,V);log(case=i,exact=True,only_matching_physical_frame=True,unchanged_cells=a[V].size,netcdf=True)
