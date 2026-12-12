"""B51 genuine alternate complete samples and scoped grid/time corrections."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.spatiotemporal_detail import Reconstruction
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from ecodata.spatial.regridding import uses_unverified_centre_support
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch047_root_physical_pairs import VAR,ctx,log,temp
from test_batch048_actual_station_rf_and_gap_roles import RFA,V,rf
from test_batch049_root_detail_and_range_cases import after_area,change_one
from test_batch050_verified_detail_targets_and_background_noops import A,detail_setup,scope


def test_007_weather_RF_actual_unit_conversion_preserves_verified_native_instant():
    c,_,obs,_,_=rf()
    raw=run(c,graph(RFA)).data.dataset
    b=("B","units.harmonize",[RFA[0]],{})
    q=replace(c,parameters={**c.parameters,"target_unit":"mg m-3"},
              model_constraints={**c.model_constraints,"output_unit":"mg m-3"})
    z=run(q,graph(RFA,b)).data.dataset
    np.testing.assert_allclose(z[V],raw[V]/1000.,rtol=0,atol=1e-13)
    np.testing.assert_array_equal(z.time,raw.time)
    changed=run(replace(q,observations=obs.assign(value=obs.value+.44)),graph(RFA,b)).data.dataset
    dx=float(abs(changed[V]-z[V]).max())
    assert dx==pytest.approx(.00044,abs=1e-13) and z[V].attrs["units"]=="mg m-3"
    assert "物理含义不兼容" in scope(replace(q,parameters={**q.parameters,"target_unit":"K"},
                                                 model_constraints={**q.model_constraints,"output_unit":"K"}),RFA,b)["reason"]
    netcdf(z,V)
    log(case=7,A_only_mg_m3=dx,scale=0.001,actual_RFA_UTC=True,netcdf=True)


def test_031_known_model_artifact_is_clipped_only_with_declared_P25_constraint():
    c,_,t=detail_setup()
    rec=c.parameters["reconstruction"]
    def modeled(a):
        z=a.copy(deep=True).rename({VAR:V})
        z[V].values[:]=1.3+.08*(z[V].values-280.)
        z[V].attrs.update(units="ug m-3",physical_variable="surface_mass_concentration_pm25",
                          physical_definition="original bounded-cell, instantaneous near-surface particulate model")
        return z
    raw,peer=(modeled(x.dataset) for x in c.sources)
    raw[V].values[2,2,2]=-8.
    q=replace(c,sources=(EcoDataBundle(raw),EcoDataBundle(peer)),variable=V,
        model_constraints={"unit":"ug m-3","nonnegative":True},
        parameters={"reconstruction":Reconstruction(modeled(rec.fine),modeled(rec.coarse),{**rec.request,"variable":V})})
    independent=replace(q,model_constraints={**q.model_constraints,"nonnegative":False})
    basis=run(independent,graph(A)).data.dataset
    b=("B","constraint.series_nonnegative",["detail"],{})
    z=run(q,graph(A,b)).data.dataset
    assert int((basis[V]<0).sum())==1 and int((z[V]==0).sum())==1
    np.testing.assert_allclose(z[V],np.maximum(0,basis[V]),atol=1e-12)
    np.testing.assert_array_equal(z.time,t)
    new=raw.copy(deep=True);new[V].values[2,3,3]+=.42
    y=run(replace(q,sources=(EcoDataBundle(new),q.sources[1])),graph(A,b)).data.dataset
    delta=float(abs(y[V]-z[V]).max());assert delta>.2
    assert scope(replace(q,model_constraints={"unit":"ug m-3"}),A,b)["category"]=="input_contract"
    netcdf(z,V);log(case=31,actual_affected_by_projection=1,A_only_B_delta_ug_m3=delta,netcdf=True)


def test_044_live_native_detail_then_explicit_new_bilinear_centres_not_area():
    c,d,t=detail_setup()
    q,target=after_area(c,d,4,5)
    b=("B","spatial.regrid.bilinear",["detail"],{})
    basis=run(c,graph(A)).data.dataset
    z=run(q,graph(A,b)).data.dataset
    np.testing.assert_array_equal(z.time,t)
    expected=basis[VAR].interp(lat=target.lat,lon=target.lon).values
    np.testing.assert_allclose(z[VAR],expected,rtol=0,atol=1e-10)
    yy=run(change_one(q,d),graph(A,b)).data.dataset
    delta=(yy[VAR]-z[VAR]).values
    np.testing.assert_array_equal(delta[[0,1,3,4,5]],0.)
    assert float(abs(delta).max())>.4
    assert uses_unverified_centre_support(z,VAR)
    for wrong in (target.assign_attrs(split="acceptance"),target.assign_attrs(source_id=d.attrs["source_id"]),
                  target.assign_coords(lon=target.lon+.7)):
        assert scope(replace(q,target_lon=tuple(wrong.lon.values),
                     parameters={**q.parameters,"target_grid":wrong}),A,b)["category"]=="input_contract"
    netcdf(z,VAR)
    log(case=44,A_only_bilinear_B_delta_K=float(abs(delta).max()),independent_spatial_kernel_oracle=True,
        native_source_centres=36,actual_distinct_target_centres=20,netcdf=True)


def test_055_joint_RF_exact_link_already_has_its_one_verified_label():
    c,_,_,_,_=rf()
    c=replace(c,parameters={**c.parameters,"feature_groups":{"joint":["wind","temperature"]}})
    a=("A","fusion.station_rf_joint",["source:0"],{})
    product=run(c,graph(a)).data.dataset
    t=product.time.values
    b=("B","bridge.select_time",["A"],{"timestamps":[str(t)]})
    proof=scope(c,a,b)["no_operation"]
    assert proof["executed"] is False and proof["reason_code"]=="EXACT_SINGLE_UTC_JOINT_STATION_RF_SNAPSHOT"
    assert proof["retained_values"]==product[V].size==36
    for want in ([str(t+np.timedelta64(17,"m"))],[str(t)+"+08:00"],[str(t),str(t)]):
        assert scope(c,a,(b[0],b[1],b[2],{"timestamps":want}))["category"]!="no_new_information"
    alien=xr.Dataset(coords=dict(lat=product.lat,lon=product.lon+.007),attrs=dict(crs="EPSG:4326"))
    assert scope(replace(c,parameters={**c.parameters,"target_grid":alien}),a,b)["category"]!="no_new_information"
    assert scope(replace(c,sources=(EcoDataBundle(product),)),(b[0],b[1],["source:0"],b[3]))["category"]!="no_new_information"
    # The same B actually selects a true subset from a complete independent native archive.
    native=temp("2025-10-12T00",4,point=True)
    t0=native.time.values
    actual=run(ctx(native),graph(("selected",b[1],["source:0"],{"timestamps":[str(t0[1]),str(t0[3])]}))).data.dataset
    np.testing.assert_array_equal(actual.time,t0[[1,3]])
    np.testing.assert_array_equal(actual[VAR],native[VAR].values[[1,3]])
    netcdf(product,V);netcdf(actual,VAR)
    log(case=55,already_exact_unchanged=True,kept_RFA_prediction_cells=36,independent_B_real_subset=True,netcdf=True)


def test_062_mean_of_native_detail_samples_never_promotes_to_destination_area_means():
    c,d,t=detail_setup()
    target=xr.Dataset(coords={k:d[k].values.reshape(3,2).mean(1) for k in ("lat","lon")},
                      attrs=dict(crs="EPSG:4326",source_id="separately approved coarser sample bins"))
    q=replace(c,parameters={**c.parameters,"target_grid":target})
    b=("B","spatial.xarray_mean",["detail"],{})
    a=run(c,graph(A)).data.dataset
    z=run(q,graph(A,b)).data.dataset
    bins=a[VAR].values.reshape(len(t),3,2,3,2)
    arithmetic=bins.mean((2,4))
    np.testing.assert_allclose(z[VAR].values,arithmetic,rtol=0,atol=1e-9)
    # Independent spherical geometry: geographically adjacent equal-degree
    # cells have unequal weights in latitude.
    radial=np.diff(np.sin(np.deg2rad(d.lat_bounds.values)),axis=1).ravel().reshape(3,2)
    area=(bins.sum(axis=-1)*radial[None,:,:,None]).sum(axis=2)/(2*radial.sum(axis=1)[None,:,None])
    assert float(abs(arithmetic-area).max())>0.0001
    changed=run(change_one(q,d),graph(A,b)).data.dataset
    delta=float(abs(changed[VAR]-z[VAR]).max());assert delta>.00035
    assert z[VAR].attrs["spatial_statistic"]=="sample_mean" and uses_unverified_centre_support(z,VAR)
    with xr.open_dataset(BytesIO(artifact(z,"plain-samples-not-area.nc",VAR)[0][1])) as nc:
        np.testing.assert_array_equal(nc[VAR],z[VAR]);np.testing.assert_array_equal(nc.time,t)
        assert nc[VAR].attrs["spatial_statistic"]=="sample_mean" and uses_unverified_centre_support(nc,VAR)
    log(case=62,A_fine_only_B_delta_K=delta,true_sample_not_areal=True,
        difference_from_true_area_K=float(abs(arithmetic-area).max()),netcdf=True)


def test_097_detail_to_actual_new_UTC_linear_keeps_both_donors_and_rejects_false_date():
    c,d,t=detail_setup()
    req=np.array([t[1]+np.timedelta64(21,"m"),t[2]+np.timedelta64(24,"m"),t[4]+np.timedelta64(30,"m")])
    b=("B","temporal.raster_linear",["detail"],{})
    q=replace(c,parameters={**c.parameters,"raster_target_times":list(map(str,req))})
    a=run(c,graph(A)).data.dataset
    z=run(q,graph(A,b)).data.dataset
    w=np.array([.35,.4,.5]);left=[1,2,4];right=[2,3,5]
    expected=a[VAR].values[left]*(1-w[:,None,None])+a[VAR].values[right]*w[:,None,None]
    np.testing.assert_allclose(z[VAR],expected,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(z.time,req)
    np.testing.assert_array_equal(z.detail_linear_left_native_utc,t[left])
    np.testing.assert_array_equal(z.detail_linear_right_native_utc,t[right])
    np.testing.assert_allclose(z.detail_linear_right_weight,w,rtol=0,atol=1e-13)
    for axis in ("lat","lon"):
        np.testing.assert_array_equal(z[axis+"_bounds"],d[axis+"_bounds"])
    assert uses_unverified_centre_support(z,VAR) and "time_bounds" not in z
    h=run(change_one(q,d),graph(A,b)).data.dataset
    delta=float(abs(h[VAR]-z[VAR]).max());assert delta>.3
    outside=[str(t[0]-np.timedelta64(15,"D")),str(req[0])]
    assert "bracketing" in scope(replace(q,parameters={**q.parameters,"raster_target_times":outside}),A,b)["reason"]
    assert "actual live detail" in scope(replace(q,sources=(EcoDataBundle(a),)),(b[0],b[1],["source:0"],{}))["reason"]
    other,_source,_times=detail_setup()
    for layer in (*[x.dataset for x in other.sources],other.parameters["reconstruction"].fine,
                  other.parameters["reconstruction"].coarse):
        layer[VAR].attrs["temporal_semantics"]="interval_mean"
        layer["time_bounds"]=(("time","edges"),np.stack([layer.time.values,
                                          layer.time.values+np.timedelta64(1,"h")],axis=1))
        layer.time.attrs["bounds"]="time_bounds"
    bad=replace(other,parameters={**other.parameters,"raster_target_times":list(map(str,req))})
    assert "interval means/totals" in scope(bad,A,b)["reason"]
    with xr.open_dataset(BytesIO(artifact(z,"verified-pair-of-native-donors.nc",VAR)[0][1])) as nc:
        np.testing.assert_array_equal(nc[VAR],z[VAR])
        np.testing.assert_array_equal(nc.detail_linear_right_native_utc,z.detail_linear_right_native_utc)
        np.testing.assert_array_equal(nc.detail_linear_left_native_utc,z.detail_linear_left_native_utc)
    log(case=97,A_only_B_delta_K=delta,physical_UTC_anchors_retained=True,unavailable_15day_refused=True,netcdf=True)
