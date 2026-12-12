"""B52 proof of real matched sources, role and UTC through old numeric edges."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.spatial.regridding import uses_unverified_centre_support
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch047_root_physical_pairs import VAR,ctx,log,temp
from test_batch049_root_detail_and_range_cases import after_area,change_one
from test_batch050_joint_rf_and_detail_sample_statistics import JOINT,setup as joint
from test_batch050_verified_detail_targets_and_background_noops import A,detail_setup,scope


def test_027_actual_detail_and_independent_coarse_use_true_matching_models_not_copied_dates():
    c,d,t=detail_setup()
    j,k=np.indices((3,3))
    values=279.35+.37*j+.21*k+np.arange(len(t))[:,None,None]*.27
    axes={n:np.linspace(float(d[n][0]),float(d[n][-1]),3) for n in ("lat","lon")}
    g=xr.Dataset({VAR:(("time","lat","lon"),values,dict(d[VAR].attrs))},
                coords=dict(time=d.time,**axes),attrs=dict(d.attrs,source_id="independent real second background",source_role="simulation"))
    q=replace(c,sources=(*c.sources,EcoDataBundle(g)),parameters={**c.parameters,"raster_target_times":list(map(str,t))})
    b=("second_actual_fusion","fusion.visible_anchor_residual",["detail","source:2"],{"fine_index":0,"residual_strength":.7})
    a=run(c,graph(A)).data.dataset
    z=run(q,graph(A,b)).data.dataset
    np.testing.assert_allclose(z[VAR],.7*a[VAR]+.3*g[VAR].interp(lat=a.lat,lon=a.lon),atol=1e-9,rtol=0)
    np.testing.assert_array_equal(z.time,t);assert uses_unverified_centre_support(z,VAR) and z[VAR].attrs["spatial_semantics"]=="grid_estimate"
    hotter=change_one(q,d)
    xa=run(replace(hotter,sources=(*hotter.sources,EcoDataBundle(g))),graph(A,b)).data.dataset
    other=g.copy(deep=True);other[VAR].values+=1.17
    xb=run(replace(q,sources=(*c.sources,EcoDataBundle(other))),graph(A,b)).data.dataset
    ae=float(abs(xa[VAR]-z[VAR]).max());be=float(abs(xb[VAR]-z[VAR]).max())
    assert ae>.4 and be==pytest.approx(.351)
    false=g.assign_coords(time=g.time.values+np.timedelta64(12,"D"));false.time.attrs.update(time_basis="UTC",timezone="UTC")
    for alt,pattern in ((false,"bracketed"),(g.assign_attrs(source_id=c.parameters["reconstruction"].coarse.attrs["source_id"]),"separate"),
                        (g.assign_attrs(split="holdout"),"non-scoring")):
        assert pattern in scope(replace(q,sources=(*c.sources,EcoDataBundle(alt))),A,b)["reason"]
    netcdf(z,VAR);log(case=27,A_only_delta_K=ae,independent_B_coarse_delta_K=be,old_outside_clock_refused=True,netcdf=True)


def test_032_exact_existing_detail_label_then_legacy_bilinear_different_approved_target():
    c,d,t=detail_setup();q,g=after_area(c,d,4,5)
    sel=("only_native_actual","bridge.select_time",["detail"],{"timestamps":[str(t[2])]})
    b=("B","raster_task.spatial.bilinear",[sel[0]],{})
    before=run(c,graph(A,sel)).data.dataset
    z=run(q,graph(A,sel,b)).data.dataset
    oracle=before[VAR].isel(time=0).interp(lat=g.lat,lon=g.lon)
    np.testing.assert_allclose(z[VAR].values,oracle.values,rtol=0,atol=1e-10)
    assert z.time.ndim==0 and z.time.values==t[2] and z[VAR].shape==(4,5)
    y=run(change_one(q,d),graph(A,sel,b)).data.dataset
    dx=float(abs(y[VAR]-z[VAR]).max());assert dx>.4
    newer=(sel[0],sel[1],sel[2],{"timestamps":[str(t[2]+np.timedelta64(1,"m"))]})
    assert scope(q,A,newer,b)["category"]=="input_contract"
    wrong=g.assign_coords(lon=g.lon+.95)
    assert scope(replace(q,target_lon=tuple(wrong.lon.values),parameters={**q.parameters,"target_grid":wrong}),A,sel,b)["category"]=="input_contract"
    assert uses_unverified_centre_support(z,VAR)
    netcdf(z,VAR);log(case=32,actual_A_only_K=dx,same_existing_UTC=True,netcdf=True)


def test_037_joint_model_has_one_actual_exact_UTC_but_does_not_copy_it_to_later_instant():
    c,_,_=joint()
    source=run(c,graph(JOINT)).data.dataset
    stamp=source.time.values;name=str(stamp)
    q=replace(c,parameters={**c.parameters,"raster_target_times":[name]})
    b=("B","temporal.raster_nearest",[JOINT[0]],{})
    proof=scope(q,JOINT,b)["no_operation"]
    assert proof["executed"] is False and proof["retained_values"]==source.pm25.size==36
    for clock in ([str(stamp+np.timedelta64(20,"m"))],[name+"+08:00"],[name,name]):
        assert scope(replace(q,parameters={**q.parameters,"raster_target_times":clock}),JOINT,b)["category"]!="no_new_information"
    wrong=xr.Dataset(coords=dict(lat=source.lat,lon=source.lon+.028),attrs=dict(crs="EPSG:4326"))
    assert scope(replace(q,parameters={**q.parameters,"target_grid":wrong}),JOINT,b)["category"]!="no_new_information"
    assert scope(replace(q,sources=(EcoDataBundle(source),)),(b[0],b[1],["source:0"],{}))["category"]!="no_new_information"
    native=temp("2025-10-12T00",5,point=True)
    t=native.time.values[2]+np.timedelta64(20,"m")
    sample=replace(ctx(native),parameters={"raster_target_times":[str(t)]})
    out=run(sample,graph((b[0],b[1],["source:0"],{}))).data.dataset
    np.testing.assert_array_equal(out.time,[t])
    np.testing.assert_allclose(out[VAR].values[0],native[VAR].values[2])
    netcdf(source,"pm25");netcdf(out,VAR)
    log(case=37,exact_live_noop_kept=36,independent_B_multitime_alternative=True,NC=True)


def test_048_real_single_native_detail_UTC_and_independent_humidity_feed_typed_stack():
    c,d,t=detail_setup()
    for bundle in c.sources:
        bundle.dataset.attrs["workflow_field_name"]=VAR
    n,j,k=np.indices((len(t),d.sizes["lat"],d.sizes["lon"]))
    humidity=xr.Dataset(dict(rh=(("time","lat","lon"),45.+.42*n+.91*j+.31*k,
                                           dict(units="%",physical_variable="relative_humidity",temporal_semantics="instantaneous",
                                                spatial_semantics="cell_mean",data_kind="continuous"))),
        coords=dict(time=d.time,lat=d.lat,lon=d.lon),attrs=dict(d.attrs,source_id="independent original humidity",workflow_field_name="rh"))
    q=replace(c,sources=(*c.sources,EcoDataBundle(humidity)),variable="feature_stack",model_constraints={"output_unit":"1"})
    a_time=("A_UTC","bridge.select_time",["detail"],{"timestamps":[str(t[2])]})
    h_time=("rh_UTC","bridge.select_time",["source:2"],{"timestamps":[str(t[2])]})
    b=("B","scale.semantic_stack",[a_time[0],h_time[0]],{})
    steps=(A,a_time,h_time,b)
    z=run(q,graph(*steps)).data.dataset
    base=run(c,graph(A)).data.dataset
    np.testing.assert_array_equal(z[VAR],base[VAR].values[2])
    np.testing.assert_array_equal(z.rh,humidity.rh.values[2])
    assert z.time.ndim==0 and z.time.values==t[2] and z[VAR].attrs["source_role"]=="model_estimate"
    extra=change_one(q,d);extra=replace(extra,sources=(*extra.sources,EcoDataBundle(humidity)))
    w=run(extra,graph(*steps)).data.dataset
    dx=float(abs(w[VAR]-z[VAR]).max());norm=float(abs(w.feature_stack-z.feature_stack).max())
    assert dx>.5 and norm>.1 and np.array_equal(w.rh,z.rh)
    wrong=(h_time[0],h_time[1],h_time[2],{"timestamps":[str(t[3])]})
    assert "same real UTC" in scope(q,A,a_time,wrong,b)["reason"]
    too_many=(h_time[0],h_time[1],h_time[2],{"timestamps":[str(t[2]),str(t[3])]})
    assert scope(q,A,a_time,too_many,b)["category"]=="input_contract"
    locked=replace(q,sources=(*c.sources,EcoDataBundle(humidity.assign_attrs(split="holdout"))))
    assert scope(locked,*steps)["category"]=="input_contract"
    netcdf(z,"feature_stack")
    log(case=48,A_only_named_temperature_K=dx,typed_normalized_effect=norm,independent_humidity_unchanged=True,NC=True)
