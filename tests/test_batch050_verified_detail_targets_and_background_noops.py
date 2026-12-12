"""B50 independently checks real destination centres and truthful no-ops."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr
from pyproj import CRS, Transformer

from ecodata.algorithms.registered_graph import failure_feedback
from ecodata.core.schemas import EcoDataBundle
from ecodata.spatial.regridding import uses_unverified_centre_support
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch047_root_physical_pairs import VAR,ctx,log,temp
from test_batch048_actual_station_rf_and_gap_roles import V,rf
from test_batch048_exact_background_rf_edk import RA,inputs
from test_batch049_root_detail_and_range_cases import after_area,change_one
from test_batch049_root_detail_with_safe_nearest_clock import A,sample


def detail_setup():
    c,d,t=sample()
    for source in (d,c.sources[1].dataset,c.parameters["reconstruction"].fine,c.parameters["reconstruction"].coarse):
        source[VAR].attrs["physical_definition"]="instantaneous area-mean surface temperature of a bounded original cell"
    return c,d,t


def scope(c,*steps):
    with pytest.raises(ValueError) as fail:
        run(c,graph(*steps))
    return failure_feedback(fail.value)


def test_007_original_detail_cube_is_complete_but_independent_real_time_gap_is_estimated():
    c,d,labels=detail_setup()
    z=run(c,graph(A)).data.dataset
    node=("B","baseline.temporal_linear",["detail"],{})
    skip=scope(c,A,node)["no_operation"]
    assert skip["reason_code"]=="EXACT_NATIVE_HOURLY_GRID_COMPLETE" and skip["executed"] is False
    assert skip["retained_values"]==z[VAR].size==216
    np.testing.assert_array_equal(z.time,labels)
    for axis in ("lat","lon"):
        np.testing.assert_array_equal(z[axis+"_bounds"],d[axis+"_bounds"])
    fresh=temp("2025-11-03T00",7,point=True).copy(deep=True)
    fresh[VAR].attrs.update(spatial_semantics="cell_mean",physical_definition="actual bounded-cell average at an independent UTC instant")
    fresh[VAR].values[2,2,2]=np.nan
    y=run(ctx(fresh),graph(("fresh_time_gap",node[1],["source:0"],{}))).data.dataset
    assert int(y[y[VAR].attrs["recovery_mask"]].sum())==1
    np.testing.assert_allclose(y[VAR].values[2,2,2],.5*(fresh[VAR].values[1,2,2]+fresh[VAR].values[3,2,2]),atol=1e-9)
    netcdf(z,VAR);netcdf(y,VAR)
    log(case=7,exact_live_noop=True,true_A_fields=216,independent_native_hourly_gap_estimated=1,netcdf=True)


@pytest.mark.parametrize("case",[8,71])
def test_actually_distinct_approved_native_detail_centres_are_used_and_not_measured(case):
    c,d,t=detail_setup()
    q,target=after_area(c,d,4,5)
    selector=("true_epoch","bridge.select_time",["detail"],{"timestamps":[str(t[2])]})
    if case==8:
        b=("B","spatial.nearest",["detail"],{})
        steps=(A,b)
        basis=run(c,graph(A)).data.dataset
        expected=basis[VAR].sel(lat=target.lat,lon=target.lon,method="nearest").values
    else:
        b=("B","raster_task.fusion.idw",[selector[0]],{})
        steps=(A,selector,b)
        basis=run(c,graph(A,selector)).data.dataset
        sy,sx=np.meshgrid(d.lat.values,d.lon.values,indexing="ij")
        ty,tx=np.meshgrid(target.lat.values,target.lon.values,indexing="ij")
        dest=CRS.from_proj4(f"+proj=aeqd +lat_0={ty.mean()} +lon_0={tx.mean()} +datum=WGS84 +units=m")
        projector=Transformer.from_crs("EPSG:4326",dest,always_xy=True)
        xi,yi=projector.transform(sx.ravel(),sy.ravel())
        xo,yo=projector.transform(tx.ravel(),ty.ravel())
        distance_sq=(xo[:,None]-xi[None,:])**2+(yo[:,None]-yi[None,:])**2
        assert (distance_sq>0).all()
        weights=1/distance_sq
        expected=(weights @ basis[VAR].values.ravel()/weights.sum(axis=1)).reshape(4,5)
    z=run(q,graph(*steps)).data.dataset
    np.testing.assert_array_equal(z.time,basis.time)
    np.testing.assert_allclose(z[VAR].values,expected,rtol=0,atol=1e-8)
    delta=(run(change_one(q,d),graph(*steps)).data.dataset[VAR]-z[VAR]).values
    assert float(abs(delta).max())>(.35 if case==8 else .16)
    if case==8:
        np.testing.assert_array_equal(delta[[0,1,3,4,5]],0.)
    assert uses_unverified_centre_support(z,VAR) and z[VAR].attrs["source_role"]=="model_estimate"
    assert z[VAR].attrs["physical_variable"]=="air_temperature"
    for what in ("uncertainty","latitude_bounds","longitude_bounds","lat_bounds","lon_bounds"):
        assert what not in z
    for wrong in (target.assign_attrs(split="test"),target.assign_attrs(source_id=d.attrs["source_id"]),
                  target.assign_coords(lat=target.lat-.8),
                  target.assign_coords(time=xr.DataArray(t[2]+np.timedelta64(1,"h")))):
        bad=replace(q,target_lat=tuple(wrong.lat.values),parameters={**q.parameters,"target_grid":wrong})
        assert scope(bad,*steps)["category"]=="input_contract"
    if case==71:
        wrong_clock=(selector[0],selector[1],selector[2],{"timestamps":[str(t[2]+np.timedelta64(1,"m"))]})
        assert scope(q,A,wrong_clock,b)["category"]!="no_new_information"
        without_distances=replace(q,parameters={**q.parameters,"power":0})
        assert "bounded work tile" in scope(without_distances,A,selector,b)["reason"]
        wide=xr.Dataset(coords=dict(lat=np.linspace(float(target.lat[0]),float(target.lat[-1]),238),
                       lon=np.linspace(float(target.lon[0]),float(target.lon[-1]),235)),attrs=dict(target.attrs))
        budget=replace(q,target_lat=tuple(wide.lat.values),target_lon=tuple(wide.lon.values),
                       parameters={**q.parameters,"target_grid":wide})
        assert "bounded work tile" in scope(budget,A,selector,b)["reason"]
    netcdf(z,VAR)
    log(case=case,distinguished_new_centres=int(z.sizes["lat"]*z.sizes["lon"]),A_only_B_delta_K=float(abs(delta).max()),
        independent_kernel_max_error_K=float(abs(z[VAR].values-expected).max()),original_clock=True,netcdf=True)


def test_019_joint_station_model_really_affects_controlled_output_limit():
    c,_,o,_,_=rf()
    c=replace(c,parameters={**c.parameters,"feature_groups":{"joint":["wind","temperature"]}})
    a=("joint_measured","fusion.station_rf_joint",["source:0"],{})
    b=("experimental_limits","constraint.declared_range_projection",[a[0]],{})
    p=run(c,graph(a)).data.dataset
    limits=[0.,12.3]
    q=replace(c,parameters={**c.parameters,"target_valid_range":limits})
    z=run(q,graph(a,b)).data.dataset
    expected=np.clip(p[V].values,*limits)
    np.testing.assert_allclose(z[V].values,expected,atol=1e-11,rtol=0)
    changed=(expected!=p[V].values)
    y=run(replace(q,observations=o.assign(value=o.value+.4)),graph(a,b)).data.dataset
    delta=float(abs(y[V]-z[V]).max())
    assert delta>.3 and changed.sum()==18 and (~changed).any()
    assert scope(replace(q,parameters={**q.parameters,"target_valid_range":[12.3,0.]}),a,b)["category"]=="input_contract"
    netcdf(z,V);log(case=19,actual_clipped_cells=int(changed.sum()),A_only_B_delta_ug_m3=delta,netcdf=True)


@pytest.mark.parametrize("case",[43,68])
def test_verified_live_rf_never_relabels_clock_or_geometry_as_a_noop(case):
    c,model,o,_=inputs()
    actual=run(c,graph(RA)).data.dataset
    observed_time=actual.time.values
    tag=np.datetime_as_string(observed_time)
    b=("B","temporal.raster_nearest" if case==43 else "reconstruction.grid_gap_linear",[RA[0]],{})
    keys=dict(c.parameters,
        **({"raster_target_times":[tag]} if case==43 else {"grid_gap_recovery":True,"grid_gap_interior_only":True}))
    q=replace(c,parameters=keys)
    proof=scope(q,RA,b)["no_operation"]
    assert proof["executed"] is False
    assert proof.get("retained_values",proof.get("kept_values"))==actual[V].size==36
    newer=run(replace(c,observations=o.assign(value=o.value+.45)),graph(RA)).data.dataset
    delta=float(abs(newer[V]-actual[V]).max());assert delta>.4
    different=observed_time+np.timedelta64(1,"h")
    fake_grid=xr.Dataset(coords=dict(lat=model.lat+.015,lon=model.lon),attrs=dict(crs="EPSG:4326"))
    for wrong in ({"raster_target_times":[np.datetime_as_string(different)]},
                  {"raster_target_times":[tag+"+08:00"]},{"raster_target_times":[tag,tag]},
                  {"target_grid":fake_grid}):
        assert scope(replace(q,parameters={**keys,**wrong}),RA,b)["category"]!="no_new_information"
    assert scope(replace(q,sources=(EcoDataBundle(actual),)),(b[0],b[1],["source:0"],{}))["category"]!="no_new_information"
    original=temp("2025-11-03T00",7,point=True)
    # Independent actual timesteps; never relabel the scalar RF output as a
    # measured series. The B control physically has temporal/spatial donors.
    cc=ctx(original)
    if case==43:
        target=original.time.values[2]+np.timedelta64(20,"m")
        cc=replace(cc,parameters={"raster_target_times":[np.datetime_as_string(target)]})
        positive=run(cc,graph((b[0],b[1],["source:0"],{}))).data.dataset
        np.testing.assert_array_equal(positive.time.values,[target])
        np.testing.assert_allclose(positive[VAR].values[0],original[VAR].values[2],rtol=0,atol=1e-10)
    else:
        original[VAR].values[2,2,2]=np.nan
        cc=replace(cc,parameters={"grid_gap_recovery":True,"grid_gap_interior_only":True})
        positive=run(cc,graph((b[0],b[1],["source:0"],{}))).data.dataset
        assert np.isfinite(positive[VAR].values[2,2,2])
        assert positive.grid_gap_recovered.sum().item()==1
    netcdf(actual,V);netcdf(positive,VAR)
    log(case=case,already_exact=True,explicitly_no_execution=True,rejected_fake_clock_or_grid=True,
        real_complete_B_alternate=True,true_original_A_numeric_change=delta,netcdf=True)
