"""C10 exact original directions: actual physical paths vs subset, no-op and hard guards."""
from dataclasses import replace
from io import BytesIO
import json
import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import SchemaError
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_fix50_cycle003_fusion_pairs import swap
from test_fix50_cycle005_fusion_pairs import checked_area
from test_fix50_cycle008_fusion_pairs import setup_native
from test_fix50_cycle009_fusion_pairs import area_stations

SEALED=os.getenv("FUSION_C10_SEALED")=="1"
IDW="fusion.idw"
SEL="bridge.select_time"
SEM="temporal.semantic_resample"
C="raster_task.coarse_consistency"
QP="downscale.qp"

def log(id,v,**extra):print(json.dumps(dict(original_id=id,variant=v,**extra)))

def saved(ds,v):
    with xr.open_dataset(BytesIO(artifact(ds,"c10-reopened.nc",v)[0][1])) as file:return file.load()

def station_time_scene(variant):
    c,base,_,fine,_=setup_native("09-023",variant);v=c.variable
    clock=base.time.values+np.arange(4)*np.timedelta64(1,"h")
    raw=base.drop_vars("time").assign_coords(time=("time",clock,{"time_basis":"UTC"}))
    raw[v]=(("time","lat","lon"),np.stack([base[v].values+6.2*j for j in range(4)]),base[v].attrs)
    station_extent=fine.assign_coords(time=base.time)
    station_extent[v]=(("lat","lon"),np.zeros((fine.lat.size,fine.lon.size)),base[v].attrs)
    site=area_stations(station_extent,v,variant)
    groups=[]
    for j,t in enumerate(clock):
        one=site.copy(deep=True);one["time"]=pd.Timestamp(t).isoformat()+"Z";one["value"]+=j*.45+np.sin(j/2)*np.arange(len(site))*.043
        groups.append(one)
    o=pd.concat(groups,ignore_index=True);o.attrs.update(site.attrs)
    geo=fine.drop_vars(list(fine.data_vars)).copy(deep=True).assign_attrs(source_role="target_geometry")
    for ax in ("lat","lon"):geo[ax].attrs.pop("bounds",None)
    c=replace(swap(c,raw),observations=o,parameters={"target_grid":geo,"observation_crs":"EPSG:4326"})
    return c,raw,o,clock

@pytest.mark.parametrize(("id","method"),[("10-036","station.metpy_barnes"),("10-046","station.metpy_linear")])
@pytest.mark.parametrize("variant",[0,1])
def test_multiple_or_single_actual_measured_station_epochs_selects_without_recomputing(id,method,variant):
    c,raw,rows,clock=station_time_scene(variant);v=c.variable
    p={"search_radius":200_000.,"minimum_neighbors":3} if method.endswith("barnes") else {}
    a=("A",method,["source:0"],p)
    b=("B",SEL,["A"],{"timestamps":[str(clock[j]) for j in (0,2)]})
    flow=graph(a,b)
    once=replace(swap(c,raw.isel(time=2)),observations=rows.loc[rows.time==pd.Timestamp(clock[2]).isoformat()+"Z"])
    old_a=run(once,graph(a)).data.dataset
    assert old_a.time.values==clock[2] and np.isfinite(old_a[v]).all()
    if SEALED:
        with pytest.raises(DAGError) as err:run(c,flow)
        log(id,variant,baseline_refusal=str(err.value),scalar_A_executed=True)
        return
    q=run(c,flow)
    out=q.data.dataset
    np.testing.assert_array_equal(out.time.values,clock[[0,2]])
    np.testing.assert_allclose(out[v].isel(time=1),old_a[v],atol=1e-10,rtol=0)
    receipt=backend_report(q,a[1]); assert len(receipt["actual_independent_measured_spatial_epochs"])==4
    select=backend_report(q,SEL); assert select["interpolated"] is False and select["selected_steps"]==2
    changed=rows.copy(deep=True)
    changed.loc[(changed.time==pd.Timestamp(clock[2]).isoformat()+"Z")&(changed.station_id.str.endswith(("7","8","9"))),"value"]+=.97
    q2=run(replace(c,observations=changed),flow).data.dataset
    da=float(abs(q2[v].isel(time=1)-out[v].isel(time=1)).max());assert da>.05
    np.testing.assert_array_equal(q2[v].isel(time=0),out[v].isel(time=0))
    with pytest.raises(DAGError) as err:
        run(once,graph(a,("B",SEL,["A"],{"timestamps":[str(clock[2])]})))
    assert err.value.details["kind"]=="no_new_information" and err.value.details["no_operation"]["executed"] is False
    for bad in (rows.loc[rows.time!=pd.Timestamp(clock[1]).isoformat()+"Z"],
                rows.assign(time=(pd.to_datetime(rows.time)+pd.Timedelta(minutes=17)).astype(str))):
        with pytest.raises(DAGError):run(replace(c,observations=bad),flow)
    with pytest.raises(DAGError): run(c,graph(a,("B",SEL,["A"],{"timestamps":[str(clock[0]+np.timedelta64(15,"m"))]})))
    disk=saved(out,v);np.testing.assert_array_equal(disk[v],out[v])
    log(id,variant,A_changes_retained_values=da,new_B_numeric_estimation=False,source_epochs=4,selected_epochs=2,
        same_single_UTC_is_no_op=True,netcdf=True)

@pytest.mark.parametrize("variant",[0,1])
def test_real_multi_epoch_idw_then_semantic_interpolates_new_instant_not_area_or_total(variant):
    c,raw,rows,clock=station_time_scene(variant);v=c.variable
    a=("A",IDW,["source:0"],{})
    b=("B",SEM,["A"],{})
    c=replace(c,parameters={**c.parameters,"target_time_frequency":"30min"})
    flow=graph(a,b)
    firsts=[run(replace(swap(c,raw.isel(time=j)),observations=rows.loc[rows.time==pd.Timestamp(t).isoformat()+"Z"]),graph(a)).data.dataset
            for j,t in enumerate(clock)]
    assert all(y[v].attrs["source_role"]=="model_estimate" for y in firsts)
    if SEALED:
        with pytest.raises(DAGError) as err:run(c,flow)
        log("10-061",variant,baseline_refusal=str(err.value),scalar_A_ordinarily_produces_values=True)
        return
    r=run(c,flow);out=r.data.dataset
    assert out.time.size==7 and out[v].attrs["temporal_semantics"]=="instantaneous"
    assert "time_bounds" not in out and out[v].attrs["source_role"]=="model_estimate"
    assert len(backend_report(r,IDW)["actual_independent_measured_spatial_epochs"])==4
    np.testing.assert_allclose(out[v].values[3],.5*(firsts[1][v].values+firsts[2][v].values),atol=1e-10,rtol=0)
    q=rows.copy(deep=True);q.loc[q.time==pd.Timestamp(clock[2]).isoformat()+"Z","value"]+=.91
    changed=run(replace(c,observations=q),flow).data.dataset
    inferred=float(abs(changed[v].isel(time=3)-out[v].isel(time=3)).max())
    assert inferred==pytest.approx(.455)
    np.testing.assert_array_equal(changed[v].isel(time=1),out[v].isel(time=1))
    for invalid in (c.sources[0].dataset.assign_attrs(partition="holdout"),
                    c.sources[0].dataset.assign_coords(time=clock+np.timedelta64(19,"m"))):
        with pytest.raises(DAGError):run(swap(c,invalid),flow)
    with pytest.raises(DAGError):run(replace(c,parameters={**c.parameters,"target_time_frequency":"1min"}),flow)
    disk=saved(out,v);np.testing.assert_array_equal(disk[v],out[v])
    log("10-061",variant,real_IDW_per_epoch=4,B_actual_new_instant_changes_K=inferred,
        measured_port_is_A_only=True,non_area_instantaneous=True,netcdf=True)

@pytest.mark.parametrize("variant",[0,1])
def test_live_forward_fill_model_as_IDW_donor_never_as_independent_stations(variant):
    c,base,_,fine,_=setup_native("09-023",variant);v=c.variable
    t=base.time.values+np.arange(4)*np.timedelta64(1,"h")
    raw=base.drop_vars("time").assign_coords(time=("time",t,{"time_basis":"UTC"})).assign_attrs(source_role="simulation")
    mat=np.stack([base[v].values+.2*i for i in range(4)])
    ix=(1,2,3);mat[ix]=np.nan
    raw[v]=(("time","lat","lon"),mat,dict(base[v].attrs,source_role="simulation"))
    g=fine.drop_vars(list(fine.data_vars)).assign_coords(time=xr.DataArray(t[1],attrs={"time_basis":"UTC"}))
    for ax in ("lat","lon"):g[ax].attrs.pop("bounds",None)
    c=replace(swap(c,raw),parameters={"target_grid":g})
    a=("A","baseline.temporal_ffill",["source:0"],{})
    b=("B",IDW,["A"],{})
    recovered=run(c,graph(a)).data.dataset
    assert recovered[v].values[ix]==raw[v].values[(0,2,3)]
    if SEALED:
        with pytest.raises(DAGError) as err:run(c,graph(a,b))
        log("10-085",variant,baseline_refusal=str(err.value),actual_A_restored_model_cell=True)
        return
    result=run(c,graph(a,b));out=result.data.dataset
    hit=backend_report(result,IDW)
    assert hit["actual_A_modeled_centres_used"] and hit["independent_measured_donors_created"] is False
    assert hit["forward_filled_model_donor_cells"]==1 and out.time.values==t[1]
    assert out[v].attrs["source_role"]=="model_estimate" and out[v].attrs["spatial_semantics"]=="grid_estimate"
    changed=raw.copy(deep=True);changed[v].values[0,2,3]+=1.98
    b_only=run(swap(c,changed),graph(a,b)).data.dataset
    da=float(abs(b_only[v]-out[v]).max());assert da>.05
    for bad in (g.assign_coords(time=g.time+np.timedelta64(7,"m")),
                g.assign_coords(time=raw.time.isel(time=2)),
                g.assign_attrs(source_id=raw.attrs["source_id"].upper()),
                g.assign_attrs(partition="holdout")):
        with pytest.raises(DAGError):run(replace(c,parameters={"target_grid":bad}),graph(a,b))
    disk=saved(out,v);np.testing.assert_array_equal(disk[v],out[v])
    flag=disk.original_model_donor_was_forward_filled
    assert flag.dims==("native_lat","native_lon") and int(flag.sum())==1
    log("10-085",variant,A_only_restored_model_donor_changes_B_K=da,B_requires_geometry_only=True,
        independent_measurements_created=False,netcdf=True)


def scoped_area_inputs(variant):
    c,raw,_,fine,coarse=setup_native("09-023",variant); v=c.variable
    field=fine.assign_coords(time=raw.time)
    field[v]=(("lat","lon"),np.full((fine.lat.size,fine.lon.size),279.0),dict(raw[v].attrs))
    return c,raw,fine,coarse,field


@pytest.mark.parametrize("variant",[0,1])
def test_actual_regression_krige_is_only_soft_to_independent_measured_area(variant):
    c,raw,fine,coarse,carrier=scoped_area_inputs(variant);v=c.variable
    cohort=area_stations(carrier,v,variant)
    yy,xx=np.indices((raw.lat.size,raw.lon.size))
    aux=xr.Dataset(dict(elev=(("lat","lon"),50.+3.8*yy+4.9*xx+.35*yy*xx,
                    dict(units="m",physical_variable="altitude",data_kind="continuous"))),
        coords=dict(lat=raw.lat.values,lon=raw.lon.values),
        attrs=dict(crs="EPSG:4326",source_id="original static elevation separate from the two measured networks"))
    cfg={**c.parameters,"coarse_reference":coarse,"target_grid":fine,"measured_area_prior_fine_grid":fine,
         "observation_crs":"EPSG:4326","observation_time_basis":"UTC"}
    c=replace(c,observations=cohort,auxiliaries=(aux,),parameters=cfg)
    a=("A","station.pykrige_regression",["source:0"],{})
    b=("B",C,["A"],{})
    before=run(replace(c,parameters={k:z for k,z in cfg.items() if k not in ("measured_area_prior_fine_grid","coarse_reference")}),graph(a)).data.dataset
    assert before[v].attrs["spatial_semantics"]=="point_estimate"
    if SEALED:
        with pytest.raises(SchemaError,match="requires the actual live point/centre producer") as err:
            run(c,graph(a,b))
        log("10-072",variant,baseline_refusal=str(err.value),A_actual_centre_model=True)
        return
    result=run(c,graph(a,b));out=result.data.dataset
    assert backend_report(result,C)["actual_soft_centre_algorithm"]==a[1]
    assert out[v].attrs["source_role"]=="model_estimate" and out[v].attrs["areal_support_status"]=="estimated_cell_mean_constrained_to_verified_coarse_area"
    a1=cohort.copy(deep=True);a1.loc[2:9,"value"]+=1.20
    p=run(replace(c,observations=a1),graph(a,b)).data.dataset
    independent=coarse.copy(deep=True);independent[v].values[1,0]+=.37
    q=run(replace(c,parameters={**cfg,"coarse_reference":independent}),graph(a,b)).data.dataset
    da=float(abs(p[v]-out[v]).max()); db=float(abs(q[v]-out[v]).max());assert min(da,db)>.08
    for invalid in (coarse.assign_attrs(partition="holdout"),coarse.assign_attrs(source_role="simulation"),
              coarse.assign_coords(time=coarse.time+np.timedelta64(18,"m")),coarse.assign_attrs(source_id=cohort.attrs["source_id"])):
        with pytest.raises(DAGError):run(replace(c,parameters={**cfg,"coarse_reference":invalid}),graph(a,b))
    error=checked_area(saved(out,v),coarse,v);assert error<1e-7
    log("10-072",variant,A_independent_station_only_K=da,B_independent_original_area_only_K=db,conservation_K=error,netcdf=True)

def particulate_edk(variant):
    from test_batch043_native_nearest_edk import fixture
    c,whole,stations,_=fixture();v=c.variable
    t=whole.time.values[1]+np.timedelta64(39*variant,"D")
    d=whole.isel(time=1).assign_coords(time=t).copy(deep=True)
    d.time.attrs.update(time_basis="UTC")
    phys="mass_concentration_of_pm2p5_ambient_aerosol_in_air"
    d.attrs.update(source_id="original modeled particulate drift",source_role="simulation",time_basis="UTC")
    j,k=np.indices(d[v].shape)
    values=8.1+.82*j+.46*k+.12*j*k+.13*np.sin(j+k)+.28*variant
    values[:2,:2]=.28
    d[v].values[:]=values
    d[v].attrs.update(source_role="simulation",spatial_semantics="grid_estimate",temporal_semantics="instantaneous",
                      units="ug m-3",physical_variable=phys,physical_definition="instantaneous ambient PM2.5 mass concentration")
    yy,xx=np.meshgrid(np.linspace(float(d.lat.values[2])+.004,float(d.lat[-1])-.019,4),
                      np.linspace(float(d.lon.values[2])+.006,float(d.lon[-1])-.022,4),indexing="ij")
    q=d[v].interp(lat=xr.DataArray(yy.ravel(),dims="point"),lon=xr.DataArray(xx.ravel(),dims="point")).values
    o=stations.assign(latitude=yy.ravel(),longitude=xx.ravel(),time=pd.Timestamp(t),
             value=-4.5+1.32*q+.027*np.sin(np.arange(q.size)),variable=phys,unit="ug m-3")
    o.attrs.update(source_id="independent actual measured PM2.5 field cohort")
    y=np.linspace(float(d.lat[0])+.008,float(d.lat[-1])-.01,5)
    x=np.linspace(float(d.lon[0])+.009,float(d.lon[-1])-.012,5)
    g=xr.Dataset(coords=dict(lat=y,lon=x),attrs=dict(crs="EPSG:4326"))
    return replace(swap(c,d),target_lat=tuple(y),target_lon=tuple(x),observations=o,
                   model_constraints={"unit":"ug m-3","nonnegative":True},
                   parameters={"target_grid":g,"observation_crs":"EPSG:4326"}),d,o

@pytest.mark.parametrize("variant",[0,1])
def test_actual_edk_particulate_model_negative_scores_clipped_but_not_measurements(variant):
    c,drift,stations=particulate_edk(variant);v=c.variable
    a=("A","fusion.kriging_edk",["source:0"],{"minimum_drift_cv_r2":.10})
    b=("B","constraint.series_nonnegative",["A"],{})
    # Diagnose the signed estimate itself before enforcing a nonnegative task output.
    raw=run(replace(c,model_constraints={"unit":"ug m-3"}),graph(a)).data.dataset
    assert (raw[v]<0).any() and (raw[v]>3.).any() and (stations.value>0).all()
    if SEALED:
        with pytest.raises(DAGError) as err:run(c,graph(a,b))
        log("10-076",variant,baseline_refusal=str(err.value),actual_negative_EDK_cells=int((raw[v]<0).sum()))
        return
    result=run(c,graph(a,b));out=result.data.dataset
    n=int((raw[v]<0).sum());assert backend_report(result,b[1])["clipped_values"]==n
    np.testing.assert_allclose(out[v].values[0],np.maximum(raw[v].values,0),rtol=0,atol=1e-9)
    assert out.time.values[0]==drift.time.values and out[v].attrs["source_role"]=="model_estimate"
    aa=stations.copy(deep=True);aa.loc[8:11,"value"]+=.57
    alt=run(replace(c,observations=aa),graph(a,b)).data.dataset
    da=float(abs(alt[v]-out[v]).max());assert da>.10
    wrong=stations.assign(time=stations.time+pd.Timedelta(minutes=17))
    with pytest.raises(DAGError):run(replace(c,observations=wrong),graph(a,b))
    with pytest.raises(DAGError):run(replace(c,model_constraints={"unit":"ug m-3","nonnegative":False}),graph(a,b))
    with pytest.raises(DAGError):run(swap(c,drift.assign_attrs(partition="holdout")),graph(a,b))
    p=drift.copy(deep=True);p[v].values[:2,:2]=8.2
    with pytest.raises(DAGError) as skip:run(swap(c,p),graph(a,b))
    assert skip.value.details["no_operation"]["reason_code"]=="ACTUAL_EDK_PM25_NONNEGATIVE"
    disk=saved(out,v);np.testing.assert_array_equal(disk[v],out[v]);assert disk.time.size==1
    log("10-076",variant,A_only_living_station_fit_changes_unclipped_values=da,negatives_actually_clipped=n,
        no_measured_value_clipped=True,already_nonnegative_no_op=True,netcdf=True)


def height_inputs(variant):
    c,raw,fine,coarse,carrier=scoped_area_inputs(variant);v=c.variable
    ob=area_stations(carrier,v,variant,z=True)
    h=275.+53*variant
    raw.attrs["vertical_datum"]=ob.attrs["vertical_datum"]
    ref=coarse.assign_coords(z=xr.DataArray(h,attrs={"units":"m","vertical_datum":ob.attrs["vertical_datum"],"standard_name":"height"}))
    second=area_stations(carrier,v,variant)
    second=second.assign(station_id="actual QP independently inventoried "+second.station_id,
                         latitude=np.linspace(float(fine.lat[0])+.02,float(fine.lat[-1])-.015,5).repeat(5),
                         longitude=np.tile(np.linspace(float(fine.lon[0])+.035,float(fine.lon[-1])-.031,5),5),
                         z=h,elevation_unit="m")
    second.attrs.update(source_id="entirely separate same-height QP network",vertical_unit="m",vertical_datum=ob.attrs["vertical_datum"])
    cfg={**c.parameters,"coarse_reference":ref,"observation_crs":"EPSG:4326","observation_time_basis":"UTC",
         "target_z":[h,395.+13*variant],"vertical_unit":"m"}
    c=replace(c,observations=ob,parameters=cfg)
    return c,raw,ref,second,h

@pytest.mark.parametrize("variant",[0,1])
def test_universal_3d_only_soft_same_height_priors_for_qp_actual_measured_area(variant):
    c,raw,ref,second,h=height_inputs(variant);v=c.variable
    # For absolute temperature there is no air-quality peak policy. Use a
    # bounded non-adaptive objective where both measured points and the model
    # prior retain weight; measured coarse means are still hard equalities.
    c=replace(c,parameters={**c.parameters,"qp_independent_station_observations":second,
                            "alpha":1.0,"beta":1.0,"gamma":.10,"adaptive":False,
                            "eps_abs":1.e-9,"eps_rel":1.e-9})
    a=("A","station.pykrige_universal3d",["source:0"],{})
    b=("B",QP,["A"],{})
    flow=graph(a,b)
    pre=run(c,graph(a)).data.dataset
    assert pre[v].dims==("z","lat","lon") and pre[v].attrs["spatial_semantics"]=="point_estimate"
    if SEALED:
        with pytest.raises(DAGError) as err:run(c,flow)
        log("10-080",variant,baseline_refusal=str(err.value),actual_A_levels=list(pre.z.values))
        return
    r=run(c,flow);out=r.data.dataset
    audit=backend_report(r,QP)
    assert audit["actual_Universal3D_used_only_as_soft_QP_prior"] and audit["coarse_consistency_operator"]=="verified_spherical_cell_area"
    assert out.z.item()==h and out.z.attrs["vertical_datum"]==second.attrs["vertical_datum"]
    assert out[v].attrs["source_role"]=="model_estimate" and "kriging_variance" not in out
    aa=c.observations.copy(deep=True);aa.loc[7:13,"value"]+=1.32
    p=run(replace(c,observations=aa),flow).data.dataset
    b1=ref.copy(deep=True);b1[v].values[1,0]+=.41
    q=run(replace(c,parameters={**c.parameters,"coarse_reference":b1}),flow).data.dataset
    second1=second.copy(deep=True);second1.loc[9:14,"value"]+=.74
    r1=run(replace(c,parameters={**c.parameters,"qp_independent_station_observations":second1}),flow).data.dataset
    da=float(abs(p[v]-out[v]).max());db=float(abs(q[v]-out[v]).max());dx=float(abs(r1[v]-out[v]).max());assert min(da,db,dx)>.025
    wrong_models=[]
    for extra in (dict(vertical_datum="unrelated"),dict(partition="holdout"),dict(source_id=c.observations.attrs["source_id"])):
        false=second.copy(deep=True);false.attrs.update(extra);wrong_models.append(false)
    for bad in [second.assign(z=h+5),*wrong_models]:
        with pytest.raises(DAGError):
            run(replace(c,parameters={**c.parameters,"qp_independent_station_observations":bad}),flow)
    for bad in (ref.assign_coords(z=ref.z+13.),ref.assign_attrs(source_role="simulation"),
                ref.assign_coords(time=ref.time+np.timedelta64(17,"m"))):
        with pytest.raises(DAGError):
            run(replace(c,parameters={**c.parameters,"coarse_reference":bad}),flow)
    disk=saved(out,v);err=checked_area(disk.isel(time=0),ref,v);assert err<1e-7 and disk.z.item()==h
    log("10-080",variant,actual_height_m=h,A_actual_estimate_only_K=da,B_coarse_measurement_only_K=db,
        B_independent_stations_only_K=dx,conservation_K=err,netcdf=True)

@pytest.mark.parametrize("variant",[0,1])
def test_actual_ordinary3d_not_independent_hour_median_history_both_standalone_controls(variant):
    from test_batch030_hour_median_preserves_utc_rain_totals import native,V
    from ecodata.algorithms.station_series import station_target_from_dataset

    c0,raw,_,_,_=height_inputs(variant);v=c0.variable
    a=("A","station.pykrige_ordinary3d",["source:0"],{})
    med="baseline.temporal_hour_median"
    positive_a=run(c0,graph(a)).data.dataset
    changed=c0.observations.copy(deep=True);changed.loc[2:9,"value"]+=1.17
    alteration=run(replace(c0,observations=changed),graph(a)).data.dataset
    da=float(abs(alteration[v]-positive_a[v]).max());assert da>.1
    base=pd.Timestamp(raw.time.values).floor("D")
    j=np.arange(24*14)
    examples=[native(base,np.full(3*24,280.2)),native(base-pd.Timedelta(days=35),279.1+.02*(j%24)+.19*np.sin(j*.49),True)]
    for z in range(len(examples)):
        w=examples[z].drop_vars("time_bounds").rename({V:v})
        w.time.attrs.pop("bounds",None)
        w[v].attrs.update(units="K",physical_variable="air_temperature",temporal_semantics="instantaneous",
                          physical_definition="Original independent hourly instantaneous site temperature at an identified location")
        examples[z]=w
    app,earlier=examples
    app[v].values[13+variant]=np.nan
    prior=dict(allow_training=True,verified_station_target=station_target_from_dataset(earlier,v),
          prior_resources={"training_reference":earlier.assign_attrs(ecodata_resource_variable=v)})
    q=AlgorithmContext((EcoDataBundle(app),),v,"continuous",parameters=prior)
    standalone=("B",med,["source:0"],{})
    own=run(q,graph(standalone)).data.dataset
    shifted=earlier.copy(deep=True);shifted[v].values+=.61
    modified=run(replace(q,parameters={**prior,"prior_resources":{"training_reference":shifted.assign_attrs(ecodata_resource_variable=v)}}),
                 graph(standalone)).data.dataset
    db=float(abs(own[v]-modified[v]).max());assert db==pytest.approx(.61)
    mixed=replace(c0,parameters={**c0.parameters,**prior})
    with pytest.raises((DAGError,ValueError)) as refusal:
        run(mixed,graph(a,("B",med,["A"],{})))
    netcdf(positive_a,v);netcdf(own,v)
    log("10-064",variant,A_valid_three_dimensional_changes_K=da,B_independent_same_quantity_earlier_control_K=db,
        numeric_connection=False,incompatible=str(refusal.value),netcdf=True)
