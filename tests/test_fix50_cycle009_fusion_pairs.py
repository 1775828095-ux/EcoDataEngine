"""C9 exact directed endpoints, numerical contrasts and honest nonnumerical links."""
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
from ecodata.algorithms.raster_reconstruction_task import grid_edges
from ecodata.algorithms.workflow_station_ports import checked_observation_parent
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from ecodata.io.structures import table_dataset
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_fix50_cycle003_fusion_pairs import swap
from test_fix50_cycle005_fusion_pairs import checked_area
from test_fix50_cycle008_fusion_pairs import setup_native
from test_remediation007_original_measured_areas import operators
from test_batch046_independent_station_gp import setup as current_stations
from test_residual_hourly_nearest_bridge import fixture as hourly_residual_fixture

SEALED=os.getenv("FUSION_C9_SEALED")=="1"
R="fusion.residual"
C="raster_task.coarse_consistency"
CRESS="station.metpy_cressman"
NAT="station.metpy_natural_neighbor"
W="fusion.primary_weighted_mean"
MED="spatial.xarray_median"
SELECT="bridge.select_time"

def log(id,variant,**kw):print(json.dumps(dict(original_id=id,variant=variant,**kw)))

def reopen(ds,v):
    with xr.open_dataset(BytesIO(artifact(ds,"c9-actual-connection.nc",v)[0][1])) as nc:return nc.load()

def rowset(ds,shift):
    return ds.assign(time=("record",[str(pd.Timestamp(t)+shift)+"Z" for t in ds.time.values]))

def residual_input(id,variant,all_epochs=False):
    from test_residual_hourly_nearest_bridge import V,U
    raw,gauge,_=hourly_residual_fixture(raw_gap=False)
    v=V
    shift=pd.Timedelta(days=43*variant)
    raw=raw.assign_coords(time=raw.time.values+shift.to_timedelta64())
    raw.time.attrs.update(time_basis="UTC")
    raw.attrs.update(source_role="simulation")
    raw[v].attrs.update(source_role="simulation",spatial_semantics="cell_mean",cell_methods="area: mean")
    for axis in ("lat","lon"):
        e=grid_edges(raw,axis);name=f"{axis}_bounds"
        raw[name]=((axis,"bnds"),np.column_stack((e[:-1],e[1:])))
        raw[axis].attrs["bounds"]=name
    gauge=gauge.isel(record=np.flatnonzero(gauge.split.values=="train"))
    gauge=gauge.assign(time=("record",[pd.Timestamp(t).isoformat()+"Z" for t in pd.to_datetime(gauge.time.values,utc=True).tz_localize(None)+shift]))
    gauge.attrs.update(ecodata_resource_provenance="measured")
    center=(3,2-variant,4)
    if id=="09-070":
        raw[v].values[center]=np.nan
        op="baseline.temporal_linear"
    else:
        raw[v].values[center]=-1.40
        gauge=gauge.copy(deep=True);gauge.value.values+=1.1
        op="constraint.series_nonnegative"
    if not all_epochs:
        n=pd.Timestamp(raw.time.values[3]).isoformat()+"Z"
        gauge=gauge.isel(record=np.flatnonzero(gauge.time.values==n))
    c=AlgorithmContext((EcoDataBundle(raw),EcoDataBundle(gauge)),v,"continuous",model_constraints={"unit":U,"nonnegative":True},
        parameters={"outside_hull":"nearest"})
    return c,raw,gauge,center,("A",op,["source:0"],{}),("B",R,["A","source:1"],{})

@pytest.mark.parametrize("id",["09-070","10-008"])
@pytest.mark.parametrize("variant",[0,1])
def test_rotating_raw_hourly_model_and_independent_station_cohorts_in_residual(id,variant):
    c,raw,gauge,center,a,b=residual_input(id,variant);v=c.variable
    # The sealed full-cube path worked when the station table was pre-normalized;
    # same complete single-hour station selection was not executable without manual binding.
    full,full_raw,full_gauge,*_=residual_input(id,variant,all_epochs=True)
    full=swap(full,full_raw,checked_observation_parent(full_gauge,field_metadata={}))
    old_positive=run(full,graph(a,b)).data.dataset
    assert old_positive[v].dims==("time","lat","lon") and old_positive.time.size==7
    initial=run(swap(c,raw),graph(a)).data.dataset[v]
    assert initial.values[center]==pytest.approx(
        float((raw[v].values[2,center[1],center[2]]+raw[v].values[4,center[1],center[2]])/2) if id=="09-070" else 0.0)
    if SEALED:
        with pytest.raises(DAGError) as bad:run(c,graph(a,b))
        log(id,variant,baseline_refusal=str(bad.value),pre_normalized_full_series_already_numeric=True)
        return
    z=run(c,graph(a,b))
    out=z.data.dataset
    report=backend_report(z,R)
    assert report["actual_A_changed_cells_at_B_epochs"]==1
    assert report["background_parent_used"] and report["measured_observation_parent_used"]
    assert out.time.values==raw.time.values[3] and out[v].attrs["spatial_semantics"]=="grid_estimate"
    pert=raw.copy(deep=True)
    if id=="09-070":
        i,j=center[1:];pert[v].values[[2,4],i,j]+=.54
    else:
        pert[v].values[center]=.70
        # Another actual model pixel is clipped too, so the compared A run still
        # has a genuine scoped correction at the independently measured epoch.
        raw2=raw.copy(deep=True);raw2[v].values[3,4,4]=-2.1;pert[v].values[3,4,4]=-2.1
        c=swap(c,raw2,gauge);out=run(c,graph(a,b)).data.dataset
    q=gauge.copy(deep=True);q.value.values+=.34
    u=run(swap(c,pert,gauge),graph(a,b)).data.dataset
    w=run(swap(c,c.sources[0].dataset,q),graph(a,b)).data.dataset
    da=float(abs(out[v]-u[v]).max());db=float(abs(out[v]-w[v]).max())
    assert min(da,db)>.3
    for bad in (rowset(gauge,pd.Timedelta(minutes=14)),gauge.assign_attrs(source_id=raw.attrs["source_id"].upper()),
                gauge.assign_attrs(partition="holdout"),gauge.assign_attrs(source_role="simulation")):
        with pytest.raises(DAGError):
            run(swap(c,c.sources[0].dataset,bad),graph(a,b))
    singleton=raw.isel(lat=[1],lon=[1])
    with pytest.raises(DAGError):run(swap(c,singleton,gauge),graph(a,b))
    with pytest.raises(DAGError):run(swap(c,raw.assign_attrs(partition="holdout"),gauge),graph(a,b))
    saved=reopen(out,v);np.testing.assert_array_equal(saved[v],out[v]); assert saved.time.values==out.time.values
    netcdf(out,v)
    log(id,variant,A_only=da,B_station_only=db,native_scalar_UTC=str(saved.time.values),
        original_full_normalized_already_numeric=True,netcdf=True)


def station_cressman(variant):
    c,raw,stations,*_=current_stations(CRESS)
    v=c.variable
    tick=np.timedelta64(47*variant,"D")
    if variant:
        raw=raw.assign_coords(time=raw.time+tick)
        raw.time.attrs.update(time_basis="UTC")
        stations=stations.copy(deep=True);stations["time"]+=pd.Timedelta(tick);stations["value"]+=.31*np.sin(np.arange(len(stations))*.81)
    cfg={k:z for k,z in c.parameters.items() if k not in {"gp_independent_station_observations","target_grid"}}
    c=replace(swap(c,raw),observations=stations,parameters=cfg,auxiliaries=())
    a=("A",CRESS,["source:0"],{"search_radius":220000.,"minimum_neighbors":3})
    return c,raw,stations,a

@pytest.mark.parametrize("variant",[0,1])
def test_cressman_fixed_peer_has_same_measured_clock_distinct_model_and_real_numerics(variant):
    c,raw,rows,a=station_cressman(variant);v=c.variable
    aa=run(c,graph(a)).data.dataset
    j,k=np.indices(aa[v].shape)
    b=raw.copy(deep=True).assign_coords(time=aa.time).assign_attrs(
       source_id="untouched independent B model at centers",source_role="simulation",time_basis="UTC")
    b[v]=(("lat","lon"),8.97+.12*j+.3*k+.061*j*k+.17*variant,dict(aa[v].attrs,source_role="simulation"))
    target=("B",W,["A","source:1"],dict(primary_index=0,primary_share=.72))
    flow=graph(a,target)
    c=swap(c,raw,b)
    p=run(c,flow);out=p.data.dataset
    if not SEALED:
        assert backend_report(p,W)["verified_distinct_original_Cressman_model_peer"]
        assert "uncertainty_covariance_assumption" not in out.attrs and out[v].attrs["source_role"]=="model_estimate"
    np.testing.assert_allclose(out[v],.72*aa[v]+.28*b[v],rtol=0,atol=1e-10)
    ra=rows.copy(deep=True);ra.loc[7:9,"value"]+=1.15
    b1=b.copy(deep=True);b1[v].values[2,1]+=.82
    da=float(abs(run(replace(c,observations=ra),flow).data.dataset[v]-out[v]).max())
    db=float(abs(run(swap(c,raw,b1),flow).data.dataset[v]-out[v]).max())
    assert min(da,db)>.05
    for invalid in (b.assign_coords(time=b.time+np.timedelta64(15,"m")),b.assign_coords(lat=b.lat+.001)):
        with pytest.raises(DAGError):run(swap(c,raw,invalid),flow)
    if not SEALED:
        for invalid in (b.assign_attrs(source_id=raw.attrs["source_id"].upper()),
                        b.assign_attrs(source_id=rows.attrs["source_id"].upper()),
                        b.assign_attrs(partition="holdout"),b.assign_attrs(source_role="measured")):
            with pytest.raises(DAGError):
                run(swap(c,raw,invalid),flow)
    saved=reopen(out,v);assert saved.time.values==aa.time.values
    log("09-090",variant,A_only=da,B_model_only=db,actual_time=str(saved.time.values),netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
def test_cressman_centres_only_into_real_different_sample_median(variant):
    c,raw,rows,a=station_cressman(variant);v=c.variable
    y,x=raw.lat.values,raw.lon.values
    assert len(y)==len(x) and len(y)%2==0
    mid=raw.drop_vars([v,"time"]).assign_attrs(source_id="original separate Cressman-centre geometry")
    geo=xr.Dataset(coords=dict(lat=y.reshape(-1,2).mean(1),lon=x.reshape(-1,2).mean(1)),
                   attrs=dict(crs="EPSG:4326",source_id="independent actual median reporting bins"))
    c=replace(c,target_lat=tuple(geo.lat.values),target_lon=tuple(geo.lon.values),parameters={**c.parameters,
            "target_grid":geo,"station_interpolation_target_grid":mid})
    first=run(c,graph(a)).data.dataset
    b=("B",MED,["A"],{})
    flow=graph(a,b)
    v2=run(c,flow).data.dataset
    truth=np.median(first[v].values.reshape(len(y)//2,2,len(x)//2,2),axis=(1,3))
    np.testing.assert_allclose(v2[v],truth,rtol=0,atol=1.e-10)
    assert v2[v].attrs["spatial_semantics"]=="grid_estimate"
    assert v2[v].attrs["spatial_statistic"]=="sample_median"
    z=rows.copy(deep=True);z.loc[1:10,"value"]+=1.18
    delta=float(abs(run(replace(c,observations=z),flow).data.dataset[v]-v2[v]).max())
    assert delta>.10
    saved=reopen(v2,v); assert saved.time.values==first.time.values
    log("10-007",variant,A_only=delta,B_extra_geometry_only=True,sample_median_not_area=True,netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
def test_verified_natural_neighbor_single_UTC_selection_is_explicit_skip(variant):
    c,raw,rows,a=station_cressman(variant);v=c.variable
    a=("A",NAT,["source:0"],{})
    p=run(c,graph(a)).data.dataset
    assert np.isfinite(p[v]).all() and p.time.ndim==0
    b=("B",SELECT,["A"],{"timestamps":[str(p.time.values)]})
    with pytest.raises(DAGError) as err:run(c,graph(a,b))
    details=err.value.details or {}
    if SEALED:
        assert details.get("kind")!="no_new_information"
        log("10-011",variant,baseline_refusal=str(err.value),netcdf=False)
        return
    assert details["kind"]=="no_new_information" and details["no_operation"]["executed"] is False
    assert details["no_operation"]["reason_code"]=="EXACT_SINGLE_UTC_METPY_NATURAL_NEIGHBOR_SNAPSHOT"
    shift=p.time.values+np.timedelta64(7,"m")
    with pytest.raises(DAGError,match="labelled time"):
        run(c,graph(a,("B",SELECT,["A"],{"timestamps":[str(shift)]})))
    with pytest.raises(DAGError,match="labelled time"):
        run(swap(c,reopen(p,v)),graph(("B",SELECT,["source:0"],b[3])))
    netcdf(p,v)
    log("10-011",variant,already_exact_UTC=str(p.time.values),B_executed=False,netcdf=True)


def area_stations(d,v,variant,*,z=False):
    ty,tx=np.meshgrid(np.linspace(float(d.lat[0])-.016,float(d.lat[-1])+.017,5),
                     np.linspace(float(d.lon[0])-.018,float(d.lon[-1])+.013,5),indexing="ij")
    j,k=np.indices(tx.shape)
    o=pd.DataFrame(dict(latitude=ty.ravel(),longitude=tx.ravel(),station_id=[f"actual own source {variant} station {i}" for i in range(tx.size)],
           variable=d[v].attrs["physical_variable"],unit=d[v].attrs["units"],time=pd.Timestamp(d.time.values).isoformat()+"Z",
           value=(278.7+.34*j+.61*k+.1*j*k+.24*np.sin(j*.55+k*.32+variant)).ravel(),
           split="train",qc_flag="VALID",source_role="measured"))
    o.attrs.update(source_id=f"original independent physical sites {variant}",time_basis="UTC",source_role="measured",
                   temporal_semantics="instantaneous",crs="EPSG:4326")
    if z:
        o["z"]=190.+(17*j+48*k+4*j*k).ravel()
        o["elevation_unit"]="m"
        o.attrs.update(vertical_unit="m",vertical_datum="orthometric reference used by independent regional profile and station sensors")
        o["value"]+=.003*o.z
    return o


@pytest.mark.parametrize("variant",[0,1])
def test_actual_ordinary_3d_layer_only_soft_to_independent_true_area(variant):
    c,raw,_,fine,coarse=setup_native("09-023",variant);v=c.variable
    site=area_stations(fine.assign_coords(time=raw.time).assign({v:(("lat","lon"),np.full((4,4),279.),raw[v].attrs)}),
                      v,variant,z=True)
    height=275.+53*variant
    raw.attrs["vertical_datum"]=site.attrs["vertical_datum"]
    ref=coarse.assign_coords(z=xr.DataArray(height,attrs={"units":"m","vertical_datum":site.attrs["vertical_datum"],
                                                        "standard_name":"height"}))
    attrs={**c.parameters,"coarse_reference":ref,"observation_crs":"EPSG:4326","observation_time_basis":"UTC",
           "target_z":[height,395.+13*variant],"vertical_unit":"m"}
    c=replace(c,observations=site,parameters=attrs)
    a=("A","station.pykrige_ordinary3d",["source:0"],{})
    b=("B",C,["A"],{})
    pre=run(c,graph(a)).data.dataset
    assert pre[v].dims==("z","lat","lon") and pre[v].attrs["spatial_semantics"]=="point_estimate"
    if SEALED:
        with pytest.raises(DAGError) as bad:
            run(c,graph(a,b))
        log("09-074",variant,baseline_refusal=str(bad.value),A_real_heights=list(pre.z.values))
        return
    result=run(c,graph(a,b));out=result.data.dataset
    rep=backend_report(result,C)
    assert rep["actual_ordinary3d_height_m"]==height and rep["original_coarse_measured_area_used"]
    assert out.z.ndim==0 and out.z.item()==height and out.z.attrs["vertical_datum"]==site.attrs["vertical_datum"]
    assert "kriging_variance" not in out and out[v].attrs["source_role"]=="model_estimate"
    mat=operators(fine,ref);guess=pre[v].sel(z=height).values.ravel()
    expected=guess+mat.T@np.linalg.solve(mat@mat.T,ref[v].values.ravel()-mat@guess)
    np.testing.assert_allclose(out[v].values.ravel(),expected,rtol=0,atol=1e-8)
    movement=site.copy(deep=True);movement.loc[2:9,"value"]+=1.40
    one=run(replace(c,observations=movement),graph(a,b)).data.dataset
    new=ref.copy(deep=True);new[v].values[1,1]+=.49
    two=run(replace(c,parameters={**attrs,"coarse_reference":new}),graph(a,b)).data.dataset
    da=float(abs(one[v]-out[v]).max());db=float(abs(two[v]-out[v]).max());assert min(da,db)>.05
    for wrong in (ref.assign_coords(z=ref.z+17),ref.assign_coords(z=ref.z.assign_attrs(vertical_datum="different frame")),
                  ref.assign_attrs(partition="holdout"),ref.assign_coords(time=ref.time+np.timedelta64(25,"m"))):
        with pytest.raises(DAGError):
            run(replace(c,parameters={**attrs,"coarse_reference":wrong}),graph(a,b))
    saved=reopen(out,v); assert saved.z.item()==height and saved.z.attrs["vertical_datum"]==site.attrs["vertical_datum"]
    err=checked_area(saved,ref,v);assert err<1e-7
    log("09-074",variant,A_stations_only_K=da,B_measured_area_only_K=db,actual_z_m=height,area_error_K=err,netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
def test_true_moved_native_pchip_keeps_anchors_for_visible_temporal_residual(variant):
    c,raw,_,fine,_=setup_native("09-023",variant);v=c.variable
    t=raw.time.values
    wanted=t+np.arange(5)*np.timedelta64(1,"h")
    uv=raw[v].values.copy()
    model=raw.drop_vars("time").assign_coords(time=("time",wanted[::2],{"time_basis":"UTC"}))
    model[v]=(("time","lat","lon"),np.stack([uv+.19*j+.05*j*np.sin(uv) for j in range(3)]),raw[v].attrs)
    cy=np.linspace(float(raw.lat[0]),float(raw.lat[-1]),3)
    cx=np.linspace(float(raw.lon[0]),float(raw.lon[-1]),3)
    j,k=np.indices((3,3))
    cb=xr.Dataset({v:(("time","lat","lon"),np.stack([278.7+.34*j+.18*k+.10*j*k+.27*i for i in range(5)]),
                       dict(raw[v].attrs,source_role="measured",spatial_semantics="cell_mean"))},
         coords=dict(time=("time",wanted,{"time_basis":"UTC"}),lat=cy,lon=cx),attrs=dict(crs="EPSG:4326",
         source_id="independent original coarse instrument time series",source_role="measured",time_basis="UTC"))
    from test_batch053_monthly_xclim_detail_native_area import bounded
    cb=bounded(cb)
    c=replace(swap(c,model,cb),parameters={"target_grid":fine})
    a=("A","raster_task.pchip",["source:0"],{})
    b=("B","fusion.visible_anchor_residual",["A","source:1"],{"fine_index":0,"residual_strength":1.})
    scalar=run(swap(c,model.isel(time=1)),graph(a)).data.dataset
    assert scalar[v].attrs["spatial_semantics"]=="grid_estimate"
    if SEALED:
        with pytest.raises(DAGError) as bad:
            run(replace(c,parameters={**c.parameters,"raster_target_times":list(map(str,wanted))}),graph(a,b))
        log("09-075",variant,baseline_refusal=str(bad.value),scalar_pchip_verified=True)
        return
    z=run(c,graph(a,b));out=z.data.dataset
    assert backend_report(z,a[1])["original_PCHIP_backend_runs"]==3
    np.testing.assert_array_equal(out.time.values,wanted.astype("datetime64[ns]"))
    np.testing.assert_allclose(out[v].isel(time=2),scalar[v],rtol=0,atol=1e-10)
    assert out[v].attrs["source_role"]=="model_estimate" and out[v].attrs["areal_support_status"]=="unverified_centre_estimate"
    alt=model.copy(deep=True);alt[v].values[1,2:4,2:4]+=1.48
    aa=run(swap(c,alt,cb),graph(a,b)).data.dataset
    later=cb.copy(deep=True);later[v].values[1,1,1]+=.86
    bb=run(swap(c,model,later),graph(a,b)).data.dataset
    da=float(abs(aa[v].isel(time=1)-out[v].isel(time=1)).max())
    db=float(abs(bb[v].isel(time=1)-out[v].isel(time=1)).max())
    assert min(da,db)>.10
    np.testing.assert_allclose(bb[v].isel(time=2),out[v].isel(time=2),rtol=0,atol=1e-10)
    for bad in (cb.assign_attrs(partition="holdout"),cb.assign_attrs(source_id=model.attrs["source_id"].upper()),
                cb.assign_coords(time=cb.time+np.timedelta64(17,"m")),cb.assign_coords(lat=cb.lat+.35)):
        with pytest.raises(DAGError):
            run(swap(c,model,bad),graph(a,b))
    saved=reopen(out,v);np.testing.assert_array_equal(saved[v],out[v])
    log("09-075",variant,A_fine_anchor_only_changes_new_time_K=da,B_original_coarse_only_changes_new_time_K=db,
        actual_original_fine_epochs=3,actual_independent_coarse_epochs=5,netcdf=True)


@pytest.mark.parametrize(("id","a_kind","b_kind"),[("09-097",C,"station.metpy_linear"),
                                                  ("10-020","spatial.regrid.conservative",CRESS)])
@pytest.mark.parametrize("variant",[0,1])
def test_area_to_station_kernel_consumes_geometry_but_not_A_numbers(id,a_kind,b_kind,variant):
    c,raw,_,fine,coarse=setup_native("09-023",variant);v=c.variable
    if a_kind==C:
        j,k=np.indices((fine.lat.size,fine.lon.size))
        raw=fine.copy(deep=True).assign_coords(time=raw.time).assign_attrs(
           source_id="separate original fine area model",source_role="simulation",crs="EPSG:4326",time_basis="UTC")
        raw[v]=(("lat","lon"),278.1+.28*j+.39*k+.075*j*k+.15*variant,dict(coarse[v].attrs,source_role="simulation"))
    c=swap(c,raw)
    a=("A",a_kind,["source:0"],{})
    prior=run(c,graph(a)).data.dataset
    observations=area_stations(prior,v,variant)
    c=replace(c,observations=observations,parameters={**c.parameters,"observation_crs":"EPSG:4326"})
    b=("B",b_kind,["A"],{"minimum_neighbors":3,"search_radius":220000.} if b_kind==CRESS else {})
    out=run(c,graph(a,b))
    r=backend_report(out,b_kind)
    assert r["parent_input_role"]=="target_geometry" and r["parent_numeric_values_used"] is False
    moved=raw.copy(deep=True)
    if a_kind==C:moved[v].values[0,0]+=2.1
    else:moved[v].values[:2,:2]+=2.1
    pre2=run(swap(c,moved),graph(a)).data.dataset
    delta_upstream=float(abs(prior[v]-pre2[v]).max());assert delta_upstream>.11
    diff_a=run(swap(c,moved),graph(a,b)).data.dataset
    np.testing.assert_array_equal(diff_a[v],out.data.dataset[v])
    moved_B=observations.copy(deep=True);moved_B.loc[6:14,"value"]+=.88
    diff_b=run(replace(c,observations=moved_B),graph(a,b)).data.dataset
    db=float(abs(diff_b[v]-out.data.dataset[v]).max());assert db>.10
    wrong=observations.copy(deep=True);wrong["time"]=(pd.Timestamp(prior.time.values)+pd.Timedelta(minutes=17)).isoformat()+"Z"
    with pytest.raises(DAGError):
        run(replace(c,observations=wrong),graph(a,b))
    saved=reopen(out.data.dataset,v);assert saved.time.values==prior.time.values
    log(id,variant,actual_numeric_shift_at_A=delta_upstream,B_response_to_A_numeric=0.,
        B_independent_station_only=db,parent_role=r["parent_input_role"],netcdf=True)
