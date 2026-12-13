"""Actual safe station results, existing alternatives, and guarded support."""
from dataclasses import replace
from io import BytesIO
import json,os
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_remediation001_station_centre_handoffs import VAR,geometry,shape
from test_remediation002_ordinary_centre_routes import kriging
from test_remediation003_physical_centre_routes import bins
from test_remediation005_measured_natural_routes import scene as metpy_scene, NAT, STATION_MID
from test_remediation50_cycle001_spatial import independent_idw
from test_remediation50_cycle003_spatial_affine import case as affine_case

O="raster_task.station.pykrige_ordinary"
I="raster_task.fusion.idw"
NEAR="raster_task.spatial.nearest"
MEAN="spatial.xarray_mean"
AFFINE="bias.station_affine"
CLIP="raster_task.nonnegative"
AREA="spatial.regrid.conservative"
MID="centre_intermediate_target_grid"
I_END="raster_idw_target_grid"

def record(tag,**kw): print(tag+" "+json.dumps(kw,ensure_ascii=False))

def exact_handoff(rid,variant,*,normalized=True):
    if rid=="06-010":
        c,raw,obs,_,mid,g,A=metpy_scene(variant)
        typ=O;r=obs  # A measured table is the numerical source, not its field carrier.
        if normalized:
            c=replace(c,parameters={k:v for k,v in c.parameters.items() if k!=STATION_MID})
            c=replace(c,parameters={**c.parameters,MID:mid})
            raw.attrs["source_role"]="simulation";raw[VAR].attrs["source_role"]="simulation"
        base_c=replace(c,parameters={"target_grid":mid,"observation_crs":"EPSG:4326",STATION_MID:mid},
                       target_lat=tuple(mid.lat.values),target_lon=tuple(mid.lon.values))
        flip=obs.copy(deep=True);flip.loc[7:15,"value"]+=1.16
        changed=replace(c,observations=flip)
    else:
        from ecodata.algorithms.contracts import AlgorithmContext

        raw,mid,g=shape("spatial.regrid.nearest",variant)
        y,x=np.indices(raw[VAR].shape)
        raw[VAR].values[:]+=.09*np.sin(.66*y+.71*x+.27*variant)
        if variant:g=geometry(g.lat.values+.0026,g.lon.values-.0055,"distinct alternate B geometry",raw.time.values)
        typ=I;A=("A",NEAR if rid=="06-065" else O,["source:0"],{})
        base_c=AlgorithmContext((EcoDataBundle(raw),),VAR,"continuous",tuple(mid.lat.values),tuple(mid.lon.values),
                   model_constraints={"unit":"K"},parameters={"target_grid":mid})
        c=replace(base_c,parameters={**base_c.parameters,I_END:g})
        flip=raw.copy(deep=True);flip[VAR].values[2:6,2:6]+=1.19
        changed=replace(c,sources=(EcoDataBundle(flip),))
    B=("B",typ,["A"],{})
    p=run(base_c,graph(A)).data.dataset
    rr=run(c,graph(A,B));answer=rr.data.dataset
    b=backend_report(rr,typ)
    assert b["boundary_extended_pixels"]==0
    oracle=kriging(p,g) if typ==O else independent_idw(p,(g.lat.values,g.lon.values))
    np.testing.assert_allclose(answer[VAR],oracle,atol=1e-9,rtol=0)
    for ax in ("lat","lon","time"):np.testing.assert_array_equal(answer[ax],g[ax])
    v=float(abs(run(changed,graph(A,B)).data.dataset[VAR]-answer[VAR]).max());assert v>.45
    assert answer[VAR].attrs["spatial_semantics"]=="grid_estimate"
    netcdf(answer,VAR)
    record("STATION50V6",rid=rid,case=variant,A_only=v,oracle=float(abs(answer[VAR].values-oracle).max()),NC=True,
           utc=str(answer.time.values),previous=bool(os.getenv("BASELINE006")))


@pytest.mark.parametrize("rid",["06-010","06-065","06-085"])
@pytest.mark.parametrize("variant",[0,1])
def test_actual_two_geometry_kernels_use_numeric_a(rid,variant):
    exact_handoff(rid,variant,normalized=not bool(os.getenv("BASELINE006")))


def mean_pair(variant,mode="singleton"):
    c,d,_,obs,_=affine_case(MEAN,alt=bool(variant),mode=mode)
    y=d.lat.values.reshape(4,2).mean(1);x=d.lon.values.reshape(4,2).mean(1)
    g=geometry(y,x,"separate original reporting grid")
    c=replace(c,target_lat=tuple(y),target_lon=tuple(x),parameters={**c.parameters,"target_grid":g})
    return c,d,obs,g,("A",MEAN,["source:0"],{}),("B",AFFINE,["A"],{})


@pytest.mark.parametrize("variant",[0,1])
def test_sample_mean_affine_actual_a_and_independent_b(variant):
    c,src,obs,g,A,B=mean_pair(variant,"scalar" if os.getenv("BASELINE006") else "singleton")
    p=run(c,graph(A)).data.dataset
    expected_A=src[VAR].values.reshape(4,2,4,2).mean((1,3))
    np.testing.assert_allclose(p[VAR].values.reshape(4,4),expected_A,rtol=0,atol=1e-9)
    cur=run(c,graph(A,B));out=cur.data.dataset
    br=backend_report(cur,AFFINE)
    assert br["training_count"]==len(obs) and br["reference_used"] is False
    pred=xr.DataArray(expected_A,coords={"lat":g.lat,"lon":g.lon}).interp(
            lat=xr.DataArray(obs.latitude.values,dims="record"),lon=xr.DataArray(obs.longitude.values,dims="record")).values
    coef=np.linalg.lstsq(np.column_stack([pred,np.ones(len(pred))]),obs.value.values,rcond=None)[0]
    np.testing.assert_allclose(out[VAR],coef[0]*expected_A+coef[1],rtol=0,atol=2e-9)
    if not os.getenv("BASELINE006"):
        assert br["verified_live_spatial_affine_input"]["producer"]==MEAN
        assert out[VAR].attrs["spatial_statistic"]=="station_fit_from_model_sample_mean"
    raw=src.copy(deep=True);raw[VAR].values[...,2:5,3:7]+=1.75
    altered=obs.copy(deep=True);altered.loc[2:5,"value"]+=.87
    u=run(replace(c,sources=(EcoDataBundle(raw),)),graph(A,B)).data.dataset
    w=run(replace(c,parameters={**c.parameters,"calibration_observations":altered}),graph(A,B)).data.dataset
    da=float(abs(out[VAR]-u[VAR]).max());db=float(abs(out[VAR]-w[VAR]).max())
    assert min(da,db)>.08
    assert out.time.values==np.atleast_1d(src.time.values)[0]
    netcdf(out,VAR)
    record("STATION50V6",rid="06-040",case=variant,A_only=da,B_only=db,oracle=float(abs(out[VAR].values-coef[0]*expected_A-coef[1]).max()),
           NC=True,utc=str(out.time.values),previous=bool(os.getenv("BASELINE006")))


@pytest.mark.parametrize("bad,match",[("alias","independently identified"),("wrong grid","complete regular native"),
    ("wrong time","times differ"),("unit","station|unit"),("area","actual complete original model centre"),
    ("holdout","mixed protected"),("hidden model holdout","finite original"),("second time","one actual verified UTC")])
def test_mean_to_affine_cannot_forge_named_support(bad,match):
    c,src,obs,g,A,B=mean_pair(0)
    o=obs.copy(deep=True)
    if bad=="alias":o.attrs["source_id"]=src.attrs["source_id"].upper()
    if bad=="wrong grid":g=g.assign_coords(lon=g.lon.values+.004)
    if bad=="wrong time":o.time=[str(t+pd.Timedelta(minutes=9)) for t in pd.to_datetime(o.time)]
    if bad=="unit":o.unit="Pa"
    if bad=="area":src[VAR].attrs["spatial_semantics"]="cell_mean"
    if bad=="holdout":o["dataset_split"]=["acceptance"]+["train"]*(len(o)-1)
    if bad=="hidden model holdout":src["dataset_split"]=xr.DataArray("acceptance")
    if bad=="second time":src=xr.concat([src,src.assign_coords(time=src.time.values+np.timedelta64(1,"h"))],dim="time")
    with pytest.raises(ValueError,match=match):
        run(replace(c,sources=(EcoDataBundle(src),),parameters={**c.parameters,"target_grid":g,"calibration_observations":o},
                    target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values)),graph(A,B))


def pollutant(variant):
    c,src,obs,_,m,_,A=metpy_scene(variant)
    src[VAR].attrs.update(physical_variable="pm25",units="ug m-3",data_kind="continuous",
                          physical_definition="Instantaneous measured airborne PM2.5 mass concentration at support centres")
    src[VAR].values[:]-=277.
    obs.value-=278.;obs.unit="ug m-3";obs.variable="pm25"
    c=replace(c,sources=(EcoDataBundle(src),),observations=obs,target_lat=tuple(m.lat.values),
              target_lon=tuple(m.lon.values),parameters={**c.parameters,"target_grid":m},
              model_constraints={"unit":"ug m-3","nonnegative":True})
    return c,src,obs,m,A,("B",CLIP,["A"],{})


@pytest.mark.parametrize("variant",[0,1])
def test_actual_positive_metpy_centres_skip_exact_projection(variant):
    c,src,obs,g,A,B=pollutant(variant)
    p=run(c,graph(A)).data.dataset
    assert float(p[VAR].min())>0.
    o=obs.copy(deep=True);o.loc[6:15,"value"]+=1.07
    other=run(replace(c,observations=o),graph(A)).data.dataset
    delta=float(abs(p[VAR]-other[VAR]).max()); assert delta>.50
    if os.getenv("BASELINE006"):
        result=run(c,graph(A,B))
        assert backend_report(result,CLIP)["negative_projection_count"]==0
        np.testing.assert_array_equal(p[VAR],result.data.dataset[VAR])
    else:
        for ctx in (c,replace(c,observations=o)):
            with pytest.raises(DAGError,match="保留 A 产物") as skip:
                run(ctx,graph(A,B))
            rec=skip.value.details
            assert rec["kind"]=="no_new_information" and rec["no_operation"]["executed"] is False
    netcdf(p,VAR)
    record("STATION50V6",rid="06-026",case=variant,A_only=delta,NC=True,
           B_executed=False if not os.getenv("BASELINE006") else True,minimum=float(p[VAR].min()),
           utc=str(p.time.values),previous=bool(os.getenv("BASELINE006")))


@pytest.mark.parametrize("bad,match",[("missing consent","explicitly nonnegative"),("other grid","grid coordinates"),
    ("other UTC","actual MetPy UTC"),("signed","physical particulate concentration")])
def test_never_clamp_wrong_variable_or_shift_support(bad,match):
    c,src,obs,m,A,B=pollutant(0)
    if bad=="missing consent":c=replace(c,model_constraints={"unit":"ug m-3"})
    if bad=="other grid":c=replace(c,target_lat=tuple(m.lat.values+.001))
    if bad=="other UTC":c=replace(c,parameters={**c.parameters,"raster_target_times":[str(src.time.values+np.timedelta64(6,"m"))]})
    if bad=="signed":src[VAR].attrs["physical_variable"]="signed_mass_anomaly";obs.variable="signed_mass_anomaly"
    with pytest.raises(ValueError,match=match):run(c,graph(A,B))


@pytest.mark.parametrize("variant",[0,1])
def test_actual_metpy_point_estimates_refused_but_true_area_remap_works(variant):
    from ecodata.algorithms.raster_reconstruction_task import grid_edges,overlap_weights
    c,src,obs,_,m,_,A=metpy_scene(variant)
    source=bins(src.copy(deep=True))
    source[VAR].attrs.update(spatial_semantics="cell_mean",data_kind="continuous",cell_methods="area: mean")
    source.attrs.update(spatial_semantics="cell_mean",source_id="independent physical raw area carrier")
    c=replace(c,sources=(EcoDataBundle(source),),parameters={**c.parameters,"target_grid":m},
              target_lat=tuple(m.lat.values),target_lon=tuple(m.lon.values))
    orig=run(c,graph(A)).data.dataset
    changed=obs.copy(deep=True);changed.loc[7:15,"value"]+=1.35
    diff=float(abs(run(replace(c,observations=changed),graph(A)).data.dataset[VAR]-orig[VAR]).max());assert diff>.50
    assert orig[VAR].attrs["spatial_semantics"]=="point_estimate"
    B=("B",AREA,["A"],{}); direct=("B",AREA,["source:0"],{})
    _,g=source.lat.values.reshape(3,2).mean(1),source.lon.values.reshape(3,2).mean(1)
    target=bins(geometry(source.lat.values.reshape(3,2).mean(1),g,"approved native area footprint"))
    for requested in ((orig.lat.values,orig.lon.values),(target.lat.values,target.lon.values)):
        ctx=replace(c,target_lat=tuple(requested[0]),target_lon=tuple(requested[1]))
        with pytest.raises(ValueError,match="requires cell_mean or flux"):run(ctx,graph(A,B))
    (_,payload),_=artifact(orig,"original-matched-point-estimates.nc",VAR)
    with xr.open_dataset(BytesIO(payload)) as loaded:
        saved=loaded.load()
    ctx=replace(c,target_lat=tuple(target.lat.values),target_lon=tuple(target.lon.values),
                observations=None,parameters={"target_grid":target})
    with pytest.raises(ValueError,match="requires cell_mean or flux"):
        run(replace(ctx,sources=(EcoDataBundle(saved),)),graph(direct))
    if not os.getenv("BASELINE006"):
        saved[VAR].attrs["spatial_semantics"]="cell_mean"
        with pytest.raises(ValueError,match="verified areal support"):
            run(replace(ctx,sources=(EcoDataBundle(saved),)),graph(direct))
    out=run(ctx,graph(direct)).data.dataset
    w=overlap_weights(grid_edges(source,"lat"),grid_edges(target,"lat"),True)
    wx=overlap_weights(grid_edges(source,"lon"),grid_edges(target,"lon"))
    truth=w@source[VAR].values@wx.toarray().T
    np.testing.assert_allclose(out[VAR],truth,atol=1e-8,rtol=0)
    netcdf(out,VAR)
    record("STATION50V6",rid="06-097",case=variant,A_only=diff,B_point_refused=True,genuine_area_NC=True,point_NC=True,
           oracle=float(abs(out[VAR].values-truth).max()),utc=str(out.time.values),previous=bool(os.getenv("BASELINE006")))


@pytest.mark.parametrize("variant",[0,1])
def test_mean_singleton_current_clock_guard_and_legacy_failure(variant):
    c,raw,stations,_,A,B=mean_pair(variant)
    if os.getenv("BASELINE006"):
        with pytest.raises(ValueError,match="Finite single 2D background required") as e:
            run(c,graph(A,B))
        record("STATION50V6_BEFORE",rid="06-040",case=variant,blocked=str(e.value))
        return
    # Both sides are complete, and their independently issued UTC clocks were
    # previously in agreement. Move only A's one actual model date, not the
    # station dates, so B must refuse rather than silently changing a clock.
    clock=raw.time.values+np.timedelta64(19,"m")
    moved=raw.assign_coords(time=(("time",),clock,dict(raw.time.attrs)))
    shifted=replace(c,sources=(EcoDataBundle(moved),))
    intermediate=run(shifted,graph(A)).data.dataset
    np.testing.assert_array_equal(intermediate.time.values,clock)
    assert np.isfinite(intermediate[VAR]).all()
    observed=pd.to_datetime(stations.time,utc=True).dt.tz_localize(None)
    assert observed.eq(pd.Timestamp(raw.time.values[0])).all() and (observed.values!=clock[0]).all()
    with pytest.raises(ValueError,match="Background and observation times differ") as e:
        run(shifted,graph(A,B))
    record("STATION50V6_CLOCK_GUARD",rid="06-040",case=variant,
           model_UTC=str(clock[0]),calibration_UTC=str(raw.time.values[0]),blocked=str(e.value))
