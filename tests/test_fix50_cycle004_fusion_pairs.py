"""Exact registered cycle004 fusion cases and scientifically complete controls."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.raster_reconstruction_task import grid_edges,overlap_weights
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact

from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch053_monthly_xclim_detail_native_area import bounded
from test_fix50_cycle001_fusion_pairs import controlled_sigma
from test_fix50_cycle003_fusion_pairs import (
    VARTEMP, base_grid, log, swap, test_native_spatial_complete_graph_uses_distinct_earlier_same_recipe_sigmas as _prior_sigmas,
)

C="raster_task.coarse_consistency"
R="constraint.declared_range_projection"
BIL="raster_task.spatial.bilinear"
U="units.harmonize"
E="fusion.kriging_edk"
Q="downscale.qp"
W="fusion.uncertainty_weighted"


@pytest.mark.parametrize(("row","method"),[("04-033","spatial.regrid.bilinear"),("04-043","raster_task.spatial.nearest")])
def test_preexisting_exact_uncertainty_for_new_spatial_edges(row,method):
    _prior_sigmas(row,method)  # 12 actual runs, physically separate A/B controls and independent output errors.


def projected_scene(method,variant):
    raw=base_grid();v=VARTEMP
    y=np.arange(31.25,33.,.5);x=np.arange(-105.75,-104.,.5)
    if method==R:
        raw=raw.isel(lat=slice(0,None,2),lon=slice(0,None,2))
        # Use complete *native* measured model cell geometries, not a relabelled subsample.
        raw=bounded(raw.drop_vars(["lat_bounds","lon_bounds"]).assign_coords(lat=y,lon=x))
        raw[v].values[:]=np.array([[278.8,281.0,282.9,284.2],[279.7,280.4,282.0,283.6],
                                  [280.5,281.2,284.1,282.4],[279.9,282.1,282.3,283.9]])
    if variant:
        raw=raw.assign_coords(time=raw.time+np.timedelta64(17,"D"))
        raw.time.attrs.update(time_basis="UTC",bounds="time_bounds")
        raw.time_bounds.values[:]+=np.timedelta64(17,"D")
        raw[v].values[:]+=.18*np.sin(np.indices(raw[v].shape).sum(axis=0))
    j,k=np.indices((2,2))
    values=281.8+.49*j+.24*k if method==BIL else np.array([[281.8,282.45],[281.9,282.55]])
    coarse=bounded(xr.Dataset({v:(("lat","lon"),values+.03*variant,
                     dict(raw[v].attrs,source_role="measured")),"time_bounds":raw.time_bounds.variable},
                    coords=dict(lat=y.reshape(2,2).mean(1),lon=x.reshape(2,2).mean(1),time=raw.time),
                    attrs=dict(crs="EPSG:4326",time_basis="UTC",source_role="measured",
                               source_id="different original area-measuring temperature network")))
    fine=bounded(xr.Dataset(coords=dict(lat=y,lon=x),attrs=dict(crs="EPSG:4326",source_id="approved independently surveyed fine lattice")))
    p={"target_grid":fine,"coarse_reference":coarse}
    if method==R:p["target_valid_range"]=(279.,282.6)
    c=AlgorithmContext((EcoDataBundle(raw),),v,"continuous",tuple(y),tuple(x),parameters=p,
                       model_constraints={"unit":"K","nonnegative":True})
    return c,raw,coarse,fine


@pytest.mark.parametrize("variant",[0,1])
@pytest.mark.parametrize(("row","method"),[("04-042",BIL),("04-092",R)])
def test_measured_coarse_projection_jointly_preserves_actual_A(row,method,variant):
    c,raw,coarse,fine=projected_scene(method,variant);v=c.variable;p=c.parameters
    a=("real_A",method,["source:0"],{})
    b=("independent_area",C,["real_A"],{})
    solo=run(c,graph(a)).data.dataset
    z=run(c,graph(a,b));out=z.data.dataset
    if method==BIL:
        assert solo[v].attrs["spatial_semantics"]=="grid_estimate"
        assert backend_report(z,C)["actual_bilinear_only_as_soft_prior"]
        assert out[v].attrs["spatial_semantics"]=="cell_mean"
        assert out[v].attrs["source_role"]=="model_estimate"
        with pytest.raises(DAGError,match="support"):
            run(swap(c,solo),graph(("all",C,["source:0"],{})))
    else:
        lo,hi=p["target_valid_range"]
        assert float(out[v].min())>=lo-1e-7 and float(out[v].max())<=hi+1e-7
        assert backend_report(z,C)["actual_upstream_declared_range_preserved"]
        np.testing.assert_allclose(solo[v],np.clip(raw[v],lo,hi),atol=1e-12,rtol=0)
        infeasible=coarse.copy(deep=True);infeasible[v].values[0,1]=hi+.05
        with pytest.raises(DAGError,match="infeasible|outside"):
            run(replace(c,parameters={**p,"coarse_reference":infeasible}),graph(a,b))
    ly=overlap_weights(grid_edges(fine,"lat"),grid_edges(coarse,"lat"),True)
    lx=overlap_weights(grid_edges(fine,"lon"),grid_edges(coarse,"lon"))
    area=lambda f:ly@f[v].values@lx.toarray().T
    np.testing.assert_allclose(area(out),coarse[v],atol=1e-7,rtol=0)
    alter=raw.copy(deep=True)
    if method==BIL:alter[v].values[2:4,2:4]+=.81
    else:alter[v].values[0,0]+=1.83
    peer=coarse.copy(deep=True);peer[v].values[0,1]+=.08 if method==R else .61
    za=run(swap(c,alter),graph(a,b)).data.dataset
    zb=run(replace(c,parameters={**p,"coarse_reference":peer}),graph(a,b)).data.dataset
    da=float(abs(za[v]-out[v]).max());db=float(abs(zb[v]-out[v]).max())
    assert min(da,db)>.035
    np.testing.assert_allclose(area(za),coarse[v],atol=1e-7,rtol=0)
    np.testing.assert_allclose(area(zb),peer[v],atol=1e-7,rtol=0)
    for bad in (coarse.assign_attrs(partition="holdout"),coarse.assign_attrs(source_id=raw.attrs["source_id"].upper()),
                coarse.assign_coords(time=coarse.time+np.timedelta64(17,"m")),coarse.assign_attrs(source_role="model_estimate")):
        with pytest.raises(DAGError):
            run(replace(c,parameters={**p,"coarse_reference":bad}),graph(a,b))
    netcdf(out,v)
    np.testing.assert_array_equal(out.time_bounds,coarse.time_bounds)
    for ax in ("lat","lon"):
        np.testing.assert_array_equal(out[ax+"_bounds"],fine[ax+"_bounds"])
    with xr.open_dataset(BytesIO(artifact(out,"measured-area-with-A.nc",v)[0][1])) as fresh:
        for ax in ("lat","lon"):
            np.testing.assert_array_equal(fresh[ax+"_bounds"],fine[ax+"_bounds"])
        np.testing.assert_allclose(area(fresh),coarse[v],atol=1e-7,rtol=0)
    log(row,variant=variant,A_only_K=da,B_only_K=db,independent_coarse_area_max_error_K=float(abs(area(out)-coarse[v]).max()),
        same_native_UTC=True,actual_declared_range=(list(p["target_valid_range"]) if method==R else None),netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
def test_04_069_exact_repeat_extreme_DQM_both_standalone_not_serial(variant):
    from test_batch025_extreme_preserve_roles_and_real_fallback import data,execute,node,station,V,SID,GAUGE,verify_seal
    app,h,obs,_=data()
    if variant:
        h=station(h[V].values+.12,"2019-01-01",SID,split="train")
        obs=station(obs[V].values+.23,"2019-01-01",GAUGE,role="measured",split="train")
        app=station(app[V].values+.33,"2026-02-01",SID)
    assert h.time_bounds.values[-1,1]<app.time_bounds.values[0,0] and np.array_equal(h.time_bounds,obs.time_bounds)
    a=node("A","bias.xsdba_extreme",["source:0"])
    dqm=node("DQM","bias.xsdba_dqm",["source:0"],nquantiles=10,adjustment_kind="+")
    A,_=execute([a],[app],h,obs)
    D,_=execute([dqm],[app],h,obs)
    seala,sealb=verify_seal(A,app),verify_seal(D,app)
    da=float(abs(A[V]-app[V]).max());dd=float(abs(D[V]-app[V]).max())
    assert min(da,dd)>.1
    b=dict(dqm,parents=["A"],parameters={**dqm["parameters"],"replay_training_prefix":True})
    with pytest.raises(ValueError,match="second bias correction"):
        execute([a,b],[app],h,obs)
    bridge=node("convert",U,["A"],target_unit="cm")
    with pytest.raises(ValueError,match="second bias correction"):
        execute([a,bridge,dict(b,parents=["convert"])],[app],h,obs)
    with xr.open_dataset(BytesIO(artifact(A,"extreme-detached.nc",V)[0][1])) as file:
        with pytest.raises(ValueError,match="second bias correction"):
            execute([dqm],[file.load()],h,obs)
    log("04-069",variant=variant,earlier_days=len(h.time),later_days=len(app.time),A_standalone_mm=da,B_standalone_mm=dd,
        sha256_A=seala,sha256_B=sealb,exact_repeat_with_replay_bridge_and_detached_blocked=True,netcdf=True)


def unit_edk_scene(variant):
    from test_batch043_native_nearest_edk import fixture

    ctx,raw,obs,_=fixture()
    src=raw.isel(time=slice(1,2)).copy(deep=True)
    v=ctx.variable
    epoch=pd.Timestamp(src.time.values[0])+pd.Timedelta(days=variant*23)
    src=src.assign_coords(time=[epoch.to_datetime64()])
    src.time.attrs.update(time_basis="UTC",timezone="UTC")
    src[v].values[:]+=.19*variant*np.cos(np.indices(src[v].shape[-2:]).sum(axis=0))
    obs=obs.assign(time=epoch,unit="degC")
    obs["value"]-=273.15
    obs["value"]+=.21*variant*np.sin(np.arange(len(obs)))
    ctx=replace(swap(ctx,src),observations=obs,parameters={k:q for k,q in ctx.parameters.items() if k!="raster_target_times"})
    a=("actual_temperature_conversion",U,["source:0"],{"target_unit":"degC"})
    b=("same_epoch_independent_measured_edk",E,[a[0]],{})
    return ctx,src,obs,epoch,a,b


@pytest.mark.parametrize("variant",[0,1])
def test_04_095_verified_converted_temperature_drift_uses_measured_Celsius_at_exact_UTC(variant):
    c,d,obs,epoch,a,b=unit_edk_scene(variant);v=c.variable
    converted=run(c,graph(a)).data.dataset
    np.testing.assert_allclose(converted[v],d[v]-273.15,atol=1e-10,rtol=0)
    flow=graph(a,b)
    result=run(c,flow);out=result.data.dataset
    assert out.time.values==epoch.to_datetime64() and out.time.attrs.get("time_basis")=="UTC"
    assert out[v].attrs["units"]=="degC" and out[v].attrs["source_role"]=="model_estimate"
    report=backend_report(result,E)
    assert report["actual_verified_unit_drift"] and report["parent_numeric_values_used"]
    assert report["drift_cv_r2"]>.75 and "uncertainty" not in out
    moved=d.copy(deep=True);moved[v].values[0,-3:,-3:]+=.99
    others=obs.copy(deep=True);others.loc[5,"value"]+=.74
    da=float(abs(run(swap(c,moved),flow).data.dataset[v]-out[v]).max())
    db=float(abs(run(replace(c,observations=others),flow).data.dataset[v]-out[v]).max())
    assert min(da,db)>.07
    for bad,msg in [
        (obs.assign(time=obs.time+pd.Timedelta(minutes=17)),"actual model UTC instant"),
        (obs.assign(unit="K"),"measured variable and unit"),
        (obs.assign(partition="holdout"),"protected measurement"),
        (obs.copy(deep=True),"separate original measured"),
    ]:
        if msg=="separate original measured":bad.attrs["source_id"]=d.attrs["source_id"].upper()
        with pytest.raises(DAGError,match=msg):
            run(replace(c,observations=bad),flow)
    with pytest.raises(DAGError,match="no substituted auxiliaries"):
        run(replace(c,auxiliaries=(d,)),flow)
    with pytest.raises(DAGError,match="instantaneous UTC"):
        run(swap(c,xr.concat([d,d.assign_coords(time=[epoch.to_datetime64()+np.timedelta64(2,"h")])],dim="time")),flow)
    netcdf(out,v)
    log("04-095",variant=variant,A_only_degC=da,B_only_degC=db,utc=str(epoch),independent_measured_stations=len(obs),
        CV_R2=report["drift_cv_r2"],negative=["UTC","unit","held","source alias","alternate drift","multiple UTC"],netcdf=True)


def qp_error_scene(variant):
    from test_batch059_preview_qp_to_joint_forest import scene
    from ecodata.algorithms.platform_search import platform_registry
    from importlib.util import find_spec

    modern=find_spec("ecodata.algorithms.qp_total_error") is not None
    if modern:
        from ecodata.algorithms.qp_total_error import KEY,FINGERPRINT
    else:
        from ecodata.algorithms.qp_original_for_selected_joint import prepare_original_area

    c,src,fine,obs,*_=scene()
    v=c.variable
    clock=src.time.values[2]+np.timedelta64(43*variant,"D")
    model=src.isel(time=slice(2,3)).assign_coords(time=[clock]).copy(deep=True)
    model.time.attrs.update(time_basis="UTC",timezone="UTC")
    station=obs.loc[obs.time.eq(pd.Timestamp(src.time.values[2]))].copy().assign(time=pd.Timestamp(clock))
    yy,xx=np.meshgrid(fine.lat.values, fine.lon.values,indexing="ij")
    j,k=np.indices(yy.shape)
    truth=280.2+.21*j+.17*k+.013*j*k+.11*np.sin(.53*j-.46*k)
    ay=overlap_weights(grid_edges(fine,"lat"),grid_edges(model,"lat"),True)
    ax=overlap_weights(grid_edges(fine,"lon"),grid_edges(model,"lon"))
    rawtruth=ay@truth@ax.toarray().T
    pointtruth=xr.DataArray(truth,dims=("lat","lon"),coords=dict(lat=fine.lat,lon=fine.lon)).interp(
        lat=xr.DataArray(station.latitude.values,dims="station"),lon=xr.DataArray(station.longitude.values,dims="station")
    ).values
    c=replace(swap(c,model),observations=station,parameters={k:p for k,p in c.parameters.items()
              if k not in {"rf_joint_independent_station_observations","rf_joint_independent_weather","reconstruction"}})
    reg=platform_registry()
    qp=reg.get(Q)
    def apply(x,o):
        local=replace(swap(c,x),observations=o)
        if not modern:
            prepared,_=prepare_original_area(local,label="Independent sealed spherical result oracle")
            expected=qp.run(prepared).data.dataset
            assert expected.attrs["coarse_consistency_operator"]=="verified_spherical_cell_area"
            # Only baseline has no new signature schema; it still receives
            # genuine independent earlier sigmas/support derived by the same solver.
            return expected,"previous solver had no exact output-error recipe receipt"
        actual=qp.run(replace(local,parameters={**c.parameters,KEY:True}))
        return actual.data.dataset,actual.report[FINGERPRINT]
    errs_a=[];errs_b=[];fingerprints=set()
    for i in range(12):
        stamp=clock-np.timedelta64(400+i*13,"D")
        raw=model.copy(deep=True).assign_coords(time=[stamp])
        raw.time.attrs.update(time_basis="UTC",timezone="UTC")
        st=station.assign(time=pd.Timestamp(stamp))
        raw[v].values[0]=rawtruth+np.random.default_rng(2411+i).normal(0,.28,rawtruth.shape)
        st["value"]=pointtruth+np.random.default_rng(8527+i).normal(0,.19,len(st))
        estimated,recipe=apply(raw,st)
        fingerprints.add(recipe)
        # Simulated independent earlier areal instrument; separate from both station network and model.
        true=truth+np.random.default_rng(5507+i).normal(0,.021,truth.shape)
        errs_a.append(estimated[v].values[0]-true)
        errs_b.append(truth+np.random.default_rng(64841+i).normal(0,.43+.02*j+.009*k,truth.shape)-true)
    sa=np.std(errs_a,axis=0,ddof=1);sb=np.std(errs_b,axis=0,ddof=1)
    assert min(sa.min(),sb.min())>.02
    model[v].values[0]=rawtruth+np.random.default_rng(4183+variant).normal(0,.31,rawtruth.shape)
    station["value"]=pointtruth+np.random.default_rng(952+variant).normal(0,.36,len(station))
    fitted,recipe=apply(model,station)
    assert fingerprints=={recipe}
    provenance=model.attrs["source_id"]
    side=controlled_sigma(fitted,v,sa,source_id=provenance,producer=Q,
                          calibration_end=str(np.datetime_as_string(clock-np.timedelta64(399,"D"))))
    side.attrs.update(calibration_reference_source_id="previous independently measured fine-area truth",
         calibration_reference_role="measured",uncertainty_recipe_fingerprint=recipe)
    # B is an independently generated original model of the *same measured
    # quantity and fine bounded areas*, not QP with a deterministic offset.
    peer=fine.assign_coords(time=fitted.time).assign_attrs(source_id="independent original native fine area B",
           time_basis="UTC",source_role="model_estimate",crs="EPSG:4326")
    peer[v]=(("time","lat","lon"),(truth+.14*np.cos(.6*k)+np.random.default_rng(11503+variant).normal(0,sb))[None,:,:],
             {key:val for key,val in fitted[v].attrs.items() if not key.startswith("coarse_consistency_")})
    peer["uncertainty"]=peer[v].copy(data=sb[None,:,:]).assign_attrs(units="K",uncertainty_kind="standard_deviation",
                                                      uncertainty_for_variable=v)
    return replace(swap(c,model,peer),parameters={**c.parameters,"workflow_uncertainty_candidates":(side,)}),model,peer,fitted,side,ay,ax


@pytest.mark.parametrize("variant",[0,1])
def test_04_028_spherical_QP_uses_same_recipe_earlier_total_error_and_distinct_peer(variant):
    c,model,peer,A,sigma,ay,ax=qp_error_scene(variant);v=c.variable
    a=("live_spherical",Q,["source:0"],{})
    b=("numeric_inverse_variance",W,[a[0],"source:1"],{})
    g=graph(a,b)
    r=run(c,g);out=r.data.dataset
    ae=float(abs(ay@A[v].values[0]@ax.toarray().T-model[v].values[0]).max())
    assert ae<1e-7
    assert backend_report(r,W)["actual_spherical_QP_weighted_with_earlier_total_error"]
    expected=(A[v]/sigma.uncertainty**2+peer[v]/peer.uncertainty**2)/(sigma.uncertainty**-2+peer.uncertainty**-2)
    np.testing.assert_allclose(out[v],expected,atol=1e-10,rtol=0)
    assert "coarse_consistency_operator" not in out.attrs and "coarse_consistency_operator" not in out[v].attrs
    assert float(abs(ay@out[v].values[0]@ax.toarray().T-model[v].values[0]).max())>.01
    assert out[v].attrs["source_role"]=="model_estimate" and out[v].attrs["spatial_semantics"]=="cell_mean"
    ma=model.copy(deep=True);ma[v].values[0,2,2]+=.93
    mb=peer.copy(deep=True);mb[v].values[0,5,5]+=1.35
    da=float(abs(run(swap(c,ma,peer),g).data.dataset[v]-out[v]).max())
    db=float(abs(run(swap(c,model,mb),g).data.dataset[v]-out[v]).max())
    assert min(da,db)>.045
    for bad,why in [
        (sigma.assign_attrs(partition="holdout"),"Held-out"),
        (sigma.assign_attrs(calibration_end="2040-01-01"),"precede"),
        (sigma.assign_attrs(calibration_reference_source_id=c.observations.attrs["source_id"].upper()),"separately identified"),
        (sigma.assign_attrs(uncertainty_recipe_fingerprint="nonmatching actual method"),"recipe fingerprint"),
        (sigma.assign_coords(lat=sigma.lat+.009),"coordinate labels"),
        (None,"Missing evidenced"),
    ]:
        with pytest.raises(DAGError,match=why):
            run(replace(c,parameters={**c.parameters,"workflow_uncertainty_candidates":(bad,) if bad is not None else ()}),g)
    with pytest.raises(DAGError,match="recipe fingerprint"):
        run(replace(c,parameters={**c.parameters,"beta":13.}),g)
    for bad,why in [(peer.assign_attrs(source_id=c.observations.attrs["source_id"].upper()),"distinct original modeled"),
                    (peer.assign_attrs(source_role="measured"),"distinct original modeled"),
                    (peer.assign_attrs(partition="holdout"),"distinct original modeled"),
                    (peer.assign_coords(time=peer.time+np.timedelta64(17,"m")),"coordinate labels")]:
        with pytest.raises(DAGError,match=why):run(swap(c,model,bad),g)
    with pytest.raises(DAGError,match="actual live converged"):
        run(swap(c,A,peer),graph((b[0],W,["source:0","source:1"],{})))
    netcdf(out,v)
    with xr.open_dataset(BytesIO(artifact(out,"scoped-QP-inverse-variance.nc",v)[0][1])) as fresh:
        assert fresh[v].attrs["source_role"]=="model_estimate"
        assert "coarse_consistency_operator" not in fresh.attrs
        for ax_name in ("time","lat_bounds","lon_bounds"):
            np.testing.assert_array_equal(fresh[ax_name],A[ax_name])
    log("04-028",variant=variant,A_only_K=da,B_only_K=db,physical_QP_area_error_K=ae,earlier_calibration_runs=12,
        blend_does_not_inherit_QP_coarse_guarantee=True,netcdf=True)


@pytest.mark.parametrize(("row","method"),[("04-033","spatial.regrid.bilinear"),("04-043","raster_task.spatial.nearest")])
def test_spatial_sigma_alternate_complete_UTC_and_lattice(row,method):
    raw=base_grid("grid_estimate")
    v=VARTEMP
    for ax in ("lat","lon"):
        name=raw[ax].attrs.pop("bounds")
        raw=raw.drop_vars(name)
    shift=np.timedelta64(21,"D")
    raw=raw.assign_coords(time=raw.time+shift)
    raw.time.attrs.update(bounds="time_bounds",time_basis="UTC")
    raw.time_bounds.values[:]+=shift
    y=np.array([31.40,31.80,32.38]);x=np.array([-105.62,-105.10,-104.61])
    target=xr.Dataset(coords=dict(lat=y,lon=x),attrs=dict(crs="EPSG:4326",source_id="different surveyed centre lattice"))
    c=AlgorithmContext((EcoDataBundle(raw),),v,"continuous",tuple(y),tuple(x),
                       parameters={"target_grid":target},model_constraints={"unit":"K","nonnegative":True})
    a=("A_exact_other_lattice",method,["source:0"],{})
    b=("B_other_model",W,[a[0],"source:1"],{})
    i,j=np.indices(raw[v].shape)
    truth=276.7+.38*i+.07*j+.036*i*j
    yi,xi=np.meshgrid((y-raw.lat.values[0])/.25,(x-raw.lon.values[0])/.25,indexing="ij")
    actual=276.7+.38*yi+.07*xi+.036*yi*xi
    err_a=[];err_b=[]
    for k in range(12):
        age=np.timedelta64(420+k*13,"D")
        old=raw.copy(deep=True).assign_coords(time=raw.time-age)
        old.time.attrs.update(raw.time.attrs)
        old.time_bounds.values[:]-=age
        old[v].values[:]=truth+np.random.default_rng(17737+k).normal(0,.31+.013*i+.009*j)
        z=run(swap(c,old),graph(a)).data.dataset
        err_a.append(z[v].values-actual)
        err_b.append(np.random.default_rng(873907+k).normal(0,.45,actual.shape))
    sa,sb=(np.std(vals,axis=0,ddof=1) for vals in (err_a,err_b))
    raw[v].values[:]=truth+np.random.default_rng(220637).normal(0,.40,truth.shape)
    ao=run(c,graph(a)).data.dataset
    sigma=controlled_sigma(ao,v,sa,source_id=raw.attrs["source_id"],producer=method,
                             calibration_end=str(np.datetime_as_string(raw.time.values-np.timedelta64(419,"D"))))
    peer=xr.Dataset({v:(("lat","lon"),actual+np.random.default_rng(71007).normal(0,sb),dict(ao[v].attrs)),
                     "time_bounds":ao.time_bounds.variable},coords=ao[v].coords,
                     attrs=dict(crs="EPSG:4326",source_id="different independent physical centre forecast",
                                source_role="model_estimate",time_basis="UTC"))
    peer["uncertainty"]=peer[v].copy(data=sb).assign_attrs(units="K",uncertainty_kind="standard_deviation",
                                                         uncertainty_for_variable=v)
    c=replace(swap(c,raw,peer),parameters={**c.parameters,"workflow_uncertainty_candidates":(sigma,)})
    full=graph(a,b)
    out=run(c,full).data.dataset
    np.testing.assert_allclose(out[v],(ao[v]*sa**-2+peer[v]*sb**-2)/(sa**-2+sb**-2),atol=1e-10,rtol=0)
    alt=raw.copy(deep=True);alt[v].values[1:5,1:5]+=.73
    peer_alt=peer.copy(deep=True);peer_alt[v].values[1,1]+=.45
    da=float(abs(run(swap(c,alt,peer),full).data.dataset[v]-out[v]).max())
    db=float(abs(run(swap(c,raw,peer_alt),full).data.dataset[v]-out[v]).max())
    assert min(da,db)>.025
    wrong=peer.assign_coords(time=peer.time+np.timedelta64(17,"m"))
    with pytest.raises(DAGError,match="coordinate labels"):
        run(swap(c,raw,wrong),full)
    netcdf(out,v)
    log(row,variant="alternate_3x3_native_UTC",A_only_K=da,B_only_K=db,
        prior_independent_error_runs=len(err_a),netcdf=True)
