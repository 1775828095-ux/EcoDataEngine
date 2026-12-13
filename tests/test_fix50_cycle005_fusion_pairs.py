"""C5 fusion-row exact rehearsal on controlled complete physical examples."""
from dataclasses import replace
from io import BytesIO
import os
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
from test_fix50_cycle003_fusion_pairs import VARTEMP,base_grid,log,swap,spatial_case
from test_fix50_cycle004_fusion_pairs import projected_scene

W="fusion.uncertainty_weighted"
M="fusion.primary_weighted_mean"
C="raster_task.coarse_consistency"
R="fusion.residual"
VIS="fusion.visible_anchor_residual"
CUBIC="raster_task.spatial.xarray_cubic"
N="raster_task.nonnegative"
IDW="raster_task.fusion.idw"
X="temporal.xclim_statistics"
OK="station.pykrige_ordinary"
CHECK_NEW_GUARDS=os.environ.get("FUSION_C5_SEALED_POSITIVE_ONLY")!="1"


def modeled_peer(geom,v,values,label="independent original raw peer model",sigma=None):
    supports=[name for name in ("time_bounds","lat_bounds","lon_bounds") if name in geom]
    ds=geom[[v,*supports]].copy(deep=True)
    ds.attrs={k:geom.attrs[k] for k in ("crs","time_basis","timezone") if k in geom.attrs}
    ds.attrs.update(source_id=label,source_role="model_estimate")
    ds[v].values[:]=values
    ds[v].attrs={k:val for k,val in geom[v].attrs.items() if k in (
       "units","physical_variable","physical_definition","temporal_semantics","spatial_semantics","spatial_statistic",
       "time_basis","timezone","data_kind")}
    ds[v].attrs.update(source_role="model_estimate")
    if sigma is not None:
        ds["uncertainty"]=ds[v].copy(data=np.broadcast_to(sigma,ds[v].shape)).assign_attrs(
            units=ds[v].attrs["units"],uncertainty_kind="standard_deviation",uncertainty_for_variable=v)
    return ds


def physical_area(values,base,v):
    return bounded(xr.Dataset({v:(("lat","lon"),values,dict(base[v].attrs,source_role="measured"))},
      coords=dict(lat=base.lat.values.reshape(2,2).mean(1),lon=base.lon.values.reshape(2,2).mean(1),time=base.time),
      attrs=dict(crs="EPSG:4326",source_id="separate original areal instrument",source_role="measured",time_basis="UTC")))


def checked_area(out,coarse,v):
    ly=overlap_weights(grid_edges(out,"lat"),grid_edges(coarse,"lat"),True)
    lx=overlap_weights(grid_edges(out,"lon"),grid_edges(coarse,"lon"))
    values=ly@out[v].values@lx.toarray().T
    return float(np.max(np.abs(values-coarse[v].values)))


@pytest.mark.parametrize("variant",[0,1])
def test_05_047_fixed_areal_blend_can_match_independent_measured_coarse(variant):
    c,a,coarse,geometry=projected_scene("constraint.declared_range_projection",variant); v=c.variable
    i,j=np.indices(a[v].shape)
    p=modeled_peer(a,v,281.3+.16*i+.09*j+.07*np.cos(i*j+2*variant))
    c=swap(c,a,p)
    n=("two_actual_raw_area_estimates",M,["source:0","source:1"],dict(primary_index=0,primary_share=.71))
    b=("native_original_coarse_area",C,[n[0]],{})
    solo=run(c,graph(n)).data.dataset
    np.testing.assert_allclose(solo[v],.71*a[v]+.29*p[v],atol=1e-11,rtol=0)
    flow=graph(n,b)
    out=run(c,flow).data.dataset
    changed=a.copy(deep=True);changed[v].values[1,1]+=1.14
    p2=coarse.copy(deep=True);p2[v].values[0,1]+=.36
    za=run(swap(c,changed,p),flow).data.dataset
    zb=run(replace(c,parameters={**c.parameters,"coarse_reference":p2}),flow).data.dataset
    da=float(abs(za[v]-out[v]).max());db=float(abs(zb[v]-out[v]).max())
    assert min(da,db)>.12
    err=checked_area(out,coarse,v);assert err<1e-7
    wrong=coarse.assign_coords(time=coarse.time+np.timedelta64(17,"m"))
    with pytest.raises(DAGError,match="verified UTC"):
        run(replace(c,parameters={**c.parameters,"coarse_reference":wrong}),flow)
    with pytest.raises(DAGError):
        run(swap(c,a,p.assign_coords(lat=p.lat+.02)),flow)
    netcdf(out,v)
    log("05-047",variant=variant,A_only_K=da,B_only_K=db,area_error_K=err,netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
def test_05_088_cubic_actual_centres_meet_independent_centre_model(variant):
    c,raw,a,geometry=spatial_case(CUBIC);v=c.variable
    # Two actual input dates and different values, with separate outer models.
    mm=np.timedelta64(19*variant,"D")
    raw=raw.assign_coords(time=raw.time+mm).copy(deep=True)
    raw.time.attrs.update(time_basis="UTC",bounds="time_bounds")
    raw.time_bounds.values[:]+=mm
    raw[v].values[:]+=.21*variant*np.sin(np.indices(raw[v].shape).sum(0))
    c=swap(c,raw)
    d=run(c,graph(a)).data.dataset
    i,j=np.indices(d[v].shape)
    peer=modeled_peer(d,v,279.1+.35*i+.21*j+.046*i*j+.08*variant)
    c=swap(c,raw,peer)
    b=("same_statistic_original_model",M,[a[0],"source:1"],dict(primary_index=0,primary_share=.69))
    out=run(c,graph(a,b)).data.dataset
    np.testing.assert_allclose(out[v],.69*d[v]+.31*peer[v],atol=1e-11,rtol=0)
    q=raw.copy(deep=True);q[v].values[3:5,3:5]+=.97
    o=peer.copy(deep=True);o[v].values[1,1]+=.75
    da=float(abs(run(swap(c,q,peer),graph(a,b)).data.dataset[v]-out[v]).max())
    db=float(abs(run(swap(c,raw,o),graph(a,b)).data.dataset[v]-out[v]).max())
    assert min(da,db)>.11
    wt=peer.assign_coords(time=peer.time+np.timedelta64(17,"m"))
    with pytest.raises(DAGError,match="scalar time"):
        run(swap(c,raw,wt),graph(a,b))
    for kind,bad in [("spatial_semantics","cell_min"),("temporal_semantics","interval_total")]:
        p=peer.copy(deep=True);p[v].attrs[kind]=bad
        with pytest.raises(DAGError,match=kind):
            run(swap(c,raw,p),graph(a,b))
    netcdf(out,v)
    log("05-088",variant=variant,A_only_K=da,B_only_K=db,netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
def test_05_053_visible_actual_two_branches_and_third_model(variant):
    from test_batch035_two_source_verified_visible_time import fixture
    from test_raster_pchip_scoped_interval import VAR

    c,_,ts=fixture(False);v=VAR
    fine,coarse=(src.dataset for src in c.sources)
    delta=np.timedelta64(21*variant,"D")
    if variant:
        fine=fine.assign_coords(time=fine.time+delta).copy(deep=True)
        coarse=coarse.assign_coords(time=coarse.time+delta).copy(deep=True)
        for ds in (fine,coarse):ds.time.attrs.update(time_basis="UTC",timezone="UTC")
        fine[v].values[:]+=.08*np.cos(np.indices(fine[v].shape).sum(0))
    c=replace(swap(c,fine,coarse),parameters={**c.parameters,"raster_target_times":list(map(str,ts+delta))})
    select=("actual_native_dates","bridge.select_time",["source:0"],dict(timestamps=list(map(str,fine.time.values))))
    a=("actual_visible",VIS,[select[0],"source:1"],{"fine_index":0,"residual_strength":.72})
    d=run(c,graph(select,a)).data.dataset
    i,j,k=np.indices(d[v].shape)
    peer=modeled_peer(d,v,283.1+.19*i+.16*j+.13*k+.048*j*k+.09*variant)
    b=("distinct_raw_peer",M,[a[0],"source:2"],dict(primary_index=0,primary_share=.73))
    c=swap(c,fine,coarse,peer)
    out=run(c,graph(select,a,b)).data.dataset
    np.testing.assert_allclose(out[v],.73*d[v]+.27*peer[v],atol=1e-11,rtol=0)
    f=fine.copy(deep=True);f[v].values[2,2,2]+=.96
    o=peer.copy(deep=True);o[v].values[1,1,1]+=.75
    da=float(abs(run(swap(c,f,coarse,peer),graph(select,a,b)).data.dataset[v]-out[v]).max())
    db=float(abs(run(swap(c,fine,coarse,o),graph(select,a,b)).data.dataset[v]-out[v]).max())
    assert min(da,db)>.12
    for kind,bad in [("spatial_semantics","cell_min"),("temporal_semantics","interval_total")]:
        p=peer.copy(deep=True);p[v].attrs[kind]=bad
        with pytest.raises(DAGError,match=kind):
            run(swap(c,fine,coarse,p),graph(select,a,b))
    if CHECK_NEW_GUARDS:
        for bad in (peer.assign_attrs(source_id=coarse.attrs["source_id"].upper()),
                    peer.assign_attrs(partition="holdout"),
                    peer.assign_attrs(source_role="measured")):
            with pytest.raises(DAGError,match="distinct original modeled"):
                run(swap(c,fine,coarse,bad),graph(select,a,b))
        assert "uncertainty_covariance_assumption" not in out.attrs
    netcdf(out,v)
    log("05-053",variant=variant,A_only_K=da,B_only_K=db,alias_and_held_guard_checked=CHECK_NEW_GUARDS,netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
def test_05_042_real_station_residual_only_soft_prior_for_measured_coarse(variant):
    from ecodata.io.structures import table_dataset
    c,_,_,geometry=projected_scene("constraint.declared_range_projection",variant); v=c.variable
    x,y=geometry.lon.values,geometry.lat.values
    iy,ix=np.indices((4,4))
    model=geometry.assign_coords(time=c.sources[0].dataset.time)
    model[v]=(("lat","lon"),279.6+.21*iy+.13*ix+.09*iy*ix,
               dict(c.sources[0].dataset[v].attrs,temporal_semantics="instantaneous",physical_definition="instantaneous surface dry-bulb temperature"))
    model.attrs.update(source_id="actual original center proxies of areal background",source_role="model_estimate",time_basis="UTC")
    model.time.attrs={"timezone":"UTC"}
    clk=pd.Timestamp(model.time.values)
    yy,xx=np.meshgrid(y,x,indexing="ij")
    i,j=np.indices((4,4))
    table=pd.DataFrame(dict(time=clk,latitude=yy.ravel(),longitude=xx.ravel(),
       station_id=[f"independent A station {i}" for i in range(16)],value=(279.4+.41*i+.12*j+.14*i*j+
             .31*np.cos(i*j*.74+variant)).ravel(),unit="K",variable=model[v].attrs["physical_variable"],
             split="train",qc_flag="VALID",source_role="measured"))
    attrs=dict(source_id="independent named A measured stations",crs="EPSG:4326",time_basis="UTC",source_role="measured",
               temporal_semantics="instantaneous")
    stations=table_dataset(table,crs="EPSG:4326").assign_attrs(attrs)
    coarse=physical_area(np.array([[280.1,281.2],[280.8,282.1]])+.08*variant,model,v)
    c=replace(swap(c,model,stations),parameters={"target_grid":geometry,"coarse_reference":coarse})
    a=("A_measured_residual",R,["source:0","source:1"],{"outside_hull":"nan"})
    b=("B_measured_coarse",C,[a[0]],{})
    from ecodata.algorithms.workflow_station_ports import checked_observation_parent
    normalized=checked_observation_parent(stations,field_metadata={})
    prepared=swap(c,model,normalized)
    actual=run(prepared,graph(a)).data.dataset
    assert actual[v].attrs["spatial_semantics"]=="grid_estimate"
    assert np.isfinite(actual[v]).all()
    result=run(c if CHECK_NEW_GUARDS else prepared,graph(a,b));out=result.data.dataset
    assert backend_report(result,C)["actual_residual_only_as_soft_prior"]
    raw=table.copy(deep=True);raw.loc[5,"value"]+=.82
    more=table_dataset(raw,crs="EPSG:4326").assign_attrs(attrs)
    other=coarse.copy(deep=True);other[v].values[1,0]+=.77
    za=run(swap(c,model,more),graph(a,b)).data.dataset
    zb=run(replace(c,parameters={**c.parameters,"coarse_reference":other}),graph(a,b)).data.dataset
    da=float(abs(za[v]-out[v]).max());db=float(abs(zb[v]-out[v]).max())
    assert min(da,db)>.34
    error=checked_area(out,coarse,v);assert error<1e-7
    for bad in (coarse.assign_attrs(source_id=attrs["source_id"].upper()),coarse.assign_attrs(partition="holdout"),
                coarse.assign_coords(time=coarse.time+np.timedelta64(17,"m")),coarse.assign_attrs(source_role="model_estimate")):
        with pytest.raises(DAGError):run(replace(c,parameters={**c.parameters,"coarse_reference":bad}),graph(a,b))
    with pytest.raises(DAGError,match="support"):
        run(swap(c,actual),graph((b[0],b[1],["source:0"],{})))
    netcdf(out,v)
    with xr.open_dataset(BytesIO(artifact(out,"residual-area.nc",v)[0][1])) as reopened:
        assert checked_area(reopened,coarse,v)<1e-7
    log("05-042",variant=variant,A_station_only_K=da,B_area_only_K=db,measured_area_error_K=error,netcdf=True)


@pytest.mark.parametrize(("row","method"),[("05-043",N),("05-063",IDW)])
@pytest.mark.parametrize("variant",[0,1])
def test_fixed_raster_error_archives_calibrated_on_output_not_input(row,method,variant):
    if method==N:
        from test_remediation50_cycle002_spatial import particulate
        raw=particulate();v="pm25"
        raw=raw.assign_attrs(source_id="original scoped airborne particulate model",source_role="model_estimate")
        raw[v].attrs.update(source_role="model_estimate",physical_definition="hourly dry fine particle mass concentration")
        y,x=raw.lat.values,raw.lon.values
        target=xr.Dataset(coords=dict(lat=y,lon=x),attrs=dict(crs="EPSG:4326",source_id="native explicit target"))
        params=dict(target_grid=target)
        c=AlgorithmContext((EcoDataBundle(raw),),v,"continuous",tuple(y),tuple(x),
                           parameters=params,model_constraints={"unit":"ug/m3","nonnegative":True})
    else:
        c,raw,_,target=spatial_case(IDW);v=c.variable
        y,x=target.lat.values,target.lon.values
    age=np.timedelta64(41*variant,"D")
    raw=raw.assign_coords(time=raw.time+age).copy(deep=True)
    raw.time.attrs.update(bounds="time_bounds",time_basis="UTC")
    raw.time_bounds.values[:]+=age
    a=("actual_first_raster",method,["source:0"],{})
    b=("actual_weighted",W,[a[0],"source:1"],{})
    si,sj=np.indices(raw[v].shape)
    yi,xi=np.meshgrid((y-raw.lat.values[0])/.25,(x-raw.lon.values[0])/.25,indexing="ij")
    if method==N:
        physical=np.maximum(.2+.21*si+.17*sj+.014*si*sj,.1)
        truth=physical
    else:
        physical=280.1+.18*si+.26*sj+.017*si*sj
        truth=280.1+.18*yi+.26*xi+.017*yi*xi
    raw[v].values[:]=physical+np.random.default_rng(77401+variant).normal(0,.41,physical.shape)
    if method==N:
        raw[v].values[0,0]=-1.03
    c=swap(c,raw)
    solo=run(c,graph(a)).data.dataset
    if method==N:
        assert (raw[v]<0).any() and (solo[v]>=0).all()
        np.testing.assert_allclose(solo[v],np.maximum(raw[v],0),atol=1e-12,rtol=0)
    early=[];other_error=[]
    for k in range(12):
        delta=np.timedelta64(320+k*9,"D")
        earlier=raw.copy(deep=True).assign_coords(time=raw.time-delta)
        earlier.time.attrs.update(raw.time.attrs)
        earlier.time_bounds.values[:]-=delta
        earlier[v].values[:]=physical+np.random.default_rng(108937+k+variant).normal(0,.56 if method==N else .35,physical.shape)
        actual=run(swap(c,earlier),graph(a)).data.dataset
        early.append(actual[v].values-truth)
        other_error.append(np.random.default_rng(859419+k+variant).normal(0,.33,truth.shape))
    s,t=(np.std(x,axis=0,ddof=1) for x in (early,other_error))
    assert min(s.min(),t.min())>.02
    peer=modeled_peer(solo,v,truth+np.random.default_rng(88933+variant).normal(0,t),sigma=t)
    if method==N:peer[v].values[:]=np.maximum(.03,peer[v].values)
    side=controlled_sigma(solo,v,s,source_id=raw.attrs["source_id"],producer=method,
                          calibration_end=str(np.datetime_as_string(raw.time.values-np.timedelta64(319,"D"))))
    c=replace(swap(c,raw,peer),parameters={**c.parameters,"workflow_uncertainty_candidates":(side,)})
    flow=graph(a,b)
    out=run(c,flow).data.dataset
    np.testing.assert_allclose(out[v],(solo[v]*s**-2+peer[v]*t**-2)/(s**-2+t**-2),atol=1e-10,rtol=0)
    q=raw.copy(deep=True);q[v].values[2:5,2:5]+=.88
    p=peer.copy(deep=True);p[v].values[1,1]+=.76
    da=float(abs(run(swap(c,q,peer),flow).data.dataset[v]-out[v]).max())
    db=float(abs(run(swap(c,raw,p),flow).data.dataset[v]-out[v]).max())
    assert min(da,db)>.035
    for bad,why in [(side.assign_attrs(partition="holdout"),"Held-out"),(side.assign_attrs(calibration_end="2044-01-01"),"precede"),
                    (side.assign_coords(lat=side.lat+.019),"coordinate labels"),(None,"Missing evidenced|缺少")]:
        opts={**c.parameters,"workflow_uncertainty_candidates":(bad,) if bad is not None else ()}
        with pytest.raises(DAGError,match=why):run(replace(c,parameters=opts),flow)
    netcdf(out,v)
    log(row,variant=variant,A_only=da,B_only=db,unit=out[v].attrs["units"],earlier_actual_error_runs=12,netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
def test_05_073_completed_xclim_month_means_fit_only_earlier_calendar_errors(variant):
    from test_batch053_monthly_xclim_detail_native_area import cases,VAR
    from test_batch035_median_gp_quality_time import known_day

    c,d,_,_,_,a,_=cases();v=VAR
    a=(a[0],a[1],["source:0"],a[3])
    geometry=d[[v,"lat_bounds","lon_bounds"]].isel(time=0,drop=True)
    lat,lon=np.indices(geometry[v].shape)
    def fixture(start,end,rng):
        days=pd.date_range(start,end,inclusive="left",freq="D")
        ds=bounded(known_day(start,len(days))).assign_attrs({**d.attrs,"source_role":"model_estimate"})
        ds[v].attrs.update({**d[v].attrs,"source_role":"model_estimate"})
        groups=days.to_period("M")
        distinct=groups.unique()
        idx=distinct.get_indexer(groups)[:,None,None]
        T=278.8+.13*lat+.19*lon+.071*lat*lon
        raw_truth=T+.02*np.sin(np.arange(len(days))[:,None,None]/7)
        ds[v].values[:]=raw_truth+rng.normal(0,.25,(len(distinct),*T.shape))[idx[:,0,0]]+rng.normal(0,.10,raw_truth.shape)
        truth=xr.DataArray(raw_truth,dims=ds[v].dims,coords=ds[v].coords).resample(time="MS").mean()
        return ds,truth
    older,prior=fixture("2021-01-01","2022-01-01",np.random.default_rng(707819+variant))
    raw,true=fixture("2024-02-01" if not variant else "2025-10-01","2024-05-01" if not variant else "2026-01-01",
                     np.random.default_rng(60387+variant))
    assert older.time_bounds.values[-1,1]<raw.time.values[0]
    c=replace(swap(c,raw),parameters={})
    earlier=run(swap(c,older),graph(a)).data.dataset
    sa=np.std(earlier[v].values-prior.values,axis=0,ddof=1)
    sb=np.std(np.random.default_rng(765355+variant).normal(0,.36,(12,*sa.shape)),axis=0,ddof=1)
    assert min(sa.min(),sb.min())>.03
    exact=run(c,graph(a));d=exact.data.dataset
    np.testing.assert_allclose(d[v],raw[v].resample(time="MS").mean(),atol=1e-10,rtol=0)
    side=controlled_sigma(d,v,sa,source_id=raw.attrs["source_id"],producer=X,calibration_end="2022-01-01")
    if CHECK_NEW_GUARDS:
        key=backend_report(exact,X)["uncertainty_recipe_fingerprint"]
        side.attrs.update(uncertainty_recipe_fingerprint=key,
                          calibration_reference_source_id="independent earlier monthly area thermometer",
                          calibration_reference_role="measured")
    p=modeled_peer(d,v,true.values+np.random.default_rng(65831+variant).normal(0,sb,d[v].shape),sigma=sb)
    c=replace(swap(c,raw,p),parameters={"workflow_uncertainty_candidates":(side,)})
    b=("numeric_complete_month_weighting",W,[a[0],"source:1"],{})
    full=graph(a,b)
    out=run(c,full).data.dataset
    np.testing.assert_allclose(out[v],(d[v]*sa**-2+p[v]*sb**-2)/(sa**-2+sb**-2),atol=1e-10,rtol=0)
    plus=raw.copy(deep=True);plus[v].values[:12,1,2]+=.96
    pp=p.copy(deep=True);pp[v].values[0,1,2]+=1.27
    da=float(abs(run(swap(c,plus,p),full).data.dataset[v]-out[v]).max())
    # Reuse the actual live A artifact for the B-only controls. This fixes
    # its already executed monthly calculation rather than re-launching
    # xclim for pure B-side changes.
    from ecodata.algorithms.platform_search import platform_registry
    registry=platform_registry()
    target=registry.get(W)
    # The high-level graph export omits internal history. Obtain the
    # actual plugin bundle (not a reconstructed/faked recipe receipt).
    live=registry.get(X).run(replace(swap(c,raw),parameters=a[3])).data
    xr.testing.assert_identical(live.dataset[v],d[v])
    def only_b(peer,archive=side):
        local=replace(c,sources=(live,EcoDataBundle(peer)),
                      parameters={"workflow_uncertainty_candidates":(archive,),
                                  "_workflow_weighted_parent_algorithms":(X,"raw")})
        check=target.compatibility(local)
        if not check.eligible:
            raise DAGError("; ".join(check.reasons))
        return target.run(local).data.dataset
    db=float(abs(only_b(pp)[v]-out[v]).max())
    assert min(da,db)>.07
    wrong=p.copy(deep=True);wrong["time_bounds"].values[0,1]-=np.timedelta64(1,"D")
    with pytest.raises(DAGError,match="matching interval"):
        only_b(wrong)
    for bad,why in [(side.assign_attrs(partition="holdout"),"Held-out"),
                   (side.assign_attrs(calibration_end="2046-03-01"),"precede")]:
        with pytest.raises(DAGError,match=why):
            only_b(p,bad)
    if CHECK_NEW_GUARDS:
        for bad,why in [(side.assign_attrs(uncertainty_recipe_fingerprint="wrong monthly recipe"),"recipe fingerprint"),
                       (side.assign_attrs(calibration_reference_source_id=raw.attrs["source_id"].upper()),"distinct earlier measured")]:
            with pytest.raises(DAGError,match=why):
                only_b(p,bad)
        with pytest.raises(DAGError,match="distinct original modeled"):
            only_b(p.assign_attrs(partition="holdout"))
    netcdf(out,v)
    np.testing.assert_array_equal(out.time_bounds,d.time_bounds)
    log("05-073",variant=variant,A_only_K=da,B_only_K=db,actual_month_days=d.contributing_sample_count.values[:,0,0].tolist(),
        earlier_complete_months=len(earlier.time),netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
def test_05_100_real_calibration_IDW_only_geometry_same_UTC(variant):
    from test_batch043_native_nearest_edk import fixture
    c,d,obs,_=fixture();v=c.variable
    t=np.datetime64("2025-06-15T12:20")+np.timedelta64(23*variant,"D")
    d=d.isel(time=slice(1,2)).assign_coords(time=[t])
    d.time.attrs.update(time_basis="UTC",timezone="UTC")
    c=replace(swap(c,d),target_lat=None,target_lon=None,auxiliaries=(),
              model_constraints={"unit":"K"})
    h=72
    earlier=pd.date_range("2024-04-01T12:20",periods=h)
    i=np.arange(h)[:,None,None]
    pp=d[v].values[0]+.02*i+.31*np.sin(i/9)
    aa=pp+1.79+.11*np.cos(i/8)
    hist=xr.DataArray(pp,dims=d[v].dims,coords=dict(time=earlier,lat=d.lat,lon=d.lon),
                      attrs=dict(d[v].attrs,source_id=d.attrs["source_id"],split="train"))
    ref=xr.DataArray(aa,dims=d[v].dims,coords=hist.coords,attrs=dict(hist.attrs,
            source_id="earlier independently measured area-support evaluation",source_role="measured"))
    assert hist.time.values[-1]<d.time.values[0]
    c=replace(c,parameters=dict(historical_simulation=hist,training_reference=ref,
                calibration_source_id=d.attrs["source_id"],adjustment_kind="+",
                observation_crs="EPSG:4326",observation_time_basis="UTC"))
    obs=obs.assign(time=pd.Timestamp(t),split=[*["train"]*(len(obs)-1),"test"])
    c=replace(c,observations=obs)
    a=("genuine_earlier_scaling","bias.xsdba_scaling",["source:0"],{})
    b=("actual_station_IDW","fusion.idw",[a[0]],{})
    start=run(c,graph(a)).data.dataset
    r=run(c,graph(a,b));out=r.data.dataset
    changed=d.copy(deep=True);changed[v].values[:]+=1.65+.34*np.cos(np.indices(changed[v].shape).sum(0))
    newer=run(swap(c,changed),graph(a)).data.dataset
    da=float(abs(newer[v]-start[v]).max());assert da>1.95
    match=run(swap(c,changed),graph(a,b)).data.dataset
    np.testing.assert_array_equal(match[v],out[v])
    alter=obs.copy(deep=True);alter.loc[alter.split.eq("train"),"value"]+=1.42
    delta=run(replace(c,observations=alter),graph(a,b)).data.dataset[v]-out[v]
    np.testing.assert_allclose(delta,1.42,atol=1e-9,rtol=0)
    alter=obs.copy(deep=True);alter.loc[alter.split.eq("test"),"value"]+=45.6
    np.testing.assert_array_equal(run(replace(c,observations=alter),graph(a,b)).data.dataset[v],out[v])
    altered=start.assign_coords(lon=start.lon+.026)
    geo=run(swap(c,altered),graph((b[0],b[1],["source:0"],{}))).data.dataset
    dx=float(abs(geo[v].values-out[v].values).max())
    assert dx>.02 and not np.array_equal(geo.lon,out.lon) and "time" not in out[v].coords
    with pytest.raises(DAGError,match="epoch differ"):
        run(replace(c,observations=obs.assign(time=obs.time+pd.Timedelta(minutes=17))),graph(a,b))
    with pytest.raises((DAGError,ValueError),match="observations|观测"):
        run(replace(c,observations=None),graph(a,b))
    netcdf(out,v);netcdf(start,v)
    log("05-100",variant=variant,A_numeric_change_K=da,B_after_A_only_K=0.,B_measured_only_K=1.42,
        B_geometry_effect_K=dx,earlier_pairs=h,application_UTC=str(t),unused_holdout=True,
        output_clock_is_not_a_dated_IDW_field=True,netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
def test_05_078_fixed_primary_needs_independent_earlier_total_error_and_third_source(variant):
    from test_batch043_native_nearest_edk import fixture
    c,src,_,_=fixture()
    v=c.variable
    src=src.isel(time=1,drop=False)
    src=src.assign_coords(time=src.time+np.timedelta64(30*variant,"D"))
    src.time.attrs.update(time_basis="UTC")
    src.attrs.update(source_id="primary native model before declared weighting",source_role="forecast")
    src[v].attrs.update(spatial_semantics="grid_estimate",source_role="forecast",time_basis="UTC")
    i,j=np.indices(src[v].shape)
    truth=283.+.12*i+.21*j+.035*i*j
    src[v].values[:]=truth+.31*np.sin(.62*i+.89*j)
    p=modeled_peer(src,v,truth+.35*np.cos(.52*i-.68*j),"second native raw model before declared weighting")
    a=("live_policy_mix",M,["source:0","source:1"],dict(primary_index=0,primary_share=.72))
    b=("third_raw_model_fusion",W,[a[0],"source:2"],{})
    c=replace(swap(c,src,p),observations=None,parameters={},target_lat=None,target_lon=None)
    r=run(c,graph(a));A=r.data.dataset
    np.testing.assert_allclose(A[v],.72*src[v]+.28*p[v],atol=1e-10,rtol=0)
    errors_a=[];errors_b=[];sigkeys=set()
    for k in range(12):
        age=np.timedelta64(400+k*11,"D")
        older=[]
        for i0,model in enumerate((src,p)):
            old=model.copy(deep=True).assign_coords(time=model.time-age)
            old.time.attrs.update(model.time.attrs)
            old[v].values[:]=truth+np.random.default_rng(276192+k+variant+8312*i0).normal(0,.38+i0*.11,truth.shape)
            older.append(old)
        rr=run(swap(c,*older),graph(a))
        sigkeys.add(backend_report(rr,M).get("uncertainty_recipe_fingerprint"))
        errors_a.append(rr.data.dataset[v].values-truth)
        errors_b.append(np.random.default_rng(420019+k+variant).normal(0,.41,truth.shape))
    da_sigma,db_sigma=(np.std(x,axis=0,ddof=1) for x in (errors_a,errors_b))
    key=backend_report(r,M).get("uncertainty_recipe_fingerprint")
    assert sigkeys=={key}
    side=controlled_sigma(A,v,da_sigma,source_id=src.attrs["source_id"],producer=M,
                           calibration_end=str(np.datetime_as_string(src.time.values-np.timedelta64(399,"D"))))
    side.attrs.update(uncertainty_recipe_fingerprint=key,calibration_reference_source_id="earlier separately measured centre instrument",
                      calibration_reference_role="measured")
    peer=modeled_peer(A,v,truth+.16*np.sin(.3*i*j)+np.random.default_rng(87059+variant).normal(0,db_sigma),
                      "third independent native raw model after primary mix",sigma=db_sigma)
    c=replace(swap(c,src,p,peer),parameters={"workflow_uncertainty_candidates":(side,)})
    all_nodes=graph(a,b)
    result=run(c,all_nodes).data.dataset
    np.testing.assert_allclose(result[v],(A[v]/da_sigma**2+peer[v]/db_sigma**2)/(da_sigma**-2+db_sigma**-2),atol=1e-10,rtol=0)
    q=src.copy(deep=True);q[v].values[2:4,2:4]+=.93
    u=peer.copy(deep=True);u[v].values[2,1]+=.87
    xa=float(abs(run(swap(c,q,p,peer),all_nodes).data.dataset[v]-result[v]).max())
    xb=float(abs(run(swap(c,src,p,u),all_nodes).data.dataset[v]-result[v]).max())
    assert min(xa,xb)>.04
    if CHECK_NEW_GUARDS:
        for bad in (peer.assign_attrs(source_id=p.attrs["source_id"].upper()),
                    peer.assign_attrs(partition="holdout"),peer.assign_attrs(source_role="measured")):
            with pytest.raises(DAGError,match="distinct original modeled"):
                run(swap(c,src,p,bad),all_nodes)
        bad_share=(a[0],a[1],a[2],{**a[3],"primary_share":.66})
        with pytest.raises(DAGError,match="recipe fingerprint"):
            run(c,graph(bad_share,b))
        bad_ref=side.assign_attrs(calibration_reference_source_id=p.attrs["source_id"].upper())
        with pytest.raises(DAGError,match="distinct earlier measured"):
            run(replace(c,parameters={"workflow_uncertainty_candidates":(bad_ref,)}),all_nodes)
        with pytest.raises(DAGError,match="actual live numerical recipe"):
            run(swap(c,A,peer),graph((b[0],b[1],["source:0","source:1"],{})))
        assert "calibrated_native_fusion_product" not in result.attrs
    netcdf(result,v)
    log("05-078",variant=variant,A_only_K=xa,B_only_K=xb,earlier_same_recipe_runs=12,
        alias_held_weights_and_detached_guard=CHECK_NEW_GUARDS,netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
def test_05_083_measured_Ordinary_and_independent_total_earlier_output_errors(variant):
    from test_batch043_native_nearest_edk import fixture
    c,raw,obs,_=fixture();v=c.variable
    t=raw.time.values[1]+np.timedelta64(31*variant,"D")
    raw=raw.isel(time=1).assign_coords(time=t)
    raw.time.attrs.update(time_basis="UTC")
    raw.attrs.update(source_id="approved separate ordinary grid geometry")
    raw[v].attrs.update(temporal_semantics="instantaneous",time_basis="UTC",spatial_semantics="point_estimate",
                        physical_definition="instantaneous dry-bulb surface air temperature at defined points")
    obs=obs.assign(time=pd.Timestamp(t))
    y,x=np.asarray(c.target_lat),np.asarray(c.target_lon)
    target=xr.Dataset(coords=dict(lat=y,lon=x),attrs=dict(crs="EPSG:4326",source_id="independent Ordinary prediction locations"))
    c=replace(swap(c,raw),observations=obs,parameters={"observation_crs":"EPSG:4326","target_grid":target})
    a=("raw_measured_PyKrige",OK,["source:0"],{"variogram_model":"linear"})
    b=("exact_point_estimate_weight",W,[a[0],"source:1"],{})
    def truth(y,x):
        i=y-float(raw.lat.min())
        j=x-float(raw.lon.min())
        return 281.8+1.43*i+1.18*j+1.96*i*j+.16*np.sin(12.7*i+3.1*j)
    yi,xi=np.meshgrid(y,x,indexing="ij")
    refs=truth(yi,xi)
    stations=truth(obs.latitude.to_numpy(),obs.longitude.to_numpy())
    obs["value"]=stations+np.random.default_rng(62367+variant).normal(0,.16,len(stations))
    A=run(c,graph(a)).data.dataset
    errors_a=[];errors_b=[]
    for k in range(12):
        earlier=t-np.timedelta64(450+k*12,"D")
        prev=raw.assign_coords(time=earlier);prev.time.attrs.update(raw.time.attrs)
        old=obs.assign(time=pd.Timestamp(earlier),value=stations+np.random.default_rng(27703+k+variant).normal(0,.21,len(stations)))
        p=run(replace(swap(c,prev),observations=old),graph(a)).data.dataset
        errors_a.append(p[v].values-refs)
        errors_b.append(np.random.default_rng(51913+k+variant).normal(0,.38,refs.shape))
    sa,sb=(np.std(x,axis=0,ddof=1) for x in (errors_a,errors_b))
    assert min(sa.min(),sb.min())>.015 and "kriging_variance" in A
    side=controlled_sigma(A,v,sa,source_id=raw.attrs["source_id"],producer=OK,
                           calibration_end=str(np.datetime_as_string(t-np.timedelta64(449,"D"))))
    peer=modeled_peer(A,v,refs+np.random.default_rng(150271+variant).normal(0,sb),sigma=sb)
    c=replace(swap(c,raw,peer),parameters={**c.parameters,"workflow_uncertainty_candidates":(side,)})
    full=graph(a,b)
    z=run(c,full).data.dataset
    np.testing.assert_allclose(z[v],(A[v]/sa**2+peer[v]/sb**2)/(sa**-2+sb**-2),atol=1e-10,rtol=0)
    q=obs.copy(deep=True);q.loc[6,"value"]+=.92
    p=peer.copy(deep=True);p[v].values[1,1]+=1.75
    da=float(abs(run(replace(c,observations=q),full).data.dataset[v]-z[v]).max())
    db=float(abs(run(swap(c,raw,p),full).data.dataset[v]-z[v]).max())
    assert min(da,db)>.025
    missing=replace(c,parameters={**c.parameters,"workflow_uncertainty_candidates":()})
    with pytest.raises(DAGError,match="Missing evidenced|缺少"):
        run(missing,full)
    failed=p.assign_coords(time=p.time+np.timedelta64(17,"m"))
    with pytest.raises(DAGError,match="coordinate labels"):
        run(swap(c,raw,failed),full)
    if CHECK_NEW_GUARDS:
        for bad in (obs.assign(time=obs.time+pd.Timedelta(minutes=17)),
                    obs.assign(source_role="forecast"),obs.assign(partition="holdout")):
            with pytest.raises(ValueError,match="original measured QC-only stations"):
                run(replace(c,observations=bad),full)
        with pytest.raises(ValueError,match="distinct original modeled"):
            run(swap(c,raw,peer.assign_attrs(source_id=obs.attrs["source_id"].upper())),full)
    netcdf(z,v)
    log("05-083",variant=variant,A_station_only_K=da,B_model_only_K=db,earlier_PyKrige_runs=12,
        kriging_variance_not_used_as_total_error=True,netcdf=True)
