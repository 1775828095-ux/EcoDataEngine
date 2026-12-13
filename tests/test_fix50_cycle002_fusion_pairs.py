"""Scope the real second-cycle repairs with complete small scientific cases."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.raster_reconstruction_task import grid_edges,overlap_weights
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report

Q="downscale.qp"
E="fusion.kriging_edk"
W="fusion.uncertainty_weighted"
M="fusion.primary_weighted_mean"
C="raster_task.coarse_consistency"
N="raster_task.nonnegative"

def log(row,**extra):print(json.dumps(dict(original_id=row,**extra),ensure_ascii=False))

def swap(c,*rows):return replace(c,sources=tuple(EcoDataBundle(d) for d in rows))

def test_02_090_same_utc_independent_coarse_and_measured_stations_keep_a_soft_edk_prior():
    from test_batch058_original_edk_to_joint_native import setup
    from test_batch053_monthly_xclim_detail_native_area import bounded

    context,raw,a_obs,b_obs=setup()
    c=context(a_obs,b_obs);v=c.variable
    y=np.asarray(raw.lat);x=np.asarray(raw.lon)
    assert len(y)%2==0 and len(x)%2==0
    yy=y.reshape(-1,2).mean(axis=1); xx=x.reshape(-1,2).mean(axis=1)
    j,k=np.indices((len(yy),len(xx)))
    field_attrs={**raw[v].attrs,"spatial_semantics":"cell_mean","source_role":"measured",
                 "physical_definition":"actual instantaneous mean of each coarse footprint"}
    coarse=bounded(xr.Dataset({v:(("lat","lon"),8.45+.51*j+.37*k+.04*j*k,field_attrs)},
                   coords=dict(lat=yy,lon=xx,time=raw.time),attrs=dict(crs="EPSG:4326",time_basis="UTC",
                   source_id="independent actual area sensor",source_role="measured")))
    target=bounded(xr.Dataset(coords=dict(lat=y,lon=x),attrs=dict(crs="EPSG:4326",source_id="approved fine target bounds")))
    p={k:h for k,h in c.parameters.items() if k not in {"rf_joint_independent_station_observations",
          "rf_joint_independent_weather","feature_groups"}}
    p.update(coarse_reference=coarse,target_grid=target,qp_independent_station_observations=b_obs,
             alpha=14.,beta=2.5,gamma=.4)
    c=replace(c,parameters=p)
    a=("native_edk",E,["source:0"],{})
    b=("area_QP",Q,[a[0]],{})
    flow=graph(a,b)
    full=run(c,flow);out=full.data.dataset
    fit=backend_report(full,Q)
    assert fit["actual_EDK_used_only_as_soft_QP_prior"] and fit["independent_measured_coarse_area"]
    l=overlap_weights(grid_edges(target,"lat"),grid_edges(coarse,"lat"),True)
    w=overlap_weights(grid_edges(target,"lon"),grid_edges(coarse,"lon"))
    area=lambda d:l@d[v].values.squeeze()@w.toarray().T
    np.testing.assert_allclose(area(out),coarse[v],rtol=0,atol=1e-7)
    moved_a=a_obs.copy(deep=True);moved_a.loc[moved_a.index[3:11],"value"]+=.91
    moved_b=b_obs.copy(deep=True);moved_b.loc[moved_b.index[4:8],"value"]+=.87
    aa=run(replace(c,observations=moved_a),flow).data.dataset
    bb=run(replace(c,parameters={**p,"qp_independent_station_observations":moved_b}),flow).data.dataset
    d1=float(abs(aa[v]-out[v]).max());d2=float(abs(bb[v]-out[v]).max())
    assert min(d1,d2)>.01
    for z in (aa,bb):np.testing.assert_allclose(area(z),coarse[v],rtol=0,atol=1e-7)
    for bad in (coarse.assign_attrs(source_role="model_estimate"),coarse.assign_attrs(partition="holdout"),
                coarse.assign_coords(time=coarse.time+np.timedelta64(21,"m"))):
        with pytest.raises(DAGError,match="independent true same-UTC measured"):
            run(replace(c,parameters={**p,"coarse_reference":bad}),flow)
    dup=b_obs.copy(deep=True);dup.loc[dup.index[0],"station_id"]=a_obs.station_id.iloc[0]
    with pytest.raises(DAGError,match="disjoint"):
        run(replace(c,parameters={**p,"qp_independent_station_observations":dup}),flow)
    assert "uncertainty" not in out
    netcdf(out,v)
    log("02-090",only_A=d1,only_B=d2,area_error=float(abs(area(out)-coarse[v]).max()),
        original_measured_area_only=True,negative=["model or held area","wrong UTC","reused station"],netcdf=True)


def _aod_scene():
    from test_batch015_coarse_consistency_exact_interval import fixture
    from test_batch053_monthly_xclim_detail_native_area import bounded

    d,r,c,_=fixture(1);v=c.variable
    d=bounded(d.isel(time=0).assign_attrs(source_role="model_estimate"))
    r=bounded(r.assign_attrs(source_role="measured"))
    r.time_bounds.values[:]=d.time_bounds.values
    d[v].attrs.update(source_role="model_estimate")
    r[v].attrs.update(source_role="measured")
    return replace(swap(c,d),parameters={"coarse_reference":r}),d,r


@pytest.mark.parametrize(("row","stat"),[("02-088","max"),("03-018","min")])
def test_like_regional_extrema_fuse_only_on_the_same_real_estimand_support(row,stat):
    c,raw,ref=_aod_scene();v=c.variable
    target=xr.Dataset(coords=dict(lat=ref.lat.values,lon=ref.lon.values),attrs=dict(crs="EPSG:4326"))
    peer=raw.copy(deep=True).assign_attrs(source_id="distinct model estimates on same original fine footprint")
    k,j=np.indices(raw[v].shape)
    peer[v].values[:]=.31+.017*k+.022*j+.002*k*j
    p={"target_grid":target}
    c=replace(swap(c,raw,peer),target_lat=tuple(ref.lat.values),target_lon=tuple(ref.lon.values),parameters=p)
    a=("actual_"+stat,"spatial.xarray_"+stat,["source:0"],{})
    other=("same_physical_"+stat,"spatial.xarray_"+stat,["source:1"],{})
    b=("matched_extrema",M,[a[0],other[0]],dict(primary_index=0,primary_share=.71))
    full=graph(a,other,b)
    f=run(c,full).data.dataset
    oracle=lambda z:getattr(z[v].values.reshape(2,2,2,2),stat)(axis=(1,3))
    np.testing.assert_allclose(f[v],.71*oracle(raw)+.29*oracle(peer),rtol=0,atol=1e-12)
    assert f[v].attrs["spatial_semantics"]=="cell_"+stat and f[v].attrs["spatial_statistic"]==stat
    altered=raw.copy(deep=True); altered[v].values[:2,:2]+=.12
    alternate=peer.copy(deep=True); alternate[v].values[2:,2:]+=.099
    da=float(abs(run(swap(c,altered,peer),full).data.dataset[v]-f[v]).max())
    db=float(abs(run(swap(c,raw,alternate),full).data.dataset[v]-f[v]).max())
    assert da==pytest.approx(.71*.12) and db==pytest.approx(.29*.099)
    wrong=(other[0],"spatial.xarray_"+("min" if stat=="max" else "max"),other[2],{})
    with pytest.raises(DAGError,match="semantics"):
        run(c,graph(a,wrong,b))
    with pytest.raises(DAGError,match="scalar time"):
        run(swap(c,raw,peer.assign_coords(time=peer.time+np.timedelta64(13,"m"))),full)
    netcdf(f,v)
    log(row,stat=stat,A_only=da,B_only=db,negative=["opposite statistic","different scalar UTC"],netcdf=True)


def test_03_022_clipped_original_true_cells_still_use_independent_coarse_in_B():
    c,raw,coarse=_aod_scene();v=c.variable
    raw[v].values[0,0]=-.034
    a=("nonnegative",N,["source:0"],{})
    b=("actual_coarse_model",C,[a[0]],{})
    flow=graph(a,b);c=swap(c,raw)
    out=run(c,flow).data.dataset
    l=overlap_weights(grid_edges(raw,"lat"),grid_edges(coarse,"lat"),True)
    w=overlap_weights(grid_edges(raw,"lon"),grid_edges(coarse,"lon"))
    area=lambda d:l@d[v].values@w.toarray().T
    np.testing.assert_allclose(area(out),coarse[v],rtol=0,atol=1e-8)
    before=run(c,graph(a)).data.dataset;assert before[v].values[0,0]==0.
    alt=raw.copy(deep=True);alt[v].values[0,0]=.071
    other=coarse.copy(deep=True);other[v].values[0,0]+=.063
    da=float(abs(run(swap(c,alt),flow).data.dataset[v]-out[v]).max())
    independent=run(replace(c,parameters={"coarse_reference":other}),flow).data.dataset
    db=float(abs(independent[v]-out[v]).max())
    assert min(da,db)>.03
    np.testing.assert_allclose(area(independent),other[v],rtol=0,atol=1e-8)
    centre=raw.copy(deep=True); centre[v].attrs["spatial_semantics"]="grid_estimate"
    with pytest.raises(DAGError,match="same declared.*support"):
        run(swap(c,centre),flow)
    with pytest.raises(DAGError,match="Locked scoring"):
        run(replace(c,parameters={"coarse_reference":other.assign_attrs(split="holdout")}),flow)
    netcdf(out,v)
    log("03-022",A_only=da,B_only=db,area_error=float(abs(area(out)-coarse[v]).max()),
        original_area_value_was_clipped=True,negative=["centre estimate","held coarse"],netcdf=True)


def test_02_091_live_area_mean_before_qp_proves_whole_actual_area_not_sample_mean():
    from test_batch053_monthly_xclim_detail_native_area import bounded
    from test_batch048_exact_background_rf_edk import inputs

    c,_,original_obs,_=inputs()
    v=c.variable
    # Piecewise-constant over each two-row latitude block. Arithmetic over
    # the source cells is exactly equal to a spherical mean for this fixture.
    y=np.linspace(31.1,32.5,8);x=np.linspace(110.1,111.5,8)
    y2=y.reshape(-1,2).mean(1);x2=x.reshape(-1,2).mean(1)
    j,k=np.indices((8,8))
    d=bounded(xr.Dataset({v:(("lat","lon"),8.1+.71*(j//2)+.18*k,
                    dict(c.sources[0].dataset[v].attrs,spatial_semantics="cell_mean",source_role="model_estimate"))},
                   coords=dict(lat=y,lon=x,time=c.sources[0].dataset.time),
                   attrs=dict(crs="EPSG:4326",time_basis="UTC",source_role="model_estimate",source_id="original zonal areal model")))
    coarse=bounded(xr.Dataset(coords=dict(lat=y2,lon=x2),attrs=dict(crs="EPSG:4326",source_id="certified modeled area aggregation geometry")))
    target=bounded(xr.Dataset(coords=dict(lat=y,lon=x),attrs=dict(crs="EPSG:4326",source_id="independently approved fine area geometry")))
    obs=original_obs.copy(deep=True)
    n=int(np.sqrt(len(obs))); iy,ix=np.indices((n,n))
    obs.latitude=np.linspace(y.min()+.03,y.max()-.04,n)[iy.ravel()]
    obs.longitude=np.linspace(x.min()+.04,x.max()-.03,n)[ix.ravel()]
    c=replace(swap(c,d),target_lat=tuple(y),target_lon=tuple(x),observations=obs,auxiliaries=(),
              parameters={"target_grid":coarse,"qp_area_target_grid":target})
    a=("actual_average","spatial.xarray_mean",["source:0"],{})
    b=("solve_area",Q,[a[0]],{})
    p=run(c,graph(a,b));out=p.data.dataset
    l=overlap_weights(grid_edges(target,"lat"),grid_edges(coarse,"lat"),True)
    w=overlap_weights(grid_edges(target,"lon"),grid_edges(coarse,"lon"))
    area=lambda f:l@f.values.squeeze()@w.toarray().T
    original_error=float(abs(area(out[v])-area(d[v])).max())
    assert original_error<1e-7, f"Actual spherical coarse error: {original_error}"
    assert backend_report(p,Q)["actual_modeled_coarse_mean_used"]
    alt=d.copy(deep=True);alt[v].values[:2,:2]+=.58
    other=run(swap(c,alt),graph(a,b)).data.dataset
    da=float((area(other[v])-area(out[v]))[0,0]);assert da==pytest.approx(.58,abs=1e-7)
    broken=d.copy(deep=True);broken[v].values[0,:2]+=.94
    with pytest.raises(DAGError,match="complete actual coarse cell means"):
        run(swap(c,broken),graph(a,b))
    bad=obs.copy(deep=True);bad.loc[bad.index[0],"time"]+=pd.Timedelta(minutes=17)
    with pytest.raises(DAGError,match="time|UTC"):
        run(replace(c,observations=bad),graph(a,b))
    netcdf(out,v)
    log("02-091",only_A_area_model=da,area_error=float(abs(area(out[v])-area(d[v])).max()),
        true_modeled_area_not_measured=True,negative=["unequal area arithmetic bias","wrong station UTC"],netcdf=True)


def test_03_042_original_cubic_values_soft_while_independent_real_area_is_hard():
    from test_batch053_monthly_xclim_detail_native_area import bounded
    from test_raster_interpolated_support import physical_source,V as VAR

    raw=physical_source("cell_mean")
    v=VAR
    raw=raw.assign_attrs(source_id="original modeled cells used by cubic")
    y=np.arange(31.25,33.,.5); x=np.arange(-105.75,-104.,.5)
    j,k=np.indices((2,2))
    dg=dict(raw[v].attrs,source_role="measured")
    coarse=bounded(xr.Dataset({v:(("lat","lon"),284+.82*j+.31*k,dg),"time_bounds":raw.time_bounds.variable},
        coords=dict(lat=y.reshape(2,2).mean(1),lon=x.reshape(2,2).mean(1),time=raw.time),
        attrs=dict(crs="EPSG:4326",time_basis="UTC",source_role="measured",source_id="separate actual retained coarse measurements")))
    fine=bounded(xr.Dataset(coords=dict(lat=y,lon=x),attrs=dict(crs="EPSG:4326",source_id="approved actual fine cell edges")))
    query=xr.Dataset(coords=dict(lat=y,lon=x),attrs=dict(crs="EPSG:4326",source_id="in-domain cubic query positions"))
    p={"target_grid":fine,"raster_cubic_target_grid":query,"coarse_reference":coarse}
    c=AlgorithmContext((EcoDataBundle(raw),),v,"continuous",tuple(y),tuple(x),parameters=p,
                       model_constraints={"unit":"K","nonnegative":True})
    a=("cubic_N","raster_task.spatial.xarray_cubic",["source:0"],{})
    b=("measured_area",C,[a[0]],{})
    prior=run(c,graph(a)).data.dataset
    assert prior[v].attrs["spatial_semantics"]=="grid_estimate"
    hit=run(c,graph(a,b));out=hit.data.dataset
    assert backend_report(hit,C)["actual_cubic_only_as_soft_prior"]
    l=overlap_weights(grid_edges(fine,"lat"),grid_edges(coarse,"lat"),True)
    w=overlap_weights(grid_edges(fine,"lon"),grid_edges(coarse,"lon"))
    area=lambda d:l@d[v].values@w.toarray().T
    np.testing.assert_allclose(area(out),coarse[v],rtol=0,atol=5e-8)
    assert float(abs(out[v]-prior[v]).max())>.05
    alt=raw.copy(deep=True);alt[v].values[2,2]+=.71
    indep=coarse.copy(deep=True);indep[v].values[0,0]+=.62
    other=run(swap(c,alt),graph(a,b)).data.dataset
    independent=run(replace(c,parameters={**p,"coarse_reference":indep}),graph(a,b)).data.dataset
    da=float(abs(other[v]-out[v]).max());db=float(abs(independent[v]-out[v]).max())
    assert min(da,db)>.05
    np.testing.assert_allclose(area(other),coarse[v],rtol=0,atol=5e-8)
    np.testing.assert_allclose(area(independent),indep[v],rtol=0,atol=5e-8)
    detached=replace(c,sources=(EcoDataBundle(prior),))
    with pytest.raises(DAGError,match="support"):
        run(detached,graph((b[0],b[1],["source:0"],{})))
    interval_conflict=coarse.copy(deep=True)
    interval_conflict[v].attrs["temporal_semantics"]="accumulation"
    for invalid in (coarse.assign_attrs(partition="holdout"),coarse.assign_attrs(source_id=raw.attrs["source_id"]),interval_conflict):
        with pytest.raises(DAGError):
            run(replace(c,parameters={**p,"coarse_reference":invalid}),graph(a,b))
    netcdf(out,v)
    log("03-042",only_A=da,only_B=db,area_error=float(abs(area(out)-coarse[v]).max()),
        actual_cubic_initial_model_not_observation=True,negative=["detached estimates","held coarse or duplicate input"],netcdf=True)


@pytest.mark.parametrize("row",["02-060","02-070","02-092"])
def test_complete_IDW_same_physics_routes_read_only_A_geometry(row):
    from test_batch032_idw_centre_not_qp_area import source,T
    from test_batch046_eqm_edk_independent_exact_utc import case

    c=source();v=c.variable
    model=c.sources[0].dataset.copy(deep=True)
    fixed=c.observations.copy(deep=True)
    b=("measured_idw","fusion.idw",["live"],{})
    if row=="02-060":
        fallback=model.copy(deep=True).assign_attrs(source_id="separate native fallback model")
        fallback[v].values[:]+=.53
        model[v].values[1,1]=np.nan
        a=("live","fusion.series_missing_fallback",["source:0","source:1"],{"primary_index":0})
        alternative=fallback.copy(deep=True);alternative[v].values[1,1]+=.89
        inputs=swap(c,model,fallback); changed=swap(c,model,alternative)
    elif row=="02-070":
        c,model,fixed,a,_=case();v=c.variable
        a=("live",a[1],a[2],a[3])
        alternative=model.copy(deep=True);alternative[v].values[...,3:6,2:5]+=.92
        inputs=c;changed=swap(c,alternative)
    else:
        model[v].values[1,1]=-.67
        a=("live","constraint.series_nonnegative",["source:0"],{})
        alternative=model.copy(deep=True);alternative[v].values[1,1]=1.91
        # The projection expects a named time axis with a real bounded interval.
        # A genuine instantaneous whole day not averaged is a timed native cube.
        model=model.expand_dims("time",axis=0);alternative=alternative.expand_dims("time",axis=0)
        for ds in (model,alternative):ds.time.attrs.update(timezone="UTC",time_basis="UTC")
        c=replace(c,model_constraints={"unit":"K","nonnegative":True},
                  parameters={**c.parameters,"nonnegative":True})
        inputs=swap(c,model);changed=swap(c,alternative)
    fa=run(inputs,graph(a)).data.dataset
    af=run(changed,graph(a)).data.dataset
    an=float(abs(af[v]-fa[v]).max());assert an>.2
    end=run(inputs,graph(a,b)).data.dataset
    again=run(changed,graph(a,b)).data.dataset
    np.testing.assert_array_equal(again[v],end[v])
    independent=fixed.copy(deep=True)
    independent.loc[independent.index[:5],"value"]+=1.21
    measured=run(replace(inputs,observations=independent),graph(a,b)).data.dataset
    db=float(abs(measured[v]-end[v]).max());assert db>.1
    # Independent alternative control: same real B geometry and station
    # measurements minus the entire numeric A path.
    raw=replace(inputs,sources=(EcoDataBundle(fa),))
    alone=run(raw,graph((b[0],b[1],["source:0"],{}))).data.dataset
    np.testing.assert_array_equal(alone[v],end[v])
    assert np.isfinite(end[v]).all()
    for d in (fa,end):netcdf(d,v)
    log(row,A_own_change=an,A_only_changes_B=0.,independent_measured_B_change=db,
        B_without_A_numeric_exact_match=True,same_variable=True,netcdf=True)


def test_03_043_actual_metpy_full_error_from_independent_earlier_same_recipe():
    from test_fix50_cycle001_fusion_pairs import controlled_sigma
    from test_batch027_affine_and_eqm_physical_routes import physical_grid,VAR

    raw=physical_grid("2025-08-18T12",1,instantaneous=True).isel(time=0,drop=False)
    v=VAR
    raw=raw.assign_attrs(source_role="model_estimate",source_id="native original temperature forecast for MetPy")
    raw[v].attrs["source_role"]="model_estimate"
    raw[v].attrs["physical_definition"]="original surface dry-bulb temperature in kelvin"
    y=np.linspace(float(raw.lat.min())+.03,float(raw.lat.max())-.04,4)
    x=np.linspace(float(raw.lon.min())+.05,float(raw.lon.max())-.06,4)
    target=xr.Dataset(coords=dict(lat=y,lon=x),attrs=dict(crs="EPSG:4326",source_id="independent local target centres"))
    c=AlgorithmContext((EcoDataBundle(raw),),v,"continuous",tuple(y),tuple(x),
                       parameters={"target_grid":target},model_constraints={"unit":"K"})
    a=("metpy_native","raster_task.station.metpy_linear",["source:0"],{})
    b=("weighted_native",W,[a[0],"source:1"],{})
    q=graph(a,b)
    a0=run(c,graph(a)).data.dataset
    # 20 earlier manual independent model-error draws passed through the
    # same actual MetPy kernel, against separately observed synthetic truth.
    t0=raw.time.values-np.timedelta64(400,"D")
    original=raw.assign_coords(time=t0);original.time.attrs.update(raw.time.attrs)
    L,X=np.meshgrid(x,y)
    truth=279.25+.7*(L-x[0])+.38*(X-y[0])
    L0,X0=np.meshgrid(raw.lon.values,raw.lat.values)
    truth_native=279.25+.7*(L0-x[0])+.38*(X0-y[0])
    j,k=np.indices(truth.shape); errors_a=[]; errors_b=[]
    for i in range(20):
        d=original.copy(deep=True)
        d[v].values[:]=truth_native+np.random.default_rng(26000+i).normal(0,.31,d[v].shape)
        z=run(swap(c,d),graph(a)).data.dataset
        errors_a.append(z[v].values-truth)
        errors_b.append(np.random.default_rng(50300+i).normal(0,.57+.013*j+.021*k,truth.shape))
    sa=np.std(errors_a,axis=0,ddof=1);sb=np.std(errors_b,axis=0,ddof=1)
    peer=a0.copy(deep=True).assign_attrs(source_role="model_estimate",source_id="separate temperature forecast")
    peer[v].values[:]=279.63+.21*j+.36*k+.056*j*k+np.random.default_rng(60343).normal(0,sb)
    peer["uncertainty"]=peer[v].copy(data=sb).assign_attrs(units="K",uncertainty_kind="standard_deviation",
                    uncertainty_for_variable=v)
    sig=controlled_sigma(a0,v,sa,source_id=raw.attrs["source_id"],producer=a[1],calibration_end=str(t0))
    c=replace(swap(c,raw,peer),parameters={**c.parameters,"workflow_uncertainty_candidates":(sig,)})
    out=run(c,q).data.dataset
    ideal=(a0[v]/sa**2+peer[v]/sb**2)/(sa**-2+sb**-2)
    np.testing.assert_allclose(out[v],ideal,rtol=0,atol=1e-10)
    m=raw.copy(deep=True);m[v].values[2:4,2:5]+=.89
    independent=peer.copy(deep=True);independent[v].values[3,1]+=.75
    da=float(abs(run(swap(c,m,peer),q).data.dataset[v]-out[v]).max())
    db=float(abs(run(swap(c,raw,independent),q).data.dataset[v]-out[v]).max())
    assert min(da,db)>.017
    for bad in (sig.assign_attrs(calibration_end="2030-01-01"),sig.assign_attrs(partition="holdout")):
        with pytest.raises(DAGError,match="Held-out|precede"):
            run(replace(c,parameters={**c.parameters,"workflow_uncertainty_candidates":(bad,)}),q)
    netcdf(out,v)
    log("03-043",A_only_K=da,B_only_K=db,earlier_independent_recipe_runs=20,
        uncertainty_not_manufactured=True,negative=["future error estimate","held uncertainty"],netcdf=True)
