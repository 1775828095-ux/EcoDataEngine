"""Eight exact release C6 directions on two complete physical scenarios each."""
import os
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
from test_fix50_cycle003_fusion_pairs import VARTEMP,base_grid,log,swap,spatial_case
from test_fix50_cycle005_fusion_pairs import modeled_peer,checked_area
from test_remediation50_cycle001_spatial import independent_idw

CHECK_NEW=os.environ.get("FUSION_C6_SEALED")!="1"
AFF="bias.station_affine"
C="raster_task.coarse_consistency"
E="fusion.kriging_edk"
IDW="raster_task.fusion.idw"
M="spatial.xarray_max"
MED="spatial.xarray_median"
MEAN="spatial.xarray_mean"
PTS="bridge.points_to_grid"
QP="downscale.qp"
REM="spatial.regrid.conservative"
W="fusion.uncertainty_weighted"


def cells_with_edges(y,x,var=None,values=None,field_attrs=None,*,identity,role=None,clock=None):
    attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id=identity)
    if role:attrs["source_role"]=role
    c=xr.Dataset(coords=dict(lat=(y[:-1]+y[1:])*.5,lon=(x[:-1]+x[1:])*.5),attrs=attrs)
    for ax,edges in zip(("lat","lon"),(y,x)):
        name=ax+"_bounds"
        c[name]=((ax,"bounds"),np.stack([edges[:-1],edges[1:]],axis=1))
        c[ax].attrs["bounds"]=name
    if clock is not None:
        c=c.assign_coords(time=clock)
    if var:
        c[var]=(("lat","lon") if np.ndim(values)==2 else ("time","lat","lon"),values,
                {**field_attrs,**({"source_role":role} if role else {})})
    return c


@pytest.mark.parametrize("variant",[0,1])
def test_06_022_verified_uniform_affine_area_and_independent_coarser_measured(variant):
    from test_remediation50_cycle003_spatial_affine import case
    c,raw,_,stations,_=case(REM,alt=bool(variant));v=c.variable
    g=raw.drop_vars(v).drop_vars("time").assign_attrs(source_id="independent approved native fine boundaries")
    yy,xx=np.indices((4,4))
    coarse=cells_with_edges(grid_edges(g,"lat")[::2],grid_edges(g,"lon")[::2],v,
            281.1+.17*yy+.09*xx+.052*yy*xx,raw[v].attrs,
            identity="original different measured coarse area instrument",role="measured",clock=raw.time)
    c=replace(c,target_lat=tuple(raw.lat.values),target_lon=tuple(raw.lon.values),
              parameters={**c.parameters,"target_grid":g,"coarse_reference":coarse},
              model_constraints={"unit":"K"})
    a=("live_affine_model_area",AFF,["source:0"],{})
    b=("coarse_independent_measured",C,[a[0]],{})
    aa=run(c,graph(a)).data.dataset
    assert aa[v].attrs["spatial_semantics"]=="cell_mean"
    assert aa[v].attrs["source_role"]=="model_estimate"
    result=run(c,graph(a,b));out=result.data.dataset
    sta=stations.copy(deep=True);sta.loc[2:4,"value"]+=.83
    dirty=coarse.copy(deep=True);dirty[v].values[1,1]+=.54
    da=float(abs(run(replace(c,parameters={**c.parameters,"calibration_observations":sta}),graph(a,b)).data.dataset[v]-out[v]).max())
    db=float(abs(run(replace(c,parameters={**c.parameters,"coarse_reference":dirty}),graph(a,b)).data.dataset[v]-out[v]).max())
    assert min(da,db)>.02
    error=checked_area(out,coarse,v);assert error<1e-7
    with pytest.raises(DAGError,match="UTC"):
        run(replace(c,parameters={**c.parameters,"coarse_reference":coarse.assign_coords(time=coarse.time+np.timedelta64(17,"m"))}),graph(a,b))
    with pytest.raises(DAGError,match="Locked"):
        run(replace(c,parameters={**c.parameters,"coarse_reference":coarse.assign_attrs(split="holdout")}),graph(a,b))
    if CHECK_NEW:
        with pytest.raises(DAGError,match="distinct approved"):
            run(replace(c,parameters={**c.parameters,"coarse_reference":coarse.assign_attrs(
                source_id=stations.attrs["source_id"].upper())}),graph(a,b))
        with pytest.raises(DAGError,match="live certified"):
            run(swap(c,aa),graph((b[0],C,["source:0"],{})))
    netcdf(out,v)
    log("06-022",variant=variant,A_station_fit_only_K=da,B_area_only_K=db,area_error_K=error,netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
def test_06_100_two_actual_lattices_MAX_then_IDW_estimates(variant):
    c,raw,a,target=spatial_case("spatial.xarray_min");v=c.variable
    a=(a[0],M,a[2],a[3])
    if variant:
        delta=np.timedelta64(43,"D")
        raw=raw.assign_coords(time=raw.time+delta).copy(deep=True)
        raw.time.attrs.update(time_basis="UTC",bounds="time_bounds")
        raw.time_bounds.values[:]+=delta
        raw[v].values[:]+=.19*np.sin(np.indices(raw[v].shape).sum(axis=0))
    yl=np.linspace(float(target.lat[0])+.11,float(target.lat[-1])-.13,3)
    xl=np.linspace(float(target.lon[0])+.07,float(target.lon[-1])-.14,4)
    second=xr.Dataset(coords=dict(lat=yl,lon=xl,time=raw.time),
           attrs=dict(crs="EPSG:4326",source_id="separately approved in-domain IDW destination",time_basis="UTC"))
    c=replace(swap(c,raw),parameters={**c.parameters,"raster_idw_target_grid":second})
    b=("idw_own_approved_target",IDW,[a[0]],{})
    cand=run(c,graph(a)).data.dataset
    assert cand[v].attrs["spatial_semantics"]=="cell_max"
    np.testing.assert_array_equal(cand[v],raw[v].values.reshape(4,2,4,2).max(axis=(1,3)))
    result=run(c,graph(a,b));out=result.data.dataset
    np.testing.assert_allclose(out[v],independent_idw(cand,(yl,xl),var=v),atol=1e-10,rtol=0)
    assert out[v].attrs["spatial_semantics"]=="grid_estimate"
    assert out[v].attrs["source_role"]=="model_estimate"
    assert backend_report(result,IDW)["used_modeled_centres_not_observations"]
    q=raw.copy(deep=True);q[v].values[2:4,2:4]+=1.55
    da=float(abs(run(swap(c,q),graph(a,b)).data.dataset[v]-out[v]).max())
    assert da>.15
    no={k:x for k,x in c.parameters.items() if k!="raster_idw_target_grid"}
    with pytest.raises(ValueError,match="no new information|already on target|不增加信息"):
        run(replace(c,parameters=no),graph(a,b))
    for bad in (second.assign_coords(time=second.time+np.timedelta64(17,"m")),second.assign_attrs(split="holdout")):
        with pytest.raises(DAGError):
            run(replace(c,parameters={**c.parameters,"raster_idw_target_grid":bad}),graph(a,b))
    netcdf(out,v)
    log("06-100",variant=variant,A_only_K=da,correct_MAX_sample_as_donor=True,independent_B_is_geometry_only=True,
        identical_lattice_is_not_new_processing=True,netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
def test_07_018_MAX_real_native_cells_and_same_recipe_prior_error(variant):
    c,raw,a,target=spatial_case("spatial.xarray_min");v=c.variable
    a=(a[0],M,a[2],a[3])
    if variant:
        age=np.timedelta64(17,"D")
        raw=raw.assign_coords(time=raw.time+age).copy(deep=True)
        raw.time.attrs.update(time_basis="UTC",bounds="time_bounds")
        raw.time_bounds.values[:]+=age
    u,vx=np.indices(raw[v].shape)
    T=278.1+.33*u+.18*vx+.041*u*vx+.21*np.sin(.4*u+.8*vx)
    actual=T.reshape(4,2,4,2).max(axis=(1,3))
    raw[v].values[:]=T+np.random.default_rng(31059+variant).normal(0,.32,T.shape)
    c=swap(c,raw)
    sole=run(c,graph(a)).data.dataset
    np.testing.assert_array_equal(sole[v],raw[v].values.reshape(4,2,4,2).max(axis=(1,3)))
    assert sole[v].attrs["spatial_semantics"]=="cell_max"
    errors=[];other=[]
    for k in range(12):
        age=np.timedelta64(410+k*12,"D")
        old=raw.copy(deep=True).assign_coords(time=raw.time-age)
        old.time.attrs.update(raw.time.attrs)
        old.time_bounds.values[:]-=age
        old[v].values[:]=T+np.random.default_rng(31269+k+variant).normal(0,.31,T.shape)
        errors.append(run(swap(c,old),graph(a)).data.dataset[v].values-actual)
        other.append(np.random.default_rng(72037+k+variant).normal(0,.35,actual.shape))
    sa,sb=(np.std(l,axis=0,ddof=1) for l in (errors,other))
    side=controlled_sigma(sole,v,sa,source_id=raw.attrs["source_id"],producer=M,
                           calibration_end=str(np.datetime_as_string(raw.time.values-np.timedelta64(409,"D"))))
    peer=modeled_peer(sole,v,actual+np.random.default_rng(177397+variant).normal(0,sb),sigma=sb)
    c=replace(swap(c,raw,peer),parameters={**c.parameters,"workflow_uncertainty_candidates":(side,)})
    b=("actual_MAX_inverse_variance",W,[a[0],"source:1"],{})
    out=run(c,graph(a,b)).data.dataset
    np.testing.assert_allclose(out[v],(sole[v]/sa**2+peer[v]/sb**2)/(sa**-2+sb**-2),atol=1e-10,rtol=0)
    q=raw.copy(deep=True);q[v].values[2:4,2:4]+=.89
    p=peer.copy(deep=True);p[v].values[2,2]+=.73
    da=float(abs(run(swap(c,q,peer),graph(a,b)).data.dataset[v]-out[v]).max())
    db=float(abs(run(swap(c,raw,p),graph(a,b)).data.dataset[v]-out[v]).max())
    assert min(da,db)>.05
    wrong=side.copy(deep=True);wrong.lat_bounds.values[1,0]+=.015
    for bad,why in [(wrong,"matching interval"),(side.assign_attrs(partition="holdout"),"Held-out"),
                    (side.assign_attrs(calibration_end="2040-01-01"),"precede")]:
        with pytest.raises(DAGError,match=why):
            run(replace(c,parameters={**c.parameters,"workflow_uncertainty_candidates":(bad,)}),graph(a,b))
    if CHECK_NEW:
        with pytest.raises(DAGError,match="live numerical provenance"):
            run(swap(c,sole,peer),graph((b[0],W,["source:0","source:1"],{})))
    netcdf(out,v)
    log("07-018",variant=variant,A_only_K=da,B_only_K=db,earlier_runs=12,statistic="verified maximum of source cell values",netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
def test_07_002_real_area_cell_median_only_soft_initial_pattern(variant):
    c,raw,a,fine=spatial_case("spatial.xarray_min");v=c.variable
    if variant:
        step=np.timedelta64(31,"D")
        raw=raw.assign_coords(time=raw.time+step).copy(deep=True)
        raw.time.attrs.update(time_basis="UTC",bounds="time_bounds")
        raw.time_bounds.values[:]+=step
        raw[v].values[:]+=.26*np.sin(np.indices(raw[v].shape).sum(axis=0))
    values=np.array([[278.9,280.2],[281.1,281.9]])+.082*variant
    coarse=cells_with_edges(grid_edges(fine,"lat")[::2],grid_edges(fine,"lon")[::2],v,values,raw[v].attrs,
                identity="different real measured coarse cell mean",role="measured",clock=raw.time)
    coarse["time_bounds"]=raw.time_bounds.variable
    c=replace(swap(c,raw),parameters={**c.parameters,"coarse_reference":coarse})
    a=(a[0],MED,a[2],a[3]);b=("actually_measured_area_QP",C,[a[0]],{})
    d=run(c,graph(a)).data.dataset
    assert d[v].attrs["spatial_semantics"]=="cell_median"
    np.testing.assert_array_equal(d[v],np.median(raw[v].values.reshape(4,2,4,2),axis=(1,3)))
    result=run(c,graph(a,b));out=result.data.dataset
    assert backend_report(result,C)["actual_median_only_as_soft_prior"]
    q=raw.copy(deep=True);q[v].values[2:4,2:4]+=.91
    independent=coarse.copy(deep=True);independent[v].values[0,1]+=.62
    da=float(abs(run(swap(c,q),graph(a,b)).data.dataset[v]-out[v]).max())
    db=float(abs(run(replace(c,parameters={**c.parameters,"coarse_reference":independent}),graph(a,b)).data.dataset[v]-out[v]).max())
    assert min(da,db)>.28
    err=checked_area(out,coarse,v);assert err<1e-7
    for bad in (coarse.assign_attrs(partition="holdout"),coarse.assign_attrs(source_role="model_estimate"),
                coarse.assign_coords(time=coarse.time+np.timedelta64(17,"m"))):
        with pytest.raises(DAGError):run(replace(c,parameters={**c.parameters,"coarse_reference":bad}),graph(a,b))
    with pytest.raises(DAGError,match="support"):
        run(swap(c,d),graph((b[0],C,["source:0"],{})))
    with xr.open_dataset(BytesIO(artifact(out,"median-as-soft-input.nc",v)[0][1])) as reopened:
        assert checked_area(reopened,coarse,v)<1e-7
    netcdf(out,v)
    log("07-002",variant=variant,A_only_K=da,B_only_K=db,independent_coarse_equality_K=err,
        input_median_not_an_area_mean=True,netcdf=True)


def qp_scene(variant):
    from test_batch059_preview_qp_to_joint_forest import scene
    c,src,g,obs,_,_,a,_,_,_=scene();v=c.variable
    j=1+variant*2
    model=src.isel(time=slice(j,j+1)).copy(deep=True)
    model[v].attrs.update(physical_definition="instantaneous screen-level modeled surface air temperature averaged over verified cells")
    model.time.attrs.update(time_basis="UTC")
    clock=model.time.values[0]
    obs=obs.loc[obs.time.eq(pd.Timestamp(clock))].copy()
    yy,xx=np.indices((g.sizes["lat"],g.sizes["lon"]))
    true=282+.15*yy+.21*xx+.028*yy*xx+.25*np.sin(yy*.65+xx*.31+variant)
    wy=overlap_weights(grid_edges(g,"lat"),grid_edges(model,"lat"),True)
    wx=overlap_weights(grid_edges(g,"lon"),grid_edges(model,"lon"))
    model[v].values[0]=wy@true@wx.toarray().T
    # A and B are two original instruments with different true support.
    # Separate role IDs. Truth is controlled so simultaneous equalities are feasible.
    prob=g[[k for k in g.data_vars]]
    target_y=grid_edges(g,"lat")[[0,3,7,len(g.lat)]]
    target_x=grid_edges(g,"lon")[[0,5,9,len(g.lon)]]
    y2=overlap_weights(grid_edges(g,"lat"),target_y,True)
    x2=overlap_weights(grid_edges(g,"lon"),target_x)
    extra=cells_with_edges(target_y,target_x,v,y2@true@x2.toarray().T,
          model[v].attrs,identity="independent crossed-measurement coarser area instrument",role="measured",
          clock=model.time.isel(time=0))
    c=replace(swap(c,model),observations=obs,parameters={**c.parameters,"target_grid":g,
              "coarse_reference":extra},model_constraints={"unit":"K","nonnegative":True})
    return c,model,g,extra,a,true,wy,wx,y2,x2


@pytest.mark.parametrize("variant",[0,1])
def test_07_025_actual_QP_retains_original_anchors_when_B_adds_new_independent_areas(variant):
    c,root,fine,extra,a,true,wy,wx,y2,x2=qp_scene(variant);v=c.variable
    b=("new_crossing_measured_coarse",C,[a[0]],{})
    full=graph(a,b)
    result=run(c,full);out=result.data.dataset
    q=backend_report(result,C)
    assert q["original_measured_QP_anchor_preserved"] and q["additional_independent_coarse_rows"]>0
    receipt = q["resource_preparation"]["degradation_operator"]
    assert receipt["status"] in {"DERIVED", "VERIFIED"}
    assert receipt["coarse_cells"] == extra[v].size
    assert receipt["target_cells"] == out[v].size
    z=out[v].values
    base0=wy@z@wx.toarray().T
    base1=y2@z@x2.toarray().T
    erra=float(abs(base0-root[v].values[0]).max());errb=float(abs(base1-extra[v].values).max())
    assert max(erra,errb)<1e-6
    new=c.observations.copy(deep=True);new.loc[new.index[5:8],"value"]+=.98
    # B-only perturbation comes from a true field in the nullspace of all A hard areas,
    # so the two area systems remain simultaneously feasible.
    delta=np.zeros_like(true)
    delta[2,4]=1.32;delta[2,5]=-1.32
    delta[2,7]=.60;delta[3,7]=-.60*(np.sin(np.deg2rad(grid_edges(fine,"lat")[3]))-
          np.sin(np.deg2rad(grid_edges(fine,"lat")[2])))/(np.sin(np.deg2rad(grid_edges(fine,"lat")[4]))-
          np.sin(np.deg2rad(grid_edges(fine,"lat")[3])))
    np.testing.assert_allclose(wy@delta@wx.toarray().T,0,atol=1e-10)
    b2=extra.copy(deep=True);b2[v].values[:]+=y2@delta@x2.toarray().T
    changedA=run(replace(c,observations=new),full).data.dataset
    changedB=run(replace(c,parameters={**c.parameters,"coarse_reference":b2}),full).data.dataset
    da=float(abs(changedA[v]-out[v]).max());db=float(abs(changedB[v]-out[v]).max())
    assert min(da,db)>.02
    for changed,obs in ((changedA,extra),(changedB,b2)):
        assert max(checked_area(changed,root.isel(time=0,drop=False),v),checked_area(changed,obs,v))<1e-6
    for invalid in (extra.assign_attrs(source_id=root.attrs["source_id"].upper()),extra.assign_attrs(partition="holdout"),
                    extra.assign_coords(time=extra.time+np.timedelta64(18,"m"))):
        with pytest.raises((ValueError,DAGError)):
            run(replace(c,parameters={**c.parameters,"coarse_reference":invalid}),full)
    duplicate=root.isel(time=0,drop=False).assign_attrs(source_id="independent but repeated geometry")
    with pytest.raises(DAGError,match="add no independent"):
        run(replace(c,parameters={**c.parameters,"coarse_reference":duplicate}),full)
    netcdf(out,v)
    with xr.open_dataset(BytesIO(artifact(out,"simultaneous-area-coarse.nc",v)[0][1])) as reread:
        assert max(checked_area(reread,extra,v),checked_area(reread,root.isel(time=0,drop=False),v))<1e-6
    log("07-025",variant=variant,A_station_only_K=da,B_independent_area_only_K=db,
        A_original_measured_area_max_error_K=erra,B_new_measured_area_max_error_K=errb,
        additional_independent_coarse_rows=int(q["additional_independent_coarse_rows"]),netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
def test_07_029_modern_conservative_new_true_areas_from_actual_live_QP(variant):
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.algorithms.qp_original_for_selected_joint import prepare_original_area

    c,root,fine,other,a,_,wy,wx,_,_=qp_scene(variant);v=c.variable
    dst=other.drop_vars([v,"time"]).assign_attrs(source_id="separately approved conservative WGS84 new cells")
    c=replace(c,parameters={k:p for k,p in c.parameters.items() if k!="coarse_reference"})
    c=replace(c,parameters={**c.parameters,"conservative_area_target_grid":dst})
    b=("actual_modern_area_overlap",REM,[a[0]],{})
    ready,_=prepare_original_area(c,label="independent exact earlier spherical QP oracle")
    original=platform_registry().get(QP).run(ready).data.dataset
    assert np.isfinite(original[v]).all()
    assert float(abs(wy@original[v].values[0]@wx.toarray().T-root[v].values[0]).max())<1e-7
    result=run(c,graph(a,b));out=result.data.dataset
    assert backend_report(result,REM)["upstream_live_spherical_qp"]
    ay=overlap_weights(grid_edges(fine,"lat"),grid_edges(dst,"lat"),True)
    ax=overlap_weights(grid_edges(fine,"lon"),grid_edges(dst,"lon"))
    np.testing.assert_allclose(out[v].values[0],ay@original[v].values[0]@ax.toarray().T,atol=1e-9,rtol=0)
    obs=c.observations.copy(deep=True);obs.loc[obs.index[5:9],"value"]+=1.84
    offset=run(replace(c,observations=obs),graph(a,b)).data.dataset
    da=float(abs(offset[v]-out[v]).max());assert da>.011
    def total(d):
        sy=np.diff(np.sin(np.deg2rad(grid_edges(d,"lat"))))
        sx=np.diff(np.deg2rad(grid_edges(d,"lon")))
        return float(np.sum(d[v].values[0]*sy[:,None]*sx[None,:]))
    error=abs(total(out)-total(original));assert error<1e-11
    assert out[v].attrs["source_role"]=="model_estimate" and "coarse_consistency_operator" not in out.attrs
    for wrong in (dst.assign_attrs(partition="holdout"),dst.assign_attrs(source_id=fine.attrs["source_id"])):
        with pytest.raises((DAGError,ValueError)):
            run(replace(c,parameters={**c.parameters,"conservative_area_target_grid":wrong}),graph(a,b))
    with xr.open_dataset(BytesIO(artifact(out,"new-modern-conservative-area.nc",v)[0][1])) as reread:
        assert abs(total(reread)-total(original))<1e-11
    netcdf(out,v)
    log("07-029",variant=variant,A_station_only_K=da,B_geometry_only_not_second_values=True,
        whole_footprint_integral_error=error,actual_lattice=list(out[v].shape),netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
def test_06_018_original_point_QC_and_distinct_earlier_output_error(variant):
    from ecodata.algorithms.platform_search import platform_registry
    if CHECK_NEW:
        from ecodata.algorithms.point_grid_total_error import KEY

    now=np.datetime64("2025-04-19T11:20")+np.timedelta64(43*variant,"D")
    y,x=np.meshgrid(np.linspace(32.,33.8,5),np.linspace(-110.,-108.4,5),indexing="ij")
    iy,ix=np.meshgrid(np.linspace(32.22,33.56,4),np.linspace(-109.82,-108.58,4),indexing="ij")
    def truth(y,x):
        return 277.5+.52*(y-32)+.72*(x+110)+.13*(y-32)*(x+110)+.13*np.cos(2.44*y-1.21*x)
    actual=truth(iy,ix)
    p=truth(y,x).ravel()
    v="temperature"
    field=dict(units="K",physical_variable="air_temperature",physical_definition="actual instantaneous dry-bulb temperature",
               spatial_semantics="point",temporal_semantics="instantaneous",source_role="measured",time_basis="UTC")
    ds=xr.Dataset({v:("point",p.copy(),field),
                  "station_id":("point",[f"original in-domain measured site {i}" for i in range(25)]),
                  "variable":("point",["air_temperature"]*25),"split":("point",["train"]*25),
                  "qc_flag":("point",["VALID"]*25),"unit":("point",["K"]*25)},
         coords=dict(time=xr.DataArray(now,attrs=dict(time_basis="UTC")),point=np.arange(25),
                     latitude=("point",y.ravel()),longitude=("point",x.ravel())),
         attrs=dict(crs="EPSG:4326",source_id="actual original point network",
                    time_basis="UTC",source_role="measured",temporal_semantics="instantaneous"))
    ds[v].values[:]+=np.random.default_rng(85017+variant).normal(0,.26,len(p))
    c=AlgorithmContext((EcoDataBundle(ds),),v,"continuous",tuple(iy[:,0]),tuple(ix[0]),
                       parameters={},model_constraints={"unit":"K"})
    a=("actual_point_kriging_not_area",PTS,["source:0"],dict(method="idw",power=2.0))
    b=("verified_original_third_estimate",W,[a[0],"source:1"],{})
    registry=platform_registry()
    plugin=registry.get(PTS)
    def run_prior(d):
        return plugin.run(replace(swap(c,d),parameters={**a[3],**({KEY:True} if CHECK_NEW else {})}))
    fit=run_prior(ds)
    est=fit.data.dataset
    if CHECK_NEW:
        assert est[v].attrs["source_role"]=="model_estimate"
    k=fit.report.get("uncertainty_recipe_fingerprint")
    aerr=[];berr=[]
    for j in range(12):
        delta=np.timedelta64(350+j*12,"D")
        past=ds.copy(deep=True).assign_coords(time=ds.time-delta)
        past.time.attrs.update(ds.time.attrs)
        past[v].values[:]=p+np.random.default_rng(23019+j+variant).normal(0,.29,len(p))
        old=run_prior(past)
        assert old.report.get("uncertainty_recipe_fingerprint")==k
        aerr.append(old.data.dataset[v].values-actual)
        berr.append(np.random.default_rng(78311+j+variant).normal(0,.41,actual.shape))
    sa,sb=(np.std(q,axis=0,ddof=1) for q in (aerr,berr))
    sigma=controlled_sigma(est,v,sa,source_id=ds.attrs["source_id"],producer=PTS,
             calibration_end=str(np.datetime_as_string(now-np.timedelta64(349,"D"))))
    sigma.attrs.update(uncertainty_recipe_fingerprint=k,calibration_reference_source_id="independent earlier grid-centre thermometer",
                        calibration_reference_role="measured")
    peer=modeled_peer(est,v,actual+np.random.default_rng(45371+variant).normal(0,sb),sigma=sb)
    c=replace(swap(c,ds,peer),parameters={"workflow_uncertainty_candidates":(sigma,)})
    full=graph(a,b)
    out=run(c,full).data.dataset
    np.testing.assert_allclose(out[v],(est[v]/sa**2+peer[v]/sb**2)/(sa**-2+sb**-2),atol=1e-10,rtol=0)
    if CHECK_NEW:assert out[v].attrs["source_role"]=="model_estimate"
    q=ds.copy(deep=True);q[v].values[7:11]+=.91
    p2=peer.copy(deep=True);p2[v].values[1,1]+=1.09
    da=float(abs(run(swap(c,q,peer),full).data.dataset[v]-out[v]).max())
    db=float(abs(run(swap(c,ds,p2),full).data.dataset[v]-out[v]).max())
    assert min(da,db)>.06
    if CHECK_NEW:
        for wrong in (ds.assign_attrs(partition="holdout"),ds.assign_attrs(source_role="model_estimate"),
                      ds.assign(qc_flag=("point",["REJECTED",*["VALID"]*24]))):
            with pytest.raises(DAGError):run(swap(c,wrong,peer),full)
        for bad,why in [(sigma.assign_attrs(partition="holdout"),"Held-out"),
                        (sigma.assign_attrs(uncertainty_recipe_fingerprint="wrong interpolation recipe"),"recipe fingerprint")]:
            with pytest.raises(DAGError,match=why):
                run(replace(c,parameters={"workflow_uncertainty_candidates":(bad,)}),full)
    netcdf(out,v)
    log("06-018",variant=variant,A_point_only_K=da,B_independent_model_only_K=db,
        earlier_actual_runs=12,point_output_inferred_model=out[v].attrs.get("source_role"),
        sealed_measurement_role_preserved=not CHECK_NEW,netcdf=True)


@pytest.mark.parametrize("variant",[0,1])
def test_06_052_EDK_with_independent_measured_response_then_really_new_centre_bins(variant):
    from test_batch043_native_nearest_edk import fixture
    c,src,obs,_=fixture();v=c.variable
    src=src.isel(time=slice(1,2)).copy(deep=True)
    t=src.time.values[0]+np.timedelta64(37*variant,"D")
    src=src.assign_coords(time=[t]);src.time.attrs.update(time_basis="UTC",timezone="UTC")
    src.attrs.update(source_id="original model drift at verified UTC",source_role="model_estimate",time_basis="UTC")
    y=np.linspace(float(src.lat[0])+.061,float(src.lat[-1])-.061,6)
    x=np.linspace(float(src.lon[0])+.071,float(src.lon[-1])-.071,6)
    target=xr.Dataset(coords=dict(lat=y,lon=x),attrs=dict(crs="EPSG:4326",source_id="actual EDK evaluation centres"))
    rect=xr.Dataset(coords=dict(lat=y.reshape(3,2).mean(1),lon=x.reshape(3,2).mean(1)),
           attrs=dict(crs="EPSG:4326",source_id="distinct approved bins of the EDK centre estimates"))
    obs=obs.assign(time=pd.Timestamp(t))
    if variant:
        src[v].values[0]+=.09*np.sin(np.indices(src[v].shape[-2:]).sum(0))
        obs["value"]+=.12*np.sin(np.arange(len(obs)))
    c=replace(swap(c,src),observations=obs,target_lat=tuple(y),target_lon=tuple(x),
              parameters=dict(target_grid=target,observation_crs="EPSG:4326",edk_sample_mean_target_grid=rect))
    a=("actual_measured_external_drift",E,["source:0"],{})
    b=("new_arithmetic_centre_bins",MEAN,[a[0]],{})
    result=run(c,graph(a,b));out=result.data.dataset
    assert out[v].shape==(3,3) and out.time.values==t
    assert out[v].attrs["spatial_semantics"]=="grid_estimate" and out[v].attrs["spatial_statistic"]=="sample_mean"
    proof=backend_report(result,E)
    assert proof["drift_cv_r2"]>.68 and proof["parent_numeric_values_used"]
    assert backend_report(result,MEAN)["actual_EDK_prediction_centre_mean"]
    # Direct EDK uses the unmodified actual same station/model inputs; the
    # candidate's stricter UTC gate changes metadata, not interpolation numbers.
    baseline=run(replace(c,parameters={k:p for k,p in c.parameters.items() if k!="edk_sample_mean_target_grid"}),graph(a)).data.dataset
    np.testing.assert_allclose(out[v],baseline[v].values.reshape(3,2,3,2).mean(axis=(1,3)),atol=1e-10,rtol=0)
    x1=src.copy(deep=True);x1[v].values[0,2:4,2:4]+=.67
    w=obs.copy(deep=True);w.loc[5,"value"]+=.76
    da=float(abs(run(swap(c,x1),graph(a,b)).data.dataset[v]-out[v]).max())
    db=float(abs(run(replace(c,observations=w),graph(a,b)).data.dataset[v]-out[v]).max())
    assert min(da,db)>.035
    for bad,why in [(obs.assign(time=obs.time+pd.Timedelta(minutes=17)),"actual model UTC"),
                    (obs.assign(partition="holdout"),"protected measurement")]:
        with pytest.raises(DAGError,match=why):run(replace(c,observations=bad),graph(a,b))
    netcdf(out,v)
    log("06-052",variant=variant,A_drift_only_K=da,A_independent_measured_only_K=db,B_geometry_only_not_replacement=True,
        center_sample_mean_not_area=True,edk_cv_R2=proof["drift_cv_r2"],netcdf=True)
