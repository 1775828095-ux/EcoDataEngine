"""Two narrowly proven native complete grid handlers, kept non-numbered in preview."""
from dataclasses import replace
import numpy as np
import pytest
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch047_root_physical_pairs import VAR,log
from test_batch049_root_detail_and_range_cases import after_area,change_one
from test_batch050_verified_detail_targets_and_background_noops import A,detail_setup,scope


def test_complete_only_actual_linear_gap_skip_and_true_original_hole():
    c,d,t=detail_setup()
    raw=run(c,graph(A)).data.dataset
    b=("linear_gap","reconstruction.grid_gap_linear",[A[0]],{"grid_gap_recovery":True})
    details=scope(c,A,b)
    assert details["no_operation"]["reason_code"]=="EXACT_DETAIL_NATIVE_RASTER_COMPLETE_BEFORE_LINEAR_GAP"
    assert details["no_operation"]["retained_values"]==216
    assert details["no_operation"]["executed"] is False
    mod=d.copy(deep=True);mod[VAR].values[2,2,2]=np.nan
    separate=replace(c,sources=(EcoDataBundle(mod),))
    fixed=run(separate,graph((b[0],b[1],["source:0"],b[3]))).data.dataset
    assert np.isfinite(fixed[VAR]).all()
    np.testing.assert_array_equal(fixed.time,t)
    netcdf(raw,VAR);netcdf(fixed,VAR)
    log(case=1,preview_only=True,exact_scope_typed_no_op=216,actual_independent_hole_B=True,NC=True)


def test_modern_nearest_real_native_detail_to_different_approved_centres():
    c,d,t=detail_setup()
    q,approved=after_area(c,d,5,6)
    a=run(c,graph(A)).data.dataset
    b=("modern_nearest","spatial.regrid.nearest",[A[0]],{})
    result=run(q,graph(A,b)).data.dataset
    pred=a[VAR].sel(lat=approved.lat,lon=approved.lon,method="nearest")
    np.testing.assert_allclose(result[VAR],pred,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(result.time,t)
    assert result[VAR].attrs["spatial_semantics"]=="grid_estimate"
    changed=run(change_one(q,d),graph(A,b)).data.dataset
    diff=float(abs(changed[VAR]-result[VAR]).max());assert diff>.5
    with pytest.raises(ValueError,match="distinct approved"):
        run(replace(q,parameters={**q.parameters,"target_grid":approved.assign_attrs(split="holdout")}),graph(A,b))
    netcdf(result,VAR)
    log(case=51,preview_only=True,grid_centre_changes=30,A_only_K=diff,real_native_UTCs=len(t),NC=True)


def test_native_detail_to_true_utm_resampling_not_area_transfer():
    from pyproj import Transformer
    from ecodata.spatial.regridding import uses_unverified_centre_support

    c,d,t=detail_setup()
    # This case checks an actual new meter-based output geometry, not metadata-only alignment.
    b=("projected","bridge.reproject_crs",[A[0]],{"target_crs":"EPSG:32649","resampling":"nearest"})
    before=run(c,graph(A)).data.dataset
    result=run(c,graph(A,b)).data.dataset
    assert result.attrs["crs"]=="EPSG:32649" and result[VAR].dims==("time","y","x")
    assert result.x.attrs["units"]==result.y.attrs["units"]=="m"
    assert uses_unverified_centre_support(result,VAR)
    assert result[VAR].attrs["source_role"]=="model_estimate"
    assert "lat_bounds" not in result and "lon_bounds" not in result
    np.testing.assert_array_equal(result.time,t)
    xp,yp=np.meshgrid(result.x.values,result.y.values)
    lon,lat=Transformer.from_crs("EPSG:32649","EPSG:4326",always_xy=True).transform(xp,yp)
    inside=(lat>=d.lat.values[0])&(lat<=d.lat.values[-1])&(lon>=d.lon.values[0])&(lon<=d.lon.values[-1])
    assert inside.sum()>=12
    j=np.argmin(abs(lat[...,None]-d.lat.values),axis=-1)
    k=np.argmin(abs(lon[...,None]-d.lon.values),axis=-1)
    np.testing.assert_allclose(result[VAR].values[:,inside],before[VAR].values[:,j[inside],k[inside]],rtol=0,atol=1e-10)
    changed=run(change_one(c,d),graph(A,b)).data.dataset
    diff=float(abs(changed[VAR]-result[VAR]).max());assert diff>.25
    netcdf(result,VAR)
    log(case=16,preview_only=True,true_UTM_centres=int(inside.sum()),A_only_K=diff,NC=True)


def independent_coarse_setup():
    from ecodata.algorithms.spatiotemporal_detail import Reconstruction
    from test_batch053_monthly_xclim_detail_native_area import bounded
    c,d,t=detail_setup()
    d=d.assign_attrs(source_id="independent original modeled fine surface UTC")
    orig=c.parameters["reconstruction"]
    f=bounded(orig.fine.copy(deep=True).assign_attrs(source_id="original earlier sparse native model anchors"))
    k=bounded(orig.coarse.copy(deep=True).assign_attrs(source_id="first independently measured original coarse instrument"))
    rec=Reconstruction(f,k,orig.request)
    c=replace(c,sources=(EcoDataBundle(d),c.sources[1]),parameters={**c.parameters,"reconstruction":rec})
    # Separate measured channel on the same physical coarse geometry and selected native UTC.
    peer=k.sel(time=t[2],drop=False).copy(deep=True).assign_attrs(source_id="second original independently measured coarse instrument")
    peer[VAR].values[:]+=np.array([[.26,-.18,.15],[-.10,.24,.30],[.19,-.21,.28]])
    t_req=peer.time.values
    select=("exact","bridge.select_time",[A[0]],{"timestamps":[str(t_req)]})
    b=("measured_projection","raster_task.coarse_consistency",[select[0]],{})
    return c,d,peer,(A,select,b)


def test_detail_selected_actual_utc_to_independent_true_coarse_area_projection():
    from ecodata.algorithms.raster_reconstruction_task import grid_edges,overlap_weights

    c,d,peer,steps=independent_coarse_setup()
    basis=run(c,graph(*steps[:2])).data.dataset
    q=replace(c,parameters={**c.parameters,"coarse_reference":peer})
    result=run(q,graph(*steps)).data.dataset
    ly=overlap_weights(grid_edges(d,"lat"),grid_edges(peer,"lat"),True)
    lx=overlap_weights(grid_edges(d,"lon"),grid_edges(peer,"lon"))
    def aggregate(z):
        return ly@z[VAR].values@lx.toarray().T
    assert result.time.values==peer.time.values and result.time.dims==()
    assert result[VAR].attrs["source_role"]=="model_estimate"
    assert float(abs(result[VAR]-basis[VAR]).max())>.10
    np.testing.assert_allclose(aggregate(result),peer[VAR],rtol=0,atol=1e-7)
    changed=run(change_one(q,d),graph(*steps)).data.dataset
    a=float(abs(changed[VAR]-result[VAR]).max()); assert a>.25
    other=peer.copy(deep=True);other[VAR].values[1,1]+=.21
    changed=run(replace(q,parameters={**q.parameters,"coarse_reference":other}),graph(*steps)).data.dataset
    b=float(abs(changed[VAR]-result[VAR]).max()); assert b>.15
    np.testing.assert_allclose(aggregate(changed),other[VAR],rtol=0,atol=1e-7)
    ref=c.parameters["reconstruction"].coarse
    for alt, reason in (
        (peer.assign_attrs(source_role="model_estimate"), "original independent measured"),
        (peer.assign_attrs(source_id=ref.attrs["source_id"]), "original independent measured"),
        (peer.assign_attrs(split="holdout"), "original independent measured|Locked scoring"),
        (peer.assign_coords(time=peer.time+np.timedelta64(17,"m")), "same verified UTC epoch")):
        with pytest.raises(ValueError,match=reason):
            run(replace(q,parameters={**q.parameters,"coarse_reference":alt}),graph(*steps))
    unknown=d[["lat_bounds","lon_bounds"]].copy(deep=True)
    unknown.lat_bounds.values[0,-1]+=.011
    unknown.lat_bounds.values[1,0]+=.011
    with pytest.raises(ValueError,match="actual fine cell boundaries"):
        run(replace(q,parameters={**q.parameters,"target_grid":unknown}),graph(*steps))
    netcdf(result,VAR)
    log(case=11,preview_only=True,A_only_K=a,independent_B_coarse_K=b,NC=True)
