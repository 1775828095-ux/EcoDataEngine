"""B53 bounded native area versus RF centre statistics and a true no-op."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.raster_reconstruction_task import grid_edges, overlap_weights
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch047_root_physical_pairs import VAR, log
from test_batch048_exact_background_rf_edk import RA, inputs
from test_batch050_joint_rf_and_detail_sample_statistics import grid
from test_batch050_verified_detail_targets_and_background_noops import A, detail_setup, scope
from test_batch053_monthly_xclim_detail_native_area import bounded


def test_026_same_utc_background_forest_sample_mean_is_not_measured_area():
    c,d,_,_=inputs()
    v=c.variable
    a=run(c,graph(RA)).data.dataset
    b=("mean","spatial.xarray_mean",[RA[0]],{})
    q=replace(c,parameters={**c.parameters,"target_grid":grid(d)})
    z=run(q,graph(RA,b)).data.dataset
    np.testing.assert_allclose(z[v],a[v].values.reshape(3,2,3,2).mean((1,3)),rtol=0,atol=1e-10)
    assert z[v].attrs["spatial_statistic"]=="sample_mean" and z[v].attrs["spatial_semantics"]=="grid_estimate"
    y=c.observations.copy();y.loc[y.index[6:11],"value"]+=.83
    m=run(replace(q,observations=y),graph(RA,b)).data.dataset
    delta=float(abs(m[v]-z[v]).max())
    assert delta>.05
    with pytest.raises(ValueError,match="unverified destination area|equal-area"):
        run(q,graph(RA,(b[0],b[1],b[2],dict(ape_complete_cells=True))))
    netcdf(z,v)
    log(case=26,actual_A_only_delta=delta,NC=True)


def test_032_complete_detail_does_not_need_cubic_and_actual_hole_does():
    c,d,t=detail_setup()
    r=run(c,graph(A)).data.dataset
    b=("B","reconstruction.grid_gap_cubic",[A[0]],{"grid_gap_recovery":True})
    proof=scope(c,A,b)["no_operation"]
    assert proof["executed"] is False and proof["retained_values"]==216
    assert proof["reason_code"]=="EXACT_DETAIL_NATIVE_RASTER_COMPLETE_BEFORE_CUBIC_GAP"
    edit=d.copy(deep=True)
    edit[VAR].values[2,2,2]=np.nan
    cube=run(replace(c,sources=(EcoDataBundle(edit),)),graph((b[0],b[1],["source:0"],b[3]))).data.dataset
    assert np.isfinite(cube[VAR]).all() and np.array_equal(cube.time,t)
    no_fake=replace(c,sources=(EcoDataBundle(r),))
    raw_result=run(no_fake,graph((b[0],b[1],["source:0"],b[3])))
    terminal=[node for node in raw_result.report["trace"]
              if node.get("outputs",{}).get("field",{}).get("metadata",{}).get("algorithm")==b[1]]
    assert len(terminal)==1
    receipt=terminal[0]["outputs"]["field"]["metadata"]["report"]
    assert receipt.get("analytic_identity") is True and "actual_detail_receipt_preserved" not in receipt
    shift=replace(c,parameters={**c.parameters,"raster_target_times":[str(t[0]+np.timedelta64(7,"m"))]})
    assert "no_operation" not in scope(shift,A,b)
    netcdf(cube,VAR);netcdf(r,VAR)
    log(case=32,actual_detail_retained=216,independent_one_original_gap=True,NC=True)


def _subdivide(d, both):
    g=d
    for axis in (("lat","lon") if both else ("lon",)):
        old=grid_edges(d,axis)
        center=np.asarray(d[axis])
        quarter=np.diff(old)*.25
        new=np.column_stack([center-quarter,center+quarter]).ravel()
        ix=np.arange(len(center)).repeat(2)
        g=g.isel({axis:ix}).assign_coords({axis:new})
    arr=g[VAR].values.copy()
    iy,ix=np.indices(arr.shape[-2:])
    arr += .12*np.sin(.68*iy+.77*ix)+.094*iy*ix
    g=g.assign({VAR:g[VAR].copy(data=arr)}).drop_vars(["lat_bounds","lon_bounds"])
    return bounded(g)


def test_063_scoped_arithmetic_only_is_an_area_mean_for_verified_equal_areas():
    c,d,t=detail_setup()
    target=d[["lat_bounds","lon_bounds"]].assign_attrs(crs="EPSG:4326",source_id="approved distinct bounded receiving geometry")
    p={**c.parameters,"target_grid":target}
    a=("aggregate","spatial.xarray_mean",["source:0"],{})
    b=(A[0],A[1],[a[0],"source:1"],A[3])
    pos=_subdivide(d,False)
    q=replace(c,sources=(EcoDataBundle(pos),c.sources[1]),parameters=p)
    w=run(q,graph(a,b)).data.dataset
    assert w[VAR].attrs["spatial_semantics"]=="cell_mean"
    np.testing.assert_array_equal(w.time,t)
    for axis in ("lat","lon"):
        np.testing.assert_array_equal(w[axis+"_bounds"],d[axis+"_bounds"])
    recipe=c.parameters["reconstruction"]
    np.testing.assert_allclose(recipe.aggregate(w[VAR]),recipe.coarse_values,rtol=0,atol=1e-9)
    yy=overlap_weights(grid_edges(pos,"lat"),grid_edges(d,"lat"),True)
    xx=overlap_weights(grid_edges(pos,"lon"),grid_edges(d,"lon"))
    result=run(q,graph(a)).data.dataset
    orb=np.stack([(yy@r)@xx.T for r in pos[VAR].values])
    np.testing.assert_allclose(result[VAR],orb,rtol=0,atol=1e-9)
    edit=pos.copy(deep=True);edit[VAR].values[2,2,4:6]+=.83
    nw=run(replace(q,sources=(EcoDataBundle(edit),c.sources[1])),graph(a,b)).data.dataset
    delta=float(abs(nw[VAR]-w[VAR]).max());assert delta>.3
    bad=_subdivide(d,True)
    with pytest.raises(ValueError,match="cell-mean support"):
        run(replace(q,sources=(EcoDataBundle(bad),c.sources[1])),graph(a,b))
    netcdf(w,VAR)
    log(case=63,A_only_K=delta,native_equal_area_oracle_K=float(abs(result[VAR].values-orb).max()),NC=True)
