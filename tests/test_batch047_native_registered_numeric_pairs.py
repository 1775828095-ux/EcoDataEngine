"""The numerical value is new in each of three exact registered graph edges."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.interpolate import griddata
from pyproj import Transformer
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.raster_reconstruction_task import overlap_weights
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph, run
from test_batch015_coarse_consistency_exact_interval import fixture as coarse_fixture
from test_batch042_visible_native_metpy_targets import scenario as visible_fixture, VAR as TEMP


def test_visible_native_model_then_different_true_interior_bilinear_grid():
    ctx, native, fine, coarse, a, b, target, stamp = visible_fixture()
    b = ("b", "raster_task.spatial.bilinear", ["a"], {})
    direct = run(ctx,graph(a,b))
    out = direct.data.dataset
    base = run(native,graph(a)).data.dataset[TEMP].isel(time=0)
    np.testing.assert_allclose(out[TEMP],base.interp(lat=target.lat,lon=target.lon),atol=1e-10,rtol=0)
    assert out.time.values == stamp
    receipt = next(k["outputs"]["field"]["metadata"]["report"] for k in direct.report["trace"] if k["operation"]=="fusion.visible_anchor_residual")
    assert receipt["visible_checked_bilinear_distinct_destination"] is True
    p = fine.copy(deep=True)
    p[TEMP].values[1,-3:,-3:] += .91
    q = coarse.copy(deep=True)
    q[TEMP].values[2,1:3,1:3] += .73
    for ss in ((EcoDataBundle(p),ctx.sources[1]),(ctx.sources[0],EcoDataBundle(q))):
        assert float(abs(run(replace(ctx,sources=ss),graph(a,b)).data.dataset[TEMP]-out[TEMP]).max()) > .2
    wrong=coarse.assign_coords(time=coarse.time.values + np.timedelta64(2,"D"))
    wrong.time.attrs.update(coarse.time.attrs)
    with pytest.raises(ValueError,match="bracketing the requested UTC"):
        run(replace(ctx,sources=(ctx.sources[0],EcoDataBundle(wrong))),graph(a,b))
    with xr.open_dataset(BytesIO(artifact(out,"native-visible-bilinear-distinct.nc",TEMP)[0][1])) as nc:
        np.testing.assert_array_equal(nc[TEMP],out[TEMP]);np.testing.assert_array_equal(nc.time,out.time)


def test_instantaneous_area_temporal_estimate_then_independent_measured_coarser_constraint():
    raw,ref,ctx,_ = coarse_fixture()
    v=ctx.variable
    drop=lambda x:x.drop_vars("time_bounds")
    raw=drop(raw).assign_attrs(source_role="model_estimate")
    j=2; fixed=raw.time.values
    epoch=fixed[j]+np.timedelta64(30,"m")
    clock=dict(timezone="UTC",time_basis="UTC")
    ref=drop(ref).assign_coords(time=xr.DataArray(epoch,attrs=clock))
    e0=[31.,31.38,32.,32.63,33.];e1=[110.,110.64,111.,111.67,112.]
    for ds, step in ((raw,1),(ref,2)):
        ds.time.attrs=dict(clock);ds[v].attrs["temporal_semantics"]="instantaneous"
        for axis,edges in (("lat",e0),("lon",e1)):
            e=edges[::step]
            ds[axis+"_bounds"]=((axis,"geo"),np.c_[e[:-1],e[1:]])
            ds[axis].attrs["bounds"]=axis+"_bounds"
    lhs=overlap_weights(e0,e0[::2],latitude=True)
    rhs=overlap_weights(e1,e1[::2])
    params=dict(coarse_reference=ref,raster_target_times=[str(epoch)],
                target_grid=raw[["lat_bounds","lon_bounds"]],
                degradation_operator=sparse.kron(lhs,rhs))
    c=replace(ctx,sources=(EcoDataBundle(raw),),parameters=params)
    gg=graph(("a","temporal.raster_linear",["source:0"],{}),("b","raster_task.coarse_consistency",["a"],{}))
    out=run(c,gg).data.dataset
    np.testing.assert_allclose(lhs@out[v].values@rhs.toarray().T,ref[v],atol=1e-7,rtol=0)
    assert out.linear_native_left_utc.values==fixed[j]
    assert out.linear_native_right_utc.values==fixed[j+1]
    move=raw.copy(deep=True);move[v].values[j,1,1]+=.13
    assert float(abs(run(replace(c,sources=(EcoDataBundle(move),)),gg).data.dataset[v]-out[v]).max())>.025
    fake=ref.assign_attrs(source_id=raw.attrs["source_id"])
    with pytest.raises(ValueError,match="separately identified actual measured"):
        run(replace(c,parameters={**params,"coarse_reference":fake}),gg)
    wrong_grid=params["target_grid"].copy(deep=True)
    wrong_grid.lat_bounds.values[0,1]+=.014
    wrong_grid.lat_bounds.values[1,0]+=.014
    with pytest.raises(ValueError,match="retain the original raster-linear cell bounds"):
        run(replace(c,parameters={**params,"target_grid":wrong_grid}),gg)
    with pytest.raises(ValueError,match="query bracketed"):
        run(replace(c,parameters={**params,"raster_target_times":[str(fixed[-1]+np.timedelta64(1,"h"))]}),gg)
    with xr.open_dataset(BytesIO(artifact(out,"matched-actual-temporal-area-projection.nc",v)[0][1])) as nc:
        for k in (v,"time","linear_native_left_utc","linear_native_right_utc","lat_bounds","lon_bounds"):
            np.testing.assert_array_equal(nc[k],out[k])


def _independent_weighted_sources(gap):
    t=pd.date_range("2025-11-09T09:17",periods=4,freq="h")
    y=30.+np.arange(6)*.08;x=110.+np.arange(6)*.08
    j,k=np.indices((6,6));h=np.arange(4)[:,None,None];v="pm25"
    truth=12.+.23*j+.36*k+.029*j*k+.12*h
    fields=[];cal=[]
    for i,scale in enumerate((.18+.014*j+.009*k,.45+.016*k)):
        rng=np.random.default_rng(89234+100*i)
        sd=np.std(rng.normal(0,scale,size=(64,*truth.shape)),axis=0,ddof=1)
        current=truth+rng.normal(0,scale,size=truth.shape)
        current[gap]=np.nan
        sd[gap]=np.nan
        raw=xr.Dataset({v:(("time","lat","lon"),current,dict(units="ug m-3",spatial_semantics="grid_estimate",
              temporal_semantics="instantaneous",physical_variable="pm2p5_mass_concentration"))},
              coords=dict(time=t,lat=y,lon=x),attrs=dict(source_id=f"native-independent-model-{i}",
              crs="EPSG:4326",time_basis="UTC",source_role="model_estimate"))
        raw.time.attrs.update(timezone="UTC")
        side=raw.rename({v:"uncertainty"}).copy(deep=True)
        side.uncertainty.values[:]=sd
        side.uncertainty.attrs["uncertainty_kind"]="standard_deviation"
        side.attrs.update(source_id=f"independent-matched-instrument-error-calibration-{i}",
              ecodata_resource_role="output_uncertainty",ecodata_resource_for=raw.attrs["source_id"],
              ecodata_resource_variable=v,uncertainty_for_algorithm="raw",ecodata_resource_provenance="independent_calibration",
              uncertainty_method="64 earlier separately instrument-validated same-native-support episodes",
              calibration_end="2025-10-22T11:30")
        fields.append(EcoDataBundle(raw));cal.append(side)
    return AlgorithmContext(tuple(fields),v,"continuous",tuple(y),tuple(x),parameters=dict(
        workflow_uncertainty_candidates=tuple(cal),workflow_application_start=str(t[0])))


def test_true_common_weighted_gap_uses_both_independent_inputs_and_no_guessed_sigma_or_edge():
    gap=(1,3,3);c=_independent_weighted_sources(gap); v=c.variable
    a=("a","fusion.uncertainty_weighted",["source:0","source:1"],{})
    b=("b","reconstruction.grid_gap_cubic",["a"],dict(grid_gap_recovery=True))
    x=run(c,graph(a)).data.dataset
    result=run(c,graph(a,b))
    out=result.data.dataset
    assert x[v].isnull().sum()==out.grid_gap_recovered.sum()==1 and out.grid_gap_recovered.values[gap]
    keep=np.isfinite(x[v].values)
    np.testing.assert_array_equal(out[v].values[keep],x[v].values[keep])
    assert np.isnan(out.uncertainty.values[gap])
    xx,yy=np.meshgrid(x.lon.values,x.lat.values)
    px,py=Transformer.from_crs("EPSG:4326","EPSG:32649",always_xy=True).transform(xx,yy)
    points=np.c_[px.ravel(),py.ravel()]
    inside=keep[1].ravel(); expected=griddata(points[inside],x[v].values[1].ravel()[inside],
        [[px[3,3],py[3,3]]],method="cubic")[0]
    np.testing.assert_allclose(out[v].values[gap],expected,atol=1e-10)
    for i in (0,1):
        z=c.sources[i].dataset.copy(deep=True);z[v].values[1,2:5,2:5]+=.72
        sources=list(c.sources);sources[i]=EcoDataBundle(z)
        assert abs(run(replace(c,sources=tuple(sources)),graph(a,b)).data.dataset[v].values[gap]-expected)>.05
    with pytest.raises(ValueError,match="jointly missing interior PM"):
        run(_independent_weighted_sources((1,0,0)),graph(a,b))
    with xr.open_dataset(BytesIO(artifact(out,"weighted-joint-gap.nc",v)[0][1])) as nc:
        for k in (v,"time","grid_gap_recovered","uncertainty"):
            np.testing.assert_array_equal(nc[k],out[k])
