from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import RectBivariateSpline

from ecodata.algorithms.contracts import AlgorithmContext, AlgorithmResult
from ecodata.algorithms.galileo_terrain_projection import MARK, quality_scope, scoped_result
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch052_galileo_typed_geometry_and_units import tokens,V


@pytest.mark.parametrize("method",["spatial.xarray_min","raster_task.spatial.xarray_cubic"])
def test_explicit_supported_nonphysical_feature_operations(method):
    a=tokens();d=a.dataset;raw=d[V].values
    y,x=d.y.values,d.x.values
    if method=="spatial.xarray_min":
        ty=y.reshape(-1,2).mean(axis=1);tx=x.reshape(-1,2).mean(axis=1)
        want=np.min(raw.reshape(len(ty),2,len(tx),2,128),axis=(1,3))
        bad=xr.DataArray(tx+2.,dims="x",attrs=dict(units="m"))
    else:
        ty=y[:3]+[10.,21.,44.];tx=x[:3]+[21.,39.,48.]
        want=np.stack([RectBivariateSpline(y,x,raw[:,:,k],kx=3,ky=3)(ty,tx) for k in range(128)],axis=-1)
        bad=xr.DataArray(tx+300.,dims="x",attrs=dict(units="m"))
    c=AlgorithmContext((a,),V,"continuous",parameters=dict(target_grid=xr.Dataset(
        coords=dict(y=("y",ty,dict(units="m")),x=("x",tx,dict(units="m"))),attrs=dict(crs="EPSG:32610"))))
    p=platform_registry().get(method)
    out=p.run(c).data.dataset
    np.testing.assert_allclose(out[V],want,rtol=0,atol=5e-6 if method.endswith("_cubic") else 1e-6)
    assert out[V].attrs["source_role"]=="learned_feature" and out[V].attrs["not_an_observation_or_areal_statistic"]=="true"
    with xr.open_dataset(BytesIO(artifact(out,"scoped-component.nc",V)[0][1])) as read:
        xr.testing.assert_equal(read[V],out[V])
    t=c.parameters["target_grid"]
    for g in (t.assign_coords(x=bad),t.assign_attrs(split="holdout"),t.assign(estimate=("x",tx)),t.assign_attrs(crs="EPSG:4326")):
        assert not p.compatibility(replace(c,parameters={"target_grid":g})).eligible
    assert not p.compatibility(replace(c,sources=(EcoDataBundle(d),))).eligible


@pytest.mark.parametrize("method,count_key,time_dim",[
    ("raster_task.nonnegative","negative_projection_count",False),("constraint.series_nonnegative","clipped_values",True)])
def test_only_actual_approved_slope_sign_is_bound_to_terminal_model_roles(method,count_key,time_dim):
    d=tokens().dataset.assign_attrs(official_groups="SRTM")
    c0=dict(lat=[37.8,37.81],lon=[-123.3,-123.29],time=xr.DataArray(np.datetime64("2025-09-12T19:12"),attrs=dict(timezone="UTC")))
    global_attrs=dict(crs="EPSG:4326", source_id="native actual terrain product",
                      workflow_member_token="explicit same terrain member",source_role="model_estimate")
    attrs=dict(temporal_semantics="instantaneous",spatial_semantics="grid_estimate",data_kind="continuous")
    a=xr.Dataset({"slope":(("lat","lon"),[[-.2,2.],[4.,5.]],dict(attrs,physical_variable="terrain_slope_angle",units="degree"))},
                 coords=c0,attrs=dict(global_attrs,workflow_field_name="slope"))
    q=xr.Dataset({"elevation":(("lat","lon"),[[338.,342.],[341.,346.]],dict(attrs,physical_variable="surface_altitude",units="m"))},
                 coords=c0,attrs=dict(global_attrs,workflow_field_name="elevation"))
    if time_dim:
        a=a.expand_dims("time");q=q.expand_dims("time")
    b=a.assign(slope=a.slope.clip(min=0.))
    live=[dict(algorithm=method,report={count_key:1}),dict(algorithm="source")]
    root=AlgorithmContext((EcoDataBundle(b),EcoDataBundle(q)),V,"continuous",model_constraints=dict(nonnegative=True))
    A=dict(id="p",algorithm=method,parents=["source:0"]);B=dict(id="t",algorithm="features.galileo_nano",parents=["p","source:1"])
    g=dict(output="t",nodes=[A,B])
    out=AlgorithmResult(EcoDataBundle(d.copy(deep=True)),B["algorithm"],{})
    def test(ok,context=root,receipt=live,native=a):
        product=replace(out,data=EcoDataBundle(d.copy(deep=True)))
        data=scoped_result(context,receipt,[EcoDataBundle(native)],product).data.dataset
        assert (MARK in data.attrs)==ok
        assert bool(quality_scope(data,g,B,V))==ok
        if ok:
            assert quality_scope(data,g,B,V)["original_changed_centres"]==1
            assert quality_scope(data,g,B,"precipitation") is None
            detached=dict(B,parents=["source:0","source:1"])
            assert quality_scope(data,dict(g,nodes=[detached]),detached,V) is None
    test(True)
    test(False,receipt=[dict(algorithm="source",report={count_key:1}),live[1]])
    test(False,receipt=[dict(algorithm=method,report={count_key:2}),live[1]])
    test(False,context=replace(root,model_constraints={}))
    test(False,native=a.assign_attrs(split="holdout"))
    test(False,native=a.assign(slope=b.slope))
    test(False,native=a.assign(slope=a.slope.assign_attrs(physical_variable="closed_category")))
    test(False,context=replace(root,sources=(EcoDataBundle(b),EcoDataBundle(q.assign_coords(time=q.time+np.timedelta64(1,"h"))))))
