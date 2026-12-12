"""Recovering a raster from area-source point samples does not recover area support."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_qp_explicit_station_time_bounds import V,X,Y,QP,fixture

SAMPLE="bridge.grid_to_points"
RESTORE="bridge.points_to_grid"


def sol(c,*nodes):
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,dict(nodes=list(nodes),output=nodes[-1]["id"]),
                                               auto_bridge=False,allow_method_replanning=False)


def implementation(method):
    original=fixture()
    source=original.sources[0].dataset.copy(deep=True)
    # Genuine area values. A separate approved position-only survey is not
    # data measured at those locations even if their centres match exactly.
    source.attrs["source_role"]="measured"
    source[V].attrs["source_role"]="measured"
    lat,lon=np.meshgrid(source.lat,source.lon,indexing="ij")
    geometry=xr.Dataset(coords=dict(point=np.arange(4),lat=("point",lat.ravel()),lon=("point",lon.ravel())),
                       attrs=dict(crs="EPSG:4326",source_role="geometry_only",source_id="separate-points-survey"))
    # Genuine point conditioning of QP at all original hourly instants,
    # independent of model/reference values. The earlier fixture has
    # measured 3h aggregates; use valid native instantaneous controls here.
    source=source.drop_vars("time_bounds");source.time.attrs.pop("bounds")
    source[V].attrs["temporal_semantics"]="instantaneous"
    obs=original.observations.iloc[:4].drop(columns=["interval_start","interval_end"])
    tables=[obs.assign(time=f"{np.datetime_as_string(t,unit='s')}Z") for t in source.time.values]
    obs=pd.concat(tables,ignore_index=True)
    c=replace(original,sources=(EcoDataBundle(source),EcoDataBundle(geometry)),observations=obs)
    sample=dict(id="point",algorithm=SAMPLE,parents=["source:0","source:1"],parameters={"method":method})
    qp=dict(id="qp",algorithm=QP,parents=["point"],parameters={})
    return c,source,sample,qp


@pytest.mark.parametrize("method",["linear","nearest"])
def test_true_area_values_sampled_as_model_points_never_native_area(method):
    c,s,a,b=implementation(method)
    actual=sol(c,a).data.dataset
    assert actual[V].dims==("time","point")
    np.testing.assert_array_equal(actual[V],s[V].values.reshape(6,4))
    np.testing.assert_array_equal(actual.time,s.time)
    for meta in (actual.attrs,actual[V].attrs):
        assert meta["spatial_semantics"]=="point_estimate"
        assert meta["source_spatial_semantics"]=="cell_mean"
        assert meta["source_role"]=="model_estimate"
        assert meta["areal_support_status"]=="unverified_centre_estimate"
    with pytest.raises(DAGError,match="Downscaling requires a value field on lat/lon"):
        sol(c,a,b)
    # Same-lattice interpolation can return the same numerical values, but
    # cannot reconstruct the physical footprint semantics automatically.
    restore=dict(id="restore",algorithm=RESTORE,parents=["point","source:0"],parameters={"method":"linear"})
    grid=sol(c,a,restore).data.dataset
    np.testing.assert_allclose(grid[V],s[V],rtol=0,atol=1e-9)
    assert grid[V].attrs["areal_support_status"]=="unverified_centre_estimate"
    with pytest.raises(DAGError,match="actual areal coarse values"):
        sol(c,a,restore,dict(b,parents=["restore"]))
    native=sol(c,dict(b,parents=["source:0"])).data.dataset
    np.testing.assert_allclose(native[V].values.reshape(6,2,2,2,2).mean(axis=(2,4)),s[V],
                               rtol=0,atol=1e-5)
    (_,payload),_=artifact(actual,"sampled-values-are-not-instruments.nc",V)
    with xr.open_dataset(BytesIO(payload)) as resumed:
        np.testing.assert_array_equal(resumed[V],actual[V])
        assert resumed[V].attrs["source_role"]=="model_estimate"
        assert resumed[V].attrs["areal_support_status"]=="unverified_centre_estimate"


def test_new_area_sampling_point_label_cannot_unlock_hourly_station_recovery():
    c,source,a,_=implementation("linear")
    lat,lon=float(source.lat.values[0]),float(source.lon.values[0])
    survey=xr.Dataset(coords=dict(point=[0],lat=("point",[lat]),lon=("point",[lon])),
        attrs=dict(crs="EPSG:4326",source_role="geometry_only",source_id="single-survey-position"))
    locator=xr.Dataset({V:100.},coords=dict(lat=lat,lon=lon),attrs=dict(crs="EPSG:4326",
        source_role="measured",source_id="independent-site-registry",station_id="only-verified-site"))
    c=replace(c,sources=(c.sources[0],EcoDataBundle(survey)),parameters={
        "verified_station_target":station_target_from_dataset(locator,V)})
    public=sol(c,a)
    assert public.report["trace"][-1]["outputs"]["field"]["metadata"]["report"]["sampled_source_areal_support"]=="cell_mean"
    field=platform_registry().get(SAMPLE).run(c).data
    assert field.dataset[V].attrs["spatial_semantics"]=="point_estimate"
    assert field.history[-1].parameters["sampled_source_areal_support"]=="cell_mean"
    adapter=dict(id="station",algorithm="bridge.station_series",parents=["point"],parameters={"series_kind":"hourly"})
    with pytest.raises(DAGError,match="Sampled area values are not eligible"):
        sol(c,a,adapter)
    # A genuine in-process receipt still wins if copied file labels are
    # absent (e.g. older serializer). Removing it doesn't grant authority.
    meta=field.dataset.copy(deep=True)
    for attrs in (meta.attrs, meta[V].attrs):
        attrs.pop("point_sampling_original_areal_support")
    with_history=replace(c,sources=(replace(field,dataset=meta),))
    hv=platform_registry().get("bridge.station_series").compatibility(
        replace(with_history,parameters=dict(c.parameters,series_kind="hourly")))
    assert not hv.eligible and "Sampled area values are not eligible" in hv.reasons[0]
