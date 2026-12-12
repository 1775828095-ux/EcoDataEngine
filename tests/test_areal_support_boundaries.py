"""A grid of point estimates is not verified areal support."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.io.structures import table_dataset


LAT, LON = 30+.25*np.arange(6), 110+.25*np.arange(6)
TARGET = tuple(LAT[::2]+.125), tuple(LON[::2]+.125)
TIME = "2025-06-15T12:20:00+00:00"


def operation(identifier, algorithm, parents, **opts):
    return dict(id=identifier,algorithm=algorithm,parents=parents,parameters=opts)


def run(context, *steps):
    pipe=UnifiedAlgorithmPipeline(platform_registry())
    graph=dict(nodes=list(steps),output=steps[-1]["id"])
    result=pipe.run_graph(context,graph,auto_bridge=False,allow_method_replanning=False)
    assert result.report["connection"]["status"]=="QUALITY_ACCEPTED"
    return result.data.dataset


@pytest.mark.parametrize("conservative",["spatial.conservative","spatial.regrid.conservative"])
def test_point_flux_density_never_inherits_area_for_conservative_regridding(conservative):
    yy,xx=np.meshgrid(LAT,LON,indexing="ij")
    flux=180.+10*(yy-30)+5*(xx-110)
    attrs=dict(units="W/m^2",data_kind="continuous",physical_variable="surface_shortwave_flux_density",
               spatial_semantics="flux",physical_definition="point radiometer flux density")
    points=xr.Dataset({"field":("point",flux.ravel(),attrs)},
        coords=dict(point=np.arange(flux.size),lat=("point",yy.ravel()),lon=("point",xx.ravel())),
        attrs=dict(source_id="independent-point-radiometers",crs="EPSG:4326",spatial_semantics="flux"))
    c=AlgorithmContext((EcoDataBundle(points),),"field","continuous",tuple(LAT),tuple(LON),
        model_constraints={"unit":"W/m^2"})
    a=operation("PointGrid","bridge.points_to_grid",["source:0"],method="linear")
    target=run(c,a)
    np.testing.assert_allclose(target.field,flux)
    assert target.field.attrs["spatial_semantics"]==target.attrs["spatial_semantics"]=="grid_estimate"
    with pytest.raises(DAGError,match="Conservative regridding requires cell_mean or flux"):
        run(c,a,operation("Area",conservative,["PointGrid"]))
    b=operation("Area",conservative,["source:0"])
    with pytest.raises(DAGError,match="Conservative regridding requires cell_mean or flux"):
        run(replace(c,sources=(EcoDataBundle(target),),target_lat=TARGET[0],target_lon=TARGET[1]),b)
    # Same units, but independent genuine areas (explicitly piecewise constant)
    # rather than a grid of point interpolation values, remain admissible.
    raw=xr.Dataset({"field":(("lat","lon"),np.full((6,6),198.5),
        dict(attrs,physical_definition="area-mean radiative flux density"))},
        coords=dict(lat=LAT,lon=LON),attrs=dict(crs="EPSG:4326",source_id="areal-sensor"))
    remap=run(replace(c,sources=(EcoDataBundle(raw),),target_lat=TARGET[0],target_lon=TARGET[1]),b)
    np.testing.assert_allclose(remap.field,198.5)


def test_true_area_background_plus_point_residual_is_not_a_verified_area_result():
    t=pd.Timestamp(TIME).tz_localize(None).to_datetime64()
    values=280.+3*(LAT-30)[:,None]+4*(LON-110)[None,:]
    area=xr.Dataset({"temperature":(("lat","lon"),values,dict(
        units="K",physical_variable="air_temperature",temporal_semantics="instantaneous",
        spatial_semantics="cell_mean",data_kind="continuous"))},
        coords=dict(lat=LAT,lon=LON,time=xr.DataArray(t,attrs={"time_basis":"UTC"})),
        attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="original-cell-area"))
    lon,lat=np.meshgrid([110.20,110.57,110.96],[30.16,30.59,30.99])
    obs=pd.DataFrame(dict(latitude=lat.ravel(),longitude=lon.ravel(),station_id=[f"site{i}" for i in range(9)],
        unit="K",variable="air_temperature",value=283+4*lat.ravel()%4+1.8*lon.ravel()%7,
        time=TIME,split="train",qc_flag="VALID"))
    points=table_dataset(obs,crs="EPSG:4326").assign_attrs(source_id="separate-measured-stations",source_role="measured",
        time_basis="UTC",temporal_semantics="instantaneous",ecodata_resource_role="observations",
        ecodata_resource_provenance="measured",ecodata_resource_for="original-cell-area",ecodata_resource_variable="temperature")
    c=AlgorithmContext((EcoDataBundle(area),EcoDataBundle(points)),"temperature","continuous",
        target_lat=TARGET[0],target_lon=TARGET[1],observations=obs,model_constraints={"unit":"K"})
    res=operation("Residual","fusion.residual",["source:0","source:1"])
    estimated=run(c,res)
    assert np.max(abs(estimated.temperature.values-area.temperature.values))>.2
    assert estimated.temperature.attrs["spatial_semantics"]=="grid_estimate"
    assert estimated.background_value.attrs["spatial_semantics"]=="cell_mean"
    np.testing.assert_array_equal(estimated.background_value,area.temperature)
    b=operation("Area","spatial.regrid.conservative",["Residual"])
    with pytest.raises(DAGError,match="Conservative regridding requires cell_mean or flux"):
        run(c,res,b)
    unaltered=run(replace(c,sources=(EcoDataBundle(area),),observations=None),dict(b,parents=["source:0"]))
    assert unaltered.temperature.attrs["spatial_semantics"]=="cell_mean"


def _area_temperature(lat,lon,*,source_id):
    y,x=np.meshgrid(np.asarray(lat)-30,np.asarray(lon)-110,indexing="ij")
    vals=281+4.9*x+2.1*y+.9*x*y+.42*np.sin(2*x)
    t=pd.Timestamp(TIME).tz_localize(None).to_datetime64()
    return xr.Dataset({"temperature":(("lat","lon"),vals,dict(
            units="K",physical_variable="air_temperature",temporal_semantics="instantaneous",
            spatial_semantics="cell_mean",data_kind="continuous"))},
        coords=dict(lat=list(lat),lon=list(lon),time=xr.DataArray(t,attrs={"time_basis":"UTC"})),
        attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id=source_id,spatial_semantics="cell_mean"))


@pytest.mark.parametrize("conservative",["spatial.conservative","spatial.regrid.conservative"])
def test_edk_drift_area_does_not_define_point_prediction_support(conservative):
    raw=_area_temperature(LAT,LON,source_id="independent-operational-drift")
    y,x=np.meshgrid(LAT[1:-1],LON[1:-1],indexing="ij")
    u,v=x.ravel()-110,y.ravel()-30
    obs=pd.DataFrame(dict(latitude=y.ravel(),longitude=x.ravel(),time=TIME,split="train",
        source_id="independent-measured-stations",station_id=[f"observed{i}" for i in range(len(u))],
        unit="K",variable="air_temperature",qc_flag="VALID",
        value=283+5.25*u+2.22*v+1.03*u*v+.35*np.sin(2.1*u)+.11*np.cos(3*u+4*v)))
    c=AlgorithmContext((EcoDataBundle(raw),),"temperature","continuous",tuple(LAT),tuple(LON),
        observations=obs,parameters={"observation_crs":"EPSG:4326"},model_constraints={"unit":"K"})
    a=operation("Kriged","fusion.kriging_edk",["source:0"],minimum_drift_cv_r2=.25)
    prediction=run(c,a)
    assert prediction.temperature.attrs["spatial_semantics"]==prediction.attrs["spatial_semantics"]=="grid_estimate"
    assert "point predictions" in prediction.temperature.attrs["spatial_support_basis"]
    assert prediction.attrs["source_role"]==prediction.temperature.attrs["source_role"]=="model_estimate"
    assert prediction.attrs["ecodata_resource_provenance"]=="model_estimate"
    assert np.max(np.abs(prediction.temperature.values-raw.temperature.values))>1
    b=operation("Area",conservative,["Kriged"])
    with pytest.raises(DAGError,match="Conservative regridding requires cell_mean or flux"):
        run(c,a,b)
    c=replace(c,target_lat=TARGET[0],target_lon=TARGET[1])
    b=dict(b,parents=["source:0"])
    with pytest.raises(DAGError,match="Conservative regridding requires cell_mean or flux"):
        run(replace(c,sources=(EcoDataBundle(prediction),)),b)
    remap=run(c,b)
    assert remap.temperature.shape==(3,3)
    assert remap.temperature.attrs["spatial_semantics"]=="cell_mean"


@pytest.mark.parametrize("algorithm",["raster_task.station.pykrige_ordinary","raster_task.spatial.nearest"])
def test_raster_centre_approximation_cannot_claim_new_coarse_area_consistency(algorithm):
    raw=_area_temperature(LAT,LON,source_id="independent-raw-background")
    y,x=(30.19,30.43,30.67,30.91),(110.18,110.42,110.66,110.90)
    fine=_area_temperature(y,x,source_id="independent-fine-area-control")
    coarse=_area_temperature((30.31,30.79),(110.30,110.78),source_id="separate-coarse-area")
    coarse.temperature.values[:]=[[283.1,285.7],[284.6,286.8]]
    c=AlgorithmContext((EcoDataBundle(raw),),"temperature","continuous",y,x,
        parameters={"coarse_reference":coarse},model_constraints={"unit":"K"})
    a=operation("Interpolated",algorithm,["source:0"])
    interpolated=run(c,a)
    assert interpolated.temperature.attrs["spatial_semantics"]==interpolated.attrs["spatial_semantics"]=="grid_estimate"
    b=operation("QP","raster_task.coarse_consistency",["Interpolated"])
    with pytest.raises(DAGError,match="same declared physical variable, unit and pixel support"):
        run(c,a,b)
    control=run(replace(c,sources=(EcoDataBundle(fine),)),dict(b,parents=["source:0"]))
    assert control.temperature.attrs["spatial_semantics"]=="cell_mean"
    assert np.max(np.abs(control.temperature.values-fine.temperature.values))>.1


def test_nearest_identity_preserves_area_only_when_explicit_cell_footprints_match():
    y,x=(30.19,30.43,30.67,30.91),(110.18,110.42,110.66,110.90)
    raw=_area_temperature(y,x,source_id="original-cell-means")
    for axis,coord in (("lat",y),("lon",x)):
        name=axis+"_bounds"
        coord=np.asarray(coord)
        raw[name]=((axis,"bounds"),np.column_stack((coord-.12,coord+.12)))
        raw[axis].attrs["bounds"]=name
    headers=raw.drop_vars("temperature").copy(deep=True)
    c=AlgorithmContext((EcoDataBundle(raw),),"temperature","continuous",y,x,
        parameters={"target_grid":headers},model_constraints={"unit":"K"})
    a=operation("Nearest","raster_task.spatial.nearest",["source:0"])
    identical=run(c,a)
    np.testing.assert_array_equal(identical.temperature,raw.temperature)
    assert identical.temperature.attrs["spatial_semantics"]=="cell_mean"
    moved=headers.copy(deep=True)
    moved.lat_bounds.values[1,1]+=.01
    moved.lat_bounds.values[2,0]+=.01
    changed_support=run(replace(c,parameters={"target_grid":moved}),a)
    np.testing.assert_array_equal(changed_support.temperature,raw.temperature)
    assert changed_support.temperature.attrs["spatial_semantics"]=="grid_estimate"
