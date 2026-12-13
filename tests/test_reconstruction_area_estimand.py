"""A comparable fine-pixel estimate isn't verified areal support."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.autonomous_field import measured
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.raster_reconstruction_task import edges
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_areal_support_boundaries import _area_temperature, operation, run

VARIABLE="temperature"
LAT,LON=(30+.25*np.arange(6),110+.25*np.arange(6))
TARGET=(tuple(30+np.array([.19,.43,.67,.91])),tuple(110+np.array([.18,.42,.66,.90])))
DATES=pd.date_range("2025-06-14T12:20:00",periods=3,freq="D")


def bounded(ds):
    for axis in ("lat","lon"):
        edge=edges(ds[axis])
        name=axis+"_bounds"
        ds[name]=((axis,"bounds"),np.column_stack((edge[:-1],edge[1:])))
        ds[axis].attrs["bounds"]=name
    return ds


def timed_grid(lat,lon,source,indices):
    one=bounded(_area_temperature(lat,lon,source_id=source))
    one[VARIABLE].attrs["physical_definition"]="near-surface air temperature"
    values=one[VARIABLE].values[None,:,:]+np.array(indices)[:,None,None]*.7
    ds=one.drop_vars((VARIABLE,"time"))
    ds=ds.assign_coords(time=DATES[list(indices)])
    ds[VARIABLE]=(("time","lat","lon"),values,dict(one[VARIABLE].attrs))
    ds.time.attrs["time_basis"]="UTC"
    return ds


@pytest.mark.parametrize("conservative",["spatial.conservative","spatial.regrid.conservative"])
def test_visible_estimate_scores_only_on_native_footprints_but_is_not_conservative(conservative):
    fine=timed_grid(LAT,LON,"independent-fine-raw",(0,2))
    coarse=timed_grid((29.95,30.625,31.30),(109.95,110.625,111.30),"independent-coarse-raw",(0,1,2))
    fine_save=fine.copy(deep=True)
    c=AlgorithmContext((EcoDataBundle(fine),EcoDataBundle(coarse)),VARIABLE,"continuous",
        tuple(LAT),tuple(LON),parameters={"raster_target_times":[str(t) for t in DATES]},
        model_constraints={"unit":"K"})
    a=operation("Anchored","fusion.visible_anchor_residual",["source:0","source:1"],
        fine_index=0,residual_strength=.8)
    actual=run(c,a)
    for scope in (actual.attrs,actual[VARIABLE].attrs):
        assert scope["spatial_semantics"]=="cell_mean"
        assert scope["areal_support_status"]=="unverified_centre_estimate"
        assert scope["source_role"]=="model_estimate"
    assert measured(actual,fine[VARIABLE],c)["denominator"]==72
    xr.testing.assert_identical(fine,fine_save)
    b=operation("Aggregate",conservative,["Anchored"])
    with pytest.raises(DAGError,match="verified areal support"):
        run(c,a,b)
    # Storage must not erase the physical boundary, even for an old export
    # that still has the specific reconstruction provenance but no new tag.
    product,_=artifact(actual,"anchor.nc",VARIABLE)
    with xr.open_dataset(BytesIO(product[1]),decode_coords="all") as exported:
        reopened=exported.load()
    assert reopened.attrs["areal_support_status"]==reopened[VARIABLE].attrs["areal_support_status"]=="unverified_centre_estimate"
    into=replace(c,sources=(EcoDataBundle(reopened),),target_lat=tuple(LAT[::2]+.125),
                 target_lon=tuple(LON[::2]+.125))
    b=dict(b,parents=["source:0"])
    with pytest.raises(DAGError,match="verified areal support"):
        run(into,b)
    earlier=reopened.copy(deep=True)
    for attrs in (earlier.attrs,earlier[VARIABLE].attrs):
        attrs.pop("areal_support_status")
    with pytest.raises(DAGError,match="verified areal support"):
        run(replace(into,sources=(EcoDataBundle(earlier),)),b)
    valid=run(replace(into,sources=(EcoDataBundle(fine),)),b)
    assert valid[VARIABLE].attrs["spatial_semantics"]=="cell_mean"

    # A new lattice no longer estimates the same native cell footprints.
    moved=run(replace(c,target_lat=TARGET[0],target_lon=TARGET[1]),a)
    assert moved[VARIABLE].attrs["spatial_semantics"]=="grid_estimate"
    assert "lat_bounds" not in moved and "lon_bounds" not in moved
    different_support=fine.drop_vars(VARIABLE).copy(deep=True)
    different_support.lat_bounds.values[1,1]+=.01
    different_support.lat_bounds.values[2,0]+=.01
    different_support.lat.encoding["bounds"]=different_support.lat.attrs.pop("bounds")
    shifted=run(replace(c,parameters=dict(c.parameters,target_grid=different_support)),a)
    assert shifted[VARIABLE].attrs["spatial_semantics"]=="grid_estimate"


def test_actual_coarse_qp_rejects_tagged_estimates_on_either_input_and_keeps_true_area():
    y,x=TARGET
    original=bounded(_area_temperature(y,x,source_id="fine-area"))
    true_coarse=bounded(_area_temperature((30.31,30.79),(110.30,110.78),source_id="coarse-area"))
    true_coarse[VARIABLE].values[:]=[[283.1,285.7],[284.6,286.8]]
    c=AlgorithmContext((EcoDataBundle(original),),VARIABLE,"continuous",y,x,
        parameters={"coarse_reference":true_coarse},model_constraints={"unit":"K"})
    b=operation("QP","raster_task.coarse_consistency",["source:0"])
    estimated=original.copy(deep=True)
    estimated[VARIABLE].attrs["areal_support_status"]="unverified_centre_estimate"
    with pytest.raises(DAGError,match="verified areal support"):
        run(replace(c,sources=(EcoDataBundle(estimated),)),b)
    false_coarse=true_coarse.assign_attrs(data_role="cross_sensor_residual_reconstruction")
    with pytest.raises(DAGError,match="verified areal support"):
        run(replace(c,parameters={"coarse_reference":false_coarse}),b)
    p=operation("Pchip","raster_task.pchip",["source:0"])
    source=bounded(_area_temperature(LAT,LON,source_id="native-different-raster"))
    moved=replace(c,sources=(EcoDataBundle(source),))
    prediction=run(moved,p)
    assert prediction[VARIABLE].attrs["spatial_semantics"]=="grid_estimate"
    with pytest.raises(DAGError,match="same declared physical variable, unit and pixel support"):
        run(moved,p,dict(b,parents=["Pchip"]))
    exact=run(c,p)
    assert exact[VARIABLE].attrs["spatial_semantics"]=="cell_mean"
    np.testing.assert_allclose(exact[VARIABLE],original[VARIABLE])
    changed_bounds=original.drop_vars(VARIABLE).copy(deep=True)
    changed_bounds.lat_bounds.values[1,1]+=.01
    changed_bounds.lat_bounds.values[2,0]+=.01
    changed_bounds.lat.encoding["bounds"]=changed_bounds.lat.attrs.pop("bounds")
    shifted=run(replace(c,parameters=dict(c.parameters,target_grid=changed_bounds)),p)
    np.testing.assert_allclose(shifted[VARIABLE],original[VARIABLE])
    assert shifted[VARIABLE].attrs["spatial_semantics"]=="grid_estimate"
    valid=run(c,b)
    assert valid[VARIABLE].attrs["spatial_semantics"]=="cell_mean"
    assert np.max(np.abs(valid[VARIABLE].values-original[VARIABLE].values))>.1
