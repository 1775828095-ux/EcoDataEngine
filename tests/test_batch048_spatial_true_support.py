"""Spatial support: not every real numerical result represents a true cell mean."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pytest
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch047_root_physical_pairs import ctx,temp,VAR
from test_batch042_category_fractions_raster_nonnegative_noop import ctx as native_classes,V as LAND
from test_batch041_root_verified_calendar_and_nearest import genuine_spatial_bounds


def targets(d):
    y0,y1=d.lat.values[[0,-1]]+[.06,-.06]
    x0,x1=d.lon.values[[0,-1]]+[.07,-.07]
    py=np.r_[y0,y0,y1,y1,d.lat.values[2]+.03,np.linspace(y0+.11,y1-.13,7)]
    px=np.r_[x0,x1,x0,x1,d.lon.values[2]+.035,np.linspace(x0+.10,x1-.13,7)[[2,5,1,6,0,4,3]]]
    wy=np.linspace(y0+.12,y1-.11,7)
    wx=np.linspace(x0+.10,x1-.13,5)
    p=xr.Dataset({VAR:("point",np.zeros(len(px)),dict(units="K",spatial_semantics="point",physical_variable="air_temperature"))},
         coords=dict(point=np.arange(len(px)),lat=("point",py),lon=("point",px)),
         attrs=dict(crs="EPSG:4326",source_id="independent surveyed point geometry",source_role="target_geometry"))
    t=xr.Dataset(coords=dict(lat=wy,lon=wx),attrs=dict(crs="EPSG:4326",source_id="different approved geometry"))
    return p,t,np.c_[py,px]


@pytest.mark.parametrize("case,method",[(29,"linear"),(55,"cubic")])
def test_native_filled_cells_change_real_independent_target_geometry_values(case,method):
    d=temp("2026-05-20T03",3,point=True)
    d[VAR].values[1,2,2]=np.nan
    p,t,pts=targets(d)
    cs=(EcoDataBundle(d),EcoDataBundle(p),EcoDataBundle(t))
    c=replace(ctx(d),sources=cs,target_lat=tuple(t.lat.values),target_lon=tuple(t.lon.values))
    a=("a","reconstruction.grid_gap_"+method,["source:0"],{"grid_gap_recovery":True})
    b=("p","bridge.grid_to_points",["a","source:1"],{"method":"linear"})
    ops=[a,b]
    if case==55:
        ops.append(("g","bridge.points_to_grid",["p","source:2"],{"method":"linear"}))
    q=run(c,graph(*ops)).data.dataset
    av=run(c,graph(a)).data.dataset
    sample=[RegularGridInterpolator((av.lat,av.lon),row)(pts) for row in av[VAR].values]
    expected=np.array(sample if case==29 else [LinearNDInterpolator(pts,row)(
        np.stack(np.meshgrid(t.lat,t.lon,indexing="ij"),axis=-1)) for row in sample])
    np.testing.assert_allclose(q[VAR],expected,atol=1e-9,rtol=0)
    np.testing.assert_array_equal(q.time,d.time)
    assert q[VAR].attrs["spatial_semantics"]==("point_estimate" if case==29 else "grid_estimate")
    moved=d.copy(deep=True)
    moved[VAR].values[1,[1,2,2,3],[2,1,3,2]]+=1.27
    out=run(replace(c,sources=(EcoDataBundle(moved),*cs[1:])),graph(*ops)).data.dataset
    delta=float(abs(q[VAR]-out[VAR]).max())
    assert delta>.7
    netcdf(q,VAR)
    print(json.dumps(dict(case=case,numeric=True,only_native_A_changes_B_K=delta,NetCDF=True)))


def test_nominal_point_samples_do_not_acquire_true_polygon_class_support():
    d=temp("2026-05-20T03",3,point=True)
    p,t,_=targets(d)
    p=p.drop_vars(VAR)
    p[LAND]=("point",np.resize([1,4,8],len(p.point)),dict(units="1",physical_variable="nominal_land_cover",
        spatial_semantics="point_category",data_kind="categorical"))
    p.attrs.update(source_role="measured")
    c=replace(ctx(d),sources=(EcoDataBundle(p),EcoDataBundle(t)),variable=LAND,semantic_type="categorical",
              target_lat=tuple(t.lat.values),target_lon=tuple(t.lon.values),
              parameters={"spatial_semantics":"cell_category"},model_constraints={"unit":"1"})
    a=("a","bridge.points_to_grid",["source:0","source:1"],{"method":"nearest"})
    b=("b","spatial.xarray_fractions",["a"],{})
    q=run(c,graph(a)).data.dataset
    assert set(np.unique(q[LAND]))<={1,4,8} and q[LAND].attrs["spatial_semantics"]=="category_point_estimate"
    assert q[LAND].attrs["areal_support_status"]=="unverified_centre_estimate"
    with pytest.raises(ValueError,match="nearest sample"):
        run(c,graph((a[0],a[1],a[2],{"method":"idw"})))
    with pytest.raises(ValueError,match="cell-category support"):
        run(c,graph(a,b))
    with xr.open_dataset(BytesIO(artifact(q,"categorical-centres-not-areas.nc",LAND)[0][1])) as r:
        x=r.load()
    with pytest.raises(ValueError,match="cell-category support"):
        run(replace(c,sources=(EcoDataBundle(x),)),graph(("fresh","spatial.xarray_fractions",["source:0"],{})))
    nc=native_classes();raw=genuine_spatial_bounds(nc.sources[0].dataset)
    z=run(replace(nc,sources=(EcoDataBundle(raw),)),graph(("valid","spatial.xarray_fractions",["source:0"],{}))).data.dataset
    assert bool(((z[LAND]>0)&(z[LAND]<1)).any())
    netcdf(z,LAND)
    print(json.dumps(dict(case=25,nominal_role_guard=True,manual_label_refused=True,independent_native_area=True,NetCDF=True)))


def test_station_rf_bin_median_remains_only_a_statistic_of_predicted_centres():
    from test_batch048_actual_station_rf_and_gap_roles import rf,V
    c,d,o,_,_=rf()
    native=xr.Dataset(coords=dict(lat=d.lat.values.reshape(3,2).mean(1),lon=d.lon.values.reshape(3,2).mean(1)),
         attrs=dict(crs="EPSG:4326",source_id="approved distinct receiving area cells"))
    c=replace(c,parameters={**c.parameters,"target_grid":native,"feature_groups":{"background":["wind","temperature"]}})
    a=("a","fusion.station_rf_background",["source:0"],{})
    b=("b","spatial.xarray_median",["a"],{})
    prior=run(c,graph(a)).data.dataset
    out=run(c,graph(a,b)).data.dataset
    np.testing.assert_allclose(out[V],np.median(prior[V].values.reshape(3,2,3,2),axis=(1,3)),atol=1e-9,rtol=0)
    assert out[V].attrs["spatial_statistic"]=="sample_median"
    assert out[V].attrs["spatial_semantics"]=="grid_estimate"
    assert out[V].attrs["areal_support_status"]=="unverified_centre_estimate"
    np.testing.assert_array_equal(out.time,prior.time)
    pulled=o.copy(deep=True);pulled["value"]+=.73
    changed=run(replace(c,observations=pulled),graph(a,b)).data.dataset
    effect=float(abs(out[V]-changed[V]).max());assert effect>.35
    netcdf(out,V)
    print(json.dumps(dict(case=57,numeric=True,A_only_causal=effect,NetCDF=True)))
