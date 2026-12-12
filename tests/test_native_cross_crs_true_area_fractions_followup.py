"""Trial: a true area operation from original classes, never relabeled nearest output."""
from dataclasses import replace
from io import BytesIO
import json
import numpy as np
import pytest
import xarray as xr
from pyproj import Transformer

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph, run
from test_batch041_root_verified_calendar_and_nearest import genuine_spatial_bounds
from test_batch042_category_fractions_raster_nonnegative_noop import ctx as initial, V

B=("B","spatial.xarray_fractions",["source:0"],{})


def fixture():
    c=initial()
    y=37.315+.071*np.arange(8);x=-123.615+.071*np.arange(8)
    raw=genuine_spatial_bounds(c.sources[0].dataset.assign_coords(lat=y,lon=x))
    start_lat,end_lat=y[0]-.0355,y[-1]+.0355
    start_lon,end_lon=x[0]-.0355,x[-1]+.0355
    t=Transformer.from_crs("EPSG:4326","EPSG:32610",always_xy=True)
    xs,ys=t.transform([start_lon,end_lon,end_lon,start_lon],[start_lat,start_lat,end_lat,end_lat])
    def inside(z):
        mn,mx=min(z),max(z)
        return np.linspace(.84*mn+.16*mx,.16*mn+.84*mx,6)
    x_edges,y_edges=inside(xs),inside(ys)
    r=xr.Dataset(dict(x_bounds=(("x","bounds"),np.column_stack((x_edges[:-1],x_edges[1:]))),
                      y_bounds=(("y","bounds"),np.column_stack((y_edges[:-1],y_edges[1:])))),
                 coords=dict(x=(x_edges[:-1]+x_edges[1:])/2,y=(y_edges[:-1]+y_edges[1:])/2),
                 attrs=dict(crs="EPSG:32610"))
    r.x.attrs.update(units="m",bounds="x_bounds");r.y.attrs.update(units="m",bounds="y_bounds")
    return replace(c,sources=(EcoDataBundle(raw),),target_lat=tuple(r.y.values),target_lon=tuple(r.x.values),
           parameters={"target_grid":r}),raw,r


def output(c,*op):
    return run(c,graph(*op)).data.dataset


def test_original_native_area_registered_path_reaches_distinct_true_projected_grid():
    c,d,ref=fixture()
    q=output(c,B)
    assert q[V].dims==("category","time","y","x") and q.attrs["crs"]=="EPSG:32610"
    assert bool(((q[V]>0)&(q[V]<1)).any())
    assert q[V].attrs["areal_support_status"]=="explicit_polygon_overlap"
    assert "Shapely" in q.attrs["algorithm_backend"] and "PROJ" in q.attrs["algorithm_backend"]
    np.testing.assert_allclose(q[V].sum("category"),1.,rtol=0,atol=2.e-8)
    np.testing.assert_array_equal(q.time,d.time)
    for ax in ("x","y"):np.testing.assert_array_equal(q[ax+"_bounds"],ref[ax+"_bounds"])
    e=d.copy(deep=True);e[V].values[1,2,2]=8. if e[V].values[1,2,2]!=8. else 4.
    q2=output(replace(c,sources=(EcoDataBundle(e),)),B)
    div=abs(q2[V]-q[V])
    np.testing.assert_array_equal(div.values[:,[0,2,3]],0.)
    delta=float(div.max());assert delta>.1
    f,_=artifact(q,"original-area-polygon-shares.nc",V)
    with xr.open_dataset(BytesIO(f[1])) as nc:
        np.testing.assert_array_equal(nc[V],q[V])
        for axis in ("x","y","time"):np.testing.assert_array_equal(nc[axis],q[axis])
    print(json.dumps(dict(scope="authorized original cells to explicit different geometry",
                          changed_original_native_class_changes_B_area_share=delta,netcdf=True)))


@pytest.mark.parametrize("fault",["false_nearest_footprint","missing_original_bounds","incomplete_target_orbit","holds_new_clock"])
def test_only_true_complete_original_and_destination_footprints_are_usable(fault):
    c,d,r=fixture()
    if fault=="false_nearest_footprint":
        d[V].attrs["areal_support_status"]="unverified_centre_estimate"
    elif fault=="missing_original_bounds":
        d=d.drop_vars(d.lat.attrs["bounds"])
    elif fault=="incomplete_target_orbit":
        r=r.assign_coords(x=r.x+18000.)
        r.x.attrs.update(bounds="x_bounds",units="m")
        r.x_bounds.values[:]+=18000.
    else:
        r=r.assign_coords(time=np.datetime64("2027-09-03"))
    with pytest.raises(ValueError,match="area categories|explicitly declared|Incomplete original physical|new clock"):
        output(replace(c,sources=(EcoDataBundle(d),),parameters={"target_grid":r}),B)


def test_bounded_categories_keep_actual_original_time_edges_on_new_spatial_grid():
    c,d,_=fixture()
    start=d.time.values
    end=start+np.timedelta64(12,"h")
    d["category_time_bounds"]=(("time","time_vertices"),np.column_stack((start,end)))
    d.time.attrs["bounds"]="category_time_bounds"
    d.time.encoding["units"]=d.category_time_bounds.encoding["units"]="hours since 2000-01-01"
    altered=replace(c,sources=(EcoDataBundle(d),))
    q=output(altered,B)
    assert q.time.attrs["bounds"]=="category_time_bounds" and q.attrs["time_basis"]=="UTC"
    np.testing.assert_array_equal(q.category_time_bounds,d.category_time_bounds)
    with xr.open_dataset(BytesIO(artifact(q,"actual-category-interval.nc",V)[0][1])) as reloaded:
        np.testing.assert_array_equal(reloaded.category_time_bounds,d.category_time_bounds)
        np.testing.assert_array_equal(reloaded.time,d.time)
    wrong=d.copy(deep=True)
    wrong["category_time_bounds"].values[1,1]=wrong["category_time_bounds"].values[0,0]
    with pytest.raises(ValueError,match="actual categorical UTC|ordered"):
        output(replace(c,sources=(EcoDataBundle(wrong),)),B)
