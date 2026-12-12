"""Original area categories are not nearest centre estimates on CRS-warped cells."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
from pyproj import Transformer
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch041_root_verified_calendar_and_nearest import genuine_spatial_bounds
from test_batch042_category_fractions_raster_nonnegative_noop import ctx as base, V

A="bridge.reproject_crs"
B="spatial.xarray_fractions"


def make():
    c=base()
    d=c.sources[0].dataset.copy(deep=True)
    y=37.30+.07*np.arange(8)
    x=-123.56+.07*np.arange(8)
    d=genuine_spatial_bounds(d.assign_coords(lat=y,lon=x))
    return replace(c,sources=(EcoDataBundle(d),),
                   target_lat=tuple(y.reshape(4,2).mean(1)),target_lon=tuple(x.reshape(4,2).mean(1))),d


def go(c,*nodes):
    return run(c,graph(*nodes)).data.dataset


def test_041_actual_metric_warp_labels_are_not_new_verified_areas():
    c,d=make()
    a=("A",A,["source:0"],{"target_crs":"EPSG:32610","resampling":"nearest"})
    out=go(c,a)
    assert out[V].dims==("time","y","x") and out.x.attrs["units"]==out.y.attrs["units"]=="m"
    assert out[V].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
    assert out[V].attrs["spatial_semantics"]=="category_point_estimate"
    np.testing.assert_array_equal(out.time,d.time)
    lon,lat=Transformer.from_crs("EPSG:32610","EPSG:4326",always_xy=True).transform(*np.meshgrid(out.x,out.y))
    assert float(np.max(abs(lon[0,:]-lon[-1,:])))>1e-4
    x0=d.lon.values[0]-.035;y0=d.lat.values[0]-.035
    iy=np.floor((lat-y0)/.07).astype(int);ix=np.floor((lon-x0)/.07).astype(int)
    support=(0<=iy)&(iy<8)&(0<=ix)&(ix<8)&np.isfinite(out[V].values[0])
    assert support.sum()>30
    np.testing.assert_array_equal(out[V].values[:,support],d[V].values[:,iy[support],ix[support]])
    f,_=artifact(out,"actual-projected-class-centres.nc",V)
    with xr.open_dataset(BytesIO(f[1])) as q:
        assert q[V].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT and q.x.attrs["units"]=="m"
        np.testing.assert_array_equal(q[V],out[V])
    print(json.dumps(dict(case=41,real_metric_crs=True,transverse_lon_shift=float(np.max(abs(lon[0,:]-lon[-1,:]))),
                          independent_native_nearest_donors=True,netcdf=True)))


def test_041_subsequent_fractions_fail_live_and_after_reopen_but_original_area_works():
    c,d=make()
    geographic=("A",A,["source:0"],{"target_crs":"EPSG:4269","resampling":"nearest"})
    b=("B",B,["A"],{})
    f=go(c,geographic)
    assert f[V].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
    with pytest.raises(ValueError,match="confirmed cell-category support"):
        go(c,geographic,b)
    with pytest.raises(ValueError,match="confirmed cell-category support"):
        go(replace(c,parameters={**c.parameters,"spatial_semantics":"cell_category"}),geographic,b)
    raw,_=artifact(f,"actual-geographic-warp.nc",V)
    with xr.open_dataset(BytesIO(raw[1])) as q:
        geog=replace(c,sources=(EcoDataBundle(q.load()),))
        with pytest.raises(ValueError,match="confirmed cell-category support"):
            go(geog,("B",B,["source:0"],{}))
    exact=("A",A,["source:0"],{"target_crs":"EPSG:4326","resampling":"nearest"})
    v=go(c,exact,b)
    w=go(c,("B",B,["source:0"],{}))
    np.testing.assert_allclose(v[V],w[V])
    np.testing.assert_allclose(v[V].sum("category"),1.,atol=1e-10)
    assert bool(((v[V]>0)&(v[V]<1)).any())
    netcdf(w,V)
