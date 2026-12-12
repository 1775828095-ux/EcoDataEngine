"""The final MetPy target must not make its visible parent interpolate there first."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import LinearNDInterpolator
from pyproj import CRS, Transformer

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch027_affine_and_eqm_physical_routes import physical_grid,VAR

A="fusion.visible_anchor_residual"
B="raster_task.station.metpy_linear"


def scenario():
    d=physical_grid("2025-08-18",24,instantaneous=True)
    f=d.isel(time=[5,16]).copy(deep=True).assign_attrs(source_id="original-fine-instant-model")
    y=np.linspace(float(d.lat.min())-.06,float(d.lat.max())+.06,4)
    x=np.linspace(float(d.lon.min())-.05,float(d.lon.max())+.07,4)
    g=d.isel(time=[4,8,11,14,17]).interp(lat=y,lon=x,kwargs=dict(fill_value="extrapolate")).assign_attrs(
        source_id="independent-actual-coarse-model")
    yy,xx=np.indices((4,4));g[VAR].values[:]+=.13+.04*yy+.11*xx
    epoch=d.time.values[11]
    q=AlgorithmContext((EcoDataBundle(f),EcoDataBundle(g)),VAR,"continuous",tuple(f.lat.values),tuple(f.lon.values),
        parameters=dict(raster_target_times=[str(epoch)]),model_constraints={"unit":"K"})
    dy=np.linspace(float(f.lat.min())+.11,float(f.lat.max())-.08,4)
    dx=np.linspace(float(f.lon.min())+.075,float(f.lon.max())-.095,5)
    target=xr.Dataset(coords=dict(lat=dy,lon=dx),attrs=dict(crs="EPSG:4326",source_id="independently-reviewed-target"))
    c=replace(q,target_lat=tuple(dy),target_lon=tuple(dx),parameters={**q.parameters,"target_grid":target})
    a=("a",A,["source:0","source:1"],dict(fine_index=0,residual_strength=.63))
    b=("b",B,["a"],{})
    return c,q,f,g,a,b,target,epoch


def test_original_A_lattice_then_distinct_B_centres_native_UTC_and_positive_causality():
    c,q,f,g,a,b,t,epoch=scenario()
    r=run(c,graph(a,b))
    o=r.data.dataset
    full=run(q,graph(a)).data.dataset[VAR].values[0]
    zz,yy=np.meshgrid(t.lon.values,t.lat.values)
    xx0,yy0=np.meshgrid(f.lon.values,f.lat.values)
    dst=CRS.from_proj4(f"+proj=aeqd +lat_0={float(yy.mean())} +lon_0={float(zz.mean())} +datum=WGS84 +units=m")
    crs=Transformer.from_crs("EPSG:4326",dst,always_xy=True)
    x,y=crs.transform(xx0.ravel(),yy0.ravel())
    X,Y=crs.transform(zz,yy)
    desired=LinearNDInterpolator(np.c_[x,y],full.ravel())(X,Y)
    np.testing.assert_allclose(o[VAR],desired,rtol=0,atol=1e-10)
    assert o.time.dims==() and o.time.values==epoch
    p=f.copy(deep=True);p[VAR].values[1,-3:,-3:]+=.91
    v=g.copy(deep=True);v[VAR].values[2,1:3,1:3]+=.73
    alone_f=run(replace(c,sources=(EcoDataBundle(p),c.sources[1])),graph(a,b)).data.dataset
    alone_c=run(replace(c,sources=(c.sources[0],EcoDataBundle(v))),graph(a,b)).data.dataset
    assert min(float(abs(alone_f[VAR]-o[VAR]).max()),float(abs(alone_c[VAR]-o[VAR]).max()))>.25
    with xr.open_dataset(BytesIO(artifact(o,"actual-visible-to-metpy-new-raster.nc",VAR)[0][1])) as f1:
        np.testing.assert_array_equal(f1[VAR],o[VAR])
        np.testing.assert_array_equal(f1.time,o.time)


def test_preserve_no_change_scope_and_reject_forged_geometry_or_held_values():
    c,q,f,g,a,b,t,epoch=scenario()
    same=t.assign_coords(lat=f.lat.values,lon=f.lon.values)
    ext=t.assign_coords(lat=np.r_[float(f.lat.min())-.03,t.lat.values[1:]])
    tm=t.assign_coords(time=epoch+np.timedelta64(11,"m"))
    tm.time.attrs.update(time_basis="UTC")
    def apply(ds):
        return run(replace(c,target_lat=tuple(ds.lat.values),target_lon=tuple(ds.lon.values),
                   parameters={**c.parameters,"target_grid":ds}),graph(a,b))
    for invalid,expected in [(same,"no new information"),(ext,"strictly inside"),(tm,"different verified UTC"),
          (t.assign_attrs(split="holdout"),"protected scoring geometry"),
          (t.assign(fake=xr.DataArray(np.ones((4,5)),dims=("lat","lon"))),"not another numerical raster")]:
        with pytest.raises(ValueError,match=expected):apply(invalid)
    with pytest.raises(ValueError,match="protected scoring data"):
        run(replace(c,sources=(EcoDataBundle(f.assign_attrs(split="final_test")),c.sources[1])),graph(a,b))
    # The original standalone path remains bound to its independently
    # declared requested target, rather than changing it silently.
    standalone=run(c,graph(a)).data.dataset
    np.testing.assert_array_equal(standalone.lat,t.lat)
    np.testing.assert_array_equal(standalone.lon,t.lon)
