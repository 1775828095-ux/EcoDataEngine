"""Previously unverified chart: centre estimates, exact UTC, stable complete data."""
from dataclasses import replace
import json

import numpy as np
import pytest
import xarray as xr
from pyproj import CRS, Transformer
from scipy.interpolate import LinearNDInterpolator, PchipInterpolator

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import SchemaError
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from test_batch021_history_output_directions import graph, run, netcdf
from test_batch024_prior_exact_spatial import backend_report

VAR="temperature"
AT=np.datetime64("2025-04-27T10:00:00","ns")
MEAN="spatial.xarray_mean"
NEAREST="spatial.regrid.nearest"
PCHIP="raster_task.pchip"
B="raster_task.station.metpy_linear"

def geometry(y,x,identity,time=None):
    z=xr.Dataset(coords={"lat":y,"lon":x},attrs={"crs":"EPSG:4326","source_id":identity})
    if time is not None:
        z=z.assign_coords(time=time);z.time.attrs["time_basis"]="UTC"
    return z

def shape(method,phase=0,flip=False):
    lat=np.linspace(31.1+.1*phase,31.9+.1*phase,8)
    lon=np.linspace(111.5-.1*phase,112.2-.1*phase,8)
    y,x=np.indices((8,8))
    values=285+.20*y+.26*x+.021*x*y+.24*np.sin(.45*x+.73*y+.2*phase)+.032*x*x
    raw=geometry(lat,lon,"orig-registered-forecast-"+str(phase),AT+np.timedelta64(phase,"h"))
    raw.attrs.update(source_role="simulation",time_basis="UTC")
    raw[VAR]=(("lat","lon"),values,dict(units="K",physical_variable="air_temperature",data_kind="continuous",
          temporal_semantics="instantaneous",spatial_semantics="grid_estimate",source_role="simulation"))
    if method==MEAN:
        ys=lat.reshape(4,2).mean(1)
        xs=lon.reshape(4,2).mean(1)
    else:
        ys=np.linspace(lat[0]+.032,lat[-1]-.072,5)
        xs=np.linspace(lon[0]+.028,lon[-1]-.065,5)
    mid=geometry(ys,xs,"approved-intermediate-centres")
    query=geometry(np.linspace(ys[0]+.025,ys[-1]-.034,4),
                   np.linspace(xs[0]+.036,xs[-1]-.029,5),"approved-final-centres",
                   raw.time.values)
    if flip:
        raw[VAR].values[2:5,2:5]+=.86
    return raw,mid,query

def context(raw,mid,query,*,scoped=False):
    params=({"target_grid":query,"centre_intermediate_target_grid":mid} if scoped else {"target_grid":mid})
    return AlgorithmContext((EcoDataBundle(raw),),VAR,"continuous",tuple(query.lat.values),tuple(query.lon.values),
            parameters=params,model_constraints={"unit":"K"})

def ref_linear(upstream,query):
    Y,X=np.meshgrid(query.lat.values,query.lon.values,indexing="ij")
    y,x=np.meshgrid(upstream.lat.values,upstream.lon.values,indexing="ij")
    local=CRS.from_proj4(f"+proj=aeqd +lat_0={Y.mean()} +lon_0={X.mean()} +datum=WGS84 +units=m")
    transform=Transformer.from_crs("EPSG:4326",local,always_xy=True)
    u,v=transform.transform(x.ravel(),y.ravel())
    U,V=transform.transform(X,Y)
    return LinearNDInterpolator(np.c_[u,v],upstream[VAR].values.ravel())(U,V)

def pair(method, p=0, *, scoped=False):
    raw,mid,query=shape(method,p)
    c=context(raw,mid,query,scoped=scoped)
    a=("A",method,["source:0"],{})
    b=("B",B,["A"],{})
    standalone=replace(c,target_lat=tuple(mid.lat.values),target_lon=tuple(mid.lon.values),
                       parameters={"target_grid":mid})
    prior=run(standalone,graph(a)).data.dataset
    assert np.array_equal(prior.lat,mid.lat) and np.array_equal(prior.lon,mid.lon)
    found=run(c,graph(a,b))
    out=found.data.dataset
    assert backend_report(found,B)["boundary_extended_pixels"]==0
    assert out.time.ndim==0 and out.time.values==raw.time.values
    np.testing.assert_array_equal(out.lat,query.lat)
    np.testing.assert_array_equal(out.lon,query.lon)
    np.testing.assert_allclose(out[VAR],ref_linear(prior,query),rtol=0,atol=1e-10)
    if method==MEAN:
        np.testing.assert_allclose(prior[VAR],raw[VAR].values.reshape(4,2,4,2).mean((1,3)),atol=1e-10,rtol=0)
    if method==NEAREST:
        np.testing.assert_allclose(prior[VAR],raw[VAR].sel(lat=mid.lat,lon=mid.lon,method="nearest"),atol=1e-10,rtol=0)
    if method==PCHIP:
        actual=PchipInterpolator(raw.lon,PchipInterpolator(raw.lat,raw[VAR].values,axis=-2)(mid.lat),axis=-1)(mid.lon)
        np.testing.assert_allclose(prior[VAR],actual,atol=1e-10,rtol=0)
    raw_plus,_,_=shape(method,p,True)
    changed=run(replace(c,sources=(EcoDataBundle(raw_plus),)),graph(a,b)).data.dataset
    delta=float(abs(changed[VAR]-out[VAR]).max())
    assert delta>.29
    netcdf(out,VAR)
    print("STATION50 "+json.dumps(dict(method=method,case=p,upstream_impact_K=delta,
         utc=str(out.time.values),points=int(out[VAR].size),oracle_max_K=float(np.max(abs(out[VAR].values-ref_linear(prior,query)))),NC=True)))
    return c,a,b

@pytest.mark.parametrize("method",[MEAN,NEAREST])
@pytest.mark.parametrize("phase",[0,1])
def test_early_mean_nearest_metpy_complete_existing_controls(method,phase):
    pair(method,phase,scoped=method==NEAREST)

@pytest.mark.parametrize("phase",[0,1])
def test_early_pchip_then_distinct_metpy_needs_typed_intermediate(phase):
    pair(PCHIP,phase,scoped=True)

@pytest.mark.parametrize("defect",["time","outside","held","same","values","detached","wrong_crs","unverified_clock"])
def test_same_grid_and_forged_geometries_do_not_count(defect):
    raw,mid,goal=shape(PCHIP)
    a=("A",PCHIP,["source:0"],{})
    b=("B",B,["A"],{})
    if defect=="time":goal=goal.assign_coords(time=AT+np.timedelta64(12,"m"));goal.time.attrs["time_basis"]="UTC"
    if defect=="outside":goal=goal.assign_coords(lat=goal.lat.values-.18)
    if defect=="held":mid=mid.assign_attrs(split="holdout")
    if defect=="same":goal=geometry(mid.lat.values,mid.lon.values,"different name, same centres",AT)
    if defect=="values":mid=mid.assign(secret=(("lat","lon"),np.ones((mid.sizes["lat"],mid.sizes["lon"]))))
    if defect=="wrong_crs":goal=goal.assign_attrs(crs="EPSG:32651")
    if defect=="unverified_clock":raw.time.attrs.clear();raw.attrs.pop("time_basis")
    c=context(raw,mid,goal,scoped=True)
    if defect=="detached":
        with pytest.raises(SchemaError,match="exact live spatial producer"):
            run(c,graph(("B",B,["source:0"],{})))
    else:
        with pytest.raises(ValueError,match="UTC|geometry-only|strictly inside"):
            run(c,graph(a,b))
