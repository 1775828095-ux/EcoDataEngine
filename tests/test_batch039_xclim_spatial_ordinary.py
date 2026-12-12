"""Run exact B39 #045 with the official writable Xclim worker."""
from dataclasses import replace
import json
import numpy as np
from pykrige.ok import OrdinaryKriging
from pyproj import CRS, Transformer
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch035_median_gp_quality_time import known_day,ctx,VAR

def test_045_actual_full_leap_feb_then_spatial_ordinary_from_real_month():
    settings={"target_frequency":"MS","statistic":"mean","temporal_semantics":"interval_mean","ape_complete_periods":True}
    d=known_day("2024-02-01",29)
    d[VAR].attrs.update(physical_definition="Modeled native true daily average air temperature at spatial cell centres",spatial_semantics="grid_estimate")
    y=tuple(np.linspace(float(d.lat.values[0])+.035,float(d.lat.values[-1])-.08,5))
    x=tuple(np.linspace(float(d.lon.values[0])+.027,float(d.lon.values[-1])-.064,6))
    c=replace(ctx(d),target_lat=y,target_lon=x,model_constraints={"unit":"K"})
    A=("A","temporal.xclim_statistics",["source:0"],settings)
    B=("B","raster_task.station.pykrige_ordinary",["A"],{})
    st=run(c,graph(A)).data.dataset
    result=run(c,graph(A,B))
    out=result.data.dataset
    np.testing.assert_allclose(st[VAR].isel(time=0),d[VAR].values.mean(axis=0),atol=1.e-9,rtol=0)
    assert [n["algorithm"] for n in result.report["graph"]["nodes"]]==["temporal.xclim_statistics","raster_task.station.pykrige_ordinary"]
    yy,xx=np.meshgrid(y,x,indexing="ij")
    sy,sx=np.meshgrid(d.lat.values,d.lon.values,indexing="ij")
    dst=CRS.from_proj4(f"+proj=aeqd +lat_0={yy.mean()} +lon_0={xx.mean()} +datum=WGS84 +units=m")
    proj=Transformer.from_crs("EPSG:4326",dst,always_xy=True)
    estimated=OrdinaryKriging(*proj.transform(sx.ravel(),sy.ravel()),st[VAR].values.ravel(),variogram_model="linear",pseudo_inv=True)
    q,_=estimated.execute("points",*proj.transform(xx.ravel(),yy.ravel()))
    np.testing.assert_allclose(out[VAR],np.asarray(q).reshape(xx.shape),atol=1.e-9,rtol=0)
    np.testing.assert_array_equal(out.time_bounds,np.asarray(["2024-02-01","2024-03-01"],dtype="datetime64[ns]"))
    d2=d.copy(deep=True); d2[VAR].values[11]+=2.9
    perturbed=run(replace(c,sources=(EcoDataBundle(d2),)),graph(A,B)).data.dataset
    np.testing.assert_allclose(perturbed[VAR]-out[VAR],.1,atol=1.e-8,rtol=0)
    assert out[VAR].attrs["spatial_semantics"]=="grid_estimate" and out.time.ndim==0
    netcdf(out,VAR)
    print(json.dumps(dict(id=45,native_original_daily_samples=29,one_original_day_A_only_B_K=float((perturbed[VAR]-out[VAR]).max()),
           exact_estimates=int(out[VAR].size),netcdf=True,more_spatial_donors_are_not_measured=True)))
