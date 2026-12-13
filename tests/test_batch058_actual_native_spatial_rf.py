"""Verified spatially transformed model centres are actual signed RF predictors."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from ecodata.algorithms.rf_native_spatial_predictors import PROOF

TIME=np.datetime64("2025-09-14T18:00","ns")
BG="fusion.station_rf_background"; JO="fusion.station_rf_joint"
AFFECTED=[
    ("constraint.declared_range_projection",BG),("spatial.xarray_mean",BG),
    ("raster_task.spatial.xarray_cubic",JO),("spatial.xarray_median",BG),
    ("spatial.xarray_cubic",BG),("spatial.xarray_median",JO),
    ("spatial.median_filter",BG),("spatial.regrid.nearest",JO),
    ("spatial.xarray_min",BG),("spatial.xarray_mean",JO),
]

def sample(a,b):
    fvc=a=="constraint.declared_range_projection"
    var="fvc" if fvc else "temperature"
    units="1" if fvc else "K"
    phys="fractional_vegetation_cover" if fvc else "air_temperature"
    x=110.07+.07*np.arange(8);y=29.88+.07*np.arange(8)
    iy,ix=np.indices((8,8))
    v=(.14+.041*iy+.039*ix+.006*iy*ix+.019*np.sin(.72*iy-.37*ix) if fvc else
       276.3+.35*iy+.47*ix+.082*iy*ix+.73*np.sin(.71*iy-.23*ix))
    if fvc:v[0,0]=-.19
    field=dict(units=units,data_kind="continuous",spatial_semantics="grid_estimate",
               physical_variable=phys,temporal_semantics="instantaneous",source_role="simulation")
    d=xr.Dataset({var:(("lat","lon"),v,field)},coords=dict(lat=y,lon=x,time=TIME),
           attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="actual native independent model",source_role="simulation"))
    d.time.attrs.update(timezone="UTC",time_basis="UTC")
    yy,xx=y,x
    if a in {"spatial.xarray_mean","spatial.xarray_median","spatial.xarray_min"}:
        yy=y.reshape(-1,2).mean(1);xx=x.reshape(-1,2).mean(1)
    if a in {"spatial.xarray_cubic","raster_task.spatial.xarray_cubic","spatial.regrid.nearest"}:
        yy=y[1:-1]+.018;xx=x[1:-1]-.014
    if a=="raster_task.spatial.xarray_cubic":
        d=d.expand_dims("time");d[var]=d[var].transpose("time","lat","lon")
    g=xr.Dataset(coords=dict(lat=yy,lon=xx),attrs=dict(crs="EPSG:4326",source_id="explicit original receiver"))
    oy,ox=np.meshgrid(np.linspace(yy[0]+.005,yy[-1]-.004,4),np.linspace(xx[0]+.005,xx[-1]-.004,4),indexing="ij")
    j=np.arange(16);nums=.21+.029*j+.02*np.sin(j*.73) if fvc else 277.+.53*j+.25*np.sin(j*.64)
    obs=pd.DataFrame(dict(latitude=oy.ravel(),longitude=ox.ravel(),time=pd.Timestamp(TIME).tz_localize("UTC"),
        unit=units,variable=phys,split="train",qc_flag="VALID",source_role="measured",
        station_id=[f"real-sensor-{k}" for k in j],value=nums))
    obs.attrs.update(crs="EPSG:4326",source_id="independent original same-hour stations",source_role="measured",
                     temporal_semantics="instantaneous",time_basis="UTC")
    gy,gx=np.indices((len(yy),len(xx)))
    met=xr.Dataset(dict(humidity=(("lat","lon"),40.+2.1*gy+.31*gx+.07*gx*gy,
         dict(units="%",physical_variable="relative_humidity",temporal_semantics="instantaneous"))),
         coords=dict(lat=yy,lon=xx,time=TIME),attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="independent actual meteorological archive"))
    met.time.attrs.update(timezone="UTC")
    c=AlgorithmContext((EcoDataBundle(d),),var,"continuous",tuple(yy),tuple(xx),observations=obs,
        auxiliaries=(met,) if b==JO else (),parameters={"target_grid":g,"observation_crs":"EPSG:4326",
           "observation_time_basis":"UTC","feature_groups":{"weather":["humidity"]}})
    if a=="raster_task.spatial.xarray_cubic":
        c=replace(c,parameters={**c.parameters,"raster_cubic_target_grid":g,"cubic_target_grid":g})
    an=("A",a,["source:0"],{"target_valid_range":[0,1]} if fvc else {})
    bn=("B",b,["A"],{})
    return c,d,obs,an,bn

@pytest.mark.parametrize("a,b",AFFECTED)
def test_real_explicit_model_field_and_independent_B_station_both_change_release(a,b):
    c,d,o,an,bn=sample(a,b);v=c.variable
    route=graph(an,bn)
    res=run(c,route);out=res.data.dataset
    proof=backend_report(res,a)[PROOF]
    assert proof["producer"]==a and proof["actual_observed_area"] is False
    rf=backend_report(res,b)
    assert rf.get("model_feature_parent",rf.get("actual_upstream_background_model"))==a
    q=d.copy(deep=True);q[v].values[...,2:6,1:5]+=.32 if v=="fvc" else 7.43
    qa=run(replace(c,sources=(EcoDataBundle(q),)),route).data.dataset
    moved=o.copy(deep=True);moved.loc[4:13,"value"]+=.056 if v=="fvc" else .77
    qb=run(replace(c,observations=moved),route).data.dataset
    assert float(abs(qa[v]-out[v]).max())>.01
    assert float(abs(qb[v]-out[v]).max())>.01
    assert out[v].attrs["spatial_semantics"]=="grid_estimate"
    f,_=artifact(out,"verified-upstream-model-station-RF.nc",v)
    with xr.open_dataset(BytesIO(f[1])) as rd:
        np.testing.assert_array_equal(rd[v],out[v]); assert rd.time.values==TIME

@pytest.mark.parametrize("a,b", [("spatial.xarray_median",BG),("raster_task.spatial.xarray_cubic",JO)])
@pytest.mark.parametrize("fault",["held_raw","held_station","wrong_station","wrong_resource","different_epoch","area"])
def test_false_spatial_signal_cannot_bind_or_use_protected_inputs(a,b,fault):
    c,d,o,an,bn=sample(a,b)
    if fault=="held_raw":d=d.assign_attrs(split="holdout")
    if fault=="held_station":o=o.assign(split="holdout")
    if fault=="wrong_station":o.attrs["source_id"]=d.attrs["source_id"]
    if fault=="different_epoch":o=o.assign(time=o.time+pd.Timedelta(minutes=21))
    if fault=="area":d[c.variable].attrs["spatial_semantics"]="cell_mean"
    if fault=="wrong_resource":
        g=c.parameters["target_grid"].assign_attrs(source_id=d.attrs["source_id"])
        c=replace(c,parameters={**c.parameters,"target_grid":g,"raster_cubic_target_grid":g,"cubic_target_grid":g})
    with pytest.raises(ValueError,match="RF|observation"):
        run(replace(c,sources=(EcoDataBundle(d),),observations=o),graph(an,bn))
