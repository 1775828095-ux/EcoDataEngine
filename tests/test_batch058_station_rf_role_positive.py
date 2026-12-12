"""Physical controls for distinct new model-centre and two-cohort roles."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.station_rf_pchip_background import REGRESSION,REGRESSION_NAME,RESOURCE
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch046_independent_station_gp import setup as independent,V as KP,T as KT,RESOURCE as GP_RESOURCE
from test_batch048_actual_station_rf_and_gap_roles import rf,V,T

R=("a",REGRESSION,["source:0"],{})
RB=("b","fusion.station_rf_background",["a"],{})

def regression():
    c,d,g,h,*_=independent(REGRESSION)
    cfg={k:v for k,v in c.parameters.items() if k!=GP_RESOURCE}
    c=replace(c,target_lat=tuple(d.lat.values),target_lon=tuple(d.lon.values),parameters={**cfg,RESOURCE:h})
    return c,d,g,h

def test_regression_actual_original_model_predictor_and_B_separate_response():
    c,d,g,h=regression()
    r=run(c,graph(R,RB));base=r.data.dataset
    p=backend_report(r,RB[1])
    assert p["actual_distinct_regression_station_cohorts"] and p["features"]==[REGRESSION_NAME]
    a=g.copy(deep=True);a.loc[8:13,"value"]+=1.08
    some=h.copy(deep=True);some.loc[4,"value"]+=.62
    x=run(replace(c,observations=a),graph(R,RB)).data.dataset
    y=run(replace(c,parameters={**c.parameters,RESOURCE:some}),graph(R,RB)).data.dataset
    assert abs(x[KP]-base[KP]).max().item()>.14 and abs(y[KP]-base[KP]).max().item()>.17
    ok=d.copy(deep=True);ok[KP].values[:]+=5.
    np.testing.assert_allclose(run(replace(c,sources=(EcoDataBundle(ok),)),graph(R,RB)).data.dataset[KP],base[KP],atol=1e-10)
    assert base.time.values==KT and base[KP].attrs["source_role"]=="model_estimate"
    netcdf(base,KP)

@pytest.mark.parametrize("fault",["held","times","reuse-terrain","reuse-cohort","no-terrain","bad-terrain-quantity","same-coordinate"])
def test_regression_cohort_terrain_and_actual_UTC_protect_B(fault):
    c,_,g,h=regression()
    h=h.copy(deep=True)
    if fault=="held":h["partition"]="train";h.loc[0,"partition"]="holdout"
    if fault=="times":h["time"]+=np.timedelta64(1,"h")
    if fault=="reuse-terrain":h.attrs["source_id"]=c.auxiliaries[0].attrs["source_id"]
    if fault=="reuse-cohort":h.attrs["source_id"]=g.attrs["source_id"]
    if fault=="same-coordinate":h.loc[0,["latitude","longitude"]]=g.loc[0,["latitude","longitude"]].to_numpy()
    if fault=="no-terrain":c=replace(c,auxiliaries=())
    if fault=="bad-terrain-quantity":
        alt=c.auxiliaries[0].copy(deep=True);alt.surveyed_elevation.attrs.update(units="Pa",physical_variable="surface_air_pressure")
        c=replace(c,auxiliaries=(alt,))
    with pytest.raises(ValueError):
        run(replace(c,parameters={**c.parameters,RESOURCE:h}),graph(R,RB))

NATIVE=[("weather","raster_task.station.metpy_linear"),("background","raster_task.fusion.idw"),("weather","raster_task.fusion.idw")]
def native(group):
    c,d,obs,cov,g=rf()
    c=replace(c,parameters={**c.parameters,"feature_groups":{group:list(cov.data_vars)}})
    z=replace(c,target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),parameters={**c.parameters,"target_grid":g})
    return c,z,d,obs,g

@pytest.mark.parametrize(("group","method"),NATIVE)
def test_actual_rf_intermediary_and_distinct_complete_centre_scope(group,method):
    c,z,raw,obs,geometry=native(group)
    A=("A","fusion.station_rf_"+group,["source:0"],{})
    B=("B",method,["A"],{})
    a=run(c,graph(A)).data.dataset
    full=run(z,graph(A,B));b=full.data.dataset
    checked=backend_report(full,B[1]);first=backend_report(full,A[1])
    assert checked["boundary_extended_pixels"]==0
    assert first["kept_RF_native_for_new_centre_operation"]==method
    assert b[V].attrs["spatial_semantics"]=="grid_estimate" and b.time.values==T
    detached=run(replace(z,sources=(EcoDataBundle(a),)),graph((B[0],B[1],["source:0"],{}))).data.dataset
    np.testing.assert_allclose(b[V],detached[V],atol=1e-10,rtol=0)
    change=obs.copy(deep=True);change.loc[6:10,"value"]+=.83
    newer=run(replace(z,observations=change),graph(A,B)).data.dataset
    assert abs(newer[V]-b[V]).max().item()>.43
    wrong=geometry.assign_coords(lat=geometry.lat.values-.25)
    with pytest.raises(ValueError,match="inside the actual native grid"):
        run(replace(z,target_lat=tuple(wrong.lat.values),parameters={**z.parameters,"target_grid":wrong}),graph(A,B))
    duplicate=geometry.assign_attrs(source_id=raw.attrs["source_id"])
    with pytest.raises(ValueError,match="distinct checked geometry"):
        run(replace(z,parameters={**z.parameters,"target_grid":duplicate}),graph(A,B))
    late=geometry.assign_coords(time=T+np.timedelta64(1,"h"));late.time.attrs["time_basis"]="UTC"
    with pytest.raises(ValueError,match="geometry UTC differs"):
        run(replace(z,parameters={**z.parameters,"target_grid":late}),graph(A,B))
    netcdf(b,V)

def test_actual_metpy_centres_not_a_measurement_are_joint_model_feature():
    c,z,d,o,g=native("weather")
    aux=c.auxiliaries[0].interp(lat=g.lat,lon=g.lon)
    aux.temperature.attrs["physical_variable"]="air_temperature"
    aux.wind.attrs["physical_variable"]="wind_speed"
    use=o.latitude.between(float(g.lat.min()),float(g.lat.max())) & o.longitude.between(float(g.lon.min()),float(g.lon.max()))
    z=replace(z,observations=o.loc[use],auxiliaries=(aux,))
    a=("A","raster_task.station.metpy_linear",["source:0"],{})
    b=("B","fusion.station_rf_joint",["A"],{})
    p=run(z,graph(a,b));base=p.data.dataset
    assert backend_report(p,b[1])["actual_upstream_model_feature_used"] is True
    y,x=np.indices(d[V].shape)
    q=d.copy(deep=True);q[V].values[:]+=.58*np.sin(.45*x+.99*y)
    now=run(replace(z,sources=(EcoDataBundle(q),)),graph(a,b)).data.dataset
    assert abs(base[V]-now[V]).max().item()>.05 and base.time.values==T
    with pytest.raises(ValueError):
        run(replace(z,auxiliaries=(aux.assign_coords(time=T+np.timedelta64(1,"h")),)),graph(a,b))
    with pytest.raises(ValueError):
        run(replace(z,auxiliaries=(aux.assign_attrs(source_id=d.attrs["source_id"]),)),graph(a,b))
    netcdf(base,V)
