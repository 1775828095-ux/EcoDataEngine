"""Exact live raw modeled Ordinary Kriging predictor plus independent real B roles."""
from dataclasses import replace
import json
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch044_native_gp_raster_ordinary import fixture,VAR

A=("A","raster_task.station.pykrige_ordinary",["source:0"],{})
B=("B","fusion.station_rf_background",["A"],{})
G=graph(A,B)

def inputs():
    c,d,ob,geom=fixture()
    d[VAR].attrs.update(spatial_semantics="grid_estimate")
    # 16 separate measured network coordinates wholly inside the actual new
    # center prediction. They are not the pseudo points created only from A.
    x,y=np.meshgrid(np.linspace(float(geom.lon[0])+.01,float(geom.lon[-1])-.01,4),
                    np.linspace(float(geom.lat[0])+.01,float(geom.lat[-1])-.01,4))
    ob=ob.assign(latitude=y.ravel(),longitude=x.ravel())
    d.attrs.update(source_role="simulation")
    return replace(c,sources=(EcoDataBundle(d),),observations=ob),d,ob

def test_096_true_ordinary_new_centres_and_independent_B_sensor_result():
    c,d,o=inputs()
    result=run(c,G);z=result.data.dataset
    assert backend_report(result,A[1])["boundary_extended_pixels"]==0
    bp=backend_report(result,B[1])
    assert bp["actual_upstream_background_model"]==A[1] and bp["separate_original_measurements"]
    assert z[VAR].attrs["spatial_semantics"]=="grid_estimate" and z[VAR].attrs["source_role"]=="model_estimate"
    assert z.time.ndim==0 and z.time.values==d.time.values
    q=d.copy(deep=True);q[VAR].values[2:5,1:4]+=3.52
    other=run(replace(c,sources=(EcoDataBundle(q),)),G).data.dataset
    b=o.copy(deep=True);b.loc[3:12,"value"]+=.64
    rf=run(replace(c,observations=b),G).data.dataset
    da=float(abs(other[VAR]-z[VAR]).max());db=float(abs(rf[VAR]-z[VAR]).max())
    assert min(da,db)>.08
    netcdf(z,VAR)
    print("B58_HISTORY "+json.dumps(dict(case=96,verdict="N",A_real_modeled_only_K=da,distinct_B_current_stations_only_K=db,
           B_original_measured_stations=len(o),original_clock=str(z.time.values),never_calls_A_model_measured=True,NC=True)))

@pytest.mark.parametrize("bad,why",[("held","protected"),("clock","exact-UTC"),("outside","within actual modeled footprint"),
    ("same_source","exact-UTC"),("wrong_role","exact-UTC"),("field_not_geometry","geometry only")])
def test_096_declines_unsafe_surface_and_independent_roles(bad,why):
    c,d,ob=inputs();g=c.parameters["target_grid"]
    if bad=="held":d=d.assign_attrs(split="holdout")
    if bad=="clock":ob=ob.assign(time=ob.time+pd.Timedelta(minutes=12))
    if bad=="outside":
        y=g.lat.values.copy();y[0]=d.lat.values[0]-.1
        g=g.assign_coords(lat=y);c=replace(c,target_lat=tuple(y))
    if bad=="same_source":ob.attrs["source_id"]=d.attrs["source_id"]
    if bad=="wrong_role":ob.attrs["source_role"]="model_estimate"
    if bad=="field_not_geometry":g=g.assign(fake=("lat",np.arange(len(g.lat))))
    with pytest.raises(ValueError,match=why):
        run(replace(c,sources=(EcoDataBundle(d),),observations=ob,parameters=dict(c.parameters,target_grid=g)),G)
