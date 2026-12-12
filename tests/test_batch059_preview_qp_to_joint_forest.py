"""Native spherical QP prior into separate same-UTC fitted model centres."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.algorithms.raster_reconstruction_task import grid_edges,overlap_weights
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch047_root_physical_pairs import VAR,log
from test_batch053_root_exact_detail_and_rf import _qp_inputs

QP="downscale.qp"
RF="fusion.station_rf_joint"
JOINT_OBS="rf_joint_independent_station_observations"
JOINT_WEATHER="rf_joint_independent_weather"

def scene():
    _,src,t,c,g=_qp_inputs()
    src=src.copy(deep=True).assign_attrs(source_id="original actual measured regional cell means",source_role="measured")
    src[VAR].attrs.update(source_role="measured",data_kind="continuous")
    src.time.attrs.update(time_basis="UTC",timezone="UTC")
    y,x=g.lat.values,g.lon.values
    stamp=src.time.values[2]
    def site(id,ys,xs,ts):
        j,k=np.indices(ys.shape)
        row=np.arange(j.size)
        v=281.17+.43*j+.29*k+.036*j*k+.21*np.sin(j*.92+.65*k)
        df=pd.concat([pd.DataFrame(dict(time=pd.Timestamp(t),station_id=[f"{id} {i}" for i in row],
                      latitude=ys.ravel(),longitude=xs.ravel(),value=v.ravel()+.15*n,
                      variable=src[VAR].attrs["physical_variable"],unit=src[VAR].attrs["units"],
                      split="train",qc_flag="VALID",source_role="measured")) for n,t in enumerate(ts)],ignore_index=True)
        df.attrs.update(source_id=id,source_role="measured",crs="EPSG:4326",time_basis="UTC",
                        temporal_semantics="instantaneous")
        return df
    ay,ax=np.meshgrid(np.linspace(y[0]+.025,y[-1]-.037,5),np.linspace(x[0]+.021,x[-1]-.026,5),indexing="ij")
    by,bx=np.meshgrid(np.linspace(y[0]+.017,y[-1]-.028,4),np.linspace(x[0]+.044,x[-1]-.039,4),indexing="ij")
    a,b=site("actual original point thermometers for QP",ay,ax,src.time.values),site("separate independent B temperature stations",by,bx,[stamp])
    j,k=np.indices((len(y),len(x)))
    met=xr.Dataset(dict(wind=(("lat","lon"),3.1+.087*j+.15*k+.09*np.cos(.44*k),
                dict(units="m/s",physical_variable="wind_speed",temporal_semantics="instantaneous")),
              humidity=(("lat","lon"),55.+.71*j+.24*k+.06*j*k,
                dict(units="%",physical_variable="relative_humidity",temporal_semantics="instantaneous"))),
              coords=dict(lat=y,lon=x,time=xr.DataArray(stamp,attrs=dict(time_basis="UTC"))),
              attrs=dict(crs="EPSG:4326",time_basis="UTC",source_role="forecast",source_id="separate physical B forecast wind and humidity"))
    p={**c.parameters,JOINT_OBS:b,JOINT_WEATHER:met,"feature_groups":{"weather":["wind","humidity"]},
       "observation_crs":"EPSG:4326","initial_method":"bilinear","beta":5.,"adaptive":False,"eps_abs":1e-9,"eps_rel":1e-9}
    c=replace(c,sources=(EcoDataBundle(src),),observations=a,auxiliaries=(),parameters=p)
    up=("qp",QP,["source:0"],{})
    select=("at","bridge.select_time",[up[0]],{"timestamps":[str(stamp)]})
    rf=("B",RF,[select[0]],{})
    return c,src,g,a,b,met,up,select,rf,stamp


def test_live_true_area_qp_values_both_qp_and_independent_station_perturbation_peak():
    c,d,g,o,b,met,a,s,r,stamp=scene()
    live=graph(a,s,r)
    result=run(c,live);z=result.data.dataset
    proof=backend_report(result,RF)
    q=backend_report(result,QP)
    assert proof["model_feature_parent"]==QP and proof["original_spherical_QP_used_as_modeled_predictor"]
    assert q["coarse_consistency_operator"]=="verified_spherical_cell_area"
    o1=o.copy(deep=True);o1.loc[(o1.time==pd.Timestamp(stamp)) & (o1.station_id.str.endswith(("7","8","9"))),"value"]+=2.33
    b1=b.copy(deep=True);b1.loc[5:10,"value"]+=.85
    zz1=run(replace(c,observations=o1),live).data.dataset
    zz2=run(replace(c,parameters={**c.parameters,JOINT_OBS:b1}),live).data.dataset
    da,db=float(abs(z[VAR]-zz1[VAR]).max()),float(abs(z[VAR]-zz2[VAR]).max())
    assert min(da,db)>.025
    assert z.time.values==stamp and z[VAR].attrs["spatial_semantics"]=="grid_estimate"
    netcdf(z,VAR);log(batch=59,case=1,preview=True,A_QP_training_only_K=da,independent_B_fit_K=db,
                       actual_QP_spherical_constraint_error_K=q["coarse_consistency_max_abs_error"],NC=True)


@pytest.mark.parametrize("fault",["held_native","held_A","held_B","same_B_station","same_B_station_source","same_B_weather","wrong_B_UTC","missing_native_area"])
def test_live_area_predictor_does_not_use_held_or_substitute_independent_roles(fault):
    c,d,g,o,b,met,a,s,r,stamp=scene()
    if fault=="held_native":d=d.assign_attrs(split="holdout")
    if fault=="held_A":o=o.assign(partition="holdout")
    if fault=="held_B":b=b.assign(partition="holdout")
    if fault=="same_B_station":b.loc[6,"station_id"]=o.station_id.iloc[7]
    if fault=="same_B_station_source":b.attrs["source_id"]=o.attrs["source_id"]
    if fault=="same_B_weather":met=met.assign_attrs(source_id=d.attrs["source_id"])
    if fault=="wrong_B_UTC":b=b.assign(time=b.time+pd.Timedelta(minutes=15))
    if fault=="missing_native_area":d=d.drop_vars("lat_bounds")
    q=replace(c,sources=(EcoDataBundle(d),),observations=o,
              parameters={**c.parameters,JOINT_OBS:b,JOINT_WEATHER:met})
    with pytest.raises(ValueError):
        run(q,graph(a,s,r))
