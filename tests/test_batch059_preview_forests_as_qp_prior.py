"""Result-facing cases 35/41; independent area observations are not RF predictions."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.algorithms.raster_reconstruction_task import grid_edges,overlap_weights
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch047_root_physical_pairs import log
from test_batch048_actual_station_rf_and_gap_roles import rf,V,T
from test_batch053_monthly_xclim_detail_native_area import bounded

MEASURE="qp_independent_station_observations"
WEATHER="fusion.station_rf_weather"
JOINT="fusion.station_rf_joint"
QP="downscale.qp"

def scene(algo):
    c,d,first,cov,_=rf()
    cov.wind.attrs["physical_variable"]="wind_speed"
    cov.temperature.attrs["physical_variable"]="air_temperature"
    cov.attrs.update(source_role="forecast")
    fields=["wind","temperature"]
    if algo==JOINT:
        j,k=np.indices(d[V].shape)
        cov["second_independent_background_PM"]=(("lat","lon"),9.4+.37*j+.29*k+.087*j*k+.48*np.cos(.34*j+.47*k),
          dict(units=d[V].attrs["units"],temporal_semantics="instantaneous",physical_variable=d[V].attrs["physical_variable"],
               source_role="model_estimate"))
        fields.append("second_independent_background_PM")
    y,x=np.asarray(d.lat),np.asarray(d.lon)
    yy,xx=np.meshgrid(np.linspace(y[0]+.017,y[-1]-.025,4),np.linspace(x[0]+.021,x[-1]-.031,4),indexing="ij")
    j,k=np.indices(yy.shape)
    other=pd.DataFrame(dict(time=pd.Timestamp(T),latitude=yy.ravel()+1e-3*j.ravel(),longitude=xx.ravel(),
        value=(9.2+.45*j+.49*k+.06*j*k+.29*np.sin(k*.87-j*.64)).ravel(),
        unit=d[V].attrs["units"],variable=d[V].attrs["physical_variable"],split="train",
        qc_flag="VALID",source_role="measured",station_id=[f"independent QP ground {n}" for n in range(j.size)]))
    other.attrs.update(crs="EPSG:4326",time_basis="UTC",source_id="independent original QP ground network B",
                       source_role="measured",temporal_semantics="instantaneous")
    yy,xx=y.reshape(-1,2).mean(1),x.reshape(-1,2).mean(1)
    j,k=np.indices((len(yy),len(xx)))
    coarse=bounded(xr.Dataset({V:(("lat","lon"),9.45+.619*j+.41*k+.061*j*k,
                      {**d[V].attrs,"spatial_semantics":"cell_mean","source_role":"measured"})},
                    coords=dict(lat=yy,lon=xx,time=d.time),
                    attrs=dict(crs="EPSG:4326",source_id="independent measured regional area bins",
                               source_role="measured",time_basis="UTC")))
    fine=bounded(xr.Dataset(coords=dict(lat=y,lon=x),attrs=dict(crs="EPSG:4326",source_id="fourth source native fine cell geometry")))
    c=replace(c,auxiliaries=(cov,),parameters={**c.parameters,"feature_groups":{algo.rsplit("_",1)[-1]:fields},
        "target_grid":fine,"coarse_reference":coarse,MEASURE:other,
        "alpha":17.,"beta":3.5,"gamma":.45,"adaptive":False,"eps_abs":1e-8,"eps_rel":1e-8})
    a=("rf_prior",algo,["source:0"],{})
    b=("true_qp",QP,[a[0]],{})
    return c,d,first,other,coarse,a,b


def aggregate(z,fine,coarse):
    l=overlap_weights(grid_edges(fine,"lat"),grid_edges(coarse,"lat"),True)
    x=overlap_weights(grid_edges(fine,"lon"),grid_edges(coarse,"lon"))
    return l@z[V].values.squeeze()@x.toarray().T


@pytest.mark.parametrize(("i","method"),[(35,WEATHER),(41,JOINT)])
def test_two_original_measured_roles_while_real_forecast_is_only_prior(i,method):
    c,d,a,b,coarse,up,qp=scene(method)
    flow=graph(up,qp)
    actual=run(c,flow); z=actual.data.dataset
    receipt=backend_report(actual,QP)
    assert receipt["actual_RF_used_only_as_soft_QP_prior"]==method and receipt["actual_coarse_area_from_independent_measured_source"]
    assert receipt["coarse_consistency_operator"]=="verified_spherical_cell_area"
    fine=c.parameters["target_grid"]
    np.testing.assert_allclose(aggregate(z,fine,coarse),coarse[V],atol=1e-7,rtol=0)
    np.testing.assert_array_equal(z.time.values,np.atleast_1d(d.time.values))
    ao=a.copy(deep=True);ao.loc[4:8,"value"]+=2.01
    bo=b.copy(deep=True);bo.loc[3:8,"value"]+=1.02
    aa=run(replace(c,observations=ao),flow).data.dataset
    bb=run(replace(c,parameters={**c.parameters,MEASURE:bo}),flow).data.dataset
    da,db=float(abs(aa[V]-z[V]).max()),float(abs(bb[V]-z[V]).max())
    for out in (aa,bb):np.testing.assert_allclose(aggregate(out,fine,coarse),coarse[V],atol=1e-7,rtol=0)
    hold=coarse.copy(deep=True);hold[V].values[1,1]+=.74
    new=run(replace(c,parameters={**c.parameters,"coarse_reference":hold}),flow).data.dataset
    np.testing.assert_allclose(aggregate(new,fine,hold),hold[V],atol=1e-7,rtol=0)
    assert min(da,db)>.03 and float(abs(new[V]-z[V]).max())>.50
    assert z[V].attrs["source_role"]=="model_estimate" and z[V].attrs["spatial_semantics"]=="cell_mean"
    netcdf(z,V); log(batch=59,case=i,preview=True,A_soft_only_pm=da,independent_B_station_pm=db,
         exact_measured_area_max_error=float(abs(aggregate(z,fine,coarse)-coarse[V].values).max()),NC=True)


@pytest.mark.parametrize("method",[WEATHER,JOINT])
@pytest.mark.parametrize("fault",["alias_station","aliased_coarse","detached","held_coarse","wrong_time","model_coarse","missing_native_bounds","wrong_station_time"])
def test_never_substitute_station_forecast_for_measured_coarse_or_share_fit(method,fault):
    c,d,a,b,coarse,up,qp=scene(method)
    c2=coarse.copy(deep=True); b2=b.copy(deep=True)
    if fault=="alias_station":b2.loc[4,"station_id"]=a.station_id.iloc[0]
    if fault=="aliased_coarse":c2.attrs["source_id"]=a.attrs["source_id"]
    if fault=="held_coarse":c2.attrs["partition"]="holdout"
    if fault=="wrong_time":c2=c2.assign_coords(time=c2.time+np.timedelta64(13,"m"))
    if fault=="model_coarse":c2[V].attrs["source_role"]="model_estimate"
    if fault=="missing_native_bounds":c2=c2.drop_vars("lat_bounds")
    if fault=="wrong_station_time":b2["time"]+=pd.Timedelta(minutes=19)
    c=replace(c,parameters={**c.parameters,"coarse_reference":c2,MEASURE:b2})
    if fault=="detached":
        z=run(c,graph(up)).data.dataset
        c=replace(c,sources=(EcoDataBundle(z),))
        flow=graph((qp[0],qp[1],["source:0"],qp[3]))
    else:
        flow=graph(up,qp)
    with pytest.raises(ValueError):
        run(c,flow)
