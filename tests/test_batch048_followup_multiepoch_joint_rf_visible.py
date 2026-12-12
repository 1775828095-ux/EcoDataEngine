"""Non-counting B48 #070 follow-up using independently complete native development epochs."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.station_rf_visible_epochs import A,B,MASK,V_SOURCE,V_USED,CLOCK
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run

V="pm25"
PHYS="pm2p5_mass_concentration"
UTC=dict(time_basis="UTC",timezone="UTC")


def scene():
    t=pd.date_range("2025-10-20T07:10",periods=7,freq="h")
    anchors=t[[0,3,6]]; request=t[1:6]
    y=30.+np.arange(6)*.08;x=110.+np.arange(6)*.08
    yy,xx=np.indices((6,6)); h=np.arange(3)[:,None,None]
    q=dict(data_kind="continuous",units="ug m-3",physical_variable=PHYS,temporal_semantics="instantaneous",
       physical_definition="instantaneous PM2.5 mass concentration at native same-height regional lower atmosphere")
    fine=xr.Dataset({V:(("time","lat","lon"),10.2+.27*yy+.35*xx+.062*yy*xx+.56*h,
                        dict(q,spatial_semantics="grid_estimate"))},
        coords=dict(time=anchors,lat=y,lon=x),attrs=dict(UTC,crs="EPSG:4326",source_id="native UTC PM model",source_role="model_estimate"))
    cy=np.linspace(y[0]-.04,y[-1]+.045,4);cx=np.linspace(x[0]-.044,x[-1]+.046,4)
    iy,ix=np.indices((4,4))
    low=xr.Dataset({V:(("time","lat","lon"),10.55+.39*iy+.44*ix+.049*iy*ix+np.arange(len(t))[:,None,None]*.11,
                       dict(q,spatial_semantics="cell_mean"))},coords=dict(time=t,lat=cy,lon=cx),
        attrs=dict(UTC,crs="EPSG:4326",source_id="distinct current coarse measuring instrument",source_role="measured"))
    for ds in (fine,low):
        ds.time.attrs.update(UTC)
        for axis in ("lat","lon"):
            centers=ds[axis].values;s=centers[1]-centers[0]
            ds[axis+"_bounds"]=((axis,"bounds"),np.c_[centers-.5*s,centers+.5*s])
            ds[axis].attrs["bounds"]=axis+"_bounds"
    a,b=np.meshgrid(np.linspace(y[0]+.018,y[-1]-.018,6),np.linspace(x[0]+.013,x[-1]-.014,6),indexing="ij")
    base=11.15+.73*(a-y[0])/.08+.27*(b-x[0])/.08+.044*(a-y[0])*(b-x[0])/.08**2+np.sin(15.2*(b-x[0]))
    groups=[]
    for i,t0 in enumerate(anchors):
        groups.append(pd.DataFrame(dict(latitude=a.ravel(),longitude=b.ravel(),
                        value=base.ravel()+.48*i,station_id=[f"distinct-dev-PM-site-{j}" for j in range(a.size)],
                        split="train",qc_flag="VALID",time=t0,variable=PHYS,unit="ug m-3")))
    obs=pd.concat(groups,ignore_index=True)
    obs.attrs.update(UTC,source_id="original contemporaneous development PM station measurements",source_role="measured",
                     crs="EPSG:4326",temporal_semantics="instantaneous")
    cov=xr.Dataset({
        "relative_humidity":(("time","lat","lon"),47.1+.8*yy+1.12*xx+.1*yy*xx+.18*h,dict(UTC,units="%",physical_variable="relative_humidity",temporal_semantics="instantaneous")),
        "wind_speed":(("time","lat","lon"),3.23+.39*yy+.103*xx+.31*np.sin(.64*yy+.23*xx)+.09*h,
                     dict(UTC,units="m s-1",physical_variable="wind_speed",temporal_semantics="instantaneous"))},
        coords=dict(time=anchors,lat=y,lon=x),
        attrs=dict(UTC,crs="EPSG:4326",source_id="distinct physical humidity and wind instruments",source_role="measured"))
    cov.time.attrs.update(UTC)
    params=dict(feature_groups=dict(joint=["relative_humidity","wind_speed"]),observation_crs="EPSG:4326",
                raster_target_times=list(map(str,request.to_numpy())))
    ctx=AlgorithmContext((EcoDataBundle(fine),EcoDataBundle(low)),V,"continuous",tuple(y),tuple(x),observations=obs,
                  auxiliaries=(cov,),parameters=params,model_constraints=dict(unit="ug m-3"))
    a=("forest",A,["source:0"],{});b=("visible",B,["forest","source:1"],dict(fine_index=0,residual_strength=.73))
    return ctx,graph(a,b),anchors,request


def test_actual_each_UTC_forest_contributes_to_independent_coarse_visible_product():
    c,g,anchors,req=scene()
    direct=run(c,g)
    out=direct.data.dataset
    np.testing.assert_array_equal(out.time,req)
    np.testing.assert_array_equal(out.joint_rf_original_utc,anchors)
    for axis in ("lat","lon"):
        np.testing.assert_array_equal(out[axis+"_bounds"],c.sources[0].dataset[axis+"_bounds"])
    assert out[V_SOURCE].sum()==108 and out[V_USED].sum()==180
    receipt=next(r["outputs"]["field"]["metadata"]["report"] for r in direct.report["trace"] if r["operation"]==A)
    assert len(receipt[CLOCK])==3 and receipt["actual_joint_RF_train_cohort_sizes"]==[36]*3
    assert out[V].attrs["spatial_semantics"]=="grid_estimate"
    assert out[V].attrs["source_role"]=="model_estimate"
    p=c.observations.copy(deep=True)
    p.loc[(p.time==anchors[1]) & (p.latitude>30.25),"value"]+=1.13
    ca=run(replace(c,observations=p),g).data.dataset
    low=c.sources[1].dataset.copy(deep=True);low[V].values[2,1:3,1:3]+=.69
    cb=run(replace(c,sources=(c.sources[0],EcoDataBundle(low))),g).data.dataset
    da=float(abs(ca[V]-out[V]).max());db=float(abs(cb[V]-out[V]).max())
    assert min(da,db)>.2
    untouched=run(c,graph(("direct",B,["source:0","source:1"],dict(fine_index=0,residual_strength=.73)))).data.dataset
    bypass=float(abs(untouched[V]-out[V]).max())
    assert bypass>.4
    assert float(abs(ca[V].isel(time=2)-out[V].isel(time=2)).max())>.4
    assert not any(ca[V].isnull().values.ravel())
    f,_=artifact(out,"verified-multiepoch-joint-rf-visible.nc",V)
    with xr.open_dataset(BytesIO(f[1])) as nc:
        for n in (V,V_SOURCE,V_USED,"time","joint_rf_original_utc","lat_bounds","lon_bounds","visible_measured_coarse_left_native_utc",
                  "visible_joint_rf_right_native_utc"):
            np.testing.assert_array_equal(nc[n],out[n])
    print(dict(A_observation_difference=da,B_coarse_difference=db,raw_bypass_difference=bypass,pos_count=out[V].size))


def test_no_shifted_reused_or_protected_training_data_or_fake_coarse_coverage():
    c,g,anchors,_=scene()
    late=c.observations.copy(deep=True);late.time+=pd.Timedelta(minutes=7)
    held=c.observations.copy(deep=True);held.loc[0,"split"]="holdout"
    wrong_cov=c.auxiliaries[0].assign_coords(time=c.auxiliaries[0].time.values+np.timedelta64(1,"h"))
    wrong_cov.time.attrs.update(UTC)
    raw=c.sources[1].dataset
    steal=raw.assign_attrs(source_id=c.observations.attrs["source_id"])
    wrong_rating=raw.assign_attrs(source_role="model_estimate")
    point=raw.copy(deep=True)
    point[V].attrs["spatial_semantics"]="grid_estimate"
    future=raw.assign_coords(time=raw.time.values+np.timedelta64(2,"h"))
    future.time.attrs.update(UTC)
    queries={**c.parameters,"raster_target_times":[str(anchors[0]-pd.Timedelta(minutes=2)),str(anchors[1])]}
    for bad,reason in [
        (replace(c,observations=late),"original measured UTC readings"),
        (replace(c,observations=held),"train-only measured"),
        (replace(c,auxiliaries=(wrong_cov,)),"exact original UTC epoch"),
        (replace(c,sources=(c.sources[0],EcoDataBundle(steal))),"distinct independent same-quantity"),
        (replace(c,sources=(c.sources[0],EcoDataBundle(wrong_rating))),"measured coarse source"),
        (replace(c,sources=(c.sources[0],EcoDataBundle(point))),"measured coarse source"),
        (replace(c,sources=(c.sources[0],EcoDataBundle(future))),"bracketed by observed coarse UTC"),
        (replace(c,parameters=queries),"bracketed by observed coarse UTC")]:
        with pytest.raises(ValueError,match=reason):
            run(bad,g)
