"""Exact recovered C12 spatial evidence, generated physical fixtures and reopened output."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.exceptions import ValidationError
from ecodata.core.schemas import EcoDataBundle
from test_remediation50_cycle001_spatial import VAR,actual,context,field,op,put,witness
from test_remediation50_cycle005_spatial import identity_target
from test_remediation50_cycle007_spatial import local_history, station_case, independent_calendar_estimates
from test_remediation50_cycle008_honest_points import _native_station_background,_true_grid
from test_remediation50_cycle009_spatial import assert_choice,desktop_case,native_case
from test_remediation50_cycle011_spatial import nc,coarse_scene,_area_oracle,extending_case
from test_reconstruction_area_estimand import bounded

MED="spatial.median_filter";SEM="temporal.semantic";DAILY="reconstruction.daily_nearest"
OLD="spatial.conservative";CONS="spatial.regrid.conservative";LIN="baseline.temporal_linear"
NEAR="baseline.temporal_nearest";MIN="spatial.xarray_min";KNN="baseline.temporal_calendar_knn"
AFFINE="fusion.station_grid_affine";MONTH="fusion.station_grid_monthly_ratio"
BIL="spatial.regrid.bilinear";CUBIC="spatial.xarray_cubic";UNI="station.pykrige_universal";SELECT="bridge.select_time"
RAIN="precip"


def actual_intervals(i, *, daily=True, precipitation=False, holes=False, count=None):
    d,q,g=coarse_scene(i)
    t=(count or (12 if daily else 24))
    start=pd.Timestamp("2024-05-01" if not i else "2025-02-01")
    step=np.timedelta64(1,"D" if daily else "h")
    dates=start.to_datetime64()+np.arange(t)*step
    d=d.drop_vars([VAR,"time"]).assign_coords(time=xr.DataArray(dates,dims="time",
        attrs=dict(time_basis="UTC",bounds="time_bounds")))
    d["time_bounds"]=(("time","bounds"),np.column_stack((dates,dates+step)))
    d.time.encoding["units"]=d.time_bounds.encoding["units"]="hours since 2000-01-01"
    d.attrs.update(source_role="forecast",time_basis="UTC",source_id=f"identified native UTC model cell support {i}")
    yy,xx=np.meshgrid(d.lat,d.lon,indexing="ij")
    vals=(8. if precipitation else 275.)+np.sin(yy*4)+2*np.cos(xx*7)+.48*np.arange(t)[:,None,None]
    if holes:vals[3]=np.nan
    v=RAIN if precipitation else VAR
    d[v]=(("time","lat","lon"),vals,dict(temporal_semantics="accumulation" if precipitation else "interval_mean",
         physical_variable="precipitation_amount" if precipitation else "air_temperature",
         physical_definition="original fixed modeled area cells averaged in their own explicit UTC support",
         units="mm/day" if precipitation else "K",spatial_semantics="cell_mean",data_kind="continuous"))
    return d,v,q,g


@pytest.mark.parametrize("daily",(True,False))
def test_11061_spatial_median_keeps_real_interval_then_actual_temporal_mean(daily):
    from scipy.ndimage import median_filter
    for i in (0,1):
        d,v,_,_=actual_intervals(i,daily=daily)
        a=op("A",MED); b=op("B",SEM,"A",target_time_frequency="3D" if daily else "4h")
        c=context(d,(None,None),var=v);z=field(c,a,b);n=3 if daily else 4
        expected=median_filter(d[v].values,size=(1,3,3),mode="reflect").reshape(-1,n,4,4).mean(1)
        np.testing.assert_allclose(z[v],expected,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(z.time_bounds,d.time_bounds.values.reshape(-1,n,2)[:,[0,-1],[0,1]])
        moved=d.copy(deep=True);moved[v].values[1]+=2.4+i*.6
        diff=(field(put(c,moved),a,b)[v]-z[v]).values
        np.testing.assert_allclose(diff[0],(2.4+i*.6)/n,rtol=0,atol=1e-10)
        np.testing.assert_allclose(diff[1:],0,rtol=0,atol=1e-10)
        alone=field(c,op("B",SEM,target_time_frequency="3D" if daily else "4h"))
        assert float(abs(alone[v]-z[v]).max())>.5 and z[v].attrs["spatial_semantics"]=="grid_estimate"
        np.testing.assert_array_equal(nc(z,v).time_bounds,z.time_bounds)
        wrong=d.copy(deep=True);wrong.time.attrs["timezone"]="CST"
        with pytest.raises(ValueError,match="UTC|clock|continuous"):actual(put(c,wrong),a,b)
        witness("11-061",variant=i+1,daily_native=daily,A_only_B_new_interval_K=(2.4+i*.6)/n,CF_NETCDF=True)


def true_station(d,v):
    station=d.isel(lat=[1],lon=[1]).copy(deep=True)
    station.attrs.update(source_role="measured",source_id="an independent measured point gauge",station_id="fixed station")
    station[v].attrs.update(spatial_semantics="point",source_role="measured")
    return station


def test_11062_daily_nearest_real_native_area_then_legacy_area_not_from_single_station():
    for i in (0,1):
        d,v,q,g=actual_intervals(i,precipitation=True,holes=True)
        a,b=op("A",DAILY,max_gap_days=1),op("B",OLD,"A")
        c=context(d,q,var=v,unit="mm/day",parameters={"target_grid":g},more={"nonnegative":True})
        z=field(c,a,b);y=d[v].values.copy();y[3]=y[2]
        np.testing.assert_allclose(z[v],_area_oracle(y,d),rtol=0,atol=1e-10)
        np.testing.assert_array_equal(z.time_bounds,d.time_bounds)
        moved=d.copy(deep=True);moved[v].values[2,1,1]+=.9+i*.3
        change=float((field(put(c,moved),a,b)[v]-z[v]).isel(time=3,lat=0,lon=0))
        assert .20<change<.32
        read=nc(z,v)
        for k in ("lat","lon"):np.testing.assert_array_equal(read[k+"_bounds"],g[k+"_bounds"])
        np.testing.assert_array_equal(read.time_bounds,d.time_bounds)
        assert int(read[z[v].attrs["native_temporal_recovery_provenance"]].sum())==16
        station=true_station(d,v);p=field(put(c,station),a)
        assert p[v].shape[1:]==(1,1) and np.isfinite(p[v]).all()
        with pytest.raises(ValueError,match="cell_mean|footprint|areal"):actual(put(c,station),a,b)
        witness("11-062",variant=i+1,A_only_new_B_actual_area_rain=change,NETCDF=True,single_gauge_guard=True)


def test_daily_true_source_bounds_and_clock_are_required_before_rain_recovery():
    for i in (0,1):
        d,v,q,g=actual_intervals(i,precipitation=True,holes=True)
        assert float(np.abs(d.lat.values[0]-q[0][0]))>.01 and g.sizes["lat"]!=d.sizes["lat"]
        a,b=op("A",DAILY,max_gap_days=1),op("B",OLD,"A")
        c=context(d,q,var=v,unit="mm/day",parameters={"target_grid":g},more={"nonnegative":True})
        full=d.copy(deep=True);full[v].values[3]=full[v].values[2]+.4
        control=field(put(c,full),op("B",OLD))
        np.testing.assert_allclose(control[v],_area_oracle(full[v].values,full),atol=1e-10,rtol=0)
        nc(control,v)
        for fault in ("edge","overlap","unordered","held","unknown_area","coverage"):
            bad=d.copy(deep=True);case=c
            if fault=="edge":bad[v].values[0]=np.nan
            elif fault=="overlap":bad.time_bounds.values[3,1]+=np.timedelta64(2,"h")
            elif fault=="unordered":bad=bad.isel(time=np.r_[1,0,np.arange(2,len(bad.time))])
            elif fault=="held":bad["split"]=("time",["development","holdout"]+["development"]*(len(bad.time)-2))
            elif fault=="unknown_area":bad[v].attrs["areal_support_status"]="unverified_centre_estimate"
            else:
                x=(tuple(np.array(q[0])+.5),q[1]);outside=bounded(identity_target(x,f"partially supported target {i}"))
                case=replace(c,target_lat=x[0],parameters={"target_grid":outside})
            with pytest.raises((ValueError,ValidationError),match="ordered|regular|monotonic|unprotected|UTC|bounds|coverage|area|间隔|时间"):
                actual(put(case,bad),a,b)


@pytest.mark.parametrize("rid,a_id,b_id",[("11-092",LIN,CONS),("12-022",NEAR,MIN)])
def test_current_hourly_true_grid_a_then_actual_conservative_or_sample_min(rid,a_id,b_id):
    for i in (0,1):
        d,q,g=coarse_scene(i)
        c=context(d,q,parameters={"target_grid":g})
        a,b=op("A",a_id),op("B",b_id,"A");z=field(c,a,b)
        v=d[VAR].values.copy();v[2]=(v[1]+v[3])*.5 if a_id==LIN else v[1]
        expected=_area_oracle(v,d) if b_id==CONS else v.reshape(len(v),2,2,2,2).min((2,4))
        np.testing.assert_allclose(z[VAR],expected,atol=1e-10,rtol=0)
        if b_id==MIN:r,x=np.unravel_index(v[2,:2,:2].argmin(),(2,2))
        else:r=x=0
        moved=d.copy(deep=True);moved[VAR].values[1,r,x]-=1.6+i*.4
        delta=float((field(put(c,moved),a,b)[VAR]-z[VAR]).isel(time=2,lat=0,lon=0))
        assert -.51<delta<-.18 if b_id==CONS else delta==pytest.approx(-1.6-i*.4)
        read=nc(z,VAR)
        for k in ("lat","lon"):np.testing.assert_array_equal(read[k+"_bounds"],g[k+"_bounds"])
        assert z[VAR].attrs["spatial_semantics"]==("cell_mean" if b_id==CONS else "grid_estimate")
        srcname=z[VAR].attrs["native_temporal_recovery_provenance"]
        assert read[srcname].dims==("time","recovery_source_lat","recovery_source_lon") and int(read[srcname].sum())==16
        assert field(c,op("B",b_id))[VAR].isel(time=2).isnull().all()
        bad=d.assign(split=("time",np.where(np.arange(len(d.time))==1,"holdout","train")))
        with pytest.raises(ValueError,match="unprotected|protected"):actual(put(c,bad),a,b)
        witness(rid,variant=i+1,A_only_new_B_amount=delta,NETCDF=True,CF_bounds=True)


@pytest.mark.parametrize("rid,a_id,b_id",[("11-072",AFFINE,BIL),("12-027",MONTH,CUBIC)])
def test_station_prior_outputs_remain_true_point_despite_real_B_geometry(tmp_path,rid,a_id,b_id):
    for i in (0,1):
        c,d,history,earlier=_native_station_background(tmp_path/(rid+str(i)),a_id,bool(i))
        a=("A",a_id,["source:0","source:1"],{});p=field(c,a);v=c.variable
        used=~np.isfinite(d[v].values)
        np.testing.assert_array_equal(p[v].values[~used],d[v].values[~used])
        assert np.isfinite(p[v]).all() and used.sum()==3
        t=earlier.copy(deep=True);t[v].values[:]=t[v].values*1.09+.32
        moved=replace(c,parameters={**c.parameters,"prior_resources":dict(historical_simulation=history,training_reference=t)})
        effect=float(abs(field(moved,a)[v]-p[v]).max());assert effect>.2
        grid=_true_grid(v,p.time,p.time_bounds,bool(i))
        axes=tuple(tuple(grid[k].values[0]+np.array([.33,.81,1.44])) for k in ("lat","lon"))
        g=identity_target(axes,f"independent positive destination {i}")
        bc=replace(c,target_lat=axes[0],target_lon=axes[1],parameters={**c.parameters,"target_grid":g})
        b=op("B",b_id,"A")
        for steps in ((a,b),(a,op("unit","units.harmonize","A",target_unit="cm/day"),op("B",b_id,"unit"))):
            with pytest.raises((ValueError,ValidationError),match="axis|lat|lon|rectilinear|station|spatial"):actual(bc,*steps)
        z=field(replace(bc,sources=(EcoDataBundle(grid),)),op("B",b_id))
        assert np.isfinite(z[v]).all() and z[v].shape[-2:]==(3,3)
        nc(p,v);nc(z,v)
        witness(rid,variant=i+1,original_measured_points_retained=True,Earlier_A_only_point_change=effect,
                independent_B_control=True,held_assessment_not_used=True,NETCDF=True)


def universal_scene(i):
    d=native_case(i).isel(time=[0,1,3,4]).copy(deep=True)
    d[VAR].attrs.update(physical_definition="true instantaneous thermometer model support",
        physical_variable="air_temperature",temporal_semantics="instantaneous",units="K")
    lat=np.linspace(d.lat.values[0],d.lat.values[-1],4);lon=np.linspace(d.lon.values[0],d.lon.values[-1],4)
    yy,xx=np.meshgrid(lat,lon,indexing="ij");rows=[]
    for j,t in enumerate(d.time.values):
        measured=(278.+.6*j+np.sin(yy*4)+.71*xx+1.4*np.cos((yy-yy.mean())*(xx-xx.mean())*4)).ravel()
        rows.append(pd.DataFrame(dict(station_id=[f"survey-thermometer-{k}" for k in range(16)],latitude=yy.ravel(),
           longitude=xx.ravel(),value=measured,unit="K",variable="air_temperature",time=pd.Timestamp(t),
           split="train",qc_flag="VALID")))
    o=pd.concat(rows,ignore_index=True)
    o.attrs.update(crs="EPSG:4326",source_role="measured",source_id=f"separately identified real measurements {i}",
                  time_basis="UTC",temporal_semantics="instantaneous")
    axes=tuple(tuple(np.asarray(d[k])[1:3]+.031) for k in ("lat","lon"))
    g=identity_target(axes,f"independent supported UK reporting geometry {i}")
    c=context(d,axes,parameters=dict(target_grid=g,observation_crs="EPSG:4326",observation_time_basis="UTC"))
    return d,replace(c,observations=o)


def test_11091_independent_real_universal_epochs_then_only_subset_not_new_values():
    for i in (0,1):
        d,c=universal_scene(i);a=op("A",UNI,variogram_model="linear")
        pick=[1,3];b=op("B",SELECT,"A",timestamps=list(map(str,d.time.values[pick])))
        z=field(c,a,b)
        for k,j in enumerate(pick):
            one=d.isel(time=j);o=c.observations.loc[c.observations.time==pd.Timestamp(one.time.values)].copy()
            raw=field(replace(put(c,one),observations=o),a)
            np.testing.assert_allclose(z[VAR].isel(time=k),raw[VAR],rtol=0,atol=1e-8)
        q=c.observations.copy(deep=True);q.loc[q.time==pd.Timestamp(d.time.values[1]),"value"]+=1.17+i*.22
        diff=(field(replace(c,observations=q),a,b)[VAR]-z[VAR]).values
        np.testing.assert_allclose(diff[0],1.17+i*.22,rtol=0,atol=1e-7)
        np.testing.assert_allclose(diff[1],0,rtol=0,atol=1e-8)
        one=d.isel(time=1);o=c.observations.loc[c.observations.time==pd.Timestamp(one.time.values)].copy()
        for target,case in [(d.time.values,c),([one.time.values],replace(put(c,one),observations=o))]:
            with pytest.raises(DAGError,match="already|重复|recalculate") as exact:
                actual(case,a,op("B",SELECT,"A",timestamps=list(map(str,target))))
            assert exact.value.details["no_operation"]["executed"] is False
        with pytest.raises(ValueError,match="missing|cannot|coverage"):
            actual(c,a,op("B",SELECT,"A",timestamps=[str(d.time.values[1]+np.timedelta64(33,"m"))]))
        q.loc[0,"split"]="holdout"
        with pytest.raises(ValueError,match="held|protected|train"):actual(replace(c,observations=q),a,b)
        nc(z,VAR)
        witness("11-091",variant=i+1,actual_measured_epochs_before_selection=4,retained_A_shift=1.17+i*.22,
                selector_new_numeric=False,NETCDF=True)


def test_12007_actual_calendar_knn_does_not_make_measured_area():
    for i in (0,1):
        app,prior=station_case(i,60);app[VAR].values[5]=np.nan;c=local_history(app,prior);a=op("A",KNN);p=field(c,a)
        assert p[VAR].dims==("time",) and np.isfinite(p[VAR]).all()
        assert p[VAR].values[5]==pytest.approx(independent_calendar_estimates(prior,app.time.values[[5]])[0])
        earlier=prior.copy(deep=True);earlier[VAR].values[:]+=.91
        alt=field(local_history(app,earlier),a)
        assert alt[VAR].values[5]-p[VAR].values[5]==pytest.approx(.91)
        np.testing.assert_array_equal(alt[VAR].values[np.isfinite(app[VAR].values)],app[VAR].values[np.isfinite(app[VAR].values)])
        d,q,g=coarse_scene(i);cx=replace(c,target_lat=q[0],target_lon=q[1],parameters={**c.parameters,"target_grid":g})
        b=op("B",OLD,"A")
        with pytest.raises((ValueError,ValidationError),match="lat|lon|area"):actual(cx,a,b)
        area=d.drop_vars([VAR,"time"]).assign_coords(time=prior.time.values[:7])
        area[VAR]=(("time","lat","lon"),d[VAR].values,dict(d[VAR].attrs));area.time.attrs.update(time_basis="UTC")
        with pytest.raises((ValueError,ValidationError),match="station|point|series|entity"):actual(put(cx,area),a,b)
        d[VAR]=d[VAR].interpolate_na(dim="time");z=field(context(d,q,parameters={"target_grid":g}),op("B",OLD))
        assert np.isfinite(z[VAR]).all() and z[VAR].shape==(7,2,2)
        nc(p,VAR);nc(z,VAR)
        witness("12-007",variant=i+1,actual_calendar_knn_same_point=True,earlier_verified_hours=len(prior.time),
                complete_valid_distinct_B_area_control=True,NETCDF=True)


@pytest.mark.parametrize("rid,x,y",[("11-062",DAILY,OLD),("11-092",LIN,CONS),("12-022",NEAR,MIN)])
def test_c12_ordinary_given_graph_binds_actual_geometry_and_product(tmp_path,rid,x,y):
    for i in (0,1):
        if x==DAILY:
            d,v,q,g=actual_intervals(i,precipitation=True,count=20)
            k=[3,17];d[v].values[k]=np.nan;d[v].attrs["ecodata_model_output_minimum"]=0.
            a=op("A",x,max_gap_days=1)
        else:
            raw,q,g=coarse_scene(i);v=VAR
            d,vals=extending_case(raw,v,gap=True)
            d[v]=(raw[v].dims,vals,dict(raw[v].attrs));k=[6,len(d.time)-17];a=op("A",x)
        b=op("B",y,"A")
        scan,choice,ids=desktop_case(tmp_path/(rid+str(i)),d,v,(a,b),geometry=True,resource=("target_grid",g))
        assert choice["resource_bindings"]=={"target_grid":ids["target_grid.nc"]}
        z,r=assert_choice(scan,choice,[x,y]);assert r["formal_acceptance"]["score"]["status"]=="not_scored"
        np.testing.assert_array_equal(z.time,d.time)
        vals=d[v].values.copy()
        for h in k:vals[h]=.5*(vals[h-1]+vals[h+1]) if x==LIN else vals[h-1]
        expected=_area_oracle(vals,d) if y!=MIN else vals.reshape(len(vals),2,2,2,2).min((2,4))
        np.testing.assert_allclose(z[v],expected,atol=1e-10,rtol=0)
        for dim in ("lat","lon"):np.testing.assert_array_equal(z[dim+"_bounds"],g[dim+"_bounds"])
        if x==DAILY:np.testing.assert_array_equal(z.time_bounds,d.time_bounds)
        witness(rid,variant=i+1,DESKTOP_GIVEN_GRAPH=True,locked_but_not_independently_scored=True,
             entire_native_UTC_series=len(z.time),NETCDF=True)


def test_c12_ordinary_median_on_explicit_true_hour_bounds_finishes_temporal_mean(tmp_path):
    from scipy.ndimage import median_filter
    for i in (0,1):
        d,v,_,_=actual_intervals(i,daily=False,count=15*24)
        a,b=op("A",MED),op("B",SEM,"A",target_time_frequency="4h")
        scan,choice,_=desktop_case(tmp_path/str(i),d,v,(a,b));z,r=assert_choice(scan,choice,[MED,SEM])
        assert r["formal_acceptance"]["score"]["status"]=="not_scored"
        np.testing.assert_array_equal(z.time_bounds,d.time_bounds.values.reshape(-1,4,2)[:,[0,-1],[0,1]])
        ref=median_filter(d[v].values,size=(1,3,3),mode="reflect").reshape(-1,4,4,4).mean(1)
        np.testing.assert_allclose(z[v],ref,atol=1e-10,rtol=0)
        witness("11-061",variant=i+1,DESKTOP_GIVEN_GRAPH=True,actual_hour_intervals=True,NETCDF=True)
