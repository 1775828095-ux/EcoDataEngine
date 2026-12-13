"""Exact C10 physical supports, actual A values and NetCDF evidence."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from test_batch024_prior_exact_spatial import backend_report
from test_remediation50_cycle001_spatial import VAR,actual,field,context,put,op,witness,netcdf
from test_remediation50_cycle005_spatial import identity_target
from test_remediation50_cycle006_spatial import timed_point
from test_remediation50_cycle007_spatial import local_history
from test_remediation50_cycle009_spatial import native_case, pm_pressure,kcase,desktop_case,assert_choice
from test_remediation50_cycle008_spatial import nearest_oracle
from test_reconstruction_area_estimand import bounded

CLIP="constraint.series_nonnegative"
NONNEG="raster_task.nonnegative"
PRESS="vertical.metpy"
LINEAR="baseline.temporal_linear"
NEAR="baseline.temporal_nearest"
RNEAR="raster_task.spatial.nearest"
KNN="baseline.temporal_calendar_knn"
CON="spatial.conservative"
DAILY="reconstruction.daily_linear"
POINT="bridge.grid_to_points"
AFFINE="bias.prior_series_affine"
MEAN="spatial.xarray_mean"
CRESS="station.metpy_cressman"
SEM="temporal.semantic_resample"
PM="mass_concentration_of_pm2p5_ambient_aerosol_in_air"


def pressure_timed(i,quantity="PM"):
    raw,_,_,_,level=pm_pressure(i)
    t=pd.date_range("2025-06-01" if not i else "2025-08-01",periods=9,freq="h").values
    raw=raw.drop_vars([k for k in ("time","time_bounds") if k in raw])
    f=raw.pm25
    vals=f.values[None,:,:,:]+.033*np.arange(len(t))[:,None,None,None]
    if quantity=="temperature":
        vals=280.+14*vals
    raw=raw.assign_coords(time=xr.DataArray(t,dims="time",attrs={"timezone":"UTC"}))
    k="pm25" if quantity=="PM" else VAR
    raw=raw.drop_vars("pm25")
    raw[k]=(("time","pressure","lat","lon"),vals,{**f.attrs,
        "temporal_semantics":"instantaneous","units":"ug m-3" if quantity=="PM" else "K",
        "physical_variable":PM if quantity=="PM" else "air_temperature",
        "physical_definition":"original same-UTC regional model pressure profile"})
    raw.attrs.update(source_id=f"genuine modeled hourly pressure profiles {i}",time_basis="UTC")
    return raw,k,level


def test_10032_actual_full_pressure_grid_clip_before_real_metpy():
    for i in (0,1):
        d,v,p=pressure_timed(i)
        c=context(d,(None,None),var=v,unit="ug m-3",more={"nonnegative":True})
        a=op("A",CLIP)
        b=op("B",PRESS,"A",vertical_coordinate="pressure",target_levels=[p])
        z=field(c,a,b)
        expected=d[v].clip(min=0).sortby("pressure").interp(pressure=[p])
        np.testing.assert_allclose(z[v],expected,atol=1e-10,rtol=0)
        np.testing.assert_array_equal(z.time,d.time)
        assert z.pressure.item()==p and z.pressure.attrs["units"]==d.pressure.attrs["units"]
        assert np.isfinite(z[v]).all()
        changed=d.copy(deep=True);changed[v].values[0,1,2,2]+=1.9
        difference=float((field(put(c,changed),a,b)[v]-z[v]).isel(time=0,pressure=0,lat=2,lon=2));assert difference>.5
        with pytest.raises(ValueError,match="not allowed|extrapolation"):
            actual(c,a,op("B",PRESS,"A",vertical_coordinate="pressure",target_levels=[float(d.pressure.max())*2]))
        netcdf(z,v)
        witness("10-032",variant=i+1,actual_pressure_interp_of_A_clipped_values=True,A_effect=difference,NETCDF=True)


def test_10034_conservative_true_area_not_paired_earlier_measured_station():
    for i in (0,1):
        d,early,gaps=kcase(i)
        native=native_case(i).isel(time=0,drop=True)
        area=native.copy(deep=True)
        for k in ("lat","lon"):
            # Make one actual coarse cell centre coincide exactly with the
            # surveyed station; same unit, quantity and interval, but no
            # assumption that the areal average is a localized station value.
            off=float(d[k])-float(native[k].values[:2].mean())
            area=area.assign_coords({k:native[k]+off})
            area[k+"_bounds"].values[:]+=off
            area[k].attrs.update(native[k].attrs)
        values=native[VAR].values[None]+.23*np.sin(np.arange(len(d.time))[:,None,None]*.33)
        area=area.assign_coords(time=xr.DataArray(d.time.values,dims="time",attrs=dict(d.time.attrs)))
        area[VAR]=(("time","lat","lon"),values,{**native[VAR].attrs,"temporal_semantics":"interval_mean"})
        area["time_bounds"]=d.time_bounds.variable
        area.time.encoding["units"]=area.time_bounds.encoding["units"]="hours since 2000-01-01"
        q=tuple(tuple(np.asarray(area[k]).reshape(2,2).mean(1)) for k in ("lat","lon"))
        g=bounded(identity_target(q,"actual independent conservatively merged support"))
        assert q[0][0]==pytest.approx(float(d.lat)) and q[1][0]==pytest.approx(float(d.lon))
        context_area=context(area,q,parameters={"target_grid":g})
        a,b=op("A",CON),op("B",KNN,"A")
        p=field(context_area,a)
        assert p[VAR].shape==(48,2,2) and p[VAR].attrs["spatial_semantics"]=="cell_mean"
        np.testing.assert_array_equal(p.time_bounds,d.time_bounds)
        qA=area.copy(deep=True);qA[VAR].values+=.79
        np.testing.assert_allclose(field(put(context_area,qA),a)[VAR]-p[VAR],.79,rtol=0,atol=1e-10)
        n=local_history(d,early)
        out=field(n,op("B",KNN))
        assert np.isfinite(out[VAR]).all() and out[VAR].dims==("time",)
        with pytest.raises(ValueError,match="station|time series|physical location|Explicit UTC"):
            actual(replace(context_area,parameters={**context_area.parameters,**n.parameters}),a,b)
        # A conservative cell is an area mean, not a measured or modeled station sample that B can claim.
        with pytest.raises(ValueError,match="conservative areal product|station"):
            actual(replace(context_area,parameters={**context_area.parameters,**n.parameters}),
                   a,op("site","bridge.station_series","A",series_kind="hourly"),op("B",KNN,"site"))
        netcdf(p,VAR);netcdf(out,VAR)
        witness("10-034",variant=i+1,VALID_A_area=True,VALID_B_separate_earlier_hours=len(early.time),
                guard_area_not_station=True,NETCDF=True)


def clipped_hourly(i):
    d=native_case(i).rename({VAR:"pm25"})
    d.pm25.attrs.update(units="ug m-3",physical_variable=PM,
       physical_definition="airborne surface particulate mass concentration on native horizontal model cells")
    vals=d.pm25.values
    vals[:]=8.+vals-vals[0,0,0]
    vals[1,1,1]=-.6-i*.3
    vals[1,3,3]=-.8
    return d


def test_10051_actual_native_raster_clip_then_restore_a_missing_utc_from_clipped_donor():
    for i in (0,1):
        d=clipped_hourly(i)
        c=context(d,(tuple(d.lat.values),tuple(d.lon.values)),var="pm25",unit="ug m-3",more={"nonnegative":True})
        a,b=op("A",NONNEG),op("B",NEAR,"A")
        m=actual(c,a,b);z=m.data.dataset
        expected=np.maximum(d.pm25.values,0)
        expected[2]=expected[1]
        np.testing.assert_allclose(z.pm25,expected,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(z.time,d.time)
        assert z.pm25.attrs["spatial_semantics"]=="cell_mean" and z.pm25.attrs["source_role"]=="model_estimate"
        bad=d.copy(deep=True);bad.pm25.values[1,1,1]=.81+i*.17
        x=field(put(c,bad),a,b)
        causal=float((x.pm25-z.pm25).isel(time=2,lat=1,lon=1));assert causal>.8
        assert float(x.pm25.values[2,3,3])==0
        netcdf(z,"pm25")
        witness("10-051",variant=i+1,A_changes_real_new_nearest_cell=causal,NETCDF=True)


def test_10057_real_single_daily_rain_station_is_not_duplicated_to_new_points():
    from test_workflow_station_series import algorithm_context,dataset,VAR as RAIN
    from test_workflow_grid_to_points_singleton_guard import graph
    from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
    from ecodata.algorithms.platform_search import platform_registry
    pipe=UnifiedAlgorithmPipeline(platform_registry())
    for i in (0,1):
        n=7+i*3
        source=dataset("D",n,daily=True,station=True,missing=(3+i,)).assign_attrs(source_role="model_estimate")
        target=dataset("D",n,daily=True,station=True,measured=True)
        valid=dataset("D",n,daily=True)
        c=algorithm_context(source)
        z=pipe.run_graph(c,graph(DAILY),allow_method_replanning=False).data.dataset
        assert z[RAIN+"__recovered"].sum()==1 and z[RAIN].attrs["spatial_semantics"]=="point"
        scope=replace(c,sources=(EcoDataBundle(source),EcoDataBundle(target)))
        for method in ("nearest","linear"):
            with pytest.raises(ValueError,match="single located station is not a raster"):
                pipe.run_graph(scope,graph(DAILY,POINT,method=method),allow_method_replanning=False)
        valid_c=replace(c,sources=(EcoDataBundle(valid),EcoDataBundle(target)))
        p=pipe.run_graph(valid_c,graph(POINT,direct_sample=True),allow_method_replanning=False).data.dataset
        assert p[RAIN].dims==("time","point") and np.isfinite(p[RAIN]).all()
        netcdf(z,RAIN);netcdf(p,RAIN)
        witness("10-057",variant=i+1,A_daily_estimates=1,no_fake_rain_station_broadcast=True,
                positive_real_daily_grid_B_control=True,NETCDF=True)


def test_10077_actual_explicit_native_pressure_columns_before_time_recovery():
    for i in (0,1):
        d,v,p=pressure_timed(i,"temperature")
        d[v].values[3]=np.nan
        c=context(d,(None,None),var=v)
        a=op("A",LINEAR)
        b=op("B",PRESS,"A",vertical_coordinate="pressure",target_levels=[p])
        z=field(c,a,b)
        expected=d[v].interpolate_na(dim="time").sortby("pressure").interp(pressure=[p])
        np.testing.assert_allclose(z[v],expected,atol=1e-9,rtol=0)
        np.testing.assert_array_equal(z.time,d.time)
        assert z.pressure.item()==p and z.pressure.attrs["units"]==d.pressure.attrs["units"]
        changed=d.copy(deep=True);changed[v].values[2,1,3,3]+=2.
        effect=float((field(put(c,changed),a,b)[v]-z[v]).isel(time=3,pressure=0,lat=3,lon=3))
        assert effect>.5
        netcdf(z,v)
        witness("10-077",variant=i+1,A_gap_new_B_pressure_response=effect,NETCDF=True)


def calibrated_grid(i):
    d=native_case(i).isel(time=[0,1,3,4,5,6])
    c=context(d,(None,None))
    n=38+i*7
    time=pd.date_range("2020-01-05" if not i else "2021-01-05",periods=n,freq="h")
    x=251.+.08*np.arange(n)[:,None,None]+.23*np.asarray(d.lat)[None,:,None]+.34*np.asarray(d.lon)[None,None,:]
    from ecodata.algorithms.quality_aware import fit_affine_source
    # Independent earlier temperature instrument archive and earlier
    # forecast share a physical environment, not the application values.
    trend=251.+.08*np.arange(n)[:,None,None]+.23*np.asarray(d.lat)[None,:,None]+.34*np.asarray(d.lon)[None,None,:]
    y=(1.07+i*.025)*trend+(1.8-i*7.5)+.05*np.sin(np.arange(n)[:,None,None]*.31)
    slope,b=fit_affine_source(x.ravel(),y.ravel())
    np.testing.assert_allclose((slope,b),np.polyfit(x.ravel(),y.ravel(),1),atol=1e-9,rtol=0)
    state=xr.Dataset(dict(affine_slope=slope,affine_intercept=b),
        attrs=dict(calibration_source_id=d.attrs["source_id"],training_end=str(time[-1]),split="train",
                   unit="K",time_basis="UTC",source_id="independent earlier fit from two disjoint same-support model/reference series"))
    return d,c,state,float(slope),float(b)


def test_10082_genuinely_gridded_prior_affine_then_actual_coarse_sample_mean():
    for i in (0,1):
        d,c,s,k,b=calibrated_grid(i)
        q=tuple(tuple(np.array(d[k]).reshape(2,2).mean(1)) for k in ("lat","lon"))
        g=bounded(identity_target(q,"actual independently asked xarray footprint"))
        c=replace(c,target_lat=q[0],target_lon=q[1],parameters={"fitted_state":s,"target_grid":g,"allow_training":True})
        a,end=op("A",AFFINE),op("B",MEAN,"A")
        z=field(c,a,end)
        expect=(k*d[VAR].values+b).reshape(6,2,2,2,2).mean((2,4))
        np.testing.assert_allclose(z[VAR],expect,atol=1e-9,rtol=0)
        alt=d.copy(deep=True);alt[VAR].values[2,:2,:2]+=1.14
        e=float((field(put(c,alt),a,end)[VAR]-z[VAR]).isel(time=2,lat=0,lon=0))
        assert e==pytest.approx(1.14*k,abs=1e-8)
        wrong=s.assign_attrs(training_end=str(d.time.values[-1]))
        with pytest.raises(ValueError,match="precede application|strictly earlier"):
            actual(replace(c,parameters={**c.parameters,"fitted_state":wrong}),a,end)
        netcdf(z,VAR)
        witness("10-082",variant=i+1,existing_actual_grid_numeric=True,A_effect=e,NETCDF=True)


def test_10087_native_temporal_linear_is_applied_then_real_raster_nearest_per_original_hour():
    for i in (0,1):
        d=native_case(i)
        xy=tuple(tuple(d[k].values[[0,1,2]]+.13+i*.031) for k in ("lat","lon"))
        c=context(d,xy,parameters={"target_grid":identity_target(xy,"independent reporting-grid geometry")})
        a,b=op("A",LINEAR),op("B",RNEAR,"A")
        p=field(c,a);z=field(c,a,b)
        oracle=np.stack([nearest_oracle(p[VAR].isel(time=k),xy) for k in range(len(p.time))])
        np.testing.assert_allclose(z[VAR],oracle,atol=1e-9,rtol=0)
        assert z[VAR].dims==("time","lat","lon")
        np.testing.assert_array_equal(z.time,d.time)
        alt=d.copy(deep=True);alt[VAR].values[1]+=1.78
        effect=float(abs(field(put(c,alt),a,b)[VAR].isel(time=2)-z[VAR].isel(time=2)).max());assert effect==pytest.approx(.89)
        netcdf(z,VAR)
        witness("10-087",variant=i+1,A_recovered_hour_drives_B_new_geometry=effect,NETCDF=True)


def cressman_case(i):
    from test_remediation009_train_metpy import input_data, V
    d,q,g=input_data(i,n=12 if not i else 16)
    times=pd.date_range("2024-10-01" if not i else "2025-03-01",periods=len(d.time),freq="h").values
    old=q.time.copy()
    for source,target in zip(d.time.values,times):
        q.loc[old==source,"time"]=target
    d=d.assign_coords(time=xr.DataArray(times,dims="time",attrs={"timezone":"UTC"}))
    bound=np.c_[times-np.timedelta64(1,"h"),times]
    d["time_bounds"]=(("time","bnds"),bound)
    d.time.attrs["bounds"]="time_bounds"
    d[V].attrs.update(temporal_semantics="interval_mean",physical_definition="hourly mean dry-air temperature")
    d.time.encoding["units"]=d.time_bounds.encoding["units"]="hours since 2000-01-01"
    q["interval_start"]=q.time-np.timedelta64(1,"h");q["interval_end"]=q.time
    q.attrs.update(temporal_semantics="interval_mean",physical_definition="hourly mean dry-air temperature")
    g.attrs.update(source_role="target_geometry",ecodata_resource_provenance="geometry")
    c=context(d,(tuple(g.lat.values),tuple(g.lon.values)),var=V,
              parameters={"target_grid":g,"observation_crs":"EPSG:4326"})
    return d,q,g,replace(c,observations=q),V


def test_10091_actual_cressman_measured_separate_obs_every_hour_then_real_interval_mean():
    from ecodata.algorithms.platform_search import platform_registry
    for i in (0,1):
        d,measures,g,c,v=cressman_case(i)
        a=op("A",CRESS);width=3 if not i else 4
        b=op("B",SEM,"A",target_time_frequency=f"{width}h")
        r=actual(c,a,b);z=r.data.dataset
        u=[]
        # Recalculate each spatial fit separately with those actual measured values, then independent arithmetic temporal mean.
        for j,t in enumerate(d.time.values):
            q=measures.loc[measures.time==t].copy()
            frame=put(replace(c,observations=q),d.isel(time=j))
            src=platform_registry().get(CRESS).run(frame).data.dataset
            u.append(src[v].values)
        want=np.stack(u).reshape(4,width,3,3).mean(1)
        np.testing.assert_allclose(z[v],want,atol=1e-10,rtol=0)
        np.testing.assert_array_equal(z.time_bounds,d.time_bounds.values.reshape(4,width,2)[:,[0,-1],[0,1]])
        new=measures.copy(deep=True);new.loc[new.time==d.time.values[2],"value"]+=1.92
        delta=(field(replace(c,observations=new),a,b)[v]-z[v]).values
        np.testing.assert_allclose(delta[0],1.92/width,atol=1e-10,rtol=0)
        np.testing.assert_array_equal(delta[1:],0.)
        raw=d.copy(deep=True);raw[v].values+=2.1
        np.testing.assert_array_equal(field(put(c,raw),a,b)[v],z[v])
        alias=measures.copy(deep=True);alias.attrs["source_id"]=d.attrs["source_id"]
        protected=measures.copy(deep=True);protected.loc[protected.index[1],"split"]="holdout"
        for wrong in (measures.drop(measures.index[3]),measures.assign(unit="mm"),
                      measures.assign(interval_end=measures.interval_end+np.timedelta64(12,"m")),alias,protected):
            with pytest.raises(ValueError,match="actual|explicit|station|same|hour|interval"):
                actual(replace(c,observations=wrong),a,b)
        netcdf(z,v)
        witness("10-091",variant=i+1,A_independent_measurement_response=float(delta[0,0,0]),
                actual_multiple_temporal_mean_boundaries=True,NETCDF=True)


def test_c10_guards_on_exact_lived_native_pm_and_pressure():
    d=clipped_hourly(0)
    a,b=op("A",NONNEG),op("B",NEAR,"A")
    c=context(d,(tuple(d.lat.values),tuple(d.lon.values)),var="pm25",unit="ug m-3",more={"nonnegative":True})
    for wrong,regex in [
        (d.assign(split=("time",["train"]*2+["holdout"]+["train"]*4)),"original untreated|unprotected"),
        (d.assign_coords(time=xr.DataArray(d.time.values,dims="time",attrs={"timezone":"Asia/Shanghai"})),"real UTC hours|UTC"),
        (d.assign(pm25=d.pm25.assign_attrs(physical_variable="signed_pm25_correction")),"physical model"),
    ]:
        with pytest.raises(ValueError,match=regex):
            actual(put(c,wrong),a,b)
    source,v,p=pressure_timed(0,"temperature")
    source[v].values[3]=np.nan
    a,b=op("A",LINEAR),op("B",PRESS,"A",vertical_coordinate="pressure",target_levels=[p])
    c=context(source,(None,None),var=v)
    bad=source.copy(deep=True);bad.pressure.attrs["units"]="m"
    with pytest.raises(ValueError,match="explicit unbounded pressure"):
        actual(put(c,bad),a,b)
    bad=source.copy(deep=True);bad[v].values[0]=np.nan
    with pytest.raises(ValueError,match="bracketed internal gaps"):
        actual(put(c,bad),a,b)
    z=field(c,a,b)
    coverage=z[z[v].attrs["prior_temporal_pressure_recovery"]]
    assert coverage.dims==("time","temporal_recovery_input_pressure","lat","lon")
    np.testing.assert_array_equal(coverage.temporal_recovery_input_pressure,source.pressure)
    assert int(coverage.sum())==3*6*6


def test_c10_precise_raster_no_repeat_or_extrapolation():
    d=native_case(0)
    a,b=op("A",LINEAR),op("B",RNEAR,"A")
    native=tuple(tuple(d[k].values) for k in ("lat","lon"))
    c=context(d,native,parameters={"target_grid":identity_target(native,"actual unchanged coordinates")})
    with pytest.raises(DAGError,match="no new information") as skip:
        actual(c,a,b)
    assert skip.value.details["no_operation"]["executed"] is False
    geo=(tuple(np.r_[d.lat.values[:2],d.lat.values[-1]+.2]),native[1])
    with pytest.raises(ValueError,match="outside the actually"):
        actual(context(d,geo,parameters={"target_grid":identity_target(geo,"out of actual local footprint")}),a,b)


def longer_native(d,v,*,clip=False,pressure=False,holes=True):
    n=15*24
    p=d.isel(time=0,drop=True)
    start=pd.Timestamp("2025-09-08")
    times=pd.date_range(start,periods=n,freq="h").values
    dims=p[v].dims
    clock=np.arange(n)
    offset=(.09*np.sin(clock*2*np.pi/24)).reshape((n,*([1]*len(dims))))
    values=p[v].values[None]+offset
    slots=(6, n-17)
    if holes:values[list(slots)]=np.nan
    if clip:
        for gap in slots:
            values[gap-1,1,1]=-.18
            values[gap-1,3,3]=-.31
    q=p.assign_coords(time=xr.DataArray(times,dims="time",attrs={"timezone":"UTC"}))
    q[v]=(("time",*dims),values,dict(d[v].attrs))
    return q


@pytest.mark.parametrize("ident",["10-032","10-051","10-077","10-087"])
def test_c10_desktop_native_and_pressure_routes_are_actually_bound_and_selected(tmp_path,ident):
    geo=None
    if ident=="10-051":
        d=longer_native(clipped_hourly(0),"pm25",clip=True)
        d.pm25.attrs["ecodata_model_output_minimum"]=0.
        v="pm25";a,b=op("A",NONNEG),op("B",NEAR,"A");steps=[NONNEG,NEAR]
    elif ident=="10-087":
        d=longer_native(native_case(0),VAR)
        v=VAR;a,b=op("A",LINEAR),op("B",RNEAR,"A");steps=[LINEAR,RNEAR]
        axes=tuple(tuple(d[k].values[:3]+.13) for k in ("lat","lon"))
        geo=identity_target(axes,"naturally independent c10 desktop raster targets")
    else:
        d,v,requested=pressure_timed(0,"temperature" if ident=="10-077" else "PM")
        d=longer_native(d,v,holes=ident=="10-077")
        impl=LINEAR if ident=="10-077" else CLIP
        if impl==CLIP:
            d[v].attrs["ecodata_model_output_minimum"]=0.
        a=op("A",impl);b=op("B",PRESS,"A",vertical_coordinate="pressure",target_levels=[requested]);steps=[impl,PRESS]
    scan,option,ids=desktop_case(tmp_path/ident,d,v,(a,b),geometry=geo is not None,
                    resource=("target_grid",geo) if geo is not None else None)
    if geo is not None:
        assert option["resource_bindings"]=={"target_grid":ids["target_grid.nc"]}
    z,receipt=assert_choice(scan,option,steps)
    assert receipt["formal_acceptance"]["lock"]["days"]>=5
    assert receipt["formal_acceptance"]["score"]["status"]=="not_scored"
    np.testing.assert_array_equal(d.time,z.time)
    if ident in {"10-032","10-077"}:
        assert z.pressure.item()==requested and z.pressure.attrs["units"]=="hPa"
        pre=d[v].clip(min=0) if ident=="10-032" else d[v].interpolate_na(dim="time")
        wanted=pre.sortby("pressure").interp(pressure=[requested])
    elif ident=="10-051":
        wanted=d[v].clip(min=0).values.copy()
        wanted[6]=wanted[5];wanted[-17]=wanted[-18]
    else:
        p=d[v].interpolate_na(dim="time")
        wanted=np.stack([nearest_oracle(p.isel(time=k),(geo.lat.values,geo.lon.values)) for k in range(len(d.time))])
    np.testing.assert_allclose(z[v],wanted,rtol=0,atol=1e-9)
    witness(ident,DESKTOP_GIVEN_GRAPH=True,LOCKED_PREDICTOR_NOT_FIT=True,ACTUAL_NETCDF=True)


def test_affine_then_arithmetic_mean_is_not_a_new_area_observation():
    d,c,s,_,_=calibrated_grid(0)
    q=tuple(tuple(np.array(d[k]).reshape(2,2).mean(1)) for k in ("lat","lon"))
    g=bounded(identity_target(q,"real fixed arithmetic sample bins"))
    c=replace(c,target_lat=q[0],target_lon=q[1],parameters={"fitted_state":s,"target_grid":g,"allow_training":True})
    a,b=op("A",AFFINE),op("B",MEAN,"A")
    r=actual(c,a,b)
    z=r.data.dataset[VAR]
    assert z.attrs["spatial_statistic"]=="sample_mean" and z.attrs["spatial_semantics"]=="grid_estimate"
    assert backend_report(r,MEAN)["destination_area_statistic_verified"] is False
    with pytest.raises(ValueError,match="areal cell means"):
        actual(replace(c,model_constraints={**c.model_constraints,"target_spatial_semantics":"cell_mean"}),a,b)
