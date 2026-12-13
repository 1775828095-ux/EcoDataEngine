"""Direct exact C11 graph and opened NetCDF, with generated physical test fields."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.exceptions import ValidationError
from ecodata.desktop.format_export import export_dataset_as
from test_remediation50_cycle001_spatial import REG, VAR, actual, context, field, op, put, witness
from test_remediation50_cycle005_spatial import identity_target
from test_remediation50_cycle009_spatial import assert_choice, desktop_case, native_case
from test_remediation50_cycle010_spatial import clipped_hourly, pressure_timed
from test_reconstruction_area_estimand import bounded

LINEAR="baseline.temporal_linear"
NEAR="baseline.temporal_nearest"
FFILL="baseline.temporal_ffill"
RNEAR="raster_task.spatial.nearest"
PCHIP="raster_task.pchip"
CUBIC="reconstruction.grid_gap_cubic"
RN="raster_task.nonnegative"
SN="constraint.series_nonnegative"
P="vertical.metpy"
MIN="spatial.xarray_min"
CONS="spatial.regrid.conservative"


def nc(d,v):
    with xr.open_dataset(BytesIO(export_dataset_as(d,"spatial-c11","NetCDF",v)[0]),decode_coords="all") as got:
        np.testing.assert_array_equal(got[v].values,d[v].values)
        for k in d[v].dims:
            np.testing.assert_array_equal(got[k],d[k])
        assert got[v].attrs["units"]==d[v].attrs["units"]
        return got.load()


def test_11001_metpy_pressure_at_original_utc_then_only_bracketed_same_level_ffill():
    for i in (0,1):
        d,v,p=pressure_timed(i,"temperature")
        d[v].values[[3,4] if i else [3]]=np.nan
        c=context(d,(None,None),var=v)
        out_unit="hPa" if d.pressure.attrs["units"]=="Pa" else "Pa"
        ratio=.01 if out_unit=="hPa" else 100.
        a,b=op("A",P,vertical_coordinate="pressure",target_levels=[p*ratio],target_vertical_unit=out_unit),op("B",FFILL,"A")
        m=actual(c,a,b);z=m.data.dataset
        expected=d[v].sortby("pressure").interp(pressure=[p]).values
        expected[[3,4] if i else [3]]=expected[2]
        np.testing.assert_allclose(z[v],expected,atol=1e-10,rtol=0)
        np.testing.assert_array_equal(z.time,d.time)
        assert z.pressure.attrs["units"]==out_unit and z.pressure.item()==pytest.approx(p*ratio)
        perturbed=d.copy(deep=True);perturbed[v].values[2,1,1,2]+=2.3+i*.4
        q=field(put(c,perturbed),a,b)
        delta=float(q[v].values[3,0,1,2]-z[v].values[3,0,1,2])
        assert delta>.7
        bypass=field(c,a)
        assert bypass[v].isel(time=3).isnull().all()
        read=nc(z,v)
        assert read[z[v].attrs["recovery_mask"]].isel(time=3).sum()==d.sizes["lat"]*d.sizes["lon"]
        for wrong,msg in (("edge","gap|inside|bracket"),("unit","pressure"),("row","protected|unprotected")):
            x=d.copy(deep=True)
            if wrong=="edge":x[v].values[0]=np.nan
            elif wrong=="unit":x.pressure.attrs["units"]="m"
            else:x["split"]=("time",["holdout"]+["train"]*(x.sizes["time"]-1))
            with pytest.raises(ValueError,match=msg):actual(put(c,x),a,b)
        witness("11-001",variant=i+1,B_new_ffill_K=delta,pressure=out_unit,origin_donor_unchanged=True,NETCDF=True)


def pchip_scene(i):
    d=native_case(i).isel(time=0)
    d[VAR].attrs.update(temporal_semantics="instantaneous")
    g=tuple(tuple(np.asarray(d[k])[:3]+.10+i*.03) for k in ("lat","lon"))
    return d,g,identity_target(g,"independent approved new PCHIP centres "+str(i),d.time.values)


def test_11002_complete_interior_pchip_must_be_retained_not_artificial_cubic_hole():
    for i in (0,1):
        d,q,g=pchip_scene(i)
        c=context(d,q,parameters={"target_grid":g,"grid_gap_recovery":True})
        a,b=op("A",PCHIP),op("B",CUBIC,"A")
        p=field(c,a)
        assert np.isfinite(p[VAR]).all() and p[VAR].shape==(3,3)
        changed=d.copy(deep=True);changed[VAR].values[:]+=.79+i*.11
        np.testing.assert_allclose(field(put(c,changed),a)[VAR]-p[VAR],.79+i*.11,atol=1e-10,rtol=0)
        with pytest.raises(DAGError,match="no remaining|complete|没有") as typed:actual(c,a,b)
        assert not typed.value.details["no_operation"]["executed"]
        assert typed.value.details["no_operation"]["reason_code"]=="COMPLETE_LIVE_PCHIP_NO_CUBIC_HOLE"
        bad_stamp=g.assign_coords(time=xr.DataArray(d.time.values+np.timedelta64(6,"h"),attrs={"timezone":"UTC"}))
        with pytest.raises(ValueError,match="UTC|time|support"):
            actual(replace(c,parameters={**c.parameters,"target_grid":bad_stamp}),a,b)
        # Independent cubic B is feasible on a truly different 6x6 grid with a bounded interior spatial gap.
        ticks=pd.date_range("2024-09-17" if not i else "2024-10-16",periods=3,freq="h")
        qy,qx=[np.linspace(float(d[k].min()),float(d[k].max()),6) for k in ("lat","lon")]
        vals=280.+np.sin(qy[None,:,None]*.27)+np.cos(qx[None,None,:]*.27)+np.arange(3)[:,None,None]*.3
        vals[1,2+i,2]=np.nan
        s=xr.Dataset({VAR:(("time","lat","lon"),vals,dict(d[VAR].attrs))},
             coords=dict(time=xr.DataArray(ticks,dims="time",attrs={"timezone":"UTC"}),lat=qy,lon=qx),
             attrs=dict(d.attrs,source_id="independent real complete cubic geometry plus a single genuine hole"))
        ctrl=context(s,(None,None),parameters={"grid_gap_recovery":True})
        bb=actual(ctrl,op("B",CUBIC));z=bb.data.dataset
        assert np.isfinite(z[VAR]).all() and int(z.grid_gap_recovered.sum())==1
        assert REG.get(CUBIC).run(ctrl).report["boundary_nearest_cells"]==0
        nc(p,VAR);nc(z,VAR)
        witness("11-002",variant=i+1,A_finite_distinct_PCHIP=int(p[VAR].size),B_not_executed=True,
                actual_separate_interior_B_control=True,NETCDF=True)


def test_11007_whole_native_clip_before_real_pressure_interpolation_not_surface_promotion():
    for i in (0,1):
        d,v,p=pressure_timed(i)
        c=context(d,(None,None),var=v,unit="ug m-3",more={"nonnegative":True})
        a,b=op("A",RN),op("B",P,"A",vertical_coordinate="pressure",target_levels=[p])
        z=field(c,a,b)
        expected=d[v].clip(min=0).sortby("pressure").interp(pressure=[p])
        np.testing.assert_allclose(z[v],expected,atol=1e-10,rtol=0)
        np.testing.assert_array_equal(z.time,d.time)
        q=d.copy(deep=True);q[v].values[0,1,2,2]+=1.9+i*.4
        effect=float((field(put(c,q),a,b)[v]-z[v]).isel(time=0,pressure=0,lat=2,lon=2))
        assert effect>.5
        with pytest.raises(ValidationError,match="负值"):
            actual(c,op("B",P,vertical_coordinate="pressure",target_levels=[p]))
        no=field(replace(c,model_constraints={k:v1 for k,v1 in c.model_constraints.items() if k!="nonnegative"}),
                 op("B",P,vertical_coordinate="pressure",target_levels=[p]))
        assert not np.array_equal(no[v],z[v])
        with pytest.raises(ValueError,match="pressure|vertical|single labelled"):
            actual(put(c,d.isel(pressure=1,drop=True)),a,b)
        wrong=d.copy(deep=True);wrong[v].attrs["units"]="K"
        with pytest.raises((ValidationError,ValueError),match="mass|PM|unit|quantity|单位"):actual(put(c,wrong),a,b)
        nc(z,v)
        witness("11-007",variant=i+1,pressure=d.pressure.attrs["units"],B_new_pressure_PM25=effect,
                separate_surface_refused=True,NETCDF=True)


def centre_scene(i, *, no_gaps=False, for_pm=False):
    d=clipped_hourly(i) if for_pm else native_case(i)
    v="pm25" if for_pm else VAR
    if no_gaps:
        d[v]=d[v].interpolate_na(dim="time")
    q=tuple(tuple(np.asarray(d[k])[:3]+.15+i*.08) for k in ("lat","lon"))
    geo=identity_target(q,"independently declared genuine raster target "+str(i))
    return d,v,q,geo


@pytest.mark.parametrize("sink,ident,scale",[(LINEAR,"11-016",.5),(NEAR,"11-031",1.)])
def test_11016_and_11031_true_new_raster_nearest_then_hourly_gap(sink,ident,scale):
    for i in (0,1):
        d,v,q,g=centre_scene(i)
        c=context(d,q,parameters={"target_grid":g})
        a,b=op("A",RNEAR),op("B",sink,"A")
        z=field(c,a,b)
        ix=[np.abs(d[k].values[:,None]-p).argmin(0) for k,p in zip(("lat","lon"),q)]
        selected=d[v].values[:,ix[0]][:,:,ix[1]].copy()
        selected[2]=selected[1] if sink==NEAR else .5*(selected[1]+selected[3])
        np.testing.assert_allclose(z[v],selected,atol=1e-10,rtol=0)
        np.testing.assert_array_equal(z.time,d.time)
        perturbed=d.copy(deep=True);perturbed[v].values[1,ix[0][1],ix[1][1]]+=1.8+i*.2
        effect=float((field(put(c,perturbed),a,b)[v]-z[v]).isel(time=2,lat=1,lon=1))
        assert effect==pytest.approx(scale*(1.8+i*.2))
        assert z[v].attrs["spatial_semantics"]=="grid_estimate" and "unverified" in z[v].attrs["areal_support_status"]
        assert nc(z,v)[z[v].attrs["recovery_mask"]].sum()==9
        with pytest.raises(ValueError,match="UTC|original|raster|Continuous per-entity"):
            actual(put(c,d.isel(time=0)),a,b)
        wrong=d.copy(deep=True);wrong.time.attrs["timezone"]="CST"
        with pytest.raises(ValueError,match="UTC|clock"):actual(put(c,wrong),a,b)
        outside=(tuple(x+9 for x in q[0]), q[1]);other=identity_target(outside,"outside")
        with pytest.raises(ValueError,match="outside|extrapolat"):
            actual(replace(c,target_lat=outside[0],parameters={"target_grid":other}),a,b)
        original=field(c,op("B",sink))
        assert not np.array_equal(original.lat,z.lat)
        witness(ident,variant=i+1,A_new_distinct_centre_grid=True,B_new_at_actual_missing_UTC=effect,NETCDF=True)


def test_11027_series_clip_real_pm_grid_then_actual_raster_nearest_not_station_promotion():
    for i in (0,1):
        d,v,q,g=centre_scene(i,no_gaps=True,for_pm=True)
        c=context(d,q,var=v,unit="ug m-3",parameters={"target_grid":g},more={"nonnegative":True})
        a,b=op("A",SN),op("B",RNEAR,"A")
        z=field(c,a,b)
        chosen=np.maximum(d[v].values,0.)[:,:3,:3]
        np.testing.assert_allclose(z[v],chosen,atol=1e-10,rtol=0)
        assert z[v].attrs["spatial_semantics"]=="grid_estimate"
        qA=d.copy(deep=True);qA[v].values[1,1,1]=.81+i*.15
        effect=float((field(put(c,qA),a,b)[v]-z[v]).isel(time=1,lat=1,lon=1))
        assert effect==pytest.approx(.81+i*.15)
        assert d[v].values[1,1,1]<0 and float(z[v].values[1,1,1])==0.
        with pytest.raises((ValidationError,ValueError),match="grid|raster|source|空间坐标"):
            actual(put(c,d.isel(lat=1,lon=1,drop=True)),a,b)
        nc(z,v)
        witness("11-027",variant=i+1,raster_new_centre_actual_clipped_PM25=effect,station_promoted=False,NETCDF=True)


def coarse_scene(i):
    d=native_case(i)
    q=tuple(tuple(np.asarray(d[k]).reshape(2,2).mean(1)) for k in ("lat","lon"))
    return d,q,bounded(identity_target(q,f"independently specified nested coarse footprints {i}"))


def test_11037_temporal_fill_then_actual_new_sample_min_not_polluted_area_label():
    for i in (0,1):
        d,q,g=coarse_scene(i)
        v=VAR
        c=context(d,q,parameters={"target_grid":g})
        a,b=op("A",LINEAR),op("B",MIN,"A")
        z=field(c,a,b)
        y=d[v].values.copy();y[2]=.5*(y[1]+y[3])
        exp=y.reshape(len(d.time),2,2,2,2).min((2,4))
        np.testing.assert_allclose(z[v],exp,atol=1e-10,rtol=0)
        np.testing.assert_array_equal(z.time,d.time)
        idx=np.unravel_index(np.argmin(y[2,:2,:2]),(2,2));qA=d.copy(deep=True)
        qA[v].values[1,idx[0],idx[1]]-=1.6+.2*i
        effect=float((field(put(c,qA),a,b)[v]-z[v]).isel(time=2,lat=0,lon=0))
        assert effect==pytest.approx(-.8-.1*i)
        assert z[v].attrs["spatial_semantics"]=="grid_estimate" and "unverified" in z[v].attrs["areal_support_status"]
        assert field(c,op("B",MIN))[v].isel(time=2).isnull().all()
        out=nc(z,v)
        assert int(out[z[v].attrs["native_temporal_recovery_provenance"]].sum())==16
        witness("11-037",variant=i+1,B_new_bin_min_at_actual_gap_K=effect,destination_area_mean=False,NETCDF=True)


def _area_oracle(field, ds):
    sy=np.asarray(ds.lat_bounds).reshape(2,2,2)
    sx=np.asarray(ds.lon_bounds).reshape(2,2,2)
    wy=np.diff(np.sin(np.deg2rad(sy)),axis=2)[...,0]
    wx=np.diff(np.deg2rad(sx),axis=2)[...,0]
    w=wy[None,:,:,None,None]*wx[None,None,None,:,:]
    return (w*field.reshape(len(field),2,2,2,2)).sum((2,4))/w.sum((2,4))


def test_11052_native_cell_nearest_then_distinct_declared_spherical_conservative_grid():
    for i in (0,1):
        d,q,g=coarse_scene(i);v=VAR
        c=context(d,q,parameters={"target_grid":g})
        a,b=op("A",NEAR),op("B",CONS,"A")
        z=field(c,a,b)
        y=d[v].values.copy();y[2]=y[1]
        np.testing.assert_allclose(z[v],_area_oracle(y,d),atol=1e-10,rtol=0)
        np.testing.assert_array_equal(z.time,d.time)
        qA=d.copy(deep=True);qA[v].values[1,0,0]+=.87+i*.13
        effect=float((field(put(c,qA),a,b)[v]-z[v]).isel(time=2,lat=0,lon=0))
        assert .2<effect<.3
        assert z[v].attrs["spatial_semantics"]=="cell_mean"
        assert field(c,op("B",CONS))[v].isel(time=2).isnull().all()
        out=nc(z,v)
        for k in ("lat","lon"):np.testing.assert_array_equal(out[k+"_bounds"],g[k+"_bounds"])
        bad=d.copy(deep=True);bad[v].attrs["areal_support_status"]="unverified_centre_estimate"
        with pytest.raises(ValueError,match="support|cell mean"):actual(put(c,bad),a,b)
        witness("11-052",variant=i+1,B_new_coarse_area_at_actual_gap_K=effect,dest_REAL_CF_bounds=True,NETCDF=True)


def extending_case(d,v,*,gap):
    base=d[v].isel(time=0).values
    n=15*24
    bounds=[k for k in ("time","time_bounds") if k in d]
    d=d.drop_vars([v,*bounds]).assign_coords(time=xr.DataArray(
       pd.date_range("2026-01-17",periods=n,freq="h").values,dims="time",attrs={"timezone":"UTC"}))
    vals=base[None]+.13*np.sin(np.arange(n).reshape((-1,)+(1,)*base.ndim)/2)
    if gap:vals[[6,n-17]]=np.nan
    return d,vals


@pytest.mark.parametrize("ident,stage,sink",[
    ("11-016",RNEAR,LINEAR),("11-027",SN,RNEAR),("11-031",RNEAR,NEAR),("11-037",LINEAR,MIN),("11-052",NEAR,CONS)])
def test_c11_desktop_given_graph_auto_binds_separate_geometry_then_reopens(tmp_path,ident,stage,sink):
    for i in (0,1):
        pm=stage==SN
        if sink in {MIN,CONS}:d,_,g=coarse_scene(i);v=VAR
        else:d,v,_,g=centre_scene(i,no_gaps=pm,for_pm=pm)
        d0,vals=extending_case(d,v,gap=not pm)
        if pm:vals[[0,6,200,343],1,1]=-.82;vals[6,2,2]=-.5
        d0[v]=(d[v].dims,vals,dict(d[v].attrs))
        if pm:d0[v].attrs["ecodata_model_output_minimum"]=0.
        a,b=op("A",stage),op("B",sink,"A")
        scan,choice,ids=desktop_case(tmp_path/(ident+str(i)),d0,v,(a,b),geometry=True,resource=("target_grid",g))
        assert choice["resource_bindings"]=={"target_grid":ids["target_grid.nc"]}
        z,r=assert_choice(scan,choice,[stage,sink])
        assert r["formal_acceptance"]["score"]["status"]=="not_scored"
        assert r["formal_acceptance"]["lock"]["days"]>=5
        np.testing.assert_array_equal(z.time,d0.time)
        ix=[np.abs(d0[k].values[:,None]-g[k].values).argmin(0) for k in ("lat","lon")]
        if sink==CONS:
            y=vals.copy();y[6]=y[5];y[-17]=y[-18]
            expected=_area_oracle(y,d0)
            for k in ("lat","lon"):np.testing.assert_array_equal(z[k+"_bounds"],g[k+"_bounds"])
        elif sink==MIN:
            y=vals.copy();y[6]=(y[5]+y[7])*.5;y[-17]=(y[-18]+y[-16])*.5
            expected=y.reshape(len(y),2,2,2,2).min((2,4))
        elif pm:expected=np.maximum(vals,0)[:,ix[0]][:,:,ix[1]]
        else:
            y=vals.copy();y[6]=y[5] if sink==NEAR else (y[5]+y[7])*.5
            y[-17]=y[-18] if sink==NEAR else (y[-18]+y[-16])*.5
            expected=y[:,ix[0]][:,:,ix[1]]
        np.testing.assert_allclose(z[v],expected,atol=1e-10,rtol=0)
        witness(ident,DESKTOP_GIVEN_GRAPH=True,variant=i+1,complete_physical_utc_hours=len(z.time),
               target_bound_from_field_contract=True,NETCDF=True,formal_accuracy_scored=False)


@pytest.mark.parametrize("ident,stage,sink",[("11-001",P,FFILL),("11-007",RN,P)])
def test_c11_desktop_given_graph_uses_actual_pressure_and_approved_concentration_floor(tmp_path,ident,stage,sink):
    for i in (0,1):
        d,v,p=pressure_timed(i,"temperature" if stage==P else "PM")
        d0,vals=extending_case(d,v,gap=stage==P)
        d0[v]=(d[v].dims,vals,dict(d[v].attrs))
        par=dict(vertical_coordinate="pressure",target_levels=[p])
        if stage==RN:d0[v].attrs["ecodata_model_output_minimum"]=0.
        a=op("A",stage,**(par if stage==P else {}))
        b=op("B",sink,"A",**(par if sink==P else {}))
        scan,choice,_=desktop_case(tmp_path/(ident+str(i)),d0,v,(a,b))
        z,r=assert_choice(scan,choice,[stage,sink])
        assert r["formal_acceptance"]["score"]["status"]=="not_scored"
        np.testing.assert_array_equal(z.time,d0.time)
        y=d0[v].clip(min=0) if stage==RN else d0[v]
        expected=y.sortby("pressure").interp(pressure=[p]).values
        if stage==P:expected[[6,-17]]=expected[[5,-18]]
        np.testing.assert_allclose(z[v],expected,atol=1e-9,rtol=0)
        witness(ident,DESKTOP_GIVEN_GRAPH=True,variant=i+1,actual_pressure_unit=z.pressure.attrs["units"],
                preserved_original_clock=len(z.time),NETCDF=True,formal_accuracy_scored=False)


@pytest.mark.parametrize("mode,operation",[("linear",LINEAR),("nearest",NEAR),("ffill",FFILL)])
def test_whole_hour_vectorization_matches_unmodified_temporal_kernel(mode,operation):
    from ecodata.algorithms.c11_spatial_hourly import fill_same_live_field
    from ecodata.algorithms.temporal_kernels import reconstruct
    from ecodata.core.schemas import EcoDataBundle, TransformRecord

    d,v,_,_=centre_scene(0)
    d[v].values[3]=np.nan
    src=EcoDataBundle(d,history=(TransformRecord(RNEAR,{},d[v].size,d[v].size),))
    c=replace(context(d,(None,None)),sources=(src,))
    missing=np.isnan(d[v]).all(("lat","lon")).values
    run=fill_same_live_field(c,operation,(d[v],missing))
    expected=[]
    ticks=pd.DatetimeIndex(d.time.values)
    for series in d[v].values.reshape(len(ticks),-1).T:
        expected.append(reconstruct(pd.Series(series,index=ticks),mode).values)
    np.testing.assert_allclose(run.data.dataset[v].values,np.asarray(expected).T.reshape(d[v].shape),atol=1e-12,rtol=0)


def test_area_and_true_sample_min_have_separate_support_and_reject_held_and_outside():
    for i in (0,1):
        d,q,g=coarse_scene(i)
        held=d.assign(split=("time",np.where(np.arange(len(d.time))==1,"holdout","train")))
        for source,sink in ((LINEAR,MIN),(NEAR,CONS)):
            a,b=op("A",source),op("B",sink,"A");c=context(d,q,parameters={"target_grid":g})
            with pytest.raises(ValueError,match="unprotected|protected"):
                actual(put(c,held),a,b)
            outsideq=(tuple(y+.5 for y in q[0]),q[1]);geo=bounded(identity_target(outsideq,"independent outside area"))
            with pytest.raises(ValueError,match="support|coverage"):
                actual(replace(c,target_lat=outsideq[0],parameters={"target_grid":geo}),a,b)
            wrong=g.assign_coords(time=xr.DataArray(d.time.values[1],attrs={"timezone":"UTC"}))
            with pytest.raises(ValueError,match="independent|lattice|UTC|geometry"):
                actual(replace(c,parameters={"target_grid":wrong}),a,b)
            same_q=tuple(tuple(d[k].values) for k in ("lat","lon"))
            same_bounds=bounded(identity_target(same_q,"copied centres and identical declared footprints"))
            with pytest.raises(DAGError,match="no new information") as skip:
                actual(replace(c,target_lat=same_q[0],target_lon=same_q[1],parameters={"target_grid":same_bounds}),a,b)
            assert skip.value.details["no_operation"]["executed"] is False


def test_area_regrid_uses_true_declared_nonmidpoint_wgs84_footprint():
    for i in (0,1):
        d,q,g=coarse_scene(i)
        y,x=(np.asarray(d[k+"_bounds"]) for k in ("lat","lon"))
        # Asymmetric approved target and a real second overlap. Exact centre
        # labels alone do NOT identify these deliberately shifted boundaries.
        g.lat_bounds.values[0,1]+=.10+i*.01
        g.lat_bounds.values[1,0]+=.10+i*.01
        out=field(context(d,q,parameters={"target_grid":g}),op("A",NEAR),op("B",CONS,"A"))
        a,b=g.lat_bounds.values[0,:]
        band=np.diff(np.sin(np.deg2rad(np.r_[a,y[0,1],y[1,1],b])))
        longitudes=np.diff(np.deg2rad(np.r_[x[0,0],x[0,1],x[1,1]]))
        expected=np.sum(d[VAR].values[1,:3,:2]*band[:,None]*longitudes[None,:])/(band.sum()*longitudes.sum())
        assert float(out[VAR].values[2,0,0])==pytest.approx(expected,abs=1e-10)
        r=nc(out,VAR)
        np.testing.assert_array_equal(r.lat_bounds,g.lat_bounds)
        assert not np.isclose(expected,_area_oracle(np.repeat(d[VAR].values[1:2],2,axis=0),d)[0,0,0],rtol=0,atol=1e-5)


@pytest.mark.parametrize("wide",(True,False))
def test_conservative_smallest_before_materializing_opposite_skew(wide):
    from ecodata.algorithms.c11_spatial_hourly import _bounded_spherical_overlap
    from ecodata.algorithms.raster_reconstruction_task import overlap_weights

    counts=(2,256) if wide else (256,2)
    src_edges=[np.linspace(lo,lo+2,n+1) for lo,n in zip((31.,-107.),counts)]
    dst_edges=[np.linspace(lo,lo+2,n+1) for lo,n in zip((31.,-107.),counts[::-1])]
    centres=lambda edges:(edges[:-1]+edges[1:])*.5
    sy,sx=[centres(e) for e in src_edges];dy,dx=[centres(e) for e in dst_edges]
    source=bounded(identity_target((sy,sx),"true original opposite-skew WGS84 model grid"))
    dest=bounded(identity_target((dy,dx),"true distinct opposite-skew WGS84 target grid"))
    for key,u,w in zip(("lat","lon"),src_edges,dst_edges):
        np.testing.assert_allclose(source[key+"_bounds"],np.c_[u[:-1],u[1:]],rtol=0,atol=1e-12)
        np.testing.assert_allclose(dest[key+"_bounds"],np.c_[w[:-1],w[1:]],rtol=0,atol=1e-12)
    row_clock=xr.DataArray(pd.date_range("2025-02-13",periods=4,freq="h"),dims="time",attrs={"timezone":"UTC"})
    f=280.+np.sin(sy[:,None])+np.cos(sx[None,:])
    data=np.stack([f,f+.2,f+.6,f+.7]);data[1]=np.nan
    original=source.assign_coords(time=row_clock).assign_attrs(source_role="forecast",time_basis="UTC")
    original[VAR]=(("time","lat","lon"),data,dict(units="K",physical_variable="air_temperature",
                    temporal_semantics="instantaneous",spatial_semantics="cell_mean",data_kind="continuous"))
    case=context(original,(tuple(dy),tuple(dx)),parameters={"target_grid":dest})
    z=field(case,op("A",NEAR),op("B",CONS,"A"))
    syw=np.diff(np.sin(np.deg2rad(src_edges[0])))
    dyw=np.diff(np.sin(np.deg2rad(dst_edges[0])))
    if wide:
        expected=np.repeat(f.reshape(2,2,128).mean(2),128,axis=0)
    else:
        expected=np.repeat((f*syw[:,None]).reshape(2,128,2).sum(1)/syw.reshape(2,128).sum(1)[:,None],128,axis=1)
    np.testing.assert_allclose(z[VAR].values[1],expected,atol=1e-9,rtol=0)
    assert (expected*dyw[:,None]*np.diff(dst_edges[1])).sum()==pytest.approx(
           (f*syw[:,None]*np.diff(src_edges[1])).sum(),abs=1e-10)
    assert nc(z,VAR)[VAR].shape==(4,*counts[::-1])

    events=[]
    class Observe:
        def __init__(self,name,matrix): self.name,self.matrix,self.shape=name,matrix,matrix.shape
        def __matmul__(self,inputs):
            # Assert before allocating: the alternative would build 65,536
            # values in the first intermediate; the valid chosen path is 2×2.
            size=self.shape[0]*inputs.shape[1]
            if not events:assert size==4
            result=self.matrix@inputs;events.append((self.name,result.shape));return result
    y,x=[Observe(k,overlap_weights(u,w,latitude=k=="lat"))
         for k,u,w in zip(("lat","lon"),src_edges,dst_edges)]
    np.testing.assert_allclose(_bounded_spherical_overlap(f,y,x),expected,atol=1e-9,rtol=0)
    assert events[0]==("lon" if wide else "lat",(2,2))
    witness("11-052",variant="skew-wide" if wide else "skew-tall",
        max_first_dense_intermediate=4,unsafe_other_axis_intermediate=65536,netcdf=True,area_oracle=True)
