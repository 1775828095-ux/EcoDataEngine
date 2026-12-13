"""Exact recovered C13 station route witnesses; no fabricated clocks, stations or area."""
from dataclasses import replace
import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.metpy_measured_residual import RESOURCE,RESULT_TARGET
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_remediation001_station_centre_handoffs import geometry
from test_remediation008_station_routes import original
from test_remediation010_station_routes import scene as c10
from test_remediation011_station_routes import V,disk,instrument,interior,emit
from test_remediation012_station_routes import surface as c12,pressure_case,interval_case

BASE=os.getenv("BASELINE013")=="1"
MEAN="spatial.xarray_mean"; REG="station.pykrige_regression"; BAR="station.metpy_barnes"; UNI="station.pykrige_universal"
LIN="station.metpy_linear"; RLIN="raster_task.station.metpy_linear"; VRT="vertical.metpy"
ROM="raster_task.station.pykrige_ordinary"; AREA="spatial.conservative"; ALIAS="spatial.regrid.conservative"
MED="baseline.temporal_hour_median"; CLIP="constraint.series_nonnegative"; KNN="baseline.temporal_calendar_knn"
PM="mass_concentration_of_pm2p5_ambient_aerosol_in_air"
UR="universal_original_independent_measured_isobaric_network"
REG_WIN="regression_original_independent_measured_window_means"
HKN="native_calendar_independent_prior_surveyed_station_network"
HMED="hour_median_original_model_history"
ROWS={"12-035":(CLIP,LIN),"12-065":(ALIAS,BAR),"12-080":(MEAN,REG),"12-090":(AREA,UNI)}


def centre(rid,i):
    a,b=ROWS[rid]
    if a==MEAN:
        c,d,mid,m,g,*_=c12("11-065",i)
    elif a in {AREA,ALIAS}:
        c,d,m,g,*_=c10("10-045",i);mid=c.parameters["target_grid"]
    else:
        raw=original(i);ts=np.datetime64("2025-08-07T04:00","ns")+np.timedelta64(i,"D")+np.arange(3)*np.timedelta64(1,"h")
        y,x=np.indices(raw[V].shape)
        d=raw.drop_vars([V,"time"]).assign_coords(time=ts)
        vals=np.stack([17+.46*y+.38*x+.12*y*x+.28*np.sin(x+y+i)+j*.37 for j in range(3)])
        vals[1,3:5,3:5]=-2.0-.2*i
        d[V]=(("time","lat","lon"),vals,{**raw[V].attrs,"units":"ug m-3","physical_variable":PM,
                   "physical_definition":"simulated dry surface particulate mass concentration at the measured inlet level"})
        d.time.attrs["time_basis"]="UTC"
        mid=geometry(raw.lat.values,raw.lon.values,f"unchanged native PM geometry {i}",ts[1])
        g=interior(d,ts[1],i);m=instrument(mid,ts[1],i)
        m["value"]-=250.;m["unit"]="ug m-3";m["variable"]=PM
        c=AlgorithmContext((EcoDataBundle(d),),V,"continuous",tuple(mid.lat.values),tuple(mid.lon.values),
                           parameters={"target_grid":mid,RESOURCE:m,RESULT_TARGET:g},
                           model_constraints={"unit":"ug m-3","nonnegative":True})
    src=d.copy(deep=True)
    if a==CLIP:src[V].values[1,3:5,3]+=8.25
    else:src[V].values[2:5,2:5]+=2.49
    return c,d,src,mid,m,g,("A",a,["source:0"],{}),("B",b,["A"],{"search_radius":63000,"minimum_neighbors":3} if b==BAR else {})


@pytest.mark.parametrize("rid",ROWS)
@pytest.mark.parametrize("i",[0,1])
def test_causal_original_centres_and_observations(rid,i):
    c,d,alter,mid,m,g,A,B=centre(rid,i);edge=graph(A,B)
    if BASE:
        with pytest.raises((SchemaError,ValueError),match="actual live background|unavailable|ESMF") as e:run(c,edge)
        safe=replace(c,parameters={"target_grid":mid})
        imgs=[run(replace(safe,sources=(EcoDataBundle(q),)),graph(A)).data.dataset for q in (d,alter)]
        if A[1]==CLIP:imgs=[p.sel(time=g.time.values) for p in imgs]
        outs=[]
        for p in imgs:
            cov=geometry(d.lat,d.lon,f"original independent static terrain case {i}")
            y,x=np.indices((len(d.lat),len(d.lon)))
            cov["terrain"]=(("lat","lon"),100+2*y+4*x+np.sin(y+x),dict(units="m",physical_variable="altitude",data_kind="continuous"))
            raw=replace(c,sources=(EcoDataBundle(p),),observations=m,auxiliaries=(cov,) if B[1]==REG else (),
                      target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),
                      parameters={"target_grid":g.drop_vars("time"),"observation_crs":"EPSG:4326"})
            outs.append(disk(run(raw,graph(("B",B[1],["source:0"],B[3]))).data.dataset,V))
        np.testing.assert_array_equal(outs[0][V],outs[1][V])
        emit("C13_BEFORE",rid=rid,i=i,A_only=0.,NC=True,reason=str(e.value))
        return
    r=run(c,edge);q=disk(r.data.dataset,V);p=backend_report(r,B[1])
    assert p["parent_numeric_values_used"] and p["point_measurements_created"] is False
    assert p["training_count"]==len(m) and q[V].attrs["source_role"]=="model_estimate"
    if A[1] in {AREA,ALIAS}:
        from test_remediation007_original_measured_areas import operators

        assert p["modeled_areal_values_used_as_covariate_not_measured_points"]
        after=run(replace(c,parameters={"target_grid":mid}),graph(A)).data.dataset
        np.testing.assert_allclose(after[V].values.ravel(),operators(d,mid)@d[V].values.ravel(),atol=1e-9,rtol=0)
    if A[1]==CLIP:assert p["actual_model_pixels_clipped_in_A"]==4
    for k in ("lat","lon","time"):np.testing.assert_array_equal(q[k],g[k])
    a=run(replace(c,sources=(EcoDataBundle(alter),)),edge).data.dataset
    n=m.copy(deep=True);n.loc[1:8,"value"]+=1.23
    b=run(replace(c,parameters={**c.parameters,RESOURCE:n}),edge).data.dataset
    da,db=[float(abs(o[V]-q[V]).max()) for o in (a,b)]
    assert min(da,db)>.035,(rid,da,db)
    emit("C13_NUMERIC",rid=rid,i=i,A_only=da,B_only=db,NC=True,unit=q[V].attrs["units"],actual_A=A[1],actual_B=B[1])


@pytest.mark.parametrize("rid",ROWS)
@pytest.mark.parametrize("bad",["time","held","modeled","archive"])
def test_guard_live_centres(rid,bad):
    c,d,alt,mid,m,g,A,B=centre(rid,0);edge=graph(A,B)
    if bad=="time":m["time"]+=pd.Timedelta(minutes=14)
    if bad=="held":m.loc[0,"split"]="holdout"
    if bad=="modeled":m.attrs["source_role"]="simulation"
    if bad=="archive":
        new=run(replace(c,parameters={"target_grid":mid}),graph(A)).data.dataset
        c=replace(c,sources=(EcoDataBundle(disk(new,V)),));edge=graph(("B",B[1],["source:0"],B[3]))
    with pytest.raises((SchemaError,ValueError),match={"time":"true UTC|matching physical quantity, unit and UTC|same actual|matching selected UTC","held":"protected|measured|development",
                   "modeled":"measured","archive":"actual live background"}[bad]):
        run(replace(c,parameters={**c.parameters,RESOURCE:m}),edge)


def universal(i):
    c,z,m,g,_,B=pressure_case(i,True)
    return replace(c,auxiliaries=(),parameters={"target_grid":g,UR:m}),z,m,g,("A",UNI,["source:0"],{}),B


@pytest.mark.parametrize("i",[0,1])
def test_universal_true_per_level_pressures(i):
    c,z,m,g,A,B=universal(i);d=graph(A,B)
    def single(k):
        h=z.pressure.values[k]
        return replace(c,sources=(EcoDataBundle(z.isel(pressure=k,drop=True)),),
                observations=m[m.pressure==h/100].drop(columns=["pressure","pressure_unit"]),
                parameters={"target_grid":g,"observation_crs":"EPSG:4326"})
    if BASE:
        old=disk(run(single(0),graph(A)).data.dataset,V)
        assert old[V].dims==("lat","lon")
        with pytest.raises((SchemaError,ValueError),match="explicit vertical coordinate") as e:run(single(0),d)
        with pytest.raises((SchemaError,ValueError),match="observation") as p:run(c,d)
        emit("C13_BEFORE",rid="12-037",i=i,NC=True,reason=str(p.value),guard=str(e.value));return
    r=run(c,d);out=disk(r.data.dataset,V);q=backend_report(r,A[1])
    assert q["actual_original_independent_measured_pressure_strata"]==4 and q["actual_universal_regional_drift"]
    a0=np.stack([run(single(k),graph(A)).data.dataset[V].values for k in range(4)])
    native=np.log(z.pressure.values);want=np.log(out.pressure.values*100)
    expected=np.stack([np.interp(want,native,a0[:,j,k]) for j,k in np.ndindex(a0.shape[-2:])],1).reshape(out[V].shape)
    np.testing.assert_allclose(expected,out[V],rtol=0,atol=1e-9)
    tbl=m.copy(deep=True)
    tbl.loc[(tbl.pressure==z.pressure.values[1]/100.)&tbl.index.to_series().mod(16).between(2,9),"value"]+=1.38
    a=run(replace(c,parameters={**c.parameters,UR:tbl}),d).data.dataset
    np.testing.assert_array_equal(a[V].values[-1],out[V].values[-1])
    moved=list(B[3]["target_levels"]);moved[0]+=12.2
    b=run(c,graph(A,(*B[:3],{**B[3],"target_levels":moved}))).data.dataset
    da=float(abs(a[V].values-out[V].values).max());db=float(abs(b[V].values[0]-out[V].values[0]).max())
    assert min(da,db)>.08
    emit("C13_NUMERIC",rid="12-037",i=i,A_only=da,B_only=db,unit="K",NC=True,actual_A=A[1],actual_B=B[1],
         B_only_role="independent true pressure query",native_pressures_Pa=z.pressure.values.tolist())


@pytest.mark.parametrize("bad",["missing_stratum","metre","held","wrong_UTC"])
def test_universal_rejects_fake_native_pressures(bad):
    c,z,m,g,A,B=universal(0)
    if bad=="missing_stratum":m=m[m.pressure!=m.pressure.iloc[0]].copy()
    if bad=="metre":m["pressure_unit"]="m"
    if bad=="held":m.loc[0,"split"]="test"
    if bad=="wrong_UTC":m["time"]+=pd.Timedelta(minutes=13)
    with pytest.raises((SchemaError,ValueError),match={"missing_stratum":"match a genuine","metre":"not a metre",
                  "held":"unscored measured samples","wrong_UTC":"actual UTC"}[bad]):
        run(replace(c,parameters={**c.parameters,UR:m}),graph(A,B))


def raster_pressure(i):
    c,z,_,g,A,_=pressure_case(i)
    A=(*A[:3],{**A[3],"target_levels":[875.+i]})
    return replace(c,parameters={"target_grid":g}),z,g,A,("B",RLIN,["A"],{})


@pytest.mark.parametrize("i",[0,1])
def test_raster_linear_verifies_live_isobaric_numeric_plane(i):
    c,z,g,A,B=raster_pressure(i);edge=graph(A,B)
    if BASE:
        one=disk(run(c,graph(A)).data.dataset,V)
        assert one.pressure.size==1 and one.pressure.attrs["units"]=="hPa"
        with pytest.raises((SchemaError,ValueError),match="Finite 2D lat/lon field required") as e:run(c,edge)
        emit("C13_BEFORE",rid="12-060",i=i,NC=True,old_actual_metpy_level=one.pressure.item(),reason=str(e.value));return
    r=run(c,edge);q=disk(r.data.dataset,V);p=backend_report(r,B[1])
    assert p["selected_pressure"]["unit"]=="hPa" and q.pressure.item()==A[3]["target_levels"][0]
    assert p["boundary_extended_pixels"]==0 and "not true point observations" in p["support_approximation"]
    assert q[V].attrs["areal_support_status"]=="unverified_centre_estimate"
    mod=z.copy(deep=True);mod[V].values[1:3,2:5,2:5]+=2.2
    a=run(replace(c,sources=(EcoDataBundle(mod),)),edge).data.dataset
    g2=g.assign_coords(lat=g.lat+.013,lon=g.lon-.011)
    b=run(replace(c,target_lat=tuple(g2.lat.values),target_lon=tuple(g2.lon.values),parameters={"target_grid":g2}),edge).data.dataset
    da,db=[float(abs(o[V].values-q[V].values).max()) for o in (a,b)];assert min(da,db)>.02
    emit("C13_NUMERIC",rid="12-060",i=i,A_only=da,B_only=db,unit="K",NC=True,actual_A=A[1],actual_B=B[1],
           result_pressure_hPa=q.pressure.item(),B_only_role="independent geographic target query, no new measurements")


@pytest.mark.parametrize("bad",["detached","wrong_UTC","fake_pressure","outside"])
def test_raster_linear_pressure_guards(bad):
    c,z,g,A,B=raster_pressure(0);edge=graph(A,B)
    if bad=="detached":
        prev=disk(run(c,graph(A)).data.dataset,V);c=replace(c,sources=(EcoDataBundle(prev),))
        edge=graph(("B",B[1],["source:0"],{}))
    if bad=="wrong_UTC":g=g.assign_coords(time=g.time+np.timedelta64(16,"m"));g.time.attrs["time_basis"]="UTC"
    if bad=="fake_pressure":z.pressure.attrs["units"]="m"
    if bad=="outside":g=g.assign_coords(lat=g.lat+2.)
    with pytest.raises((SchemaError,ValueError),match={"detached":"actual upstream MetPy","wrong_UTC":"different verified UTC","fake_pressure":"pressure",
            "outside":"inside the actual source footprint"}[bad]):
        run(replace(c,target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),parameters={"target_grid":g}),edge)


def median_native(i):
    from test_fix50_cycle011_fusion_pairs import median_scene

    z,h,c,rows,v=median_scene(i)
    # The natural input is an independently approved interpolation target
    # naming an actual hour with a real upstream missing model cell.
    g=interior(z,z.time.values[2],i)
    c=replace(c,parameters={**c.parameters,"target_grid":g},target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values))
    return c,z,h,g,("A",MED,["source:0"],{}),("B",ROM,["A"],{})


@pytest.mark.parametrize("i",[0,1])
def test_native_hour_median_to_actual_raster_ordinary(i):
    c,z,h,g,A,B=median_native(i);v=c.variable;d=graph(A,B)
    if BASE:
        from test_fix50_cycle011_fusion_pairs import median_scene,input_pair,station_peer

        raw,h0,c0,rows,_=median_scene(i)
        r=run(input_pair(c0,station_peer(rows)),graph(A,("B","fusion.residual",["A","source:1"],{})))
        q=disk(r.data.dataset,v)
        assert q.original_model_background_cell_recovered_by_earlier_hour_median.sum()==1
        with pytest.raises((SchemaError,ValueError),match="series|state|histor") as why:run(c,d)
        emit("C13_BEFORE",rid="12-030",i=i,reason=str(why.value),sibling_native_hour_median_NC=True,NC=True);return
    r=run(c,d);q=disk(r.data.dataset,v);p=backend_report(r,B[1]);truth=backend_report(r,A[1])
    assert p["parent_numeric_values_used"] and p["actual_earlier_hour_median_cells_at_B_UTC"]==1
    assert not p["new_station_measurements_created"] and p["destination_area_statistic_verified"] is False
    assert truth["actual_earlier_model_hours"]>=192 and q[v].attrs["areal_support_status"]=="unverified_centre_estimate"
    np.testing.assert_array_equal(q.time,g.time)
    h2=h.copy(deep=True)
    same=pd.DatetimeIndex(h.time.values).hour==pd.Timestamp(g.time.values).hour
    h2[v].values[same,2,3]+=1.51
    a=run(replace(c,parameters={**c.parameters,HMED:h2}),d).data.dataset
    g2=g.assign_coords(lat=g.lat+.006,lon=g.lon-.008)
    b=run(replace(c,parameters={**c.parameters,"target_grid":g2},target_lat=tuple(g2.lat.values),target_lon=tuple(g2.lon.values)),d).data.dataset
    da,db=[float(abs(o[v].values-q[v].values).max()) for o in (a,b)]
    assert min(da,db)>.02
    emit("C13_NUMERIC",rid="12-030",i=i,A_only=da,B_only=db,unit="K",NC=True,actual_A=A[1],actual_B=B[1],
           B_only_role="independent requested geographic geometry, not measured input",genuine_earlier_archive_hours=len(h.time),
           recovered_true_native_cell_at_B=1)


@pytest.mark.parametrize("bad",["other_hour","future_archive","single_site_archive","borrow_A"])
def test_native_median_scope_refuses_time_or_station_invention(bad):
    c,z,h,g,A,B=median_native(0)
    if bad=="other_hour":g=g.assign_coords(time=z.time.values[3]);g.time.attrs["time_basis"]="UTC"
    if bad=="future_archive":h=h.assign_coords(time=h.time+np.timedelta64(35,"D"));h.time.attrs["time_basis"]="UTC"
    if bad=="single_site_archive":h=h.isel(lat=slice(0,1),lon=slice(0,1))
    if bad=="borrow_A":h.attrs["source_id"]=z.attrs["source_id"]
    with pytest.raises((SchemaError,ValueError),match={"other_hour":"hour with real recovered","future_archive":"matched earlier","single_site_archive":"footprint","borrow_A":"matched earlier"}[bad]):
        run(replace(c,parameters={**c.parameters,HMED:h,"target_grid":g}),graph(A,B))


def interval_reg(i):
    c,z,m,g,w,A,_=interval_case(i)
    y,x=np.indices((len(z.lat),len(z.lon)))
    dem=geometry(z.lat.values,z.lon.values,f"independent original physical terrain for C13 interval {i}")
    dem["terrain"]=(("lat","lon"),135+5*y+7*x+21*np.sin(.5*x+.23*y),dict(units="m",physical_variable="altitude",data_kind="continuous"))
    c=replace(c,parameters={"target_grid":g,REG_WIN:m},auxiliaries=(dem,))
    return c,z,m,g,w,A,("B",REG,["A"],{})


@pytest.mark.parametrize("i",[0,1])
def test_regression_uses_same_true_interval_model_and_station_means(i):
    c,z,m,g,w,A,B=interval_reg(i);edge=graph(A,B)
    if BASE:
        prev=disk(run(replace(c,auxiliaries=(),parameters={"target_grid":g}),graph(A)).data.dataset,V)
        np.testing.assert_array_equal(prev.time_bounds,w)
        with pytest.raises((SchemaError,ValueError),match="observation|station") as e:run(c,edge)
        emit("C13_BEFORE",rid="12-070",i=i,NC=True,old_actual_windows=len(w),reason=str(e.value));return
    r=run(c,edge);o=disk(r.data.dataset,V);p=backend_report(r,B[1]);v=o[V]
    assert p["parent_numeric_values_used"] and p["independent_static_terrain_used"] and not p["invented_instant"]
    np.testing.assert_array_equal(o.time_bounds,w);np.testing.assert_array_equal(o.time,w[:,1])
    assert v.attrs["temporal_semantics"]=="interval_mean"
    mod=z.copy(deep=True);mod[V].values[:2+i,2:5,2:5]+=2.34
    a=run(replace(c,sources=(EcoDataBundle(mod),)),edge).data.dataset
    more=m.copy(deep=True);more.loc[18:25,"value"]+=1.21
    b=run(replace(c,parameters={**c.parameters,REG_WIN:more}),edge).data.dataset
    np.testing.assert_array_equal(a[V][1:],v[1:]);np.testing.assert_array_equal(b[V].values[[0,2,3]],v.values[[0,2,3]])
    da,db=[float(abs(q[V]-v).max()) for q in (a,b)];assert min(da,db)>.06
    emit("C13_NUMERIC",rid="12-070",i=i,A_only=da,B_only=db,unit="K",NC=True,actual_A=A[1],actual_B=B[1],
         exact_original_CF_bounds=w.astype(str).tolist(),independent_dem=True)


@pytest.mark.parametrize("bad",["wrong_window","holdout","measurement_as_terrain","detached"])
def test_regression_interval_guards(bad):
    c,z,m,g,w,A,B=interval_reg(0);d=graph(A,B)
    if bad=="wrong_window":m.loc[2,"interval_end"]+=pd.Timedelta(minutes=15)
    if bad=="holdout":m.loc[1,"split"]="test"
    if bad=="measurement_as_terrain":
        dem=c.auxiliaries[0].copy();dem.attrs["source_id"]=m.attrs["source_id"];c=replace(c,auxiliaries=(dem,))
    if bad=="detached":
        a=disk(run(replace(c,parameters={"target_grid":g},auxiliaries=()),graph(A)).data.dataset,V)
        c=replace(c,sources=(EcoDataBundle(a),));d=graph(("B",B[1],["source:0"],{}))
    with pytest.raises((SchemaError,ValueError),match={"wrong_window":"same UTC starting","holdout":"quality-approved",
               "measurement_as_terrain":"independent original static terrain","detached":"actual live semantic"}[bad]):
        run(replace(c,parameters={**c.parameters,REG_WIN:m}),d)


def cal_case(i):
    z=original(i);base=z[V]; y,x=np.indices(base.shape)
    t0=np.datetime64("2025-08-10T02","ns")+np.timedelta64(i*5,"D")
    t=t0+np.arange(5)*np.timedelta64(1,"h")
    n=z.drop_vars([V,"time"]).assign_coords(time=t)
    v=np.stack([base.values+.22*k+.06*np.sin(y-x+k) for k in range(len(t))])
    cells=[(3,3),(4,4),(3,4)]
    for j,k in cells:v[2,j,k]=np.nan
    n[V]=(("time","lat","lon"),v,dict(base.attrs));n.time.attrs["time_basis"]="UTC"
    n.attrs["source_id"]=f"C13 independently identified live model grid {i}"
    ix=np.array(cells)
    cy=n.lat.values[ix[:,0]];cx=n.lon.values[ix[:,1]]
    old_t=t0-np.timedelta64(55+i,"D")+np.arange(1224+i*24)*np.timedelta64(1,"h")
    uu=np.arange(len(old_t))
    vals=np.stack([280.9+1.1*k+.51*np.cos((uu%24)*np.pi/12)+.18*np.sin(uu*.17+k) for k in range(len(cells))],axis=1)
    h=xr.Dataset({V:(("time","site"),vals,{**base.attrs,"source_role":"measured","spatial_semantics":"point"}),
         "qc_flag":(("time","site"),np.full(vals.shape,"VALID"))},
         coords=dict(time=old_t,site=[f"earlier surveyed temperature site {i} {k}" for k in range(len(cells))],
                     latitude=("site",cy),longitude=("site",cx)),
         attrs=dict(source_role="measured",source_id=f"C13 earlier distinct original network {i}",crs="EPSG:4326",
                    time_basis="UTC",split="train",ecodata_resource_variable=V,ecodata_resource_for=n.attrs["source_id"]))
    h.time.attrs["time_basis"]="UTC"
    m=instrument(n,t[2],i);g=interior(n,t[2],i)
    m.attrs["source_id"]=f"C13 independent B original current observations {i}"
    c=AlgorithmContext((EcoDataBundle(n),),V,"continuous",tuple(g.lat.values),tuple(g.lon.values),
            parameters={HKN:h,RESOURCE:m,RESULT_TARGET:g,"target_grid":g,"allow_training":True},
            model_constraints={"unit":"K"})
    return c,n,h,m,g,("A",KNN,["source:0"],{}),("B",REG,["A"],{})


@pytest.mark.parametrize("i",[0,1])
def test_calendar_matches_true_prior_sites_then_regression(i):
    c,n,h,m,g,A,B=cal_case(i);edge=graph(A,B)
    if BASE:
        with pytest.raises((SchemaError,ValueError),match="series|histor|entity") as why:run(c,edge)
        site=str(h.site.values[0]);y,x=h.latitude.values[0],h.longitude.values[0]
        apps=n.sel(lat=y,lon=x).assign_attrs(entity_id=site,station_id=site)
        apps[V].attrs["spatial_semantics"]="point"
        earlier=h[[V]].isel(site=0,drop=True).drop_vars(["latitude","longitude"],errors="ignore").assign_coords(lat=y,lon=x)
        earlier.attrs.update(entity_id=site,station_id=site)
        scoped={"allow_training":True,"verified_station_target":{"entity_id":site,"crs":"EPSG:4326","lat":y,"lon":x},
                "prior_resources":{"training_reference":earlier}}
        old=replace(c,sources=(EcoDataBundle(apps),),target_lat=None,target_lon=None,parameters=scoped)
        result=disk(run(old,graph(A)).data.dataset,V)
        assert result[V].dims==("time",) and np.isfinite(result[V]).all()
        emit("C13_BEFORE",rid="12-040",i=i,NC=True,original_single_point_NC=True,
             prior_true_surveyed_sites=h.sizes["site"],reason=str(why.value));return
    r=run(c,edge);o=disk(r.data.dataset,V);p=backend_report(r,B[1]);up=backend_report(r,A[1])
    assert p["parent_numeric_values_used"] and p["actual_native_model_pixels_restored_by_calendar_at_B_UTC"]==3
    assert up["actual_original_calendar_sites"] and up["retained_original_values"]
    for k in ("lat","lon","time"):np.testing.assert_array_equal(o[k],g[k])
    hist=h.copy(deep=True);hist[V].values[:,[0,2]]+=2.10
    a=run(replace(c,parameters={**c.parameters,HKN:hist}),edge).data.dataset
    more=m.copy(deep=True);more.loc[1:8,"value"]+=1.23
    b=run(replace(c,parameters={**c.parameters,RESOURCE:more}),edge).data.dataset
    da,db=[float(abs(q[V]-o[V]).max()) for q in (a,b)];assert min(da,db)>.025
    emit("C13_NUMERIC",rid="12-040",i=i,A_only=da,B_only=db,unit="K",NC=True,actual_A=A[1],actual_B=B[1],
          independent_historical_sites=3,independent_historical_hours=len(h.time),numeric_native_UTC_changed_cells=3)


@pytest.mark.parametrize("bad",["single_station","forged_site_location","future","holdout","reuse_current_B","archive"])
def test_calendar_requires_earlier_correct_surveyed_sites(bad):
    c,n,h,m,g,A,B=cal_case(0);d=graph(A,B)
    if bad=="single_station":h=h.isel(site=slice(0,1))
    if bad=="forged_site_location":h=h.assign_coords(longitude=h.longitude+.011)
    if bad=="future":h=h.assign_coords(time=h.time+np.timedelta64(80,"D"));h.time.attrs["time_basis"]="UTC"
    if bad=="holdout":h.attrs["split"]="holdout"
    if bad=="reuse_current_B":
        m.loc[0,["latitude","longitude"]]=[h.latitude.values[0],h.longitude.values[0]]
    if bad=="archive":
        c=replace(c,sources=(EcoDataBundle(disk(n,V)),));d=graph(("B",B[1],["source:0"],{}))
    with pytest.raises((SchemaError,ValueError),match={"single_station":"distinct actual","forged_site_location":"exactly colocated","future":"strictly earlier",
          "holdout":"screened earlier","reuse_current_B":"independent resources, sites and coordinates","archive":"actual live per-site"}[bad]):
        run(replace(c,parameters={**c.parameters,HKN:h,RESOURCE:m}),d)


DESKTOP=("12-065","12-080","12-090")


@pytest.mark.parametrize("rid",DESKTOP)
@pytest.mark.parametrize("i",[0,1])
def test_desktop_finds_approved_native_and_final_geometries_and_original_station_file(tmp_path,rid,i):
    from ecodata.desktop.field_workflows import selected_result,verify
    from ecodata.desktop.recommendations import make_field_workflow_protocol,field_workflow_option
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources
    from ecodata.io.structures import table_dataset
    from test_remediation003_physical_centre_routes import bins
    from io import BytesIO

    c,z,alter,mid,m,g,A,B=centre(rid,i)
    axes={}
    for k in ("lat","lon"):
        p=z[k].values;step=p[1]-p[0];axes[k]=np.r_[p,p[-1]+step,p[-1]+2*step]
    yy,xx=np.indices((10,10));extra=280+.33*yy+.14*xx+.131*yy*xx+.26*np.sin(.6*yy+1.1*xx-i)
    extra[:8,:8]=z[V].values
    dt=z.time
    raw=geometry(axes["lat"],axes["lon"],z.attrs["source_id"],dt.values).assign_attrs(z.attrs)
    raw.time.attrs.update(dt.attrs);raw[V]=(("lat","lon"),extra,dict(z[V].attrs))
    if A[1] in {AREA,ALIAS}:raw=bins(raw)
    mid=mid.assign_coords(time=dt);mid.attrs["source_role"]="target_geometry"
    roles=("centre_intermediate_target_grid","target_grid","observations")
    vals=[]
    for j in range(5):
        folder=tmp_path/str(j);folder.mkdir()
        newer=raw.copy(deep=True)
        if j==1:newer[V].values[2:5,2:5]+=2.49
        newer.to_netcdf(folder/"forecast.nc")
        for role,g0 in zip(roles,(mid,g)):
            if role==roles[0] and j==4:
                g0=g0.assign_coords(time=g0.time+np.timedelta64(27,"m"));g0.time.attrs["time_basis"]="UTC"
            geo=g0.copy().assign_attrs(ecodata_resource_role=role,ecodata_resource_provenance="geometry",
                ecodata_resource_for=raw.attrs["source_id"],ecodata_resource_variable=V,split="development")
            geo["inert_coordinate_carrier"]=(("lat","lon"),np.full((geo.lat.size,geo.lon.size),19.1 if j==3 else 0.),dict(units="1"))
            geo.to_netcdf(folder/(role+".nc"))
        obs=m.copy(deep=True)
        if j==2:obs.loc[3:10,"value"]+=1.17
        table_dataset(obs.assign(time=obs.time.dt.strftime("%Y-%m-%dT%H:%M:%SZ")),crs="EPSG:4326").assign_attrs(
            {**m.attrs,"ecodata_resource_role":"observations","ecodata_resource_provenance":"measured",
             "ecodata_resource_for":raw.attrs["source_id"],"ecodata_resource_variable":V,"split":"development"}).to_netcdf(folder/"observations.nc")
        scan,_=Scanner().scan(folder);ids={};approved={}
        for ri,row in enumerate(scan["rows"],1):
            want={"forecast.nc":V,"observations.nc":"value"}.get(row["name"],"inert_coordinate_carrier")
            for fi,f in enumerate(row["fields"],1):
                if f["name"]==want:
                    fid=f"D{ri}.F{fi}";ids[row["name"]]=fid;approved[fid]={"variable_name":want}
        p=make_field_workflow_protocol(scan,{"fields":[ids["forecast.nc"]]},{"target_unit":"K"},approved)
        include_training_resources(scan,p,approved)
        flow=graph(("A",A[1],[ids["forecast.nc"]],A[3]),B)
        pick=field_workflow_option({"graph":flow},{"id":"c13-station-visible-numeric","field_workflow_protocol":p})
        assert pick["resource_bindings"]=={k:ids[k+".nc"] for k in roles}
        assert any(a["node"]=="B" and a["role"]=="observations" for a in pick["automatic_connections"])
        verify(scan,[pick])
        if j==4:
            assert not pick["field_trial_passed"] and "different verified UTC instant" in repr(pick["field_trials"])
            continue
        assert pick["field_trial_passed"],pick["field_trials"]
        selected=selected_result(scan,pick);receipt,=selected["original_report"]
        assert receipt["output_read_back"] and [k["algorithm"] for k in receipt["executed_graph"]["nodes"]]==[A[1],B[1]]
        with xr.open_dataset(BytesIO(selected["files"][0][1])) as o:
            for k in ("lat","lon","time"):np.testing.assert_array_equal(o[k],g[k])
            assert o[V].attrs["areal_support_status"]=="unverified_centre_estimate"
            vals.append(o[V].values.copy())
    da,db=[float(abs(vals[k]-vals[0]).max()) for k in (1,2)]
    assert min(da,db)>.04
    np.testing.assert_array_equal(vals[0],vals[3])
    emit("C13_DESKTOP",rid=rid,i=i,A_only=da,B_only=db,NC=True,automatic_three_distinct_files=True,wrong_intermediate_UTC_refused=True)


@pytest.mark.parametrize("bad",["negative_particle_sensor","valid_but_unclipped_UTC"])
def test_clip_needs_real_nonnegative_measured_particles_and_live_changes_at_B(bad):
    c,z,_,mid,m,g,A,B=centre("12-035",0)
    if bad=="negative_particle_sensor":
        m.loc[0,"value"]=-.29
    else:
        stamp=z.time.values[0]
        m["time"]=pd.Timestamp(stamp)
        g=g.assign_coords(time=stamp)
        g.time.attrs["time_basis"]="UTC"
    with pytest.raises((SchemaError,ValueError),match="active genuine same-epoch native particulate clipping"):
        run(replace(c,parameters={**c.parameters,RESOURCE:m,RESULT_TARGET:g}),graph(A,B))


@pytest.mark.parametrize("rid",["12-065","12-090"])
def test_area_receiver_never_admits_unproven_native_area(rid):
    c,z,_,mid,m,g,A,B=centre(rid,0)
    z[V].attrs.pop("cell_methods")
    with pytest.raises((SchemaError,ValueError),match="genuine original conservative mean|actual cell|declared cell"):
        run(replace(c,sources=(EcoDataBundle(z),)),graph(A,B))
