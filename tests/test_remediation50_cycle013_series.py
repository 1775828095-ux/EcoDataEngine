"""C13 two genuine independent spatial, clock and downstream numerical witnesses."""
from dataclasses import replace
import json
import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.raster_reconstruction_task import grid_edges
from ecodata.core.exceptions import EcoDataError
from ecodata.core.schemas import EcoDataBundle as wrap
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_remediation50_cycle003_series import read_artifact
from test_remediation50_cycle008_series import raster_hours
from test_remediation50_cycle009_series import grid_file
from test_remediation50_cycle011_series import desktop
from test_remediation50_cycle007_series import T
from test_remediation50_cycle012_spatial import actual_intervals,universal_scene

BEFORE=os.getenv("C13_SERIES_BEFORE")=="1"
FAIL=(ValueError,EcoDataError)
FF="baseline.temporal_ffill"
NEAR="baseline.temporal_nearest"
MED="baseline.temporal_hour_median"
SEM="temporal.semantic_resample"
LINE="raster_task.station.metpy_linear"
IDW="raster_task.fusion.idw"
UNI="station.pykrige_universal"
REG="station.pykrige_regression"
TARGETS="raster_successor_target_timestamps"


def note(i,j,entry,**kw):
    print("REM50C13 "+json.dumps(dict(original_id=i,alt=j,entry=entry,**kw),sort_keys=True))


def old(i,j,c,route):
    try:
        z=run(c,route).data.dataset
        note(i,j,"sealed_same_fixture",accepted=True,NetCDF=bool(read_artifact(z,c.variable).sizes))
    except FAIL as exc:
        note(i,j,"sealed_same_fixture",accepted=False,reason=str(exc))


def actual_route(A,B,ap=None,bp=None):
    return graph(("a",A,["source:0"],ap or {}),("b",B,["a"],bp or {}))


def geom(d,v,axes,source_id):
    return xr.Dataset(coords={a:list(b) for a,b in zip(("lat","lon"),axes)},attrs=dict(
        source_id=source_id,source_role="target_geometry",crs="EPSG:4326",split="train",
        ecodata_resource_role="target_grid",ecodata_resource_for=d.attrs["source_id"],
        ecodata_resource_provenance="geometry",ecodata_resource_variable=v))


@pytest.mark.parametrize("j",(0,1))
def test_original_raster_metpy_hour_averages_feed_strict_new_intervals(j,tmp_path):
    i="12-031"
    n=3+j
    d,v,_,_=actual_intervals(j,daily=False,count=4*n)
    # Both legal source clock conventions are tested, without changing native bounds.
    if j:
        d=d.assign_coords(time=d.time_bounds.values[:,1])
        d.time.attrs.update(time_basis="UTC",bounds="time_bounds")
        d.time.encoding["units"]=d.time_bounds.encoding["units"]="hours since 2000-01-01"
    # Select months whose starts are exact multiples of n hours.
    axes=tuple(tuple(np.asarray(d[k])[1:3]+.027) for k in ("lat","lon"))
    g=geom(d,v,axes,f"separate lawful MetPy centres {j}")
    c=AlgorithmContext((wrap(d),),v,"continuous",*axes,parameters={"target_grid":g})
    b=("b",SEM,["a"],dict(target_time_frequency=f"{n}h"))
    a=("a",LINE,["source:0"],{})
    route=graph(a,b)
    if BEFORE:
        old(i,j,c,route)
        return
    r=run(c,route);z=r.data.dataset
    def solo(s,k):
        local=s.isel(time=k).drop_vars("time_bounds")
        return run(replace(c,sources=(wrap(local),)),graph(a)).data.dataset[v].values
    p=np.stack([solo(d,k) for k in range(len(d.time))])
    expected=p.reshape(4,n,*p.shape[1:]).mean(1)
    np.testing.assert_allclose(z[v],expected,atol=1e-9,rtol=0)
    e=d.time_bounds.values.reshape(4,n,2)
    np.testing.assert_array_equal(z.time_bounds,np.column_stack([e[:,0,0],e[:,-1,1]]))
    w=d.copy(deep=True);w[v].values[1]+=1.2+.29*j
    u=run(replace(c,sources=(wrap(w),)),route).data.dataset
    dif=(u[v]-z[v]).values
    np.testing.assert_allclose(dif[0],(1.2+.29*j)/n,atol=1e-9,rtol=0)
    np.testing.assert_allclose(dif[1:],0,atol=1e-9,rtol=0)
    control=run(c,graph(("b",SEM,["source:0"],b[3]))).data.dataset
    assert control[v].shape[-2:]!=z[v].shape[-2:]
    disk=read_artifact(z,v)
    np.testing.assert_array_equal(disk.time_bounds,z.time_bounds)
    assert disk[v].attrs["spatial_semantics"]=="grid_estimate" and np.array_equal(disk[v],z[v])
    w=d.copy(deep=True);w.time_bounds.values[3,0]+=np.timedelta64(12,"m")
    for wrong in (w,d.assign_attrs(split="holdout")):
        with pytest.raises(FAIL):run(replace(c,sources=(wrap(wrong),)),route)
    note(i,j,"registered",A_only_at_B=float(dif[0,0,0]),CF_bounds=True,NetCDF=True,
         source_label="end" if j else "start",complete_bins=len(z.time))
    files=[("a-true-native-interval-model.nc",d,v),("g-approved-interior-centres.nc",grid_file(g),"target_mesh")]
    desktop(tmp_path/"metpy",files,("a",LINE,[files[0][0]],{}),b,z,v)
    note(i,j,"ordinary_desktop",NetCDF=True,CF_bounds=True)


@pytest.mark.parametrize("j",(0,1))
def test_actual_native_idw_donors_limited_to_same_centres_and_true_outages(j,tmp_path):
    i="12-041"
    _,d,_,_,_,_,_=raster_hours("09-046",bool(j))
    d=d.copy(deep=True)
    t,y,x=np.indices(d[T].shape)
    d[T].values[:]=281.+.15*t+.31*y+.59*x+np.sin(.1*t+.11*x+j)
    holes=np.array([3,10,11,22,23,24])+j
    d[T].values[holes]=np.nan
    axes=tuple(tuple(np.asarray(d[k])[[1,3,4]]+.03) for k in ("lat","lon"))
    g=geom(d,T,axes,f"separate actual interior target centre IDW {j}")
    c=AlgorithmContext((wrap(d),),T,"continuous",*axes,parameters={"target_grid":g})
    a=("a",IDW,["source:0"],{});b=("b",FF,["a"],{})
    route=graph(a,b)
    if BEFORE:
        old(i,j,c,route)
        return
    z=run(c,route).data.dataset
    donor=holes[0]-1
    solo=run(replace(c,sources=(wrap(d.isel(time=donor)),)),graph(a)).data.dataset
    np.testing.assert_allclose(z[T].values[holes[0]],solo[T],atol=1e-9,rtol=0)
    moved=d.copy(deep=True);moved[T].values[donor]+=.91+.17*j
    zz=run(replace(c,sources=(wrap(moved),)),route).data.dataset
    da=(zz[T]-z[T]).values
    np.testing.assert_allclose(da[holes[0]],.91+.17*j,atol=1e-9,rtol=0)
    assert np.flatnonzero(np.any(abs(np.nan_to_num(da))>1e-9,axis=(1,2))).tolist()==[donor,holes[0]]
    assert int(z[z[T].attrs["recovery_mask"]].sum())==27 and np.isnan(z[T].values[holes[3:]]).sum()==27
    assert z[T].attrs["spatial_semantics"]=="grid_estimate" and z[T].attrs["source_role"]=="model_estimate"
    disk=read_artifact(z,T)
    np.testing.assert_array_equal(disk.time,d.time);np.testing.assert_array_equal(disk[T],z[T])
    for wrong in (d.assign_attrs(split="holdout"),d.assign_attrs(time_basis="CST"),d.isel(time=[0,2,3,4])):
        with pytest.raises(FAIL):run(replace(c,sources=(wrap(wrong),)),route)
    with pytest.raises(FAIL,match="native hourly|live|grid"):
        run(replace(c,sources=(wrap(disk),)),graph(("b",FF,["source:0"],{})))
    note(i,j,"registered",A_only_at_B=float(da[holes[0],1,1]),new_cells=27,long_gap_cells=27,NetCDF=True)
    files=[("a-original-temperature-cube.nc",d,T),("g-checked-real-centres.nc",grid_file(g),"target_mesh")]
    desktop(tmp_path/"idw",files,("a",IDW,[files[0][0]],{}),b,z,T)
    note(i,j,"ordinary_desktop",NetCDF=True)


@pytest.mark.parametrize("j",(0,1))
@pytest.mark.parametrize(("i","A","B"),(("12-036",UNI,FF),("12-091",REG,NEAR)))
def test_measured_hourly_kriging_a_drives_different_requested_utc_values(j,i,A,B,tmp_path):
    d,c=universal_scene(j)
    v=c.variable
    actual=pd.date_range("2025-09-15T02:00" if not j else "2025-10-21T19:00",periods=len(d.time),freq="h")
    orig=d.time.values
    d=d.assign_coords(time=actual)
    d.time.attrs.update(time_basis="UTC")
    obs=c.observations.copy(deep=True)
    obs["time"]=obs.time.map(dict(zip(map(pd.Timestamp,orig),actual,strict=True)))
    obs["source_role"]="measured"
    obs.attrs.update(ecodata_resource_provenance="measured",physical_definition=d[v].attrs["physical_definition"])
    g=c.parameters["target_grid"].copy()
    g.attrs.update(source_role="target_geometry")
    c=replace(c,sources=(wrap(d),),observations=obs,parameters={**c.parameters,"target_grid":g})
    if A==REG:
        yy,xx=np.meshgrid(d.lat,d.lon,indexing="ij")
        h=xr.Dataset({"terrain_surface_height":(("lat","lon"),65.+.39*yy**2+xx*.42+np.sin(3.1*(yy+xx)),
                        dict(data_kind="continuous",units="m",physical_definition="independently measured fixed terrain elevation"))},
                     coords=dict(lat=d.lat,lon=d.lon),
                     attrs=dict(crs="EPSG:4326",source_role="static_covariate",source_id=f"independent real terrain {j}",split="train"))
        c=replace(c,auxiliaries=(h,))
    requested=actual[1:3]+pd.Timedelta(minutes=17 if B==FF else 43)
    b={TARGETS:list(map(str,requested))}
    route=actual_route(A,B,bp=b)
    if BEFORE:
        old(i,j,c,route)
        return
    z=run(c,route).data.dataset
    donors=(1,2) if B==FF else (2,3)
    single=graph(("a",A,["source:0"],{}))
    expected=[]
    for idx in donors:
        subset=obs.loc[obs.time==actual[idx]].copy()
        q=run(replace(c,sources=(wrap(d.isel(time=idx)),),observations=subset),single).data.dataset
        expected.append(q[v].values)
    np.testing.assert_allclose(z[v],np.asarray(expected),atol=1e-8,rtol=0)
    moved=obs.copy(deep=True);moved.loc[moved.time==actual[donors[0]],"value"]+=.77+.16*j
    u=run(replace(c,observations=moved),route).data.dataset
    da=(u[v]-z[v]).values
    np.testing.assert_allclose(da[0],.77+.16*j,atol=1e-7,rtol=0)
    np.testing.assert_allclose(da[1],0,atol=1e-7,rtol=0)
    # The temporal query alone, on the compound forecast instead of live fitted values, is not this route.
    with pytest.raises(FAIL):run(c,graph(("b",B,["source:0"],b)))
    for fault in ("holdout","quantity","vertical"):
        wrong=obs.copy(deep=True)
        if fault=="holdout":wrong.loc[0,"split"]="holdout"
        elif fault=="quantity":wrong.attrs["physical_definition"]="a different physical level or measured quantity"
        else:wrong["pressure"]=925.
        with pytest.raises(FAIL):run(replace(c,observations=wrong),route)
    with pytest.raises(FAIL):run(c,actual_route(A,B,bp={TARGETS:[str(actual[0]-pd.Timedelta(hours=1))]}))
    if A==REG:
        with pytest.raises(FAIL):run(replace(c,auxiliaries=(h.assign_attrs(source_id=d.attrs["source_id"]),)),route)
        with pytest.raises(FAIL):run(c,actual_route(A,B,bp={TARGETS:[str(actual[1]+pd.Timedelta(minutes=30))]}))
    disk=read_artifact(z,v)
    np.testing.assert_array_equal(disk.time,requested.values)
    np.testing.assert_array_equal(disk[v],z[v])
    donor_name="baseline_ffill_anchor_time" if B==FF else "baseline_nearest_anchor_time"
    np.testing.assert_array_equal(disk[donor_name],actual[list(donors)].values)
    note(i,j,"registered",A_only_at_B=float(da[0,0,0]),independently_fitted_UTC=len(actual),real_requested_UTC=len(requested),
        NetCDF=True,separate_physical_covariate=A==REG)
    # All support available as separate original files; user supplies only selected model and algorithm graph.
    gd=geom(d,v,tuple(tuple(g[k].values) for k in ("lat","lon")),g.attrs["source_id"])
    rows=xr.Dataset({k:("row",np.asarray(obs[k])) for k in obs.columns},
                    attrs={**obs.attrs,"row_dimension":"row","split":"train","ecodata_resource_role":"observations",
                           "ecodata_resource_for":d.attrs["source_id"],"ecodata_resource_variable":v})
    rows.value.attrs.update(units="K",physical_variable="air_temperature")
    time=xr.Dataset({"clock_placeholder":("time",np.ones(len(requested)),dict(units="1"))},
        coords=dict(time=requested),attrs=dict(source_id=f"separately declared objective times {j}",time_basis="UTC",
               temporal_semantics="instantaneous",split="train",ecodata_resource_role="target_time",
               ecodata_resource_provenance="geometry",ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=v))
    time.time.attrs.update(time_basis="UTC")
    files=[("a-original-model.nc",d,v),("g-independent-target.nc",grid_file(gd),"target_mesh"),
           ("o-independent-network.nc",rows,"value"),("r-objective-times.nc",time,"clock_placeholder")]
    if A==REG:
        cv=h.assign_attrs(ecodata_resource_role="auxiliary",ecodata_resource_provenance="measured",
                          ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=v)
        files.append(("e-independent-terrain.nc",cv,"terrain_surface_height"))
    desktop(tmp_path/"hourly-kriging",files,("a",A,[files[0][0]],{}),("b",B,["a"],{}),z,v)
    note(i,j,"ordinary_desktop",NetCDF=True,automatically_found_independent_requested_UTC=True)



@pytest.mark.parametrize("j",(0,1))
def test_actual_already_complete_qp_then_historical_median_not_repeated(j):
    from test_qp_prior_affine_fixed_original_coarse import declared,ALAT
    from test_qp_explicit_station_time_bounds import fixture,V,QP,X,Y
    from ecodata.algorithms.qp_conservative_area import prepare
    from ecodata.algorithms.platform_search import platform_registry

    i="12-044"
    c=fixture()
    raw=c.sources[0].dataset
    t=pd.date_range("2025-08-17T04:00" if not j else "2025-10-22T17:00",periods=len(raw.time),freq="h")
    d=xr.Dataset({V:(("time","lat","lon"),raw[V].values+.15*j,
        {**raw[V].attrs,"temporal_semantics":"instantaneous","physical_definition":"actual instantaneous area-average surface aerosol"})},
        coords=dict(time=t,lat=raw.lat.values,lon=raw.lon.values),
        attrs={**raw.attrs,"source_role":"measured","split":"train"})
    d.time.attrs["time_basis"]="UTC"
    d=declared(d,ALAT[::2],(110.+ALAT-30.)[::2])
    g=declared(xr.Dataset(coords=dict(lat=Y,lon=X),
        attrs=dict(crs="EPSG:4326",source_id=f"independent fine footprint QP {j}")),ALAT,110.+ALAT-30.)
    points=list(zip(Y[[0,0,2,3]],X[[0,3,1,2]],strict=True));rows=[]
    for k,stamp in enumerate(t):
        for q,(y,x) in enumerate(points):
            rows.append(dict(time=stamp.isoformat()+"Z",station_id=f"independent PM instrument {q}",
                latitude=y,longitude=x,value=5.15+.1*k+.22*q+.05*j,
                variable=d[V].attrs["physical_variable"],unit=d[V].attrs["units"],split="train",qc_flag="VALID",
                source_role="measured"))
    obs=pd.DataFrame(rows)
    obs.attrs.update(source_id=f"independent actual PM sensor network {j}",source_role="measured",crs="EPSG:4326",
                     time_basis="UTC",temporal_semantics="instantaneous")
    c=replace(c,sources=(wrap(d),),observations=obs,parameters=dict(
        target_grid=g,coarse_reference=d.copy(deep=True),observation_crs="EPSG:4326"))
    route=actual_route(QP,MED)
    if BEFORE:
        old(i,j,c,route)
        return
    inputs=prepare(c);p=platform_registry().get(QP)
    x=p.run(inputs).data.dataset
    assert np.isfinite(x[V]).all() and x.attrs["coarse_consistency_operator"]=="verified_spherical_cell_area"
    dz=obs.copy(deep=True);dz.loc[3,"value"]+=.66+.04*j
    moved=p.run(replace(inputs,observations=dz)).data.dataset
    change=float(abs(moved[V]-x[V]).max());assert change>.2
    disk=read_artifact(x,V);np.testing.assert_array_equal(disk.time,d.time)
    assert "time_bounds" not in disk
    for k in ("lat","lon"):np.testing.assert_array_equal(grid_edges(disk,k),grid_edges(g,k))
    with pytest.raises(FAIL) as skip:run(c,route)
    no=skip.value.details["no_operation"]
    assert not no["executed"] and no["reason_code"]=="VERIFIED_NATIVE_COARSE_ALREADY_COMPLETE_EACH_HOUR"
    assert no["actual_verified_hours"]==len(t) and no["actual_coarse_error"]<1.e-6
    for ref in (d.assign_attrs(split="holdout"),d.assign_coords(time=d.time+np.timedelta64(1,"h"))):
        with pytest.raises(FAIL) as bad:run(replace(c,parameters={**c.parameters,"coarse_reference":ref}),route)
        assert "no_operation" not in getattr(bad.value,"details",{})
    note(i,j,"registered_typed_noop",actual_hours=len(t),A_actual_perturbation=change,
         area_error=no["actual_coarse_error"],B_executed=False,NetCDF=True)


def partial_case(i,j):
    from ecodata.algorithms.station_series import station_target_from_dataset
    from pyproj import Transformer

    op={"12-049":"fusion.kriging_edk","12-059":"bridge.points_to_grid","12-079":"bridge.reproject_crs"}[i]
    _,d,_,old_site,_,_,_=raster_hours("09-046",bool(j))
    d=d.isel(time=slice(0,18)).copy(deep=True)
    xx,yy=np.meshgrid(np.arange(len(d.lon)),np.arange(len(d.lat)))
    t=np.arange(len(d.time))[:,None,None]
    d[T].values[:]=279.9+.62*xx+.53*yy+.28*np.sin(.51*xx+.72*yy+.15*t)+.2*t+.32*j
    holes=np.asarray([4,8,13])+j
    d[T].values[holes]=np.nan
    axes=tuple(tuple(np.asarray(d[k])[[1,2,4]]+.019) for k in ("lat","lon"))
    g=geom(d,T,axes,f"independent bounded spatial stage target {i}-{j}")
    site=(float(g.lat.values[1]),float(g.lon.values[1]))
    history=old_site.assign_coords(lat=site[0],lon=site[1]).copy(deep=True)
    history.attrs.update(station_id=f"identified earlier fixed original thermometer {i}-{j}",
                         source_id=f"independent earlier original unaltered measurement {i}-{j}")
    history[T].attrs=dict(d[T].attrs,spatial_semantics="point",source_role="measured")
    original=d
    kwargs={}
    obs=None
    if i=="12-059":
        # Explicit samples along a paired input geometry, not a fabricated station.
        original=d.stack(point=("lat","lon")).reset_index("point").assign_coords(point=np.arange(36))
        original[T].attrs["spatial_semantics"]="point_estimate"
        kwargs["method"]="linear"
    if i=="12-079":
        project=Transformer.from_crs("EPSG:4326","EPSG:3857",always_xy=True)
        east,north=project.transform(d.lon.values,d.lat.values)
        # Build genuine independent cartesian samples on an original native metre grid.
        fix_y=np.linspace(north.min(),north.max(),len(north))
        fix_x=np.linspace(east.min(),east.max(),len(east))
        original=d.rename({"lat":"y","lon":"x"}).assign_coords(y=fix_y,x=fix_x)
        original.y.attrs.update(units="m",standard_name="projection_y_coordinate")
        original.x.attrs.update(units="m",standard_name="projection_x_coordinate")
        original.attrs.update(crs="EPSG:3857",source_id=f"actual original metre grid {j}")
        history.attrs["ecodata_resource_for"]=original.attrs["source_id"]
        kwargs.update(resampling="nearest",target_crs="EPSG:4326")
    if i=="12-049":
        q=[]
        for n,stamp in enumerate(d.time.values):
            if n in holes:continue
            for iy in range(1,5):
                for ix in range(1,5):
                    q.append(dict(time=pd.Timestamp(stamp),station_id=f"actual thermometer {iy}:{ix}",
                        latitude=float(d.lat.values[iy]),longitude=float(d.lon.values[ix]),source_role="measured",
                        split="train",unit="K",variable="air_temperature",qc_flag="VALID",
                        value=283.1+1.23*(d[T].values[n,iy,ix]-281.0)+.045*np.cos(iy+ix)))
        obs=pd.DataFrame(q)
        obs.attrs.update(source_id=f"independent present actual EDK cohort {j}",source_role="measured",crs="EPSG:4326",
                         ecodata_resource_provenance="measured",time_basis="UTC",temporal_semantics="instantaneous",
                         physical_definition=d[T].attrs["physical_definition"])
    parameters=dict(allow_training=True,prior_resources={"training_reference":history},target_grid=g,
                    verified_station_target=station_target_from_dataset(history,T),observation_crs="EPSG:4326")
    a=("a",op,["source:0"],kwargs);b=("b",MED,["located"],{})
    c=AlgorithmContext((wrap(original),),T,"continuous",*axes,observations=obs,parameters=parameters)
    return c,original,history,holes,a,b


@pytest.mark.parametrize("j",(0,1))
@pytest.mark.parametrize("i",("12-049","12-059","12-079"))
def test_spatial_estimates_and_independent_earlier_median_fill_have_distinct_causality(j,i,tmp_path):
    c,d,h,holes,a,b=partial_case(i,j)
    route=graph(a,("located","bridge.station_series",["a"],{"series_kind":"hourly"}),b)
    if BEFORE:
        old(i,j,c,route)
        return
    r=run(c,route);z=r.data.dataset
    assert np.isfinite(z[T]).all() and z[T].attrs["spatial_semantics"]=="point_estimate"
    assert z[T].attrs["source_role"]=="model_estimate"
    np.testing.assert_array_equal(z.time,d.time)
    np.testing.assert_array_equal(np.flatnonzero(z[T+"__recovered"]),holes)
    use=holes[0]-1
    if i=="12-049":
        more=c.observations.copy(deep=True)
        more.loc[more.time==pd.Timestamp(d.time.values[use]),"value"]+=.69+.19*j
        moved=replace(c,observations=more)
        a_report=backend_report(r,a[1])
        assert a_report["actual_independent_same_utc_edk_fits"] and len(a_report["actual_measured_fits"])==len(d.time)-len(holes)
        with pytest.raises(FAIL):
            bad=more.copy(deep=True);bad.loc[0,"time"]+=pd.Timedelta(minutes=7)
            run(replace(c,observations=bad),route)
        with pytest.raises(FAIL):
            bad=more.copy(deep=True);bad.attrs["physical_definition"]="air temperature on a separate real pressure level"
            run(replace(c,observations=bad),route)
    else:
        change=d.copy(deep=True);change[T].values[use]+=.69+.19*j
        moved=replace(c,sources=(wrap(change),))
    diff=(run(moved,route).data.dataset[T]-z[T]).values
    assert diff[use]==pytest.approx(.69+.19*j,abs=1e-7)
    np.testing.assert_allclose(diff[holes],0,atol=1e-10,rtol=0)
    hh=h.assign({T:h[T].copy(data=h[T].values+.61+.03*j)})
    bb=run(replace(c,parameters={**c.parameters,"prior_resources":{"training_reference":hh}}),route).data.dataset
    np.testing.assert_allclose((bb[T]-z[T]).values[holes],.61+.03*j,atol=1e-8,rtol=0)
    np.testing.assert_array_equal(np.flatnonzero(abs(bb[T]-z[T])>1.e-8),holes)
    for hu in (h.assign_attrs(split="holdout"),h.assign_attrs(ecodata_resource_for="incorrect application root"),
               h.assign_coords(lon=float(h.lon)+.1)):
        with pytest.raises(FAIL):run(replace(c,parameters={**c.parameters,"prior_resources":{"training_reference":hu}}),route)
    disk=read_artifact(z,T)
    np.testing.assert_array_equal(disk.time,d.time)
    np.testing.assert_array_equal(disk[T],z[T])
    note(i,j,"registered",A_only_retained=float(diff[use]),A_only_on_new_B=0.,
         B_only_at_gaps=.61+.03*j,estimated_B_gaps=len(holes),NetCDF=True)
    if i!="12-049":
        files=[("a-original-model.nc",d,T),("h-independent-measured-earlier.nc",h,T)]
        if i=="12-059":
            g=c.parameters["target_grid"]
            files.append(("g-independent-centres.nc",grid_file(g),"target_mesh"))
        desktop(tmp_path/"hourly-site",files,("a",a[1],[files[0][0]],a[3]),("b",MED,["a"],{}),z,T)
        note(i,j,"ordinary_desktop",NetCDF=True,own_earlier_station_bound=True)
