"""End-to-end same-UTC measured residuals; no synthetic heights or fake fit stations."""
from dataclasses import replace
from io import BytesIO
import json
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from ecodata.algorithms.metpy_measured_residual import B, REG, UNITS, PRIMARY, RESOURCE, RESULT_TARGET
from test_batch021_history_output_directions import graph, run, netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch046_independent_station_gp import setup, V, T, RESOURCE as GP_RESOURCE


def case(method,variant=0):
    c,d,a,_,_,_=setup(REG)
    attrs={"time_basis":"UTC","source_role":"simulation",
           "source_id":"original first untreated model"}
    d=d.copy(deep=True)
    d[V].attrs.update(source_role="simulation", data_kind="continuous")
    iy,ix=np.indices(d[V].shape)
    d[V].values[:]=9+.13*iy+.24*ix+.09*ix*iy+.18*np.sin(ix*.4+iy*.3+variant)
    if method==REG:
        d.attrs.update(time_basis="UTC")
    else:
        d.attrs.update(attrs)
    yy,xx=np.meshgrid(d.lat.values[[0,2,3,5]],d.lon.values[[0,2,3,5]],indexing="ij")
    lat=(yy+.017*np.sin(np.arange(16).reshape(4,4)*.7)).clip(float(d.lat.min()),float(d.lat.max()))
    lon=(xx+.012*np.cos(np.arange(16).reshape(4,4)*.9)).clip(float(d.lon.min()),float(d.lon.max()))
    if variant:
        lat=np.clip(lat+.0057,float(d.lat.min()),float(d.lat.max()))
        lon=np.clip(lon-.0062,float(d.lon.min()),float(d.lon.max()))
    b=pd.DataFrame(dict(latitude=lat.ravel(),longitude=lon.ravel(),
        station_id=[f"independent-original-measured-{variant}-{i}" for i in range(16)],
        value=10+.31*np.sin(np.arange(16)*.57+variant)+.042*np.arange(16),
        unit="ug m-3",time=pd.Timestamp(T),split="train",variable="pm25",qc_flag="VALID"))
    b.attrs.update(source_id="other instrument network",source_role="measured",time_basis="UTC",
                   crs="EPSG:4326",temporal_semantics="instantaneous")
    yy=np.linspace(float(d.lat.min())+.075,float(d.lat.max())-.071,4)
    xx=np.linspace(float(d.lon.min())+.083,float(d.lon.max())-.089,5)
    g=xr.Dataset(coords=dict(lat=yy,lon=xx,time=T),attrs=dict(crs="EPSG:4326",source_id="checked actual target grid"))
    g.time.attrs["time_basis"]="UTC"
    params={k:v for k,v in c.parameters.items() if k!=GP_RESOURCE}
    params.update({RESULT_TARGET:g,RESOURCE:b})
    c=replace(c,parameters=params,sources=(EcoDataBundle(d),),observations=a if method==REG else b,
              auxiliaries=c.auxiliaries if method==REG else (),
              target_lat=tuple(d.lat.values),target_lon=tuple(d.lon.values))
    if method==UNITS:
        d[V].values[:]/=1000.
        d[V].attrs["units"]="mg m-3"
        c=replace(c,model_constraints={"unit":"mg m-3"})
        cmd=("A",method,["source:0"],{"target_unit":"ug m-3"})
    elif method==PRIMARY:
        e=d.copy(deep=True).assign_attrs(source_id="independent second original weather run")
        e[V].values[:]+=.56+.04*ix+.03*iy
        c=replace(c,sources=(EcoDataBundle(d),EcoDataBundle(e)))
        cmd=("A",method,["source:0","source:1"],dict(primary_index=0,primary_share=.62))
    else:cmd=("A",method,["source:0"],{})
    return c,d,a,b,g,cmd,("B",B,["A"],{})


@pytest.mark.parametrize("method",[UNITS,PRIMARY,REG])
@pytest.mark.parametrize("variant",[0,1])
def test_measured_residual_uses_real_A_on_same_utc_without_fake_measurement(method,variant):
    c,d,a,b,g,A,BB=case(method,variant)
    baseline=run(c,graph(A)).data.dataset
    result=run(c,graph(A,BB))
    out=result.data.dataset
    report=backend_report(result,B)
    assert report["parent_numeric_values_used"] is True
    assert report["verified_independent_measured_residual_parent"]==method
    assert report["outside_station_hull_fraction"]==0 and out.time.values==T
    assert out[V].attrs["source_role"]=="model_estimate"
    np.testing.assert_allclose(out.metpy_live_background,baseline[V].interp(lat=g.lat,lon=g.lon),atol=1e-10,rtol=0)
    np.testing.assert_allclose(out[V],out.metpy_live_background+out.metpy_measured_residual,atol=1e-10,rtol=0)
    if method==REG:
        changed=a.copy(deep=True);changed.loc[8:14,"value"]+=1.39
        c1=replace(c,observations=changed)
    else:
        changed=d.copy(deep=True)
        changed[V].values[2:5,1:4]+=.00152 if method==UNITS else 1.52
        c1=replace(c,sources=(EcoDataBundle(changed),*c.sources[1:]))
    changed_b=b.copy(deep=True);changed_b.loc[4:8,"value"]+=1.23
    a_delta=float(abs(run(c1,graph(A,BB)).data.dataset[V]-out[V]).max())
    b_delta=float(abs(run(replace(c,parameters={**c.parameters,RESOURCE:changed_b}),graph(A,BB)).data.dataset[V]-out[V]).max())
    assert a_delta>.025 and b_delta>.08
    netcdf(out,V)
    with xr.open_dataset(BytesIO(artifact(out,"independent-natural-residual.nc",V)[0][1])) as f:
        for key in ("metpy_live_background","metpy_measured_residual"):
            np.testing.assert_array_equal(f[key],out[key])
    print("STATION50 "+json.dumps(dict(method=method,case=variant,A_only=a_delta,B_only=b_delta,utc=str(out.time.values),NC=True)))


@pytest.mark.parametrize("method",[UNITS,PRIMARY,REG])
def test_geometry_only_with_no_opt_in_and_actual_old_route_had_no_parent_values(method):
    c,d,a,b,g,A,BB=case(method)
    # Grid for the old, pure station geometry route is inside B measured convex hull.
    # The approved scoped final geometry can remain an ordinary target for B only;
    # preserve the actual regression A train resource on its first operation.
    from ecodata.algorithms.metpy_measured_residual import RESULT_TARGET
    m={k:v for k,v in c.parameters.items() if k not in {RESULT_TARGET,RESOURCE}}
    if method==REG:
        c=replace(c,parameters=m)
        aa=run(c,graph(A)).data.dataset
    else:
        c=replace(c,parameters=m)
        aa=run(c,graph(A)).data.dataset
    plain=replace(c,sources=(EcoDataBundle(aa),),observations=b,auxiliaries=(),
                  target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),model_constraints={"unit":"ug m-3"})
    after=run(plain,graph(("B",B,["source:0"],{})))
    assert backend_report(after,B)["parent_numeric_values_used"] is False
    changed=aa.copy(deep=True);changed[V]+=1.2
    altered=run(replace(plain,sources=(EcoDataBundle(changed),)),graph(("B",B,["source:0"],{})))
    assert np.isfinite(after.data.dataset[V]).all()
    np.testing.assert_array_equal(after.data.dataset[V],altered.data.dataset[V])


@pytest.mark.parametrize("method",[UNITS,PRIMARY,REG])
@pytest.mark.parametrize("bug",["wrong-time","held","reuse","levels","archive","outside","wrong-unit"])
def test_never_make_measured_residual_from_improper_claims(method,bug):
    c,d,a,b,g,A,BB=case(method)
    b=b.copy(deep=True)
    q=g.copy(deep=True)
    if bug=="wrong-time":b.time+=pd.Timedelta(minutes=17)
    if bug=="held":b["partition"]="train";b.loc[4,"partition"]="holdout"
    if bug=="reuse":b.attrs["source_id"]=a.attrs["source_id"] if method==REG else d.attrs["source_id"]
    if bug=="levels":b["pressure"]=850.;b["pressure_unit"]="hPa"
    if bug=="outside":q=q.assign_coords(lat=q.lat.values-.3)
    if bug=="wrong-unit":b["unit"]="kg m-3"
    c=replace(c,parameters={**c.parameters,RESOURCE:b,RESULT_TARGET:q})
    if bug=="archive":
        bg=run(c,graph(A)).data.dataset
        c=replace(c,sources=(EcoDataBundle(bg),),model_constraints={"unit":"ug m-3"})
        with pytest.raises(ValueError,match="actual live background"):
            run(c,graph(("B",B,["source:0"],{})))
    else:
        with pytest.raises(ValueError,match="must match|protected|independent|actual native coverage|must be disjoint"):
            run(c,graph(A,BB))


def real3d(variant=0):
    from ecodata.algorithms.contracts import AlgorithmContext

    base0=28.+variant*.15
    base1=109.+variant*.17
    lats=base0+np.linspace(0.,.86,9)
    lons=base1+np.linspace(0.,.9,9)
    time=T+np.timedelta64(variant*37,"m")
    datum="WGS84 ellipsoidal height"
    z=np.array([130.,240.,420.,590.,810.])
    zz,iy,ix=np.indices((len(z),9,9))
    vals=281+.86*zz+.17*iy+.21*ix+.016*iy*ix+.11*np.sin(zz*.61+ix*.48+iy*.32+variant)
    d=xr.Dataset(dict(temp=(("z","lat","lon"),vals,dict(units="K",data_kind="continuous",
        physical_variable="air_temperature",spatial_semantics="grid_estimate",temporal_semantics="instantaneous",
        source_role="simulation"))),coords=dict(z=z,lat=lats,lon=lons,time=time),
        attrs=dict(crs="EPSG:4326",source_role="simulation",source_id="actual-native-model-metre-profile-"+str(variant),
                   time_basis="UTC",vertical_datum=datum))
    d.z.attrs.update(units="m",vertical_datum=datum,standard_name="altitude")
    rows=[]
    for j,h in enumerate([173.,318.,525.,731.]):
        for iy,i in enumerate([.115,.41,.742]):
            for ix,x in enumerate([.101,.455,.779]):
                rows.append((base0+i+.006*j+.002*ix,base1+x+.004*j+.001*iy,h,
                             280.+.0019*h+.21*iy+.42*ix+.13*np.sin(j+.81*iy+.37*ix+variant)))
    a=np.array(rows)
    t=pd.DataFrame(dict(latitude=a[:,0],longitude=a[:,1],z=a[:,2],value=a[:,3],
          station_id=[f"independent-altitude-campaign-{variant}-{i}" for i in range(len(a))],
          split="train",qc_flag="VALID",elevation_unit="m",time=pd.Timestamp(time),unit="K",variable="air_temperature"))
    t.attrs.update(source_role="measured",source_id="independent actual 3D instrument network",crs="EPSG:4326",
                   time_basis="UTC",temporal_semantics="instantaneous",vertical_datum=datum)
    mt=base0+np.array([.041,.16,.25,.36,.48,.59,.71,.82])
    mx=base1+np.array([.043,.15,.27,.40,.52,.64,.77,.86])
    g=xr.Dataset(coords={"lat":base0+np.array([.212,.331,.504,.602]),
                         "lon":base1+np.array([.207,.359,.528,.655]),"time":time},
                 attrs=dict(crs="EPSG:4326",source_id="certified actual output plan",vertical_datum=datum))
    g.time.attrs["time_basis"]="UTC"
    c=AlgorithmContext((EcoDataBundle(d),),"temp","continuous",tuple(mt),tuple(mx),observations=t,
        parameters=dict(target_grid=g,observation_crs="EPSG:4326",target_z=[240.,420.,590.],
                        vertical_unit="m",observation_time_basis="UTC"),model_constraints={"unit":"K"})
    return c,d,t,("A","spatial.nearest",["source:0"],{}),("B","station.pykrige_ordinary3d",["A"],{})


@pytest.mark.parametrize("variant",[0,1])
def test_actual_spatial_nearest_3d_prediction_informs_ordinary3d_without_fabricating_heights(variant):
    c,d,obs,a,b=real3d(variant)
    n=run(c,graph(a)).data.dataset
    np.testing.assert_array_equal(n.z,d.z)
    assert n.temp.dims==("z","lat","lon")
    r=run(c,graph(a,b))
    o=r.data.dataset
    report=backend_report(r,b[1])
    assert report["live_native_nearest_background_used"] and not report["total_uncertainty_estimated"]
    assert o.z.attrs["units"]=="m" and o.z.attrs["vertical_datum"]==d.z.attrs["vertical_datum"]
    g=c.parameters["target_grid"]
    oracle=n.temp.interp(z=c.parameters["target_z"],lat=g.lat,lon=g.lon)
    np.testing.assert_allclose(o.ordinary3d_live_background,oracle,atol=1e-10,rtol=0)
    np.testing.assert_allclose(o.temp,o.ordinary3d_live_background+o.ordinary3d_measured_residual,atol=1e-10,rtol=0)
    assert "kriging_variance" not in o and "not total model uncertainty" in o.ordinary3d_residual_variance.attrs["variance_scope"]
    changed=d.copy(deep=True);changed.temp.values[1:4,3:6,2:5]+=1.43
    ap=run(replace(c,sources=(EcoDataBundle(changed),)),graph(a,b)).data.dataset
    b2=obs.copy(deep=True);b2.loc[12:21,"value"]+=.91
    bp=run(replace(c,observations=b2),graph(a,b)).data.dataset
    da=float(abs(ap.temp-o.temp).max()); db=float(abs(bp.temp-o.temp).max())
    assert da>.19 and db>.16
    netcdf(o,"temp")
    with xr.open_dataset(BytesIO(artifact(o,"actual-same-datum-residual3d.nc","temp")[0][1])) as disk:
        np.testing.assert_array_equal(disk.z,o.z);np.testing.assert_array_equal(disk.time,d.time)
        assert disk.z.attrs["vertical_datum"]==o.z.attrs["vertical_datum"]
    print("STATION50 "+json.dumps(dict(method="spatial.nearest+station.pykrige_ordinary3d",case=variant,
        A_only=da,B_only=db,utc=str(o.time.values),heights=o.z.values.tolist(),NC=True)))


def test_ordinary3d_surface_controls_do_not_count_as_3d_model_numeric_input():
    c,d,obs,a,b=real3d()
    raw=d.isel(z=0,drop=True)
    c=replace(c,sources=(EcoDataBundle(raw),))
    z=run(c,graph(a,b)).data.dataset
    assert z.temp.dims==("z","lat","lon") and "ordinary3d_live_background" not in z
    r=raw.copy(deep=True);r.temp.values[2:6,3:6]+=2.8
    u=run(replace(c,sources=(EcoDataBundle(r),)),graph(a,b)).data.dataset
    np.testing.assert_array_equal(z.temp,u.temp)
    v=obs.copy(deep=True);v.loc[12:21,"value"]+=1.17
    newer=run(replace(c,observations=v),graph(a,b)).data.dataset
    assert float(abs(newer.temp-z.temp).max())>.3
    netcdf(z,"temp")


@pytest.mark.parametrize("fault",["mismatch","pressure","holdout","times","missing-height","out-of-domain","beyond-hull","total-variance","not-metre"])
def test_scoped_3d_never_uses_fake_metres_or_protected_labels(fault):
    c,d,obs,a,b=real3d()
    p=dict(c.parameters)
    if fault=="mismatch":obs.attrs["vertical_datum"]="EGM96"
    if fault=="pressure":d.z.attrs.update(units="hPa",standard_name="air_pressure")
    if fault=="holdout":obs["partition"]="train";obs.loc[1,"partition"]="acceptance"
    if fault=="times":obs.time+=pd.Timedelta(minutes=13)
    if fault=="missing-height":p["target_z"]=[239.,420.]
    if fault=="out-of-domain":p["target_grid"]=p["target_grid"].assign_coords(lat=p["target_grid"].lat.values-.3)
    if fault=="beyond-hull":p["target_grid"]=p["target_grid"].assign_coords(lat=p["target_grid"].lat.values-.13)
    if fault=="total-variance":p["require_uncertainty"]=True
    if fault=="not-metre":obs["elevation_unit"]="km"
    with pytest.raises(ValueError,match="datum|UTC|exact existing metre|actual model support|measured support|total uncertainty"):
        run(replace(c,sources=(EcoDataBundle(d),),observations=obs,parameters=p),graph(a,b))
