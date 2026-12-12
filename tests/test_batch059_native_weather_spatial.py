from dataclasses import replace
from io import BytesIO
import hashlib,json

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.interpolate import CubicSpline, RegularGridInterpolator

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch041_root_verified_calendar_and_nearest import genuine_spatial_bounds
from test_batch058_actual_native_spatial_rf import sample,TIME

W="fusion.station_rf_weather"
JO="fusion.station_rf_joint"
AFF="bias.prior_series_affine"


def digest(d,v):
    saved=artifact(d,"B59-physical-live-station-forest.nc",v)[0]
    with xr.open_dataset(BytesIO(saved[1]),engine="h5netcdf") as r:
        np.testing.assert_array_equal(r[v],d[v])
        for axis in ("lat","lon","time","category"):
            if axis in d.coords:
                np.testing.assert_array_equal(r[axis],d[axis])
        for k in ("physical_variable","source_role","spatial_semantics","areal_support_status","units"):
            if k in d[v].attrs:
                assert r[v].attrs[k]==d[v].attrs[k]
        return hashlib.sha256(np.ascontiguousarray(r[v].values).tobytes()).hexdigest()


def context(a,b):
    first={"spatial.bilinear":"spatial.xarray_cubic","spatial.nearest":"spatial.regrid.nearest"}.get(a,a)
    c,d,o,_,_=sample(first,JO)
    cov=c.auxiliaries[0].assign_attrs(source_role="forecast",source_id="separate actual original weather forecast, family B")
    c=replace(c,auxiliaries=(cov,),model_constraints={"unit":"K"})
    return c,d,o,("A",a,["source:0"],{}),("B",b,["A"],{})


def changed_source(c,d):
    return replace(c,sources=(EcoDataBundle(d),))


def spatial_oracle(d,p,v,a):
    y,x=d.lat.values,d.lon.values; qy,qx=p.lat.values,p.lon.values
    z=d[v].values
    if a=="spatial.xarray_median":
        np.testing.assert_allclose(p[v],np.median(z.reshape((4,2,4,2)),axis=(1,3)),rtol=0,atol=1.e-10)
        assert p[v].attrs["spatial_statistic"]=="sample_median"
        assert p[v].attrs["areal_support_status"]=="unverified_centre_estimate"
    elif a=="spatial.xarray_cubic":
        tandem=CubicSpline(x,CubicSpline(y,z,axis=0)(qy),axis=1)(qx)
        # Independent direct spline solve. The production multidimensional SciPy
        # solver has iterative numerical tolerance at absolute K scale.
        np.testing.assert_allclose(p[v],tandem,rtol=0,atol=4.e-3)
    else:
        targets=np.stack(np.meshgrid(qy,qx,indexing="ij"),axis=-1)
        method="nearest" if a=="spatial.nearest" else "linear"
        np.testing.assert_allclose(p[v],RegularGridInterpolator((y,x),z,method=method)(targets),rtol=0,atol=3.e-10)


def forest_positive(c,d,o,an,bn,extra=()):
    v=c.variable; a,b=an[1],bn[1]; route=graph(an,bn)
    ar=run(c,graph(an)).data.dataset
    br=run(c,route);p=br.data.dataset
    r=backend_report(br,b)
    assert r.get("actual_approved_native_modeled_temperature_feature",r.get("model_feature_parent"))==a
    assert p[v].attrs["spatial_semantics"]=="grid_estimate" and p[v].attrs["source_role"]=="model_estimate"
    assert p[v].attrs["areal_support_status"]=="unverified_centre_estimate"
    assert p.time.values==TIME
    if a!=AFF:
        spatial_oracle(d,ar,v,a)
        assert not np.array_equal(d.lat.values,p.lat.values) and not np.array_equal(d.lon.values,p.lon.values)
    q=d.copy(deep=True);q[v].values[...,2:6,1:5]+=7.43
    z=run(changed_source(c,q),route).data.dataset
    da=float(abs(z[v]-p[v]).max()); assert da>.02
    bad=o.copy(deep=True);bad.loc[4:13,"value"]+=.77
    z=run(replace(c,observations=bad),route).data.dataset
    db=float(abs(z[v]-p[v]).max()); assert db>.025
    cov=c.auxiliaries[0]
    for invalid in ([replace(c,observations=o.assign(time=o.time+pd.Timedelta(minutes=17))),
                     replace(c,observations=o.assign(split="holdout")),
                     replace(c,auxiliaries=(cov.assign_attrs(source_id=o.attrs["source_id"]),)),
                     replace(c,auxiliaries=(cov.assign_coords(time=TIME+np.timedelta64(1,"h")),))]+list(extra)):
        with pytest.raises(ValueError):
            run(invalid,route)
    return p,da,db,digest(p,v)


@pytest.mark.parametrize("i,a,b",[(10,"spatial.bilinear",W),(16,"spatial.nearest",JO),
    (18,"spatial.xarray_cubic",W),(25,"spatial.xarray_median",W)])
def test_actual_centres_enter_forest_with_independent_thermometers(i,a,b):
    c,d,o,an,bn=context(a,b);g=c.parameters["target_grid"]
    wrong=replace(c,parameters={**c.parameters,"target_grid":g.assign_attrs(source_id=d.attrs["source_id"])})
    _,da,db,h=forest_positive(c,d,o,an,bn,extra=(wrong,))
    print(json.dumps(dict(id=i,A_only_K=da,independent_measured_B_only_K=db,NC_array_SHA256=h)))


def affine():
    c,d,o,an,bn=context(AFF,W);v=c.variable
    app=d.expand_dims("time")
    t=TIME-np.arange(140,116,-1)*np.timedelta64(1,"h")
    simulation=xr.concat([d]*len(t),xr.IndexVariable("time",t)).copy(deep=True).assign_attrs(split="train")
    ref=simulation.copy(deep=True).assign_attrs(source_id="Independent earlier collocated measuring grid distribution C",
                                                source_role="measured")
    ty,yy,xx=np.indices(simulation[v].shape)
    simulation[v].values[:]=277+.10*ty+.4*yy+.5*xx+.006*ty*yy+.2*np.sin(.8*ty+.3*xx)
    ref[v].values[:]=2.6+1.003*simulation[v].values+.18*np.cos(.4*ty+.27*yy-.37*xx)
    ref[v].attrs["source_role"]="measured"
    for k in (app,simulation,ref):k.time.attrs.update(time_basis="UTC",timezone="UTC")
    p={**c.parameters,"prior_resources":{"historical_simulation":simulation,"training_reference":ref}}
    def with_reference(replacement):
        slope,intercept=np.polyfit(simulation[v].values.ravel(),replacement[v].values.ravel(),1)
        return {**p,"prior_resources":{**p["prior_resources"],"training_reference":replacement},
            "fitted_state":xr.Dataset(dict(affine_slope=xr.DataArray(slope),affine_intercept=xr.DataArray(intercept)),
                attrs=dict(calibration_source_id=d.attrs["source_id"],training_end=str(t[-1]),unit="K"))}
    return replace(changed_source(c,app),parameters=with_reference(ref)),app,o,an,bn,simulation,ref,with_reference


def test_affine_positive_and_shape_only_weather_supported_intermediate():
    c,d,o,an,bn,sim,ref,with_ref=affine();v=c.variable
    g=graph(an);alone=run(c,g).data.dataset
    slope,intercept=np.polyfit(sim[v].values.ravel(),ref[v].values.ravel(),1)
    np.testing.assert_allclose(alone[v],slope*d[v]+intercept,rtol=0,atol=1e-10)
    assert sim.sizes["time"]==24 and sim.time.values[-1]<d.time.values[0]
    with pytest.raises(ValueError,match="2D|two-dimensional"):
        run(c,graph(an,bn))
    sel=("selected_actual_original_time","bridge.select_time",["A"],dict(timestamps=[str(TIME)]))
    route=graph(an,sel,(bn[0],bn[1],[sel[0]],{}))
    with pytest.raises(ValueError,match="2D|two-dimensional"):
        run(c,route)
    front=run(c,graph(an,sel)).data.dataset
    assert front.time.size==1 and front.time.values[0]==TIME
    raw_b=(bn[0],bn[1],["source:0"],{})
    def direct_B(q,field):
        return run(changed_source(q,field.isel(time=0,drop=False)),graph(raw_b)).data.dataset
    b=direct_B(c,front)
    old=ref.copy(deep=True);old[v].values[:]=1.08*sim[v].values-12.3+.8*np.sin(np.arange(sim.time.size))[:,None,None]
    alt=replace(c,parameters=with_ref(old))
    upstream_delta=float(abs(run(alt,g).data.dataset[v]-alone[v]).max())
    assert upstream_delta>.25
    altered_front=run(alt,graph(an,sel)).data.dataset
    np.testing.assert_array_equal(direct_B(c,altered_front)[v],b[v])
    dates=sel[3]["timestamps"]
    with pytest.raises(ValueError):
        run(c,graph(an,(sel[0],sel[1],sel[2],dict(timestamps=[str(TIME+np.timedelta64(1,"h"))])),
                    (bn[0],bn[1],[sel[0]],{})))
    assert dates==[str(TIME)] and b.time.values==TIME
    x=o.copy(deep=True);x.loc[3:12,"value"]+=1.27
    response=float(abs(direct_B(replace(c,observations=x),front)[v]-b[v]).max());assert response>.05
    print(json.dumps(dict(id=22,earlier_matched_UTC=sim.sizes["time"],independent_ref_changes_A_K=upstream_delta,
                A_change_to_final_B_K=0,independent_B_thermometers_only_K=response,
                A_NC_array_SHA256=digest(alone,v),B_NC_array_SHA256=digest(b,v))))



def test_categorical_area_composition_does_not_become_scalar_thermal_estimate():
    c,d,o,_,_=context("spatial.xarray_median",JO)
    # Real survey pixels with completely defined WGS84 native/coarse cell edges, same instantaneous clock and region.
    yy,xx=np.indices((8,8))
    cls=np.where(yy+xx<7,1,np.where(yy>xx,4,8))
    raw=xr.Dataset({"land_class":(("lat","lon"),cls,dict(data_kind="categorical",spatial_semantics="cell_category",
        physical_variable="land_cover_classification",units="1",temporal_semantics="instantaneous",
        flag_values=np.array([1,4,8]),flag_meanings="water herbaceous tree"))}, coords={"lat":d.lat,"lon":d.lon,"time":d.time},attrs={"crs":"EPSG:4326","time_basis":"UTC","source_id":"original categorical area survey"})
    raw=genuine_spatial_bounds(raw)
    grid=genuine_spatial_bounds(c.parameters["target_grid"])
    a=("A","spatial.xarray_fractions",["source:0"],{})
    cata=replace(c,sources=(EcoDataBundle(raw),),variable="land_class",semantic_type="categorical",
        model_constraints={"unit":"1"},parameters={**c.parameters,"target_grid":grid})
    A=run(cata,graph(a)).data.dataset
    assert set(A.land_class.dims)=={"category","lat","lon"} and A.time.values==TIME
    assert A.land_class.attrs["spatial_semantics"]=="category_fraction"
    assert ((A.land_class>0.)&(A.land_class<1.)).any()
    np.testing.assert_allclose(A.land_class.sum("category"),1.,rtol=0,atol=2e-10)
    with pytest.raises(ValueError,match="2D|Two-dimensional|two-dimensional|continuous|spatial|Unit mismatch"):
        run(cata,graph(a,("B",JO,["A"],{})))
    # Independent spherical area oracle; longitude cell widths are equal.
    lat_edges=raw.lat_bounds.values
    weights=np.diff(np.sin(np.radians(lat_edges)),axis=1).ravel().reshape(4,2)
    for category in (1,4,8):
        expected=((cls==category).reshape(4,2,4,2)*weights[:,:,None,None]).sum(axis=(1,3))/(2*weights.sum(1)[:,None])
        np.testing.assert_allclose(A.land_class.sel(category=category),expected,rtol=0,atol=3e-6)
    altered=raw.copy(deep=True);altered.land_class.values[1,1]=8
    af=run(changed_source(cata,altered),graph(a)).data.dataset
    af_delta=float(abs(af.land_class-A.land_class).max());assert af_delta>.24
    # Independent lawful scalar K Joint control, calculated on the exact coarse support and clock.
    y,x=np.meshgrid(grid.lat.values,grid.lon.values,indexing="ij")
    theta=277.12+.38*(y-y.min())/.07+.47*(x-x.min())/.07+.32*np.sin(.77*(y-y.min())/.07)
    p=xr.Dataset({c.variable:(("lat","lon"),theta,d[c.variable].attrs)},
         coords={"lat":grid.lat.values,"lon":grid.lon.values,"time":d.time},
         attrs={**d.attrs,"source_id":"separate calibrated scalar thermal model for B"})
    cb=replace(changed_source(c,p),parameters={**c.parameters,"feature_groups":{"joint":["humidity"]}})
    b=("B",JO,["source:0"],{})
    bb=run(cb,graph(b)).data.dataset
    f=o.copy(deep=True);f.loc[4:13,"value"]+=.81
    moved=run(replace(cb,observations=f),graph(b)).data.dataset
    db=float(abs(moved[c.variable]-bb[c.variable]).max());assert db>.05
    print(json.dumps(dict(id=13,area_fraction_NC_SHA=digest(A,"land_class"),standalone_thermal_B_NC_SHA=digest(bb,c.variable),
     A_original_one_pixel_share_delta=af_delta,standalone_thermometers_K=db,category_not_scalar=True)))
