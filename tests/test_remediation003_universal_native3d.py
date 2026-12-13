"""Verified metre profiles, true unit/fusion values, and PyKrige Universal3D."""
from dataclasses import replace
from io import BytesIO
import json
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pykrige.uk3d import UniversalKriging3D

from ecodata.algorithms.open_source_stations import station_inputs
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_remediation001_measured_and_vertical_routing import real3d

U="units.harmonize"
W="fusion.primary_weighted_mean"
B="station.pykrige_universal3d"
V="temp"


def fixture(method,variant=0):
    c,d,o,_,_=real3d(variant)
    if method==U:
        d[V].values[:]-=273.15
        d[V].attrs["units"]="degC"
        c=replace(c,model_constraints={"unit":"degC"})
        src=(EcoDataBundle(d),)
        a=("A",U,["source:0"],{"target_unit":"K"})
    else:
        peer=d.copy(deep=True).assign_attrs(source_id="different original 3D forecasting instrument")
        h,j,i=np.indices(d[V].shape)
        peer[V].values[:]+=.41+.052*h*i+.073*np.sin(.43*j+.83*i)
        src=(EcoDataBundle(d),EcoDataBundle(peer))
        a=("A",W,["source:0","source:1"],{"primary_index":0,"primary_share":.62})
    return replace(c,sources=src),d,o,a,("B",B,["A"],{})


@pytest.mark.parametrize("method",[U,W])
@pytest.mark.parametrize("variant",[0,1])
def test_live_transformed_3d_prior_and_independent_measured_universal_residual(method,variant):
    c,d,o,A,bb=fixture(method,variant)
    m=run(c,graph(A)).data.dataset
    expected=(d[V]+273.15 if method==U else .62*d[V]+.38*c.sources[1].dataset[V])
    np.testing.assert_allclose(m[V],expected,atol=1e-10,rtol=0)
    assert m[V].attrs["units"]=="K"
    r=run(c,graph(A,bb));z=r.data.dataset
    info=backend_report(r,B)
    assert info["live_native_universal3d_numeric_parent"]==method and info["independent_measured_3d_residual"]
    assert info["backend"]=="PyKrige" and info["method"]=="universal3d"
    assert info["auxiliary_used"] is False and info["total_uncertainty_estimated"] is False
    assert z.z.attrs["units"]=="m" and z.z.attrs["vertical_datum"]=="WGS84 ellipsoidal height"
    assert z[V].dims==("z","lat","lon") and z.time.values==d.time.values
    g=c.parameters["target_grid"];levels=c.parameters["target_z"]
    base=m[V].interp(z=levels,lat=g.lat,lon=g.lon)
    vals=m[V].interp(z=xr.DataArray(o.z.values,dims="s"),lat=xr.DataArray(o.latitude.values,dims="s"),
                     lon=xr.DataArray(o.longitude.values,dims="s"))
    check=replace(c,sources=(EcoDataBundle(m),))
    _,_,_,t,p,q,_,_=station_inputs(check)
    estimator=UniversalKriging3D(p[:,0],p[:,1],t.z.values,o.value.values-vals.values,
                    variogram_model="linear",pseudo_inv=True,drift_terms=["regional_linear"])
    rr,_=estimator.execute("points",np.tile(q[:,0],len(levels)),np.tile(q[:,1],len(levels)),np.repeat(levels,len(q)))
    np.testing.assert_allclose(z.universal3d_live_background,base,atol=1e-10,rtol=0)
    np.testing.assert_allclose(z.universal3d_measured_residual,np.asarray(rr).reshape(base.shape),atol=1e-8,rtol=0)
    np.testing.assert_allclose(z[V],base+z.universal3d_measured_residual,atol=1e-10,rtol=0)
    assert "kriging_variance" not in z and "not total model uncertainty" in z.universal3d_residual_variance.attrs["variance_scope"]
    d2=d.copy(deep=True);d2[V].values[1:4,3:6,2:5]+=1.42
    u=run(replace(c,sources=(EcoDataBundle(d2),*c.sources[1:])),graph(A,bb)).data.dataset
    o2=o.copy(deep=True);o2.loc[12:21,"value"]+=.88
    w=run(replace(c,observations=o2),graph(A,bb)).data.dataset
    a_only=float(abs(u[V]-z[V]).max());b_only=float(abs(w[V]-z[V]).max())
    assert a_only>.15 and b_only>.16
    netcdf(z,V)
    with xr.open_dataset(BytesIO(artifact(z,"actual-universal3d-residual.nc",V)[0][1])) as doc:
        np.testing.assert_array_equal(doc.z,z.z)
        assert doc.z.attrs["vertical_datum"]==z.z.attrs["vertical_datum"]
        assert doc.time.values==d.time.values
    print("STATION50V3 "+json.dumps(dict(method=method,variant=variant,A_only=a_only,B_only=b_only,
        same_real_metres=z.z.values.tolist(),verified_UTC=str(z.time.values),NC=True,
        oracle=float(abs(z.universal3d_measured_residual.values-np.asarray(rr).reshape(base.shape)).max()))))


@pytest.mark.parametrize("method",[U,W])
@pytest.mark.parametrize("bad,why",[("datum","datum"),("pressure","native metres"),("held","development role"),
    ("wrong clock","same actual UTC"),("outside z","exact existing metre"),("total uncertainty","not total uncertainty"),
    ("fake model","native metres")])
def test_universal3d_native_roles_fail_closed(method,bad,why):
    c,d,o,a,b=fixture(method)
    p=dict(c.parameters)
    if bad=="datum":o.attrs["vertical_datum"]="another datum with same numeric values"
    if bad=="pressure":d.z.attrs.update(units="hPa",standard_name="air_pressure")
    if bad=="held":o["partition"]="train";o.loc[5,"partition"]="holdout"
    if bad=="wrong clock":o.time+=pd.Timedelta(minutes=13)
    if bad=="outside z":p["target_z"]=[240.,421.,590.]
    if bad=="total uncertainty":p["require_uncertainty"]=True
    if bad=="fake model":d.attrs["source_role"]="measured";d[V].attrs["source_role"]="measured"
    with pytest.raises(ValueError,match=why):run(replace(c,parameters=p),graph(a,b))


def test_universal3d_two_models_not_same_source_or_shifted_height():
    c,d,o,a,b=fixture(W)
    second=c.sources[1].dataset.copy(deep=True).assign_attrs(source_id=d.attrs["source_id"])
    with pytest.raises(ValueError,match="actual native same-UTC live model"):
        run(replace(c,sources=(c.sources[0],EcoDataBundle(second))),graph(a,b))
    x=c.sources[1].dataset.copy(deep=True).assign_coords(z=d.z.values+10.)
    x.z.attrs.update(d.z.attrs)
    with pytest.raises(ValueError,match="align|different|identical|same|exactly matching coordinates"):
        run(replace(c,sources=(c.sources[0],EcoDataBundle(x))),graph(a,b))


@pytest.mark.parametrize("method",[U,W])
def test_surface_geometry_is_not_turned_into_native_3d_background(method):
    c,_,o,a,b=fixture(method)
    roots=tuple(EcoDataBundle(ds.dataset.isel(z=0,drop=True)) for ds in c.sources)
    c=replace(c,sources=roots)
    r=run(c,graph(a,b))
    out=r.data.dataset
    assert out[V].dims==("z","lat","lon")
    assert "universal3d_live_background" not in out
    moved=roots[0].dataset.copy(deep=True);moved[V].values[2:5,3:6]+=5.
    old=run(replace(c,sources=(EcoDataBundle(moved),*roots[1:])),graph(a,b)).data.dataset
    np.testing.assert_array_equal(old[V],out[V])
    netcdf(out,V)
