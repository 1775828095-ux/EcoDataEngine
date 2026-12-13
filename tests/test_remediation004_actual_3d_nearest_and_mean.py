"""Native metre-coordinate mean/nearest actually drives measured Universal3D residuals."""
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
from test_remediation001_station_centre_handoffs import geometry
from test_remediation001_measured_and_vertical_routing import real3d

V="temp"
B="station.pykrige_universal3d"
M="spatial.xarray_mean"
N="spatial.nearest"
ROLE="native3d_mean_intermediate_grid"
IDS={M:"04-030",N:"04-050"}


def scenario(method,phase=0):
    c,d,o,_,_=real3d(phase)
    if method==M:
        native=d
        x=np.linspace(float(d.lon.min()),float(d.lon.max()),12)
        y=np.linspace(float(d.lat.min()),float(d.lat.max()),12)
        h,j,i=np.indices((len(d.z),len(y),len(x)))
        vals=281.+.82*h+.16*j+.19*i+.014*i*j+.12*np.sin(h*.81+i*.49+j*.37+phase)
        d=xr.Dataset({V:(("z","lat","lon"),vals,dict(native[V].attrs))},
            coords=dict(z=native.z,lat=y,lon=x,time=native.time),attrs=dict(native.attrs))
        mid=geometry(y.reshape(-1,2).mean(1),x.reshape(-1,2).mean(1),
                "original approved complete model blocks at each native height",d.time.values).assign_attrs(
                vertical_datum=d.z.attrs["vertical_datum"])
        c=replace(c,sources=(EcoDataBundle(d),),parameters={**c.parameters,ROLE:mid})
    else:mid=None
    return c,d,o,mid,("A",method,["source:0"],{}),("B",B,["A"],{})


@pytest.mark.parametrize("method",[M,N])
@pytest.mark.parametrize("phase",[0,1])
def test_actual_a_native_models_remain_metre_profiles_feeding_independent_universal_residual(method,phase):
    c,d,o,mid,A,bb=scenario(method,phase)
    expected_ctx=c
    if method==M:
        expected_ctx=replace(c,target_lat=tuple(mid.lat.values),target_lon=tuple(mid.lon.values),
                             parameters={**c.parameters,"target_grid":mid.drop_vars("time")})
    antecedent=run(expected_ctx,graph(A)).data.dataset
    if method==M:
        exp=d[V].values.reshape(5,6,2,6,2).mean((2,4))
    else:
        exp=d[V].sel(lat=antecedent.lat,lon=antecedent.lon,method="nearest").values
    assert antecedent[V].dims==("z","lat","lon")
    np.testing.assert_allclose(antecedent[V].values,exp,atol=1e-10,rtol=0)
    r=run(c,graph(A,bb));z=r.data.dataset
    receipt=backend_report(r,B)
    assert receipt["live_native_universal3d_numeric_parent"]==method and receipt["independent_measured_3d_residual"]
    assert receipt["method"]=="universal3d" and not receipt["total_uncertainty_estimated"]
    assert z.z.attrs["units"]=="m" and z.z.attrs["vertical_datum"]=="WGS84 ellipsoidal height"
    assert "kriging_variance" not in z and "not total model uncertainty" in z.universal3d_residual_variance.attrs["variance_scope"]
    np.testing.assert_array_equal(z.time,d.time)
    xy=c.parameters["target_grid"];levels=c.parameters["target_z"]
    x=antecedent[V].interp(z=levels,lat=xy.lat,lon=xy.lon)
    measured_model=antecedent[V].interp(z=xr.DataArray(o.z.values,dims="s"),lat=xr.DataArray(o.latitude.values,dims="s"),
                                        lon=xr.DataArray(o.longitude.values,dims="s"))
    oracle_context=replace(c,sources=(EcoDataBundle(antecedent),))
    _,_,_,train,p,q,_,_=station_inputs(oracle_context)
    kernel=UniversalKriging3D(p[:,0],p[:,1],train.z.values,o.value.values-measured_model.values,
        variogram_model="linear",pseudo_inv=True,drift_terms=["regional_linear"])
    fit,_=kernel.execute("points",np.tile(q[:,0],len(levels)),np.tile(q[:,1],len(levels)),np.repeat(levels,len(q)))
    independent=np.asarray(fit).reshape(z[V].shape)
    np.testing.assert_allclose(z.universal3d_measured_residual,independent,atol=1e-9,rtol=0)
    np.testing.assert_allclose(z[V],x+independent,atol=1e-9,rtol=0)
    m=d.copy(deep=True)
    idx=(slice(1,4),slice(4,8),slice(3,7)) if method==M else (slice(1,4),slice(3,6),slice(2,5))
    m[V].values[idx]+=1.42
    after=run(replace(c,sources=(EcoDataBundle(m),)),graph(A,bb)).data.dataset
    t=o.copy(deep=True);t.loc[12:21,"value"]+=.89
    measured=run(replace(c,observations=t),graph(A,bb)).data.dataset
    dA=float(abs(after[V]-z[V]).max());dB=float(abs(measured[V]-z[V]).max())
    assert dA>.21 and dB>.22
    netcdf(z,V)
    with xr.open_dataset(BytesIO(artifact(z,"c004-same-metres-actual-pykrige-residual.nc",V)[0][1])) as reopened:
        for k in (V,"time","z","universal3d_live_background","universal3d_measured_residual"):
            np.testing.assert_array_equal(reopened[k],z[k])
        assert reopened.z.attrs["vertical_datum"]==z.z.attrs["vertical_datum"]
    print("STATION50V4 "+json.dumps(dict(rid=IDS[method],case=phase,A_only=dA,B_only=dB,NC=True,
        oracle=float(abs(z.universal3d_measured_residual.values-independent).max()),
        real_metre_levels=list(z.z.values),verified_UTC=str(z.time.values))))


@pytest.mark.parametrize("method",[M,N])
@pytest.mark.parametrize("bad,why",[("datum","datum"),("pressure","actual native metres"),("held","development role"),
   ("changed UTC","same actual UTC"),("bad model alias","independent original measured"),
   ("hidden held","excludes protected model"),("unknown height","exact existing metre"),
   ("wrong meter unit","datum"),("outside 3d","actual model support|measured support|inside the approved intermediate")])
def test_real_height_and_station_role_never_inferred_from_2d_or_pressure(method,bad,why):
    c,d,o,mid,A,bb=scenario(method)
    options=dict(c.parameters)
    if bad=="datum":o.attrs["vertical_datum"]="another metres basis"
    if bad=="pressure":d.z.attrs.update(units="hPa",standard_name="air_pressure")
    if bad=="held":o["partition"]="train";o.loc[6,"partition"]="test"
    if bad=="changed UTC":o.time+=pd.Timedelta(minutes=17)
    if bad=="bad model alias":o.attrs["source_id"]=d.attrs["source_id"]
    if bad=="hidden held":d["partition"]=xr.DataArray("acceptance")
    if bad=="unknown height":options["target_z"]=[240.,421.,590.]
    if bad=="wrong meter unit":o.elevation_unit="km"
    if bad=="outside 3d":
        g=options["target_grid"];options["target_grid"]=g.assign_coords(lat=g.lat.values-.18)
    with pytest.raises(ValueError,match=why):run(replace(c,parameters=options),graph(A,bb))


@pytest.mark.parametrize("bad,why",[("other area label","sample means do not certify an area"),
    ("incomplete bins","complete regular native centre blocks"),("switched UTC","different verified UTC"),
    ("holdout bounds","geometry-only"),("missing intermediate","geometry-only")])
def test_native_whole_model_center_mean_scope_has_explicit_intermediate_guard(bad,why):
    c,d,o,mid,A,bb=scenario(M)
    opts=dict(c.parameters)
    if bad=="other area label":opts["ape_complete_cells"]=True
    if bad=="incomplete bins":opts[ROLE]=mid.assign_coords(lat=mid.lat.values+.0129)
    if bad=="switched UTC":
        opts[ROLE]=mid.assign_coords(time=mid.time.values+np.timedelta64(8,"m"));opts[ROLE].time.attrs["time_basis"]="UTC"
    if bad=="holdout bounds":opts[ROLE]=mid.assign_attrs(split="final_test")
    if bad=="missing intermediate":opts.pop(ROLE)
    with pytest.raises(ValueError,match=why):run(replace(c,parameters=opts),graph(A,bb))
