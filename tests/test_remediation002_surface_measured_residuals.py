"""Exactly check native nearest→Ordinary and centre sample mean→natural residual."""
from dataclasses import replace
from io import BytesIO
import json

from metpy.interpolate import interpolate_to_points
import numpy as np
import pandas as pd
from pykrige.ok import OrdinaryKriging
from pyproj import CRS, Transformer
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch024_prior_exact_spatial import backend_report
from test_remediation001_station_centre_handoffs import VAR,geometry,shape

MEAN="spatial.xarray_mean"
NEAR="spatial.nearest"
NATURAL="station.metpy_natural_neighbor"
ORDINARY="station.pykrige_ordinary"
NATURAL_PORT="metpy_independent_background_observations"
ORDINARY_PORT="ordinary_independent_background_observations"
NATURAL_TARGET="metpy_residual_target_grid"
ORDINARY_TARGET="ordinary_residual_target_grid"


def fixture(method,phase=0):
    from ecodata.algorithms.contracts import AlgorithmContext

    d,mid,goal=shape(MEAN if method==MEAN else "spatial.regrid.nearest",phase)
    y,x=np.indices(d[VAR].shape)
    d[VAR].values[:]+=.14*np.cos(.56*y+.79*phase)-.16*np.cos(.49*x+.47*y+.31*phase)
    yy,xx=np.meshgrid(np.linspace(float(mid.lat.min())+.005,float(mid.lat.max())-.007,4),
          np.linspace(float(mid.lon.min())+.003,float(mid.lon.max())-.006,4),indexing="ij")
    j=np.arange(yy.size).reshape(yy.shape)
    lat=np.clip(yy+.015*np.sin(.71*j+.42*phase),float(mid.lat.min()),float(mid.lat.max()))
    lon=np.clip(xx+.018*np.cos(.53*j+.64*phase),float(mid.lon.min()),float(mid.lon.max()))
    table=pd.DataFrame(dict(latitude=lat.ravel(),longitude=lon.ravel(),value=284.3+.067*j.ravel()+.31*np.sin(j.ravel()*.55+phase),
        station_id=[f"real-independent-retained-surface-{phase}-{k}" for k in j.ravel()],unit="K",
        variable="air_temperature",qc_flag="VALID",split="train",time=pd.Timestamp(d.time.values)))
    table.attrs.update(source_id="independent same-time measured thermometers",source_role="measured",
                     crs="EPSG:4326",time_basis="UTC",temporal_semantics="instantaneous")
    goal=geometry(np.linspace(float(mid.lat.min())+.065,float(mid.lat.max())-.062,4),
                   np.linspace(float(mid.lon.min())+.061,float(mid.lon.max())-.064,5),
                   "approved new physical final target",d.time.values)
    resource,target=(NATURAL_PORT,NATURAL_TARGET) if method==MEAN else (ORDINARY_PORT,ORDINARY_TARGET)
    params={"target_grid":mid,resource:table,target:goal,"observation_crs":"EPSG:4326"}
    c=AlgorithmContext((EcoDataBundle(d),),VAR,"continuous",tuple(mid.lat.values),tuple(mid.lon.values),
                      parameters=params,model_constraints={"unit":"K"})
    return c,d,mid,goal,table,resource,target,("A",method,["source:0"],{}),           ("B",NATURAL if method==MEAN else ORDINARY,["A"],{})


def independent_expected(prior,grid,table,algorithm):
    f=prior[VAR]
    donor=f.interp(lat=xr.DataArray(table.latitude.values,dims="sites"),lon=xr.DataArray(table.longitude.values,dims="sites"))
    pure=table.value.to_numpy()-donor.values
    yy,xx=np.meshgrid(grid.lat.values,grid.lon.values,indexing="ij")
    crs=CRS.from_proj4(f"+proj=aeqd +lat_0={yy.mean()} +lon_0={xx.mean()} +datum=WGS84 +units=m")
    tf=Transformer.from_crs("EPSG:4326",crs,always_xy=True)
    p,q=tf.transform(table.longitude.values,table.latitude.values)
    x,y=tf.transform(xx.ravel(),yy.ravel())
    if algorithm==NATURAL:
        out=interpolate_to_points(np.c_[p,q],pure,np.c_[x,y],interp_type="natural_neighbor")
    else:
        kernel=OrdinaryKriging(p,q,pure,variogram_model="linear",pseudo_inv=True)
        out,_=kernel.execute("points",x,y)
    return np.asarray(out).reshape(xx.shape)


@pytest.mark.parametrize("method",[MEAN,NEAR])
@pytest.mark.parametrize("phase",[0,1])
def test_real_measured_surface_residual_uses_upstream_predictions_after_patch(method,phase):
    c,d,mid,g,obs,role,target,a,b=fixture(method,phase)
    aa=run(c,graph(a)).data.dataset
    actual=run(c,graph(a,b))
    o=actual.data.dataset
    phi=backend_report(actual,b[1])
    assert phi["verified_independent_measured_residual_parent"]==method and phi["parent_numeric_values_used"]
    assert o[VAR].attrs["source_role"]=="model_estimate"
    assert o[VAR].attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
    tag="metpy" if method==MEAN else "ordinary"
    np.testing.assert_allclose(o[tag+"_live_background"],aa[VAR].interp(lat=g.lat,lon=g.lon),atol=1e-10,rtol=0)
    oracle=independent_expected(aa,g,obs,b[1])
    np.testing.assert_allclose(o[tag+"_measured_residual"],oracle,atol=1e-10,rtol=0)
    np.testing.assert_allclose(o[VAR],o[tag+"_live_background"]+oracle,atol=1e-10,rtol=0)
    assert np.isfinite(o[VAR]).all() and o.time.values==d.time.values
    if method==NEAR:
        assert not phi["total_uncertainty_estimated"] and not "kriging_variance" in o
        assert "not total model uncertainty" in o.ordinary_residual_variance.attrs["variance_scope"]
    moved=d.copy(deep=True);moved[VAR].values[1:4,3:7]+=1.48
    one=run(replace(c,sources=(EcoDataBundle(moved),)),graph(a,b)).data.dataset
    obs2=obs.copy(deep=True);obs2.loc[4:8,"value"]+=.96
    two=run(replace(c,parameters={**c.parameters,role:obs2}),graph(a,b)).data.dataset
    gap=float(abs(o[VAR]-one[VAR]).max()); independent=float(abs(o[VAR]-two[VAR]).max())
    assert gap>.06 and independent>.26
    netcdf(o,VAR)
    with xr.open_dataset(BytesIO(artifact(o,"validated-registered-actual-measured-residual.nc",VAR)[0][1])) as fresh:
        np.testing.assert_array_equal(fresh[tag+"_live_background"],o[tag+"_live_background"])
        np.testing.assert_array_equal(fresh[tag+"_measured_residual"],o[tag+"_measured_residual"])
    print("STATION50V2 "+json.dumps(dict(method=method,A_only=gap,B_only=independent,case=phase,NC=True,
         units="K",clock=str(o.time.values),oracle_error=float(abs(o[tag+"_measured_residual"].values-oracle).max()))))


@pytest.mark.parametrize("method",[MEAN,NEAR])
@pytest.mark.parametrize("phase",[0,1])
def test_old_plain_station_geometry_remains_nonnumeric_even_with_equal_physical_quantity(method,phase):
    c,d,mid,g,obs,role,target,a,b=fixture(method,phase)
    nn=lambda ctx:run(ctx,graph(a,b)).data.dataset
    # Both legacy algorithms have proper actual measured observations; the
    # old default must still ignore A's numbers rather than force a fit.
    legacy=replace(c,observations=obs,parameters={k:v for k,v in c.parameters.items() if k not in {role,target}})
    z=nn(legacy)
    changed=d.copy(deep=True);changed[VAR].values[1:4,3:7]+=1.48
    current=nn(replace(legacy,sources=(EcoDataBundle(changed),)))
    x=obs.copy(deep=True);x.loc[4:8,"value"]+=.96
    b_only=nn(replace(legacy,observations=x))
    b_delta=float(abs(b_only[VAR]-z[VAR]).max(skipna=True))
    np.testing.assert_array_equal(z[VAR].values,current[VAR].values)
    assert b_delta>.1
    print("BEFORE-STATION50V2 "+json.dumps(dict(method=method,case=phase,old_A_delta=0.0,old_B_delta=b_delta)))


@pytest.mark.parametrize("method",[MEAN,NEAR])
@pytest.mark.parametrize("fault,problem",[("source","independent from all A originals"),("time","must match actual variable"),
  ("unit","must match actual variable"),("protected","protected stations"),("false-station","measured provenance"),
  ("partial","complete regular|distinct actual in-domain|actual live model centre values|actual finite surface model-centre"),
  ("geometry","without extrapolation"),("pseudo-level","original measured surface stations"),("detached","live background")])
def test_measured_surface_routes_do_not_bypass_station_and_native_model_guards(method,fault,problem):
    c,d,mid,g,obs,role,target,a,b=fixture(method)
    p=dict(c.parameters)
    obs=obs.copy(deep=True)
    if fault=="source":obs.attrs["source_id"]=d.attrs["source_id"]
    if fault=="time":obs.time+=pd.Timedelta(minutes=13)
    if fault=="unit":obs.unit="celsius"
    if fault=="protected":obs["partition"]="train";obs.loc[5,"partition"]="acceptance"
    if fault=="false-station":obs.attrs["source_role"]="model_estimate"
    if fault=="partial":
        if method==MEAN:p["target_grid"]=mid.assign_coords(lat=mid.lat.values+.005)
        else:c=replace(c,target_lat=tuple(mid.lat.values-.14))
    if fault=="geometry":p[target]=g.assign_coords(lat=g.lat.values-.25)
    if fault=="pseudo-level":obs["pressure"]=975.;obs["pressure_unit"]="hPa"
    p[role]=obs
    c=replace(c,parameters=p)
    if fault=="detached":
        p0=run(c,graph(a)).data.dataset
        with pytest.raises(ValueError,match=problem):
            run(replace(c,sources=(EcoDataBundle(p0),)),graph(("B",b[1],["source:0"],{})))
    else:
        with pytest.raises(ValueError,match=problem):run(c,graph(a,b))


def test_ordinary_residual_refuses_registered_total_uncertainty_claim():
    c,_,_,_,_,_,_,a,b=fixture(NEAR)
    with pytest.raises(ValueError,match="local residual variance, not total uncertainty"):
        run(replace(c,parameters={**c.parameters,"require_uncertainty":True}),graph(a,b))
