"""Actual native linear gap estimate follows into same-UTC independent GP."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact

T=np.datetime64("2025-10-13T12:30:00","ns")
V="x"; UNIT="ug m-3"; PN="mass_concentration_of_pm2p5_ambient_aerosol_in_air"
A=dict(id="recover",algorithm="reconstruction.grid_gap_linear",parents=["source:0"],parameters={"grid_gap_recovery":True})
B=dict(id="gp",algorithm="fusion.gp_residual",parents=["recover"],parameters={})
P=UnifiedAlgorithmPipeline(platform_registry())

def fixture():
    y=30+np.arange(7)*.04;x=110+np.arange(7)*.04
    j,k=np.indices((7,7))
    signal=10.1+.18*j+.16*k+.018*j*k
    signal[4,4]=np.nan
    d=xr.Dataset({V:(("time","lat","lon"),signal[None,:,:],
      dict(units=UNIT,physical_variable=PN,physical_definition="near ground same-instant PM2.5 concentration",
           spatial_semantics="grid_estimate",temporal_semantics="instantaneous",time_basis="UTC"))},
      coords=dict(time=[T],lat=y,lon=x),
      attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="independent-single-instant-PM-model",source_role="model_estimate"))
    d.time.attrs.update(timezone="UTC")
    obs=pd.DataFrame(dict(latitude=[30.028,30.043,30.064,30.075,30.129,30.117],
                          longitude=[110.037,110.068,110.055,110.095,110.113,110.138],
                          value=[10.64,10.95,10.77,10.97,11.44,11.69],time=pd.Timestamp(T),
                          unit=UNIT,variable=PN,split="train",qc_flag="VALID",
                          station_id=[f"independent-station-{j}" for j in range(6)]))
    obs.attrs.update(crs="EPSG:4326",time_basis="UTC",temporal_semantics="instantaneous",source_role="measured",
                     source_id="measured-only-current-independent-network")
    c=AlgorithmContext((EcoDataBundle(d),),V,"continuous",tuple(y),tuple(x),observations=obs,
        model_constraints={"unit":UNIT},parameters=dict(gp_length_scale_m=7800.,gp_signal_std=.7,gp_noise_std=.22,observation_crs="EPSG:4326"))
    return c,d,obs

def run(ctx,*nodes):
    return P.run_graph(ctx,dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,
        allow_method_replanning=False).data.dataset

def positive():
    c,d,obs=fixture()
    recovered=run(c,A)
    o=run(c,A,B)
    np.testing.assert_array_equal(recovered.x.values[0][np.isfinite(d.x.values[0])],d.x.values[0][np.isfinite(d.x.values[0])])
    np.testing.assert_allclose(o.background_value,recovered.x.values[0],atol=1e-12,rtol=0)
    np.testing.assert_allclose(o.x,o.background_value+o.residual_correction,atol=1e-12,rtol=0)
    ca=d.copy(deep=True)
    ca.x.values[0,[3,4,4,5],[4,3,5,4]]+=.81
    ma=run(replace(c,sources=(EcoDataBundle(ca),)),A,B)
    ob=obs.copy(deep=True);ob.loc[0,"value"]+=.54
    mb=run(replace(c,observations=ob),A,B)
    max_x,max_y=float(abs(o.x-ma.x).max()),float(abs(o.x-mb.x).max())
    assert abs(ma.x.values[4,4]-o.x.values[4,4])>.50
    assert max_x>.5 and max_y>.12
    f,_=artifact(o,"batch033-original-real-linear-to-gp.nc",V)
    with xr.open_dataset(BytesIO(f[1])) as r:
        np.testing.assert_array_equal(r.x,o.x);assert r.time.ndim==0 and r.time.values==T
    return o,max_x,max_y

def test_linear_actual_numeric():
    positive()

@pytest.mark.parametrize("alter,match",[
    ("edge","not boundary extrapolation"),("complete","actual interior recovery"),
    ("epoch","same explicitly verified observation time"),("identity","separately identified measured"),
    ("unknown","one verified instantaneous UTC raster"),("interval","not an interval or layer"),
    ("areal","interior model recovery receipt"),("legacy-import","A finite single 2D background"),
])
def test_fail_closed_repair_source(alter,match):
    c,d,obs=fixture()
    if alter=="edge": d.x.values[0,0,0]=np.nan
    elif alter=="complete": d.x.values[0,4,4]=12.
    elif alter=="epoch":c=replace(c,observations=obs.assign(time=obs.time+pd.Timedelta(minutes=14)))
    elif alter=="identity":d.attrs["source_id"]=obs.attrs["source_id"]
    elif alter=="unknown":d.time.attrs.update(timezone="local")
    elif alter=="interval":
        d.x.attrs["temporal_semantics"]="interval_mean"
        d["time_bnds"]=(("time","bounds"),[[T,T+np.timedelta64(1,"h")]])
        d.time.attrs.update(bounds="time_bnds")
    elif alter=="areal":d.x.attrs["spatial_semantics"]="cell_mean"
    elif alter=="legacy-import":
        fake=run(c,A).assign_attrs(algorithm_id=A["algorithm"])
        c=replace(c,sources=(EcoDataBundle(fake),))
        b=dict(B,parents=["source:0"])
        with pytest.raises(ValueError,match=match):run(c,b)
        return
    with pytest.raises(ValueError,match=match):run(replace(c,sources=(EcoDataBundle(d),)),A,B)
