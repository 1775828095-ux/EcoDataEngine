"""Actual direct 2D Universal→GP with independent measured stations on the original UTC instant."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry

V="pm25"
T=np.datetime64("2025-03-26T13:08:00")
G="fusion.gp_residual"

def node(name,algorithm,parents):return dict(id=name,algorithm=algorithm,parents=parents,parameters={})

def run(c,*nodes):
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,
        dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False)

def make():
    ds=xr.Dataset({V:(("lat","lon"),np.ones((6,6))*9.)},
             coords=dict(lat=30.+np.arange(6)*.08,lon=110.+np.arange(6)*.08,time=T),
             attrs=dict(source_id="geometry-only",crs="EPSG:4326",time_basis="UTC"))
    ds[V].attrs.update(units="ug m-3",physical_variable="pm25",temporal_semantics="instantaneous")
    ys=[30.055,30.061,30.079,30.102,30.15,30.18]
    xs=[110.057,110.08,110.114,110.067,110.092,110.161]
    b=pd.DataFrame(dict(latitude=ys,longitude=xs,value=[8.9,9.3,9.6,10.,10.5,11.],
       station_id=[f"only-GP-gauge-{i}" for i in range(6)],unit="ug m-3",variable="pm25",
       split="train",qc_flag="VALID",time=[pd.Timestamp(T)]*6))
    b.attrs.update(source_role="measured",crs="EPSG:4326",time_basis="UTC",temporal_semantics="instantaneous")
    config=dict(observation_crs="EPSG:4326",gp_length_scale_m=10500.,gp_signal_std=.9,gp_noise_std=.23)
    c=AlgorithmContext((EcoDataBundle(ds),),V,"continuous",tuple(ds.lat),tuple(ds.lon),
        observations=b,model_constraints=dict(unit="ug m-3"),parameters=config)
    return c,ds,b


U="station.pykrige_universal"
A=node("universal",U,["source:0"])
B=node("gp",G,["universal"])
RESOURCE="gp_universal_observations"

def setup():
    c,ds,b=make()
    ys,xs=ds.lat.values[::2],ds.lon.values[::2]
    yy,xx=np.meshgrid(ys,xs,indexing="ij")
    y=yy.ravel()+.009;x=xx.ravel()+.007
    vals=8.1+.25*(y-30)*10+.31*(x-110)*10+.07*np.sin((y-30)*25+.3)
    a=pd.DataFrame(dict(station_id=[f"only-universal-fit-{i}" for i in range(len(y))],
        latitude=y,longitude=x,value=vals,time=[pd.Timestamp(T)]*len(y),split="train",
        unit=ds[V].attrs["units"],variable=ds[V].attrs["physical_variable"],qc_flag="VALID"))
    a.attrs.update(b.attrs)
    a.attrs.update(source_id="genuine-universal-fit-observation-cohort")
    b=b.copy(deep=True)
    b.attrs.update(source_id="genuine-gp-fit-disjoint-observation-cohort")
    c=replace(c,target_lat=tuple(ds.lat.values),target_lon=tuple(ds.lon.values),observations=a)
    return c,b

def bind(c,rows):
    return replace(c,parameters={**c.parameters,RESOURCE:rows})

def test_route():
    c,b=setup()
    bg=run(c,A).data.dataset
    assert bg.time.values==T and bg[V].attrs["source_role"]=="model_estimate"
    out=run(bind(c,b),A,B).data.dataset
    a=c.observations.copy(deep=True);a.loc[7,"value"]+=.61
    delta_a=run(bind(replace(c,observations=a),b),A,B).data.dataset
    changed=b.copy(deep=True);changed.loc[0,"value"]+=.53
    delta_b=run(bind(c,changed),A,B).data.dataset
    da,db=float(abs(out[V]-delta_a[V]).max()),float(abs(out[V]-delta_b[V]).max())
    assert da>.15 and db>.12
    np.testing.assert_allclose(out.background_value,bg[V],rtol=0,atol=1e-12)
    _,payload=artifact(out,"genuine-universal-dedicated-gp-cohort.nc",V)[0]
    with xr.open_dataset(BytesIO(payload)) as rd:
        np.testing.assert_array_equal(rd[V],out[V]);assert rd.time.values==T
        res=dict(case=45,registered_n=rd[V].size,time=str(rd.time.values),A_only_moves_B=da,
                 independent_B_only_moves_B=db,sha=sha256(rd[V].values.tobytes()).hexdigest())
    linked=b.copy(deep=True);linked.loc[0,"station_id"]=c.observations.iloc[0].station_id
    colloc=b.copy(deep=True);colloc.loc[0,["latitude","longitude"]]=c.observations.iloc[0][["latitude","longitude"]]
    already=b.copy(deep=True);already.attrs["source_id"]=c.observations.attrs["source_id"]
    wrong=b.assign(time=b.time+pd.Timedelta(minutes=7))
    holdout=b.assign(split="holdout")
    for t,expected in [(c,"separate measured cohort"),(bind(c,linked),"IDs and locations must be disjoint"),
        (bind(c,colloc),"IDs and locations must be disjoint"),(bind(c,already),"IDs and locations must be disjoint"),
        (bind(c,wrong),"exact measured epoch"),(bind(c,holdout),"retained split=train"),
        (bind(c,b.assign(pressure=875.,pressure_unit="hPa")),"unverified heights or pressure measurements")]:
        try:run(t,A,B)
        except ValueError as exc: assert expected in str(exc),(expected,str(exc))
        else:raise AssertionError("Unsafe route: "+expected)
    injected=replace(bind(c,b),sources=(EcoDataBundle(bg),))
    try:run(injected,dict(B,parents=["source:0"]))
    except ValueError as exc:assert "actual verified Universal" in str(exc),str(exc)
    else:raise AssertionError("User-supplied file attested its own lineage")
    assert res["registered_n"]==36

