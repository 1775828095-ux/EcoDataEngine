"""Live scalar residual station role cannot shrink to an unrelated or same GP cohort."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.workflow_station_ports import checked_observation_parent
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch033_live_linear_gp import fixture, run, T, V, UNIT, PN

A=dict(id="a",algorithm="fusion.residual",parents=["source:0","source:1"],parameters=dict(outside_hull="nearest"))
B=dict(id="b",algorithm="fusion.gp_residual",parents=["a"],parameters={})

def make_parent(frame):
    a=xr.Dataset.from_dataframe(frame.rename_axis("actual_station_rows"))
    return EcoDataBundle(checked_observation_parent(a.assign_attrs(frame.attrs),field_metadata={}))

def arrange():
    c,original,obs_b=fixture()
    d=original.isel(time=0).copy(deep=True);d.x.values[4,4]=11.54
    sy=np.array([30.005,30.008,30.232,30.234,30.153,30.094])
    sx=np.array([110.005,110.233,110.008,110.236,110.154,110.102])
    real=d.x.interp(lat=xr.DataArray(sy,dims="gauge"),lon=xr.DataArray(sx,dims="gauge")).values
    a=pd.DataFrame(dict(latitude=sy,longitude=sx,value=real+.085*np.arange(len(sy)),
                        time=pd.Timestamp(T),unit=UNIT,variable=PN,split="train",qc_flag="VALID",
                        station_id=[f"actual-residual-site-A-{j}" for j in range(len(sy))]))
    a.attrs.update(obs_b.attrs,source_id="independent first residual fit cohort")
    return replace(c,sources=(EcoDataBundle(d),make_parent(a))),a,obs_b

def test_live_residual_independent_second_station_fit_and_numeric_readback():
    c,aobs,bobs=arrange()
    original=run(c,A)
    out=run(c,A,B)
    np.testing.assert_allclose(out.background_value,original.x,rtol=0,atol=1e-12)
    ap=aobs.copy(deep=True);ap.loc[4,"value"]+=.69
    ca=run(replace(c,sources=(c.sources[0],make_parent(ap))),A,B)
    bp=bobs.copy(deep=True);bp.loc[0,"value"]+=.54
    cb=run(replace(c,observations=bp),A,B)
    np.testing.assert_array_equal(run(replace(c,observations=bp),A).x,original.x)
    assert float(abs(ca.x-out.x).max())>.49 and float(abs(cb.x-out.x).max())>.2
    file,_=artifact(out,"two independently fixed measured sets.nc",V)
    with xr.open_dataset(BytesIO(file[1])) as prod:
        np.testing.assert_array_equal(prod.x,out.x);assert prod.time.values==T

@pytest.mark.parametrize("kind,msg",[
    ("source","must be disjoint"),("id","must be disjoint"),("location","must be disjoint"),
    ("epoch","exact verified independent observation time"),
    ("unverified","exact verified independent observation time"),
    ("pending_primary","live, verified residual fitting lineage"),("protected","independent verified measured training table"),
    ("model","independent verified measured training table"),
    ("crs","CRS must match"),
])
def test_no_reuse_arbitrary_contract(kind,msg):
    c,a,x=arrange()
    if kind=="source": x.attrs["source_id"]=a.attrs["source_id"]
    if kind=="id": x.loc[0,"station_id"]=a.loc[4,"station_id"]
    if kind=="location": x.loc[0,["latitude","longitude"]]=a.loc[4,["latitude","longitude"]]
    if kind=="epoch":x["time"]+=pd.Timedelta(minutes=13)
    if kind=="unverified": x.attrs["time_basis"]="local unknown"
    if kind=="protected": x.attrs["split"]="holdout"
    if kind=="model": x.attrs["source_role"]="model_estimate"
    if kind=="crs": x.attrs["crs"]="EPSG:4269"
    if kind=="pending_primary":
        exported=run(c,A)
        with pytest.raises(ValueError,match=msg):
            run(replace(c,sources=(EcoDataBundle(exported),)),dict(B,parents=["source:0"]))
        return
    with pytest.raises(ValueError,match=msg):run(replace(c,observations=x),A,B)
