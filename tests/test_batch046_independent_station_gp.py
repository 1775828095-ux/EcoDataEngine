"""Test previously shared fit cohorts using distinct original UTC measurements."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph, run
from test_batch024_prior_exact_spatial import backend_report
from test_batch029_universal_gp_disjoint import make,V,T

RESOURCE="gp_independent_station_observations"
METHODS=("fusion.idw","station.metpy_natural_neighbor","station.pykrige_regression")
GP="fusion.gp_residual"


def setup(method):
    c,d,_=make()
    d[V].attrs.update(spatial_semantics="grid_estimate",physical_definition="instantaneous PM2.5 model-centre target geometry")
    x=np.linspace(float(d.lon.min())-.03,float(d.lon.max())+.025,5)
    y=np.linspace(float(d.lat.min())-.03,float(d.lat.max())+.025,5)
    m,n=np.meshgrid(x,y,indexing="xy")
    ix,iy=np.indices(m.shape)
    vals=8.9+.24*ix+.33*iy+.056*ix*iy+.107*np.sin(.42*ix+.39*iy)
    A=pd.DataFrame(dict(latitude=n.ravel(),longitude=m.ravel(),value=vals.ravel(),unit="ug m-3",variable="pm25",
         station_id=[f"real-A-fit-site-{i}" for i in range(m.size)],time=pd.Timestamp(T),split="train",qc_flag="VALID",source_role="measured"))
    A.attrs.update(source_id="independent-raw-A-fitting-network",source_role="measured",time_basis="UTC",
                   crs="EPSG:4326",temporal_semantics="instantaneous")
    z1=np.linspace(float(d.lat.min())+.038,float(d.lat.max())-.036,3)
    z2=np.linspace(float(d.lon.min())+.027,float(d.lon.max())-.033,3)
    u,w=np.meshgrid(z1,z2,indexing="ij")
    u=u+.0015*np.arange(9).reshape(3,3)
    B=pd.DataFrame(dict(latitude=u.ravel(),longitude=w.ravel(),value=np.linspace(8.45,10.7,9)+.13*np.sin(np.arange(9)),
         unit="ug m-3",variable="pm25",station_id=[f"independent-original-B-fit-site-{i}" for i in range(u.size)],
         time=pd.Timestamp(T),split="train",qc_flag="VALID",source_role="measured"))
    B.attrs.update(A.attrs,source_id="another-original-B-instrument-network-not-A")
    c=replace(c,sources=(EcoDataBundle(d),),observations=A,parameters={**c.parameters,RESOURCE:B})
    if method.endswith("regression"):
        t=np.linspace(y.min()-.025,y.max()+.027,9);q=np.linspace(x.min()-.019,x.max()+.031,9)
        iy,ix=np.indices((9,9))
        aux=xr.Dataset(dict(surveyed_elevation=(("lat","lon"),95.+17*iy+21*ix+.76*ix*iy,
               dict(units="m",data_kind="continuous",physical_variable="altitude"))),
               coords=dict(lat=t,lon=q),attrs=dict(source_id="independent-static-elevation-survey",crs="EPSG:4326"))
        c=replace(c,auxiliaries=(aux,))
    return c,d,A,B,("A",method,["source:0"],{}),("B",GP,["A"],{})


def bind(c,b):
    return replace(c,parameters={**c.parameters,RESOURCE:b})


@pytest.mark.parametrize("method",METHODS)
def test_two_actual_disjoint_measured_numerical_fits(method):
    c,d,first,second,a,b=setup(method)
    result=run(c,graph(a,b));z=result.data.dataset
    assert backend_report(result,GP)["independently_measured_interpolation_parent"]==method
    assert backend_report(result,GP)["disjoint_original_surface_fit"]
    pre=run(c,graph(a)).data.dataset
    np.testing.assert_allclose(z.background_value,pre[V],rtol=0,atol=1e-10)
    np.testing.assert_allclose(z[V],z.background_value+z.residual_correction,rtol=0,atol=1e-10)
    f=first.copy(deep=True);f.loc[12,"value"]+=.72
    s=second.copy(deep=True);s.loc[4,"value"]+=.67
    p=run(replace(c,observations=f),graph(a,b)).data.dataset
    q=run(bind(c,s),graph(a,b)).data.dataset
    assert float(abs(z[V]-p[V]).max())>.05
    assert float(abs(z[V]-q[V]).max())>.10
    inert=d.copy(deep=True);inert[V].values[:]+=9.
    np.testing.assert_array_equal(run(replace(c,sources=(EcoDataBundle(inert),)),graph(a,b)).data.dataset[V],z[V])
    with xr.open_dataset(BytesIO(artifact(z,"same-real-time-separate-original-cohorts.nc",V)[0][1])) as disk:
        np.testing.assert_array_equal(disk[V],z[V]); assert disk.time.values==T


@pytest.mark.parametrize("method",METHODS)
@pytest.mark.parametrize("fault,error",[
    ("no-resource","separate original measured"),("source-copy","must be disjoint"),
    ("station-id","must be disjoint"),("site-coordinate","must be disjoint"),
    ("time","exact independent measured epoch"),("held","protected station partitions"),
    ("pressure","surface stations"),("archive","actual live surface station fit"),
])
def test_double_fit_timestamp_fake_archive_and_wrong_scope_are_not_allowed(method,fault,error):
    c,d,original,other,a,b=setup(method)
    if fault=="no-resource":
        c=replace(c,parameters={k:v for k,v in c.parameters.items() if k!=RESOURCE})
    elif fault=="source-copy":
        o=other.copy(deep=True);o.attrs["source_id"]=original.attrs["source_id"].upper()
        c=bind(c,o)
    elif fault=="station-id":
        o=other.copy(deep=True);o.loc[0,"station_id"]=original.iloc[0].station_id.upper()
        c=bind(c,o)
    elif fault=="site-coordinate":
        o=other.copy(deep=True)
        o.loc[0,["latitude","longitude"]]=original.iloc[12][["latitude","longitude"]].values
        c=bind(c,o)
    elif fault=="time":
        c=bind(c,other.assign(time=other.time+pd.Timedelta(minutes=19)))
    elif fault=="held":
        c=bind(c,other.assign(partition=["acceptance"]+["train"]*(len(other)-1)))
    elif fault=="pressure":
        c=bind(c,other.assign(pressure=875.,pressure_unit="hPa"))
    else:
        p=run(c,graph(a)).data.dataset
        c=replace(c,sources=(EcoDataBundle(p),),auxiliaries=())
        with pytest.raises(ValueError,match=error):
            run(c,graph(("B",GP,["source:0"],{})))
        return
    with pytest.raises(ValueError,match=error):
        run(c,graph(a,b))
