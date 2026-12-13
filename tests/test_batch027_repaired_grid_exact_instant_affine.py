"""Only an executed bounded gap repair admits a true same-time affine plane."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle


def test_real_gap_and_independent_station_calibration_consume_both_numeric_inputs():
    lat=30.2 + np.arange(7)*.15
    lon=110.2 + np.arange(7)*.15
    t=np.datetime64("2025-09-15T01:00:00","ns")
    y,x=np.indices((7,7))
    field=282.+2.*y+.5*x+.06*x*y+.2*np.sin(y+x)
    raw=xr.Dataset({"temperature":(("time","lat","lon"),field[None].copy(),
        dict(units="K",data_kind="continuous",physical_variable="air_temperature",
             spatial_semantics="point_estimate",temporal_semantics="instantaneous"))},
        coords=dict(time=[t],lat=lat,lon=lon),
        attrs=dict(source_id="actual-native-forecast",source_role="model_estimate",time_basis="UTC",crs="EPSG:4326"))
    raw.temperature.values[0,3,3]=np.nan
    yi,xi=[1,1,1,3,3,3,5,5,5],[1,3,5,1,3,5,1,3,5]
    obs=pd.DataFrame(dict(latitude=lat[yi],longitude=lon[xi],value=1.08*field[yi,xi]-20.+.1*np.cos(np.arange(9)),
        time=[pd.Timestamp(t)]*9,unit=["K"]*9,variable=["air_temperature"]*9,split=["train"]*9,
        qc_flag=["VALID"]*9,station_id=[f"independent-meter-{i}" for i in range(9)]))
    obs.attrs.update(crs="EPSG:4326",source_id="independent-measurement",source_role="measured",
                     time_basis="UTC",temporal_semantics="instantaneous")
    c=AlgorithmContext((EcoDataBundle(raw),),"temperature","continuous",tuple(lat),tuple(lon),
        parameters={"calibration_observations":obs}, model_constraints={"unit":"K"})
    a=dict(id="A",algorithm="reconstruction.grid_gap_linear",parents=["source:0"],
        parameters={"grid_gap_recovery":True,"grid_gap_interior_only":True})
    b=dict(id="B",algorithm="bias.station_affine",parents=["A"],parameters={})
    pipe=UnifiedAlgorithmPipeline(platform_registry())
    def run(ctx,*g):
        return pipe.run_graph(ctx,dict(nodes=list(g),output=g[-1]["id"]),
                auto_bridge=False,allow_method_replanning=False).data.dataset
    repaired=run(c,a)
    out=run(c,a,b)
    p=repaired.temperature.values[0,yi,xi]
    slope,intercept=np.linalg.lstsq(np.column_stack([p,np.ones(9)]),obs.value,rcond=None)[0]
    np.testing.assert_allclose(out.temperature.values,repaired.temperature.values[0]*slope+intercept,atol=1e-10)
    assert out.time.dims==() and out.time.values==t and out.grid_gap_recovered.sum().item()==1
    changed=raw.copy(deep=True)
    for iy,ix in ((2,3),(3,2),(4,3),(3,4)):
        changed.temperature.values[0,iy,ix]+=.8
    moved=run(replace(c,sources=(EcoDataBundle(changed),)),a,b)
    assert float((moved.temperature-out.temperature).values[3,3]) > .65
    varied=run(replace(c,parameters={"calibration_observations":obs.assign(value=obs.value+1.2)}),a,b)
    np.testing.assert_allclose(varied.temperature-out.temperature, 1.2, atol=1e-10)
    with pytest.raises(DAGError,match="times differ"):
        run(replace(c,parameters={"calibration_observations":obs.assign(time=obs.time+pd.Timedelta(hours=1))}),a,b)
    with pytest.raises(DAGError,match="Finite single 2D"):
        run(replace(c,sources=(EcoDataBundle(repaired),)),dict(b,parents=["source:0"]))
    with pytest.raises(DAGError,match="one actual UTC instantaneous raster"):
        run(replace(c,sources=(EcoDataBundle(raw.assign_attrs(source_role="measured")),)),a,b)
    area=raw.copy(deep=True)
    area.temperature.attrs["spatial_semantics"]="cell_mean"
    with pytest.raises(DAGError,match="model centre estimates"):
        run(replace(c,sources=(EcoDataBundle(area),)),a,b)
