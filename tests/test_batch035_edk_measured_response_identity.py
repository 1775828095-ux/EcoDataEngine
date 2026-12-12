"""A prepared EDK drift covariate is allowed separate units; its response is not."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact

V="precipitation"
B="fusion.kriging_edk"

def inputs():
    y=np.linspace(29.95,30.75,6);x=np.linspace(109.95,110.75,6)
    yy,xx=np.meshgrid(y,x,indexing="ij")
    topo=170.+41.*(yy-y[0])+30.*(xx-x[0])+11.*np.sin(6.*(xx-x[0])+.25*(yy-y[0]))
    epoch=np.datetime64("2024-04-06")
    clock=np.asarray([epoch,epoch+np.timedelta64(1,"D")])
    model=xr.Dataset({V:(("lat","lon"),.09*topo-8.5,
                dict(units="mm",physical_variable="precipitation_amount",data_kind="continuous",
                     temporal_semantics="interval_total",spatial_semantics="grid_estimate")),
              "time_bounds":(("edge",),clock)},coords=dict(lat=y,lon=x,time=epoch),
              attrs=dict(crs="EPSG:4326",source_id="current-native-surface-rain-model",time_basis="UTC"))
    model.time.attrs.update(bounds="time_bounds",time_basis="UTC")
    drift=xr.Dataset({"elevation":(("lat","lon"),topo,dict(units="m",physical_variable="surface_altitude"))},
        coords=dict(lat=y,lon=x),attrs=dict(crs="EPSG:4326",source_id="independently-surveyed-topography"))
    take=np.ix_([0,2,4,5],[0,2,4,5])
    obs=pd.DataFrame(dict(station_id=[f"daily-precip-original-station-{i}" for i in range(16)],
        latitude=yy[take].ravel(),longitude=xx[take].ravel(),time=pd.Timestamp(epoch),
        value=(.1*topo-8.1)[take].ravel()+.07*np.sin(np.arange(16)),unit="mm",variable="precipitation_amount",
        split="train",qc_flag="VALID",source_role="measured"))
    obs.attrs.update(source_id="ground-precipitation-gauges-distinct-from-relief",time_basis="UTC",
          source_role="measured",crs="EPSG:4326")
    return AlgorithmContext((EcoDataBundle(model),),V,"continuous",tuple(y),tuple(x),
         observations=obs,auxiliaries=(drift,),parameters=dict(observation_crs="EPSG:4326"))

def execute(context):
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(context,
        dict(nodes=[dict(id="A",algorithm=B,parents=["source:0"],parameters={})],output="A"),
        auto_bridge=False,allow_method_replanning=False).data.dataset

def test_independent_elevation_metres_can_predict_measured_rainfall_mm(tmp_path):
    p=inputs()
    out=execute(p)
    shifted=p.observations.copy(deep=True);shifted["value"]+=1.1
    adjusted=execute(replace(p,observations=shifted))
    np.testing.assert_allclose(adjusted[V]-out[V],1.1,rtol=0,atol=2e-8)
    assert out[V].attrs["units"]=="mm" and p.auxiliaries[0].elevation.attrs["units"]=="m"
    saved,_=artifact(out, "independent-EDK-rainfall-and-relief.nc", V)
    with xr.open_dataset(BytesIO(saved[1])) as nc:
        np.testing.assert_array_equal(nc[V],out[V])
        assert nc[V].attrs["units"]=="mm"
    held=p.observations.iloc[:1].assign(unit="K",variable="air_temperature",split="final_test",value=293.)
    with_hold=pd.concat([p.observations,held],ignore_index=True)
    np.testing.assert_array_equal(execute(replace(p,observations=with_hold))[V],out[V])

@pytest.mark.parametrize("updates,clue",[
    (dict(variable="air_temperature",unit="K"),"response quantity"),
    (dict(variable="air_temperature"),"response quantity"),
    (dict(unit="K"),"response unit"),
    (dict(unit="m"),"response unit"),
])
def test_edk_cannot_publish_explicit_incompatible_station_response_under_rainfall(updates,clue):
    q=inputs()
    with pytest.raises(ValueError,match=clue):
        execute(replace(q,observations=q.observations.assign(**updates)))
