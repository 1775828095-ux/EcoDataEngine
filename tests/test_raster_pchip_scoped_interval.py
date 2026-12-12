"""A single known UTC interval can be interpolated; multiple cannot be collapsed."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import PchipInterpolator
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as

L=np.linspace(30.,32.,6)
X=np.linspace(110.,112.,6)
Y=(30.2,30.8,31.2,31.8)
C=(110.2,110.9,111.1,111.8)
VAR="t"

def hour(n=6):
    t=np.datetime64("2025-07-01T00:00","ns")+np.arange(n).astype("timedelta64[h]")
    w,u=np.indices((6,6))
    z=279.+.19*w[None]+.26*u[None]+.14*u[None]*w[None]+np.arange(n)[:,None,None]*.3
    d=xr.Dataset({VAR:(("time","lat","lon"),z,dict(units="K",physical_variable="air_temperature",
                  spatial_semantics="grid_estimate",temporal_semantics="interval_mean",data_kind="continuous")),
             "time_bounds":(("time","edges"),np.stack([t,t+np.timedelta64(1,"h")],axis=1))},
            coords=dict(time=t,lat=L,lon=X), attrs=dict(crs="EPSG:4326",time_basis="UTC",source_role="model_estimate"))
    d.time.attrs.update(timezone="UTC",bounds="time_bounds")
    d.time.encoding["units"]=d.time_bounds.encoding["units"]="hours since 2025-07-01"
    return d

def graph():
    return dict(nodes=[
         dict(id="a",algorithm="temporal.semantic",parents=["source:0"],parameters={"target_time_frequency":"6h"}),
         dict(id="b",algorithm="raster_task.pchip",parents=["a"],parameters={})],output="b")

def ctx(d):
    return AlgorithmContext((EcoDataBundle(d),),VAR,"continuous",Y,C,model_constraints={"unit":"K"})

def pipe():
    return UnifiedAlgorithmPipeline(platform_registry())

def test_one_true_aggregated_utc_interval_can_drive_pchip_and_readback():
    app=hour()
    a=graph()["nodes"][0]
    prefix=pipe().run_graph(ctx(app),dict(nodes=[a],output="a"),auto_bridge=False).data.dataset
    assert prefix.time.attrs["bounds"]=="time_bounds"
    assert prefix.time.attrs["timezone"]=="UTC"
    assert prefix.time.values[0]==app.time.values[0] # actual re-anchoring to the input convention
    result=pipe().run_graph(ctx(app),graph(),auto_bridge=False)
    assert result.report["connection"]["status"]=="QUALITY_ACCEPTED"
    out=result.data.dataset
    assert out[VAR].dims==("lat","lon") and out.time.dims==()
    assert out.time.attrs["bounds"]=="time_bounds"
    np.testing.assert_array_equal(out.time_bounds,[app.time.values[0],app.time.values[-1]+np.timedelta64(1,"h")])
    mid=app[VAR].values.mean(axis=0)
    expected=PchipInterpolator(X,PchipInterpolator(L,mid,axis=0)(Y),axis=1)(C)
    np.testing.assert_allclose(out[VAR],expected,atol=1e-9)
    altered=app.copy(deep=True)
    altered[VAR].values[1]+=1.5
    changed=pipe().run_graph(ctx(altered),graph(),auto_bridge=False).data.dataset
    np.testing.assert_allclose(changed[VAR]-out[VAR],.25,atol=1e-9)
    raw,_,_=export_dataset_as(out,"published","NetCDF",VAR)
    with xr.open_dataset(BytesIO(raw)) as recovered:
        xr.testing.assert_equal(out[VAR],recovered[VAR])
        xr.testing.assert_equal(out.time_bounds,recovered.time_bounds)
        assert recovered.time.attrs["bounds"]=="time_bounds"

def test_pchip_will_not_guess_which_of_two_intervals_or_an_unknown_clock():
    with pytest.raises(DAGError,match="Explicit single labelled raster time"):
        pipe().run_graph(ctx(hour(12)),graph(),auto_bridge=False)
    unknown=hour()
    unknown.attrs.pop("time_basis")
    unknown.time.attrs.pop("timezone")
    with pytest.raises(DAGError,match="verified UTC instant"):
        pipe().run_graph(ctx(unknown),graph(),auto_bridge=False)
