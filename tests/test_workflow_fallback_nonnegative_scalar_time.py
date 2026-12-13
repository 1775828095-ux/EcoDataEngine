"""One known UTC interval needs identical pollution projection permission in scalar or singleton form."""
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact

PM="pm25"
T=np.datetime64("2024-11-30T15:00","ns")
END=T+np.timedelta64(1,"h")
R="fusion.series_missing_fallback"
Q="raster_task.nonnegative"
UNIT="ug m-3"
LAT=(30.24,30.48)
LON=(108.1,108.31,108.52)
GRAPH=dict(nodes=[dict(id="a",algorithm=R,parents=["source:0","source:1"],parameters={"primary_index":0}),
                  dict(id="b",algorithm=Q,parents=["a"],parameters={})],output="b")

def source(values,identity,scalar):
    ds=xr.Dataset({PM:(("time","lat","lon"),np.asarray(values,dtype=float)[None,:,:],
        dict(units=UNIT,physical_variable="mass_concentration_of_pm2p5_ambient_aerosol_in_air",
             physical_definition="modeled hourly mean PM2.5 concentration at grid centres",
             temporal_semantics="interval_mean",spatial_semantics="point_estimate",time_basis="UTC")),
        "time_bounds":(("time","bounds"),[[T,END]])},
        coords={"time":[T],"lat":list(LAT),"lon":list(LON)},attrs=dict(crs="EPSG:4326",
            source_id=identity,time_basis="UTC",source_role="model_estimate"))
    ds.time.attrs.update(bounds="time_bounds",time_basis="UTC")
    ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="hours since 2001-01-01"
    return ds.isel(time=0,drop=False) if scalar else ds


def ctx(scalar, authorized):
    a=source([[.15,-.22,1.8],[.67,np.nan,2.75]],"model-series-first",scalar)
    b=source([[.51,.39,1.4],[.45,-.31,2.39]],"independent-modeled-concentration-service",scalar)
    return AlgorithmContext((EcoDataBundle(a),EcoDataBundle(b)),PM,"continuous",
        target_lat=LAT,target_lon=LON,model_constraints=dict(unit=UNIT,nonnegative=authorized))


@pytest.mark.parametrize("scalar", [False,True])
def test_true_interval_projection_preserves_bounds_after_real_fallback(scalar):
    c=ctx(scalar,True)
    product=UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,GRAPH,auto_bridge=False).data.dataset
    assert product.attrs["source_role"]=="model_estimate" and product.time.values==T
    (_,blob),_=artifact(product,"hourly-pm.nc",PM)
    with xr.open_dataset(BytesIO(blob)) as r:
        np.testing.assert_array_equal(r.time_bounds,[T,END])
        np.testing.assert_array_equal(r[PM],[[.15,0.,1.8],[.67,0.,2.75]])


@pytest.mark.parametrize("scalar", [False,True])
def test_a_time_axis_or_scalar_cannot_bypass_physical_nonnegative_constraint(scalar):
    with pytest.raises(ValueError,match="explicitly nonnegative physical quantity"):
        execute_field_graph(GRAPH,platform_registry(),ctx(scalar,False))
