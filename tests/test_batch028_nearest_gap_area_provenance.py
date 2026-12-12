"""Nearest native raster gap estimates do not acquire an areal observation."""
from dataclasses import replace
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.raster_reconstruction_task import grid_edges, overlap_weights
from ecodata.core.schemas import EcoDataBundle
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

@pytest.mark.parametrize("support",["cell_mean","flux"])
def test_actual_nearest_repairs_do_not_claim_true_measured_area(support):
    t=np.datetime64("2025-09-15T01:00:00","ns")
    bounds=[t,t+np.timedelta64(1,"h")]
    y=32.2+np.arange(6)*.2
    x=111.2+np.arange(6)*.2
    fy,fx=np.indices((6,6))
    unit, physical = ("K", "air_temperature") if support=="cell_mean" else ("W m-2", "surface_upwelling_longwave_flux_in_air")
    attr=dict(units=unit,spatial_semantics=support,data_kind="continuous",
              physical_variable=physical,temporal_semantics="interval_mean")
    real=xr.Dataset({"temperature":(("time","lat","lon"),(283.+.13*fy+.6*fx)[None],attr),
                     "time_bounds":(("time","edge"),[bounds])},
        coords=dict(lat=y,lon=x,time=[t]),attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="actual-fine-footprints"))
    real.time.attrs["bounds"]="time_bounds"
    coarse=xr.Dataset({"temperature":(("lat","lon"),np.arange(9).reshape(3,3)*.15+286.,attr),
                       "time_bounds":(("edge",),bounds)},
        coords=dict(lat=y.reshape(3,2).mean(axis=1),lon=x.reshape(3,2).mean(axis=1),time=t),
        attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="independent-true-coarse-observation"))
    coarse.time.attrs["bounds"]="time_bounds"
    for z, width in ((real,.2),(coarse,.4)):
        for axis in ("lat","lon"):
            z[axis+"_bounds"]=((axis,"edge"),z[axis].values[:,None]+np.array([-.5,.5])*width)
            z[axis].attrs["bounds"]=axis+"_bounds"
    raw=real.copy(deep=True)
    raw.temperature.values[0,3,3]=np.nan
    c=AlgorithmContext((EcoDataBundle(raw),),"temperature","continuous",tuple(y),tuple(x),
        parameters={"coarse_reference":coarse},model_constraints={"unit":unit})
    a=dict(id="A",algorithm="reconstruction.grid_gap_nearest",parents=["source:0"],parameters={"grid_gap_recovery":True})
    b=dict(id="B",algorithm="raster_task.coarse_consistency",parents=["A"],parameters={})
    p=UnifiedAlgorithmPipeline(platform_registry())
    def run(ctx,*g):
        return p.run_graph(ctx,dict(nodes=list(g),output=g[-1]["id"]),
                            auto_bridge=False,allow_method_replanning=False).data.dataset
    out=run(c,a)
    assert out.temperature.attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
    assert out.temperature.attrs["spatial_semantics"]==support
    assert out.grid_gap_recovered.sum().item()==1
    np.testing.assert_array_equal(out.temperature.values[np.isfinite(raw.temperature)],raw.temperature.values[np.isfinite(raw.temperature)])
    with pytest.raises(DAGError,match="verified areal support"):
        run(c,a,b)
    b0=dict(b,parents=["source:0"])
    actual=run(replace(c,sources=(EcoDataBundle(real),)),b0)
    ay=overlap_weights(grid_edges(real,"lat"),grid_edges(coarse,"lat"),latitude=True)
    ax=overlap_weights(grid_edges(real,"lon"),grid_edges(coarse,"lon"))
    np.testing.assert_allclose(ay @ actual.temperature.values @ ax.T,coarse.temperature,atol=1e-8)
    assert np.isfinite(actual.temperature).all()
