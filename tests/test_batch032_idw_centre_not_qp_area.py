"""Real IDW gives estimates at centres, not the coarse-area observations QP conserves."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as

V="temperature";T=np.datetime64("2024-03-14T09:00","ns")
A=dict(id="station_idw",algorithm="fusion.idw",parents=["source:0"],parameters={})
B=dict(id="area",algorithm="downscale.qp",parents=["station_idw"],parameters={})

def source():
    lat=tuple(np.linspace(31.,32.2,6));lon=tuple(np.linspace(-105.,-103.8,6))
    yy,xx=np.meshgrid(lat,lon,indexing='ij')
    d=xr.Dataset({V:(('lat','lon'),282.+.6*yy+.42*xx,dict(units="K",physical_variable=V,
       spatial_semantics="cell_mean",temporal_semantics="instantaneous",data_kind="continuous"))},
       coords=dict(lat=list(lat),lon=list(lon),time=xr.DataArray(T,attrs={"timezone":"UTC"})),
       attrs=dict(crs="EPSG:4326",source_id="known-geometry",source_role="simulation",time_basis="UTC"))
    l=np.linspace(31.12,32.08,4);x=np.linspace(-104.88,-103.92,4)
    ly,lx=np.meshgrid(l,x,indexing='ij')
    o=pd.DataFrame(dict(latitude=ly.ravel(),longitude=lx.ravel(),
        value=(282.+.6*ly+.42*lx+np.sin(ly+lx)).ravel(),unit="K",variable=V,
        time=pd.Timestamp(T),split="train",qc_flag="VALID",station_id=[f"surveyed-{i}" for i in range(16)]))
    o.attrs.update(source_role="measured",source_id="actual-independent-station-network",crs="EPSG:4326",
                   time_basis="UTC",temporal_semantics="instantaneous")
    c=AlgorithmContext((EcoDataBundle(d),),V,"continuous",lat,lon,observations=o,
                       parameters={"observation_crs":"EPSG:4326"},model_constraints={"unit":"K"})
    return c

def execute(c,*ns):
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,dict(nodes=list(ns),output=ns[-1]['id']),
      auto_bridge=False,allow_method_replanning=False).data.dataset

def test_actual_instants_from_idw_are_refused_as_qp_area_even_after_netcdf():
    c=source()
    actual=execute(c,A)
    assert np.isfinite(actual[V]).all() and actual.time.values==T
    assert actual[V].attrs["spatial_semantics"]=="grid_estimate" and actual.attrs["fusion_method"].casefold()=="idw"
    try:
        execute(c,A,B)
    except Exception as e:
        assert "actual areal coarse values" in str(e)
    else:
        pytest.fail("live IDW centre estimates misrepresented as conserved area")
    raw,_,_=export_dataset_as(actual,"native_idw_centres_are_not_areal","NetCDF",V)
    with xr.open_dataset(BytesIO(raw)) as decoded:
        old=decoded.load(); xr.testing.assert_equal(old[V],actual[V])
    lat=tuple((old.lat.values[:,None]+np.array([-.06,.06])).ravel())
    lon=tuple((old.lon.values[:,None]+np.array([-.06,.06])).ravel())
    with pytest.raises(DAGError,match="actual areal coarse values"):
        execute(replace(c,sources=(EcoDataBundle(old),),target_lat=lat,target_lon=lon),dict(B,parents=["source:0"]))
