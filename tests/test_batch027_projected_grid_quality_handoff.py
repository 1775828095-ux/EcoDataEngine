"""Metric source axes are raster dimensions, not time/elevation slices."""
from dataclasses import replace
import numpy as np
import pytest
import xarray as xr
from pyproj import Transformer
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.fusion.alignment import reproject_fields
from test_workflow_quality_observation_evidence import example, EPOCH


def test_real_meter_grid_warps_to_independent_geographic_peer_and_qa_uses_it():
    c=example()
    v="pm25"
    peer=c.sources[1].dataset.copy(deep=True)
    stamp=EPOCH.tz_localize(None).to_datetime64()
    metric=Transformer.from_crs(4326,32650,always_xy=True)
    cx,cy=metric.transform(115.5,39.5)
    # A fixed independent test geometry avoids ambiguous boundary ties.
    y=cy+825+6900*np.arange(-15,16)
    x=cx-2975+6900*np.arange(-15,16)
    e,n=np.meshgrid(x,y)
    raw=xr.Dataset({v:(("y","x"),35+2e-4*(e-cx)+3e-4*(n-cy)+.2*np.sin(e/3100),
                       {**peer[v].attrs,"temporal_semantics":"instantaneous",
                        "spatial_semantics":"grid_estimate","source_role":"model_estimate"})},
          coords=dict(y=("y",y,{"units":"m"}),x=("x",x,{"units":"m"}),
                      time=xr.DataArray(stamp,attrs={"time_basis":"UTC","timezone":"UTC"})),
          attrs=dict(crs="EPSG:32650",spatial_x="x",spatial_y="y",time_basis="UTC",
                     source_role="model_estimate",source_id="bounded-meter-fixture"))
    peer[v].attrs.update(temporal_semantics="instantaneous",spatial_semantics="grid_estimate")
    ref,_=reproject_fields(raw,peer,(v,),"nearest")
    xm,ym=metric.transform(*np.meshgrid(peer.lon.values,peer.lat.values))
    xi=(np.abs(x[None,None,:]-xm[:,:,None])).argmin(axis=2)
    yi=(np.abs(y[None,None,:]-ym[:,:,None])).argmin(axis=2)
    expected=raw[v].values[yi,xi]
    np.testing.assert_array_equal(ref[v].values,expected)
    assert ref[v].dims==("lat","lon") and ref.time.values==stamp
    reverse=peer.isel(lat=slice(None,None,-1),lon=slice(None,None,-1))
    rev,_=reproject_fields(raw,reverse,(v,),"nearest")
    np.testing.assert_array_equal(rev[v].values,expected[::-1,::-1])
    obs=c.observations.loc[c.observations.split!="test"].copy()
    obs.attrs.update(c.observations.attrs)
    c=replace(c,sources=(EcoDataBundle(raw),EcoDataBundle(peer)),observations=obs,
          parameters={"require_verified_quality_observations":True})
    a=dict(id="a",algorithm="bridge.reproject_crs",parents=["source:0","source:1"],
           parameters={"target_crs":"EPSG:4326","resampling":"nearest"})
    b=dict(id="b",algorithm="fusion.quality_aware",parents=["a","source:1"],parameters={})
    pipe=UnifiedAlgorithmPipeline(platform_registry())
    def run(context):
        return pipe.run_graph(context,dict(nodes=[a,b],output="b"),auto_bridge=False,
                              allow_method_replanning=False)
    product=run(c)
    assert product.report["connection"]["status"]=="QUALITY_ACCEPTED"
    changed=raw.copy(deep=True)
    changed[v].values[yi[7,6],xi[7,6]]+=2.2
    other=run(replace(c,sources=(EcoDataBundle(changed),EcoDataBundle(peer))))
    assert abs(other.data.dataset[v]-product.data.dataset[v]).max().item()>.08
