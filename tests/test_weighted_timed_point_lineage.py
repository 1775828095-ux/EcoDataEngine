"""A multi-point time tensor keeps physical geometry and independent sources."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import griddata

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact

W = "fusion.uncertainty_weighted"
G = "bridge.points_to_grid"
V = "temperature"
T = np.datetime64("2025-08-21T02:00:00","ns")+np.arange(3)*np.timedelta64(1,"h")
Y = np.array([30.0,30.0,30.4,30.4,30.22,30.23])
X = np.array([110.0,110.4,110.0,110.4,110.11,110.31])
TY,TX = (30.06,30.23,30.35), (110.06,110.23,110.35)


def fixture():
    truth = 281.+.38*np.arange(3)[:,None]+.17*np.arange(len(Y))[None,:]
    sources=[]
    for i in range(2):
        rng=np.random.default_rng(8034+i*1771)
        # Disjoint native point-error histories, with known earlier truth.
        scale=.17+.15*i+.016*np.arange(len(Y))
        sigma=np.std(rng.normal(size=(42,len(Y)))*scale,axis=0,ddof=1)
        estimates=truth+.27*i+rng.normal(size=truth.shape)*scale
        attrs=dict(units="K",physical_variable="air_temperature",spatial_semantics="point_estimate",
                   physical_definition="near-surface temperature modeled at individual surveyed points",
                   temporal_semantics="instantaneous",time_basis="UTC",data_kind="continuous",source_role="model_estimate")
        ds=xr.Dataset({V:(("time","point"),estimates,attrs),
           "uncertainty":(("time","point"),np.broadcast_to(sigma,estimates.shape),dict(
               uncertainty_kind="standard_deviation",units="K"))},coords=dict(
                    time=T,point=[f"survey-{i}" for i in range(len(Y))],lat=("point",Y),lon=("point",X)),
           attrs=dict(crs="EPSG:4326",time_basis="UTC",source_role="model_estimate",source_id=f"independent-native-site-{i}"))
        ds.time.attrs.update(time_basis="UTC",timezone="UTC")
        sources.append(EcoDataBundle(ds))
    return AlgorithmContext(tuple(sources),V,"continuous",TY,TX, model_constraints={"unit":"K"})


def solve(context):
    nodes=[dict(id="fuse",algorithm=W,parents=["source:0","source:1"],parameters={}),
           dict(id="grid",algorithm=G,parents=["fuse"],parameters={"method":"linear"})]
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(context,dict(nodes=nodes,output="grid"),
                                                       auto_bridge=False,allow_method_replanning=False)


def test_actual_distinct_native_point_sources_and_sigma_follow_physical_support():
    c=fixture()
    q=solve(c)
    assert q.report["connection"]["status"]=="QUALITY_ACCEPTED"
    d=q.data.dataset
    a,b=[s.dataset for s in c.sources]
    pa,pb=[a0.uncertainty.values**-2 for a0 in (a,b)]
    p=(pa*a[V].values+pb*b[V].values)/(pa+pb)
    ty,tx=np.meshgrid(TY,TX,indexing="ij")
    exact=np.stack([griddata(np.column_stack((X,Y)),x,(tx,ty),method="linear") for x in p])
    np.testing.assert_allclose(d[V],exact,rtol=0,atol=1e-12)
    assert d[V].dims==("time","lat","lon") and d[V].attrs["spatial_semantics"]=="grid_estimate"
    assert "uncertainty" not in d  # No invented propagation through spatial gridding.
    (_,raw),_=artifact(d,"physical-native-points-to-grid.nc",V)
    with xr.open_dataset(BytesIO(raw)) as read:
        np.testing.assert_array_equal(read[V],d[V])
        np.testing.assert_array_equal(read.time,T)


@pytest.mark.parametrize("kind,reason",[
    ("duplicate","same source cannot be counted twice"),
    ("mismatched","exactly matching coordinate labels"),
    ("repeated_location","finite unique physical locations"),
    ("unknown_clock","explicit verified UTC clock"),
])
def test_points_cannot_be_blended_by_flattened_labels_or_reused_id(kind,reason):
    c=fixture()
    a,b=[x.dataset.copy(deep=True) for x in c.sources]
    if kind=="duplicate":b.attrs["source_id"]=a.attrs["source_id"]
    elif kind=="mismatched":b=b.assign_coords(lat=b.lat+.02)
    elif kind=="repeated_location":
        b.lat.values[1]=b.lat.values[0]
        b.lon.values[1]=b.lon.values[0]
    elif kind=="unknown_clock":
        b.attrs.pop("time_basis")
        b.time.attrs.clear()
        b[V].attrs.pop("time_basis")
    c=replace(c,sources=(EcoDataBundle(a),EcoDataBundle(b)))
    with pytest.raises(DAGError,match=reason):
        solve(c)
