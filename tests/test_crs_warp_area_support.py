"""A real reprojection can provide centre estimates, not newly verified cell means."""
from io import BytesIO

import numpy as np
import pytest
import xarray as xr
from pyproj import Transformer

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.raster_reconstruction_task import edges, overlap_weights
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from ecodata.fusion.alignment import reproject_fields

V="temperature"
WARP="bridge.reproject_crs"
AREA="raster_task.coarse_consistency"
UTC=np.datetime64("2025-08-19T15:00:00","ns")
REG=platform_registry()


def dataset(y, x, crs, coord_names, value, source_id, role):
    ay,ax=coord_names
    d=xr.Dataset({V:((ay,ax),value,dict(units="K",physical_variable="air_temperature",
        spatial_semantics="cell_mean",temporal_semantics="instantaneous",data_kind="continuous"))},
        coords={ay:y,ax:x,"time":UTC},
        attrs=dict(crs=crs,time_basis="UTC",source_id=source_id,source_role=role))
    d.time.attrs.update(timezone="UTC",time_basis="UTC")
    return d


def native_projected():
    x0,y0=Transformer.from_crs("EPSG:4326","EPSG:6933",always_xy=True).transform(110.2,31.5)
    y,x=y0+11000*np.arange(8),x0+15000*np.arange(8)
    v,u=np.indices((len(y),len(x)))
    values=278+.9*v+.6*u+.18*v*u+.27*np.sin(.9*v+.7*u)
    return dataset(y,x,"EPSG:6933",("y","x"),values,"native-projected-model","model_estimate")


def context(data, coarse=None, target=None):
    kwargs={} if target is None else {"target_lat":tuple(target.lat.values),"target_lon":tuple(target.lon.values)}
    return AlgorithmContext((EcoDataBundle(data),),V,"continuous",**kwargs,
        parameters={} if coarse is None else {"coarse_reference":coarse},model_constraints={"unit":"K"})


def operation(i,m,ps,**kw):
    return dict(id=i,algorithm=m,parents=ps,parameters=kw)


def registered(c,*nodes):
    return UnifiedAlgorithmPipeline(REG).run_graph(c,dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,
                                                   allow_method_replanning=False)


@pytest.mark.parametrize("kernel",["bilinear","nearest"])
def test_true_projected_area_warp_refused_by_coarse_operator(kernel):
    raw=native_projected()
    a=operation("warp",WARP,["source:0"],resampling=kernel)
    b=operation("coarse",AREA,["warp"])
    rp=registered(context(raw),a)
    out=rp.data.dataset
    assert rp.report["connection"]["status"]=="QUALITY_ACCEPTED"
    assert np.isfinite(out[V]).all() and out.time.values==UTC
    assert out.attrs["crs"]=="EPSG:4326" and out[V].attrs["spatial_semantics"]=="cell_mean"
    assert out[V].attrs["areal_support_status"]=="unverified_centre_estimate"
    y,x=out.lat.values,out.lon.values
    by,bx=[np.linspace(*edges(ax)[[0,-1]],3) for ax in (y,x)]
    cy,cx=[(ar[1:]+ar[:-1])/2 for ar in (by,bx)]
    reference=dataset(cy,cx,"EPSG:4326",("lat","lon"),[[285.5,286.9],[289.7,292.1]],
                      "separate-coarse-measurement-fixture","measured")
    with pytest.raises(DAGError,match="verified areal support"):
        registered(context(raw,reference,out),a,b)
    # The safeguard survives save/reopen so the false area claim cannot be
    # revived by reimporting a completed raster file.
    (file,payload),_=artifact(out,"warped-estimate.nc",V)
    with xr.open_dataset(BytesIO(payload)) as reopened:
        assert reopened[V].attrs["areal_support_status"]=="unverified_centre_estimate"
        xr.testing.assert_equal(out[V],reopened[V])
        with pytest.raises(DAGError,match="verified areal support"):
            registered(context(reopened,reference,out),dict(b,parents=["source:0"]))
    gy,gx=np.indices((len(y),len(x)))
    native=dataset(y,x,"EPSG:4326",("lat","lon"),280.+.73*gy+.29*gx+.019*gx*gy,
                   "true-independent-target-area-fixture","model_estimate")
    actual=registered(context(native,reference,native),dict(b,parents=["source:0"])).data.dataset
    av=overlap_weights(edges(y),by,True)@np.asarray(actual[V])@overlap_weights(edges(x),bx).toarray().T
    np.testing.assert_allclose(av,reference[V],rtol=0,atol=1e-6)
    retained=REG.get(WARP).run(context(native))
    assert retained.report["skipped"]
    xr.testing.assert_identical(retained.data.dataset,native)
    assert "areal_support_status" not in retained.data.dataset[V].attrs


def test_sibling_warp_marks_only_affected_channel_and_same_grid_keeps_support():
    y=31.2+.126*np.arange(8)
    x=-106.96+.138*np.arange(8)
    v,u=np.indices((8,8))
    raw=dataset(y,x,"EPSG:4269",("lat","lon"),278.+.31*u+.62*v+.11*u*v,
                "geographic-nad83-native-cell-means","model_estimate")
    target=dataset(y[1:-1]+.03,x[1:-1]+.027,"EPSG:4326",("lat","lon"),np.full((6,6),290.),
                   "native-geometry-destination","model_estimate")
    native=raw.copy(deep=True)
    aligned,report=reproject_fields(raw,target,(V,),"bilinear")
    assert np.isfinite(aligned[V]).all() and not np.array_equal(aligned[V],raw[V].values[1:-1,1:-1])
    assert report["destination_area_statistic_verified"] is False
    assert aligned[V].attrs["areal_support_status"]=="unverified_centre_estimate"
    xr.testing.assert_identical(raw,native)
    prebound=AlgorithmContext((EcoDataBundle(raw),EcoDataBundle(target)),V,"continuous")
    a=operation("warp",WARP,["source:0","source:1"],resampling="bilinear")
    branch=registered(prebound,a)
    xr.testing.assert_equal(branch.data.dataset[V],aligned[V])
    assert branch.data.dataset[V].attrs["areal_support_status"]=="unverified_centre_estimate"
    hold=target.copy(deep=True);hold[V].values+=20.
    other=AlgorithmContext((EcoDataBundle(raw),EcoDataBundle(hold)),V,"continuous")
    xr.testing.assert_identical(registered(other,a).data.dataset,branch.data.dataset)
    unchanged,report=reproject_fields(raw,raw,(V,),"bilinear")
    assert report is None
    xr.testing.assert_identical(unchanged,raw)
