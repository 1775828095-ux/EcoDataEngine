"""Earlier replay before additive calibration of a live native areal Detail."""
from dataclasses import replace

import numpy as np
import xarray as xr
from scipy import sparse

from ecodata.core.schemas import EcoDataBundle
from ecodata.spatial.regridding import uses_unverified_centre_support
from .native_nearest_edk import _identity
from .prior_graph_replay import _bounds, _training_only
from .raster_reconstruction_task import _utc_declared, grid_edges, overlap_weights
from .spatiotemporal_detail import Reconstruction, SpatiotemporalDetail

KEY="_actual_detail_additive_scaling_prefix"
HIST_ROLES=("historical_simulation","detail_historical_peer","detail_historical_visible","detail_historical_coarse","training_reference")
MEAN_TYPES={"mean","interval_mean"}
MODELED={"model","forecast","simulation","model_estimate"}
MEASURED={"measured","observation","observed","measurement","observations"}


def _holdout(ds,v):
    protected={"test","final_test","holdout","acceptance","evaluation","independent_validation","validation","heldout","formal"}
    if any(str(f.attrs.get(key,"")).strip().casefold() in protected
           for f in (ds,*ds.variables.values()) for key in ("split","data_role","source_role","partition")):
        raise ValueError("Protected scoring sources cannot define an earlier Detail training fit")


def _support(ds,v):
    f=ds.get(v)
    if (f is None or f.dims!=("time","lat","lon") or not np.isfinite(f).all()
            or ds.attrs.get("crs")!="EPSG:4326" or not _identity(ds) or not _utc_declared(ds,f)
            or f.attrs.get("spatial_semantics")!="cell_mean" or uses_unverified_centre_support(ds,v)
            or f.attrs.get("temporal_semantics") not in MEAN_TYPES
            or not f.attrs.get("physical_variable") or not f.attrs.get("units") or f.size>2_000_000):
        raise ValueError("Balanced Detail Scaling requires identified native areal UTC interval means and matching physical units")
    _holdout(ds,v)
    b=_bounds(ds,v)
    if (b is None or not np.array_equal(b[:,0],f.time.values)
            or not np.array_equal(b[1:,0],b[:-1,1]) or np.any(b[:,1]-b[:,0]!=np.timedelta64(1,"D"))
            or not np.array_equal(b[:,0],b[:,0].astype("datetime64[D]"))):
        raise ValueError("Balanced Detail Scaling requires true contiguous native UTC daily windows")
    available=[]
    for axis in ("lat","lon"):
        dim=ds[axis]
        key=dim.attrs.get("bounds") or dim.encoding.get("bounds")
        if dim.dims!=(axis,) or not key or key not in ds or not np.all(np.diff(dim.values)>0):
            raise ValueError("Balanced Detail Scaling requires actual explicit unchanged areal bounds")
        available.append(grid_edges(ds,axis))
    return b,available


def _matches(source,earlier,v):
    current=_support(source,v);old=_support(earlier,v)
    if (_identity(source)!=_identity(earlier) or any(not source[k].equals(earlier[k]) for k in ("lat","lon"))
            or any(not np.array_equal(x,y) for x,y in zip(current[1],old[1]))
            or old[0][-1,1] > current[0][0,0]):
        raise ValueError("Historical Detail requires same named native original sources and physical bounds, strictly earlier than application")


def _operator(past, fine, coarse,v):
    _, grid=_support(fine,v); _, obs=_support(coarse,v)
    exact = sparse.kron(overlap_weights(grid[0],obs[0],latitude=True),
                        overlap_weights(grid[1],obs[1]),format="csr")
    if past.operator.shape!=exact.shape or float(np.max(np.abs((past.operator-exact).data),initial=0.))>1.e-10:
        raise ValueError("Actual Detail area operator must agree with the original declared native CF footprints")
    return exact


def bind(context, outer, spec):
    if spec is None:
        return context
    v=context.variable
    keep=outer.parameters.get("reconstruction")
    independent=(context.parameters.get("prior_resources") or {})
    if not isinstance(keep,Reconstruction) or not all(isinstance(independent.get(k),xr.Dataset) for k in HIST_ROLES):
        raise ValueError("Live Detail→Scaling requires all four native earlier Detail inputs and an independent measured area reference")
    if context.parameters.get("adjustment_kind","+")!="+":
        raise ValueError("Original measured coarse Detail supports only an independently balanced additive Scaling fit")
    original=tuple(outer.sources[i].dataset for i in spec["roots"])
    old0,old1,vis,coarse,ref=(independent[k] for k in HIST_ROLES)
    earlier=(old0,old1)
    if (len({_identity(d) for d in (old0,old1,vis,ref)})!=4 or _identity(ref)==_identity(coarse)
            or any(d.attrs.get("source_role") not in MODELED for d in earlier)
            or any(d.attrs.get("source_role") not in MEASURED for d in (ref,coarse,vis))):
        raise ValueError("Earlier Detail needs distinct original modeled parents, observed area anchors and separately measured response")
    for role,d in zip(HIST_ROLES,(old0,old1,vis,coarse,ref)):
        _training_only(d,v,role)
    for cur,prev in zip((*original,keep.fine,keep.coarse),(old0,old1,vis,coarse)):
        _matches(cur,prev,v)
    current=context.sources[0].dataset
    i=spec["fine_index"]; native=original[i]
    if any(not current[k].equals(native[k]) for k in ("time","lat","lon")):
        raise ValueError("The actual live Detail output must retain the original fine physical coordinates")
    current_H=_operator(keep,native,keep.coarse,v)
    anchor_current=keep.coarse.sel(time=current.time)
    if (not np.array_equal(_support(current,v)[0],_support(anchor_current,v)[0])
            or not np.allclose((current_H@current[v].values.reshape(len(current.time),-1).T).T,
                               anchor_current[v].values.reshape(len(current.time),-1),rtol=0,atol=1.e-8)):
        raise ValueError("Actual live Detail must preserve the current measured coarse anchor and its original UTC windows")
    history_support=_support(earlier[i],v)
    reference=_support(ref,v)
    anchors=_support(coarse,v)
    if (not 20<=len(ref.time)<=366 or not np.array_equal(history_support[0],reference[0])
            or not np.array_equal(history_support[0],anchors[0])
            or any(not np.array_equal(x,y) for x,y in zip(history_support[1],reference[1]))
            or any(not earlier[i][k].equals(ref[k]) for k in ("lat","lon"))
            or any(d[v].attrs.get(k)!=current[v].attrs.get(k)
                   for d in (old0,old1,vis,coarse,ref,*original,anchor_current)
                   for k in ("units","physical_variable","temporal_semantics"))
            or any(not np.array_equal(_support(d,v)[0],anchors[0]) for d in (old0,old1,vis))):
        raise ValueError("Earlier independent measured Detail response must match exact original daily windows, quantities and native cell bounds")
    actual=Reconstruction(vis,coarse,dict(variable=v,target_lat=list(earlier[i].lat.values),
        target_lon=list(earlier[i].lon.values),target_times=list(map(str,earlier[i].time.values))))
    H=_operator(actual,earlier[i],coarse,v)
    if not np.allclose((H@ref[v].values.reshape(len(ref.time),-1).T).T,
                       coarse[v].values.reshape(len(coarse.time),-1),rtol=0,atol=1.e-8):
        raise ValueError("Earlier fine measurements do not preserve the trusted coarse area means; use an explicit separate genuine constraint step")
    history=SpatiotemporalDetail().run(replace(context,sources=tuple(EcoDataBundle(d) for d in earlier),
        parameters=dict(context.parameters,reconstruction=actual,fine_index=i,detail_strength=spec["detail_strength"])))
    fitted=history.data.dataset
    if not np.allclose((H@fitted[v].values.reshape(len(ref.time),-1).T).T,
                       coarse[v].values.reshape(len(coarse.time),-1),rtol=0,atol=1.e-8):
        raise ValueError("Actual same-method earlier Detail replay did not preserve trusted measured coarse areas")
    proof=dict(same_two_original_earlier_detail_branches=True,training_actual_utc_days=len(ref.time),
               independent_train_reference=_identity(ref),used_application_values_for_fitting=False,
               physical_coarse_area_preserved=True)
    return replace(context,parameters=dict(context.parameters,historical_simulation=fitted[v].assign_attrs(split="train"),
        training_reference=ref[v].assign_attrs(split="train"),calibration_source_id=native.attrs["source_id"],
        resource_preparation={**context.parameters.get("resource_preparation",{}),"balanced_detail_replay":proof}))
