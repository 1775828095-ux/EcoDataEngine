"""Narrow empirically calibrated Detail error; never infer it from a fine/coarse difference."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from ecodata.core.exceptions import SchemaError
from ecodata.spatial.regridding import uses_unverified_centre_support
from .native_modeled_fallback import _bounds
from .native_nearest_edk import _identity,_protected,_PROTECTED,_ROLE_LABELS
from .raster_reconstruction_task import edges,grid_edges

DETAIL="fusion.spatiotemporal_detail"
CONTRIBUTORS="verified_detail_weighting_contributors"
WINDOW="detail_calibration_window"
STEP="detail_window_step"
ERROR="detail_calibration_error"
_NS_HOUR=3_600_000_000_000
_NS_DAY=24*_NS_HOUR


def _native(ds,variable):
    f=ds[variable]
    if (f.dims!=("time","lat","lon") or f.size>120_000 or not np.isfinite(f).all() or
            ds.attrs.get("crs")!="EPSG:4326" or not _identity(ds) or _protected(ds.attrs,f.attrs) or
            uses_unverified_centre_support(ds,variable) or f.attrs.get("physical_variable")!="air_temperature" or
            f.attrs.get("units")!="K" or f.attrs.get("spatial_semantics")!="cell_mean" or
            f.attrs.get("temporal_semantics")!="interval_mean" or not f.attrs.get("physical_definition")):
        raise SchemaError("Detail total sigma needs finite actual bounded UTC cell-mean K temperature sources")
    grid=[]
    for axis in ("lat","lon"):
        coord=ds[axis]
        named=coord.attrs.get("bounds") or coord.encoding.get("bounds")
        if (not named or named not in ds or min(coord.size,ds[named].shape[0])<2
                or not np.allclose(grid_edges(ds,axis),edges(coord),atol=1e-10,rtol=0)):
            raise SchemaError("Detail total sigma needs original regular CF cell footprints")
        grid.append(grid_edges(ds,axis))
    time=f.time.values.astype("datetime64[ns]").astype("int64")
    interval=_bounds(ds,f).astype("datetime64[ns]").astype("int64")
    if not time.size or not np.array_equal(time,interval[:,0]) or not np.all(interval[:,1]-interval[:,0]==_NS_HOUR):
        raise SchemaError("Detail total sigma needs original explicitly labelled UTC one-hour mean intervals")
    return time,interval,grid,f


def recipe(context,out,report):
    """Return evidence only after an actual verified direct bounded run."""
    setup=context.parameters["reconstruction"]
    fi=context.parameters["fine_index"]
    fine,proxy=(context.sources[i].dataset for i in (fi,1-fi))
    if (any(src.history for src in context.sources) or report.get("verified_original_collocated_utc_detail") is not True
            or report.get("reference_used") is not False or context.parameters["detail_strength"]!=1.):
        return {}
    try:
        v=context.variable
        raw=[_native(d,v) for d in (fine,proxy,setup.fine,setup.coarse,out)]
        (tf,bf,gf,f),(tp,bp,gp,p),(ts,bs,gs,s),(tc,bc,gc,c),(to,bo,go,o)=raw
        a,b=_identity(fine),_identity(setup.coarse)
        if (a==b or _identity(setup.fine)!=a or _identity(proxy)!=b or _identity(out)!=a or
                _protected(*[d.attrs for d in (fine,proxy,setup.fine,setup.coarse,out)]) or
                fine.attrs.get("source_role") not in {"model_estimate","simulation","forecast"} or
                setup.coarse.attrs.get("source_role")!="measured" or
                proxy.attrs.get("source_role")!="model_estimate" or
                any(q.attrs["physical_definition"]!=o.attrs["physical_definition"] for q in (f,p,s,c)) or
                not 2<=len(to)<=48 or not np.all(np.diff(to)==_NS_HOUR) or
                not np.array_equal(to,tf) or not np.array_equal(to,tp) or not np.array_equal(bo,bp) or
                not np.array_equal(bf,bo) or not np.isin(to,tc).all() or
                not np.array_equal(to,np.asarray(pd.DatetimeIndex(setup.request["target_times"]),dtype="datetime64[ns]").astype("int64"))):
            return {}
        if (not all(np.array_equal(x,y) for grid in (gp,gs,go) for x,y in zip(grid,gf)) or
                not all(len(x)==2*len(y)-1 and np.allclose(y,x[::2],atol=1e-10,rtol=0) for x,y in zip(gf,gc))):
            return {}
        expected=setup.coarse[v].sel(time=o.time).values.repeat(2,axis=1).repeat(2,axis=2)
        if not np.array_equal(p.values,expected):
            return {}
        cwin=setup.coarse[v].sel(time=o.time)
        if not np.array_equal(bc[np.searchsorted(tc,to)],bo) or not np.array_equal(cwin.time,o.time):
            return {}
        origin=min(x[1][0,0] for x in raw)
        rel=[(x[0]-origin).tolist() for x in raw]
        if any(not row for row in rel) or max(max(row) for row in rel)>=128*_NS_HOUR:
            return {}
        span=max(x[1][-1,1] for x in raw)-origin
        phase=int(origin%_NS_DAY)
        contract=dict(recipe="bounded native area Detail v1; exact twofold native coarse projection",
                    units="K",quantity="air_temperature",definition=o.attrs["physical_definition"],crs=out.attrs["crs"],
                    coefficients=[float(context.parameters["detail_strength"]),fi],source_ids=[a,b],
                    footprint=[arr.tolist() for arr in (*gf,*gc)],clock_slots=rel,utc_start_phase_ns=phase)
        fingerprint=sha256(json.dumps(contract,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
        return dict(uncertainty_recipe_fingerprint=fingerprint,**{CONTRIBUTORS:[a,b]},
                    detail_sigma_original_window_start=str(np.datetime64(int(origin),"ns")),
                    detail_sigma_window_hours=int(span//_NS_HOUR),detail_sigma_native_steps=len(to),
                    detail_sigma_utc_start_phase_ns=phase,
                    detail_sigma_assumes_independent_error=True)
    except (SchemaError,ValueError,TypeError,AttributeError,KeyError,IndexError):
        return {}  # This is no proof; leave all other valid Detail uses alone.


def verified_calibration(candidate,sigma,proof,other_origins):
    """Check bounded offline errors and verify sigma; never use current truth."""
    if (_protected(candidate.attrs, *(v.attrs for v in candidate.data_vars.values()))
            or any(_PROTECTED & {str(v).strip().casefold() for v in np.asarray(candidate[key]).ravel()}
                   for key in _ROLE_LABELS if key in candidate)):
        raise SchemaError("Protected or locked acceptance data cannot supply Detail calibration")
    members=proof.get(CONTRIBUTORS)
    ref=candidate.attrs.get("calibration_reference_source_id")
    if (not isinstance(members,(tuple,list)) or len(set(members))!=2 or
            not isinstance(ref,str) or not ref.strip() or ref.strip().casefold() in
            {"unknown","none","nan",*members,*other_origins} or
            candidate.attrs.get("calibration_reference_role")!="measured" or
            not _identity(candidate) or _identity(candidate) in {*members,*other_origins}):
        raise SchemaError("Detail needs independent earlier same-cell measured error reference, not a reused contributor")
    peer=candidate.attrs.get("detail_independent_peer_source_id")
    if (not isinstance(peer,str) or not peer.strip() or other_origins-set(members)!={peer.strip().casefold()}
            or candidate.attrs.get("detail_cross_source_error_policy")!="separately_justified_independent_source_errors"):
        raise SchemaError("Detail inverse variance needs an explicitly assessed independent error scope for the exact peer; correlated or unknown needs covariance")
    windows=candidate.attrs.get("detail_calibration_windows_utc")
    if not isinstance(windows,str) or len(windows)>9000:
        raise SchemaError("Detail total error needs at least six exact disjoint earlier replay windows")
    try:
        win=json.loads(windows)
        if (not isinstance(win,list) or not 6<=len(win)<=64 or
                any(not isinstance(pair,list) or len(pair)!=2 or
                    any(not isinstance(t,str) or not t.endswith("Z") for t in pair) for pair in win)):
            raise ValueError
        pairs=np.asarray([[pd.Timestamp(t).value for t in x] for x in win],dtype="int64")
        early=pd.Timestamp(proof["detail_sigma_original_window_start"]).value
        end=pd.Timestamp(candidate.attrs["calibration_end"]).value
        if (np.any(pairs[:,1]-pairs[:,0]!=proof["detail_sigma_window_hours"]*_NS_HOUR) or
                np.any(pairs[:,0]%_NS_DAY!=proof["detail_sigma_utc_start_phase_ns"]) or
                np.any(pairs[1:,0]<pairs[:-1,1]) or pairs[-1,1]>=early or end!=pairs[-1,1]):
            raise ValueError
    except (ValueError,TypeError,KeyError,OverflowError) as error:
        raise SchemaError("Detail error replay windows must be disjoint same-duration and strictly earlier than even original input anchors") from error
    error=candidate.get(ERROR)
    shape=(len(win),proof["detail_sigma_native_steps"],sigma.sizes.get("lat"),sigma.sizes.get("lon"))
    if (error is None or error.dims!=(WINDOW,STEP,"lat","lon") or error.shape!=shape or error.size>2_000_000
            or error.attrs.get("units")!="K" or error.dtype.kind not in "fiu" or sigma.attrs.get("units")!="K"
            or not np.array_equal(error[WINDOW],np.arange(len(win)))
            or not np.array_equal(error[STEP],np.arange(shape[1]))
            or any(not np.array_equal(error[ax],sigma[ax]) for ax in ("lat","lon"))
            or not np.isfinite(error).all()):
        raise SchemaError("Detail calibration needs actual finite paired earlier errors for each original cell and lead interval")
    # Windows, not repeated adjacent times or duplicated errors, are the replicates.
    samples=np.asarray(error,dtype=float).reshape(len(win),-1)
    if np.unique(samples,axis=0).shape[0]!=len(win):
        raise SchemaError("Duplicate error windows cannot count as independent calibration replicates")
    actual=np.std(error.values,axis=0,ddof=1)
    if (np.any(actual<=0.) or not np.isfinite(actual).all() or
            not np.allclose(sigma.transpose("time","lat","lon"),actual,rtol=1e-9,atol=1e-12)):
        raise SchemaError("Detail output sigma must equal the positive sample SD of the actual earlier window errors")
    return {"detail_calibration_windows":len(win),"detail_reference_source_id":ref,
            "detail_assumes_independent_error":True,
            "detail_error_mean_max_abs_K":float(np.max(np.abs(np.mean(error.values,axis=0))))}
