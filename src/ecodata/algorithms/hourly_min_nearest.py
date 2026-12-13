"""Verified sample-minimum bins may donate only within their same UTC bin series."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.engines.units import UnitEngine
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT, uses_unverified_centre_support
from .dag import DAGError
from .metpy_centre_handoff import _axes, _geometry
from .native_nearest_edk import _identity, _protected, _ROLE_LABELS, _PROTECTED
from .raster_reconstruction_task import grid_edges, _utc_declared
from .temporal_native_grid import DIMS, recover_checked_hourly_grid

A="spatial.xarray_min"
B="baseline.temporal_nearest"
ROOT="_actual_hourly_minimum_original_index"
STAGE="_actual_hourly_minimum_source"
LOCKED_WINDOW="_approved_hourly_minimum_locked_window"
_SCOPE=131072


def compile_stages(records):
    edges={}
    producers=set()
    for k,node in records.items():
        if node["operation"]!=B or len(node["parents"])!=1:
            continue
        parent,=node["parents"]
        previous=records[parent]
        if previous["operation"]!=A or len(previous["parents"])!=1:
            continue
        native=records[previous["parents"][0]]
        if native["operation"]=="source":
            edges[k]=int(native["parameters"]["source"][6:])
            producers.add(parent)
    return edges,producers


def check_root(context):
    """Only regularly sampled unprotected model-cell means on a nested execution grid."""
    ds=context.sources[0].dataset
    source=context.sources[0]
    f=ds.get(context.variable)
    target=_geometry(context.parameters.get("target_grid"),"Independent hourly minimum-bin geometry",allow_area_bounds=True)
    if (source.history or f is None or f.dims!=DIMS or set(f.coords)!=set(DIMS) or min(f.shape)<2
            or f.sizes["time"]<3 or f.size>_SCOPE or f.dtype.kind!="f"
            or ds.attrs.get("crs")!="EPSG:4326" or not _identity(ds) or _identity(ds)==_identity(target)
            or f.attrs.get("spatial_semantics")!="cell_mean" or uses_unverified_centre_support(ds,context.variable)
            or ds.attrs.get("source_role") not in {"model_estimate","simulation","forecast"}
            or f.attrs.get("source_role",ds.attrs["source_role"]) not in {"model_estimate","simulation","forecast"}
            or _protected(ds.attrs,f.attrs,*(v.attrs for v in f.coords.values()))
            or any(np.isin(np.char.lower(np.char.strip(ds[k].values.astype(str))),list(_PROTECTED)).any()
                   for k in _ROLE_LABELS if k in ds)
            or not f.attrs.get("physical_variable") or not f.attrs.get("units")
            or "time" in target.coords or context.observations is not None or context.auxiliaries
            or context.parameters.get("paired_target") or context.parameters.get("verified_station_target")
            or context.parameters.get("target_spatial_semantics") in {"cell_mean","flux"}
            or context.model_constraints.get("target_spatial_semantics") in {"cell_mean","flux"}):
        raise SchemaError("Hourly sample minimum needs actual independent nested geometry and unprotected modeled source cells, not area predictions")
    UnitEngine().parse(f.attrs["units"])
    t=f.time
    if (t.dtype.kind!="M" or np.isnat(t.values).any() or not _utc_declared(ds,f)
            or not np.all(np.diff(t.values)==np.timedelta64(1,"h"))
            or f.attrs.get("temporal_semantics")!="instantaneous"
            or t.attrs.get("bounds") or t.encoding.get("bounds") or {"time_bounds","time_bnds"}&set(ds.variables)
            or any(context.parameters.get(key) is not None for key in
                   ("raster_target_times","raster_successor_target_timestamps","timestamps","nearest_max_donor_hours"))
            or context.parameters.get("target_time_frequency") not in {None,"h","1h","1H"}):
        raise SchemaError("Hourly sample minimum requires unchanged, regular actual UTC instants, not intervals or target-time extrapolation")
    a=f.values
    if np.isinf(a).any():
        raise SchemaError("Hourly sample minimum requires finite values outside declared whole-frame missing hours")
    missing=np.isnan(a).all(axis=(1,2))
    if (not np.array_equal(np.isnan(a).any(axis=(1,2)),missing) or missing[0] or missing[-1]
            or np.any(missing[:-2]&missing[1:-1]&missing[2:])):
        raise SchemaError("Hourly sample minimum can only restore short, wholly missing UTC frames between verified complete bins")
    _axes(ds);dst=_axes(target)
    indices=[]
    for ax,q in zip(("lat","lon"),dst):
        supplied=context.target_lat if ax=="lat" else context.target_lon
        src=ds[ax]
        n=src.attrs.get("bounds") or src.encoding.get("bounds")
        if not n or n not in ds or not np.array_equal(supplied,q):
            raise SchemaError("Hourly sample minimum needs actual fixed original and requested bin boundaries")
        u,v=grid_edges(ds,ax),grid_edges(target,ax)
        pos=abs(u[:,None]-v[None]).argmin(0)
        if (not np.allclose(u[pos],v,rtol=0,atol=1e-10) or not np.all(np.diff(pos)>0)
                or np.any(abs(v)>(90 if ax=="lat" else 180))):
            raise SchemaError("Hourly sample minimum bins need fully supported footprints from original cells")
        indices.append(pos)
    if all(np.array_equal(f[k],q) for k,q in zip(("lat","lon"),dst)):
        raise SchemaError("Hourly sample minimum needs a distinct actual aggregation lattice")
    return f,target,indices,missing


def complete_receipt(f):
    reason="The actual hourly minima already have every original UTC bin; no new information"
    return dict(reason=reason,status="SKIPPED_NO_NEW_INFORMATION",executed=False,retained_values=int(f.size),
                reason_code="EXACT_HOURLY_MINIMA_ALREADY_COMPLETE",preserved_source_index=0)


def retained_in_locked_assessment(context,f):
    # Plain graph parameters and user-provided time arrays cannot request the
    # fallback. The loader supplies its actual already locked Window object.
    from ecodata.desktop.workflow_sampling import Window

    window=context.parameters.get(LOCKED_WINDOW)
    return type(window) is Window and np.array_equal(window.indices(f.time.values),np.arange(f.sizes["time"]))


def bind(context,native,parent):
    original=replace(context,sources=(native,))
    raw,geo, (y,x), missing=check_root(original)
    src,=context.sources
    ds=src.dataset
    f=ds.get(context.variable)
    proof=parent.get("report") or {}
    last=src.history[-1] if src.history else None
    if (parent.get("algorithm")!=A or last is None or last.method!=A or proof.get("method")!="min"
            or last.parameters.get("method")!="min" or f is None or f.dims!=DIMS
            or f.attrs.get("spatial_statistic") not in {"min","sample_min"}
            or _identity(ds)!=_identity(native.dataset) or not f.time.identical(raw.time)
            or not all(np.array_equal(f[a],geo[a]) for a in ("lat","lon"))
            or not all(f.attrs.get(k)==raw.attrs.get(k) for k in ("units","physical_variable"))):
        raise SchemaError("Nearest must use the actual live source-bin minimum, same physical quantity and each original UTC")
    truth=np.minimum.reduceat(raw.values[:,y[0]:y[-1],x[0]:x[-1]],y[:-1]-y[0],axis=1)
    truth=np.minimum.reduceat(truth,x[:-1]-x[0],axis=2)
    if not np.array_equal(f.values,truth,equal_nan=True):
        raise SchemaError("Actual xarray minima do not match complete source-cell samples for the verified fixed bins")
    if not missing.any() and not retained_in_locked_assessment(context,f):
        skip=complete_receipt(f)
        raise DAGError(skip["reason"],details=dict(kind="no_new_information",skip_reason=skip["reason"],
                                                  retained_input=0,no_operation=skip))
    tags=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
        spatial_semantics="grid_estimate",spatial_statistic="sample_min",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
        spatial_support_basis="minimum of actual source cell-mean samples in fixed bins, not a verified destination-cell extreme")
    # Tight scope retains only the measured geometry (not feature or uncertainty values from another source).
    out=xr.Dataset({context.variable:f.assign_attrs({**f.attrs,**tags})},attrs={**ds.attrs,**tags})
    for axis in ("lat","lon"):
        names=geo[axis].attrs.get("bounds") or geo[axis].encoding.get("bounds")
        out[names]=geo[names].variable
        coord=out[axis]
        coord.attrs={**coord.attrs,"bounds":names}
        coord.encoding={k:v for k,v in coord.encoding.items() if k!="bounds"}
    return replace(context,sources=(replace(src,dataset=out),)),missing


def run(context,identifier,missing):
    f=context.sources[0].dataset[context.variable]
    result=recover_checked_hourly_grid(context,"nearest",identifier,f,context.variable+"__recovered",None)
    receipt=result.report
    ds=result.data.dataset
    if receipt["filled"]!=int(missing.sum()*f.shape[1]*f.shape[2]) or not np.isfinite(ds[context.variable]).all():
        raise SchemaError("Actual nearest did not complete exactly the originally missing fixed-bin hours")
    ds.attrs["algorithm_id"]=identifier
    report={**receipt,"native_hourly_grid":False,"per_original_cell":False,
            "actual_hourly_spatial_bin_minimum":True,"same_fixed_bin_recovery_only":True,
            "destination_area_statistic_verified":False}
    source=context.sources[0]
    entry=replace(result.data.history[-1],parameters=report)
    return replace(result,data=replace(result.data,history=source.history+(entry,)),report=report)
