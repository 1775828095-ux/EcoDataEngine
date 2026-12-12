"""Use only the actually selected source time or strictly earlier live calibration."""
from dataclasses import replace

import numpy as np
import pandas as pd

from ecodata.core.exceptions import SchemaError
from .dqm_edk_epoch import EQM, scoped
from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import _selection_context, _utc_declared, grid_edges
from .workflow_station_ports import MEASURED

SEMANTIC_KEY = "_executor_semantic_before_same_utc_station_rf"


def prior_plane(context, method, *, require_registered_fit=False, selected_prior=False):
    if method==EQM:
        _,epoch=scoped(replace(context,auxiliaries=()))
        if epoch is None:
            raise SchemaError("Forest predictor needs live earlier EQM and separate exact-UTC application stations")
        return _checked_plane(context)
    bundle,=context.sources
    ds=bundle.dataset
    f=ds.get(context.variable)
    event=bundle.history[-1] if bundle.history else None
    if selected_prior:
        if (not event or event.method!="bridge.select_time" or event.parameters.get("selected_steps")!=1
                or event.parameters.get("interpolated") is not False or len(bundle.history)<2):
            raise SchemaError("Forest quantile predictor needs one actual selected UTC, no inferred date")
        event=bundle.history[-2]
    info=event.parameters if event and event.method==method else {}
    if require_registered_fit:
        from .rf_prior_native_snapshot import RECEIPT

        if info.get(RECEIPT) is not True or ds.attrs.get("bias_adjustment_applied")!=method:
            raise SchemaError("Forest predictor needs the verified live native RF prior fit, not an offline substitute")
    before=context.parameters.get("historical_simulation")
    reference=context.parameters.get("training_reference")
    current=context.observations
    identities=[_identity(x) for x in (ds,reference,current) if x is not None]
    if (f is None or f.dims!=("time","lat","lon") or f.sizes["time"]!=1
            or info.get("training_application_overlap")!=0 or info.get("test_used_for_fitting") is not False
            or type(info.get("application_samples")) is not int
            or (not 2<=info["application_samples"]<=128 if selected_prior else info["application_samples"]!=1)
            or type(info.get("training_samples")) is not int
            or info["training_samples"]<20 or reference is None or before is None
            or len(identities)!=3 or not all(identities) or len(set(identities))!=3 or _identity(before)!=identities[0]
            or reference.attrs.get("source_role") not in MEASURED or reference.attrs.get("split")!="train"
            or before.attrs.get("split")!="train" or _protected(before.attrs,reference.attrs)
            or not _utc_declared(ds,f) or f.attrs.get("temporal_semantics")!="instantaneous" or not np.isfinite(f.values).all()):
        raise SchemaError("Forest prior feature needs actual strict earlier bound modeled and independently measured fit")
    stamp=pd.Timestamp(f.time.values[0])
    start,end=pd.Timestamp(info["application_start"]),pd.Timestamp(info["application_end"])
    if not (pd.Timestamp(info["training_end"])<start<=stamp<=end and (selected_prior or start==end)):
        raise SchemaError("Prior feature clock must be the actual independent current fitted output UTC")
    return _checked_plane(context)


def selected_plane(context, *, background_only=False):
    bundle,=context.sources
    ds=bundle.dataset
    history=bundle.history
    event=history[-1] if history else None
    if not event or event.method!="bridge.select_time":
        raise SchemaError("Forest needs actual explicit time selection")
    previous=history[-2] if len(history)>1 else None
    hourly=previous is not None and previous.method in {"baseline.temporal_linear","baseline.temporal_ffill","baseline.temporal_nearest"}
    clipped=previous is not None and previous.method=="constraint.series_nonnegative"
    earlier_forest=bool(previous and previous.method=="reconstruction.prior_grid_forest")
    semantic=bool(previous and previous.method in {"temporal.semantic","temporal.semantic_resample"}
                  and previous.parameters.get("verified_actual_bracketed_native_model_instants") is True
              and ds.attrs.get("station_rf_semantic_native_model_clock"))
    from .station_rf_visible_selected import A as VISIBLE, RECEIPT as VISIBLE_PROOF, verify_selected as verify_visible
    visible=bool(not background_only and previous and previous.method==VISIBLE and previous.parameters.get(VISIBLE_PROOF))
    from .qp_original_for_selected_joint import QP, RECEIPT as QP_JOINT_PROOF, verify_before_forest

    live_qp=bool(not background_only and previous and previous.parameters.get(QP_JOINT_PROOF))
    if background_only and previous is not None and not (hourly or clipped or earlier_forest or semantic):
        return context,None
    if not (hourly or clipped or earlier_forest or semantic or visible or live_qp) and previous is not None:
        raise SchemaError("The selected forest model must be its actual original raw grid or a reviewed scoped operation")
    f=ds.get(context.variable)
    if (f is None or f.dims!=("time","lat","lon") or set(f.coords)!=set(f.dims) or f.sizes["time"]!=1
            or f.time.dtype.kind!="M" or np.isnat(f.time.values[0]) or not _utc_declared(ds,f)
            or f.attrs.get("temporal_semantics")!="instantaneous" or f.time.attrs.get("bounds") or f.time.encoding.get("bounds")
            or {"time_bounds","time_bnds"}&set(ds) or event.parameters.get("selected_steps")!=1
            or event.parameters.get("interpolated") is not False or ds.attrs.get("crs")!="EPSG:4326"
            or f.size>4096 or not np.isfinite(f.values).all() or _protected(ds.attrs,f.attrs)):
        raise SchemaError("Forest requires actual selection of one independently documented UTC instantaneous model plane")
    if hourly:
        info=previous.parameters
        mask=ds.get(f.attrs.get("recovery_mask"))
        if (info.get("native_hourly_grid") is not True or info.get("exact_hourly_UTC") is not True
                or info.get("per_original_cell") is not True or info.get("retained_values_unchanged") is not True
                or info.get("temporal_extrapolation") is not False
                or f.attrs.get("spatial_semantics")!="cell_mean"
                or mask is None or mask.dims!=f.dims or mask.dtype.kind not in "bui"
                or not np.isin(mask.values,[0,1]).all() or not 0<int(mask.sum())<=info.get("filled",0)):
            raise SchemaError("Native linear forest needs selected actual recovered model cells and preserved original cell support")
        for axis in ("lat","lon"):
            name=ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")
            if not name or name not in ds:
                raise SchemaError("Native linear forest needs preserved actual original spatial bounds")
            grid_edges(ds,axis)
    if clipped:
        evidence=previous.parameters
        n=evidence.get("clipped_values")
        if (evidence.get("projection")!="Nonnegative; no resampling" or type(n) is not int or not 1<=n<=16
                or event.parameters.get("original_steps")!=1 or context.model_constraints.get("nonnegative") is not True
                or not f.attrs.get("series_nonnegative_projected") or f.attrs.get("spatial_semantics")!="grid_estimate"
                or bool((f<0).any())):
            raise SchemaError("Forest uses only the live bounded no-resampling modeled projection and exact original UTC")
    if earlier_forest:
        context=_verified_earlier_grid(context,previous.parameters)
    if semantic:
        raw_clock=ds.attrs.get("station_rf_semantic_native_model_clock")
        left=ds.get("station_rf_semantic_left_native_utc")
        right=ds.get("station_rf_semantic_right_native_utc")
        import json

        declared=np.asarray(json.loads(raw_clock),dtype="datetime64[ns]")
        if (left is None or right is None or left.dims!=("time",) or right.dims!=("time",)
                or left.dtype.kind!="M" or right.dtype.kind!="M" or not np.isin(left.values,declared).all()
                or not np.isin(right.values,declared).all() or not left.values[0]<f.time.values[0]<right.values[0]):
            raise SchemaError("The semantic forest model needs the actual bracketed new output UTC with original modeled donors")
    if visible:
        verify_visible(context,previous)
    if live_qp:
        return _checked_plane(verify_before_forest(context,previous)),QP
    producer=(previous.parameters["station_rf_verified_semantic_operator"] if semantic else
              previous.method if hourly or clipped or earlier_forest or visible else "bridge.select_time")
    return _checked_plane(context),producer



def _checked_plane(context):
    import xarray as xr
    from .open_source_stations import _epoch_for_targets

    ready=_selection_context(context)
    grid=ready.parameters.get("target_grid")
    stamp=ready.sources[0].dataset.time
    if isinstance(grid,xr.Dataset) and "time" in grid.coords:
        if _epoch_for_targets(stamp.values,grid,label="Station forest selected model") is None:
            raise SchemaError("Station forest requested target UTC differs from its actual model")
    return ready



def _verified_earlier_grid(context,report):
    import re

    ds=context.sources[0].dataset
    f=ds[context.variable]
    mask=ds.get("prior_grid_forest_recovered")
    actual=ds.attrs.get("prior_grid_fit_signature","")
    ready=context.auxiliaries[0] if len(context.auxiliaries)==1 else None
    target=ready.get("training_target") if ready is not None else None
    features=report.get("features",())
    reference=_identity(ready) if ready is not None else None
    end=pd.Timestamp(report.get("training_end"))
    if (mask is None or mask.dims!=f.dims or mask.dtype.kind not in "bui" or not np.isin(mask.values,(0,1)).all()
            or not 0<int(mask.sum())<=report.get("forest_recovered_cells",0)
            or f.attrs.get("prior_grid_forest_recovery_mask")!="prior_grid_forest_recovered"
            or not isinstance(actual,str) or not re.fullmatch("[0-9a-f]{64}",actual)
            or report.get("reference_used") is not False or report.get("visible_values_preserved") is not True
            or not pd.notna(end) or end>=pd.Timestamp(f.time.values[0])
            or target is None or target.attrs.get("source_role") not in MEASURED or target.attrs.get("split")!="train"
            or _protected(ready.attrs,target.attrs) or not reference or report.get("verified_prior_covariate_archive_id")!=reference
            or reference in {_identity(ds),_identity(context.observations)}
            or not features or any(n not in ready or _protected(ready[n].attrs) for n in features)
            or tuple(target.attrs.get(k) for k in ("physical_variable","units"))!=tuple(f.attrs.get(k) for k in ("physical_variable","units"))):
        raise SchemaError("Background RF requires a verified earlier grid forest, actual native recovery mask and separate UTC raw current stations")
    return replace(context,auxiliaries=())


def attest_semantic(context,output):
    """Publish proof only for bounded actual original model centre instants."""
    if context.parameters.get(SEMANTIC_KEY) is not True:
        return {}
    import json

    bundle,=context.sources
    ds=bundle.dataset
    v=context.variable
    before=ds.get(v);after=output.get(v)
    if (bundle.history or before is None or after is None or before.dims!=("time","lat","lon")
            or after.dims!=before.dims or not 3<=len(before.time)<=72 or not 2<=len(after.time)<=144
            or before.size>65536 or after.size>131072 or ds.attrs.get("crs")!="EPSG:4326"
            or not _identity(ds) or ds.attrs.get("source_role") not in {"simulation","model_estimate","forecast"}
            or before.attrs.get("spatial_semantics")!="grid_estimate" or before.attrs.get("temporal_semantics")!="instantaneous"
            or not before.attrs.get("physical_variable") or not before.attrs.get("units")
            or before.time.dtype.kind!="M" or not _utc_declared(ds,before) or _protected(ds.attrs,before.attrs)
            or before.time.attrs.get("bounds") or before.time.encoding.get("bounds")
            or "time_bounds" in ds or "time_bnds" in ds or not np.isfinite(before).all() or not np.isfinite(after).all()
            or any(not np.array_equal(ds[axis],output[axis]) for axis in ("lat","lon"))
            or context.parameters.get("temporal_interpolation","linear")!="linear"):
        return {}
    first,after_time=pd.DatetimeIndex(before.time.values),pd.DatetimeIndex(after.time.values)
    if (first.hasnans or not first.is_unique or not first.is_monotonic_increasing or after_time.hasnans
            or after_time[0]<first[0] or after_time[-1]>first[-1] or after_time.isin(first).all()):
        return {}
    right=first.searchsorted(after_time)
    left=np.where(first.take(right)==after_time,right,right-1)
    output.attrs["station_rf_semantic_native_model_clock"]=json.dumps(list(map(str,first.values)))
    output["station_rf_semantic_left_native_utc"]=("time",first.take(left).values,{"time_basis":"UTC"})
    output["station_rf_semantic_right_native_utc"]=("time",first.take(right).values,{"time_basis":"UTC"})
    return {"verified_actual_bracketed_native_model_instants":True}
