"""Bounded native hourly recovery for real cell-mean grids, not station promotion."""
from dataclasses import replace

import numpy as np
import pandas as pd

from ecodata.algorithms.contracts import AlgorithmResult
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.temporal_kernels import reconstruct
from ecodata.core.schemas import TransformRecord

METHODS=frozenset({"linear","nearest","ffill"})
DIMS=("time","lat","lon")
MAX_NATIVE_VALUES=2_000_000
PROTECTED=frozenset({"acceptance","test","final_test","validation","independent_validation","holdout","evaluation","truth","reference"})


def native_hourly_requested(context, method):
    return (method in METHODS and len(context.sources)==1
            and not context.parameters.get("verified_station_target")
            and (field:=context.sources[0].dataset.get(context.variable)) is not None
            and field.dims==DIMS)


def verified_native_hourly(context, *, for_live_detail_noop=False, method=None):
    from ecodata.algorithms.raster_reconstruction_task import grid_edges
    from ecodata.engines.units import UnitEngine
    from ecodata.spatial.regridding import uses_unverified_centre_support

    src=context.sources[0];ds=src.dataset;field=ds[context.variable]
    role=ds.attrs.get("source_role")
    live_detail=False
    if for_live_detail_noop:
        event=src.history[-1] if src.history else None
        live_detail=(event is not None and event.method=="fusion.spatiotemporal_detail"
                     and ds.attrs.get("data_role")=="spatiotemporal_reconstruction"
                     and event.parameters.get("reference_used") is False
                     and event.parameters.get("coarse_constraint")=="exact declared cell-mean operator"
                     and np.isfinite(field.values).all())
        if not live_detail:
            raise DAGError("Treat only live complete Detail as an already finished hourly grid")
    event=src.history[0] if len(src.history)==1 else None
    native_subset=(event is not None and event.method=="bridge.select_time"
                   and event.parameters.get("method")=="exact labelled subset"
                   and event.parameters.get("interpolated") is False
                   and event.parameters.get("selected_steps")==field.sizes["time"]
                   and type(event.parameters.get("original_steps")) is int
                   and event.parameters["original_steps"]>=field.sizes["time"])
    from .hourly_raster_station_successors import NATIVE_PROJECTION,NONNEG,NATIVE_MEAN,MEAN

    from .hourly_raster_station_successors import IDW,NATIVE_IDW
    live_idw=(method=="ffill" and event is not None and event.method==IDW
             and event.parameters.get("native_fixed_centres_forward_scope") is True
             and event.parameters.get(NATIVE_IDW) is True and ds.attrs.get(NATIVE_IDW) is True
             and event.parameters.get("whole_original_gap_hours")*field.sizes["lat"]*field.sizes["lon"]==int(field.isnull().sum())
             and field.attrs.get("spatial_semantics")=="grid_estimate")
    if ds.attrs.get(NATIVE_IDW) and not live_idw:
        raise DAGError("Hourly IDW forward recovery requires actual live numeric IDW at the original UTC centres")

    live_projection=(event is not None and event.method==NONNEG and event.parameters.get(NATIVE_PROJECTION) is True
                     and event.parameters.get("original_unfilled_cells")==int(field.isnull().sum())
                     and ds.attrs.get(NATIVE_PROJECTION) is True and not np.any(field.values<0))
    live_mean=(method=="ffill" and event is not None and event.method==MEAN
               and event.parameters.get(NATIVE_MEAN) is True and ds.attrs.get(NATIVE_MEAN) is True
               and event.parameters.get("destination_area_statistic_verified") is False
               and field.attrs.get("spatial_statistic")=="sample_mean" and field.attrs.get("spatial_semantics")=="grid_estimate")
    if ds.attrs.get(NATIVE_MEAN) and not live_mean:
        raise DAGError("Native hourly centre means require the actual live verified mean before bounded forward recovery")
    from .native_hourly_conservative import A as CONSERVATIVE, RECEIPT as NATIVE_AREA

    live_area=(method=="ffill" and event is not None and event.method==CONSERVATIVE
              and ds.attrs.get(NATIVE_AREA) is True and event.parameters.get(NATIVE_AREA) is True
              and event.parameters.get("preserved_cell_means") is True
              and event.parameters.get("actual_whole_outage_hours")*field.sizes["lat"]*field.sizes["lon"]==int(field.isnull().sum()))
    if ds.attrs.get(NATIVE_AREA) and not live_area:
        raise DAGError("Native area forward recovery requires actual live conservative output on its original UTC clock")
    if (ds.attrs.get(NATIVE_PROJECTION) and not live_projection) or (
            ((src.history and not (native_subset or live_projection or live_mean or live_area or live_idw)) or ds.attrs.get("data_role")=="spatiotemporal_reconstruction") and not live_detail
            or role not in {"measured","observation","simulation","forecast","model_estimate"}
            or not ds.attrs.get("source_id") or (not (live_mean or live_idw) and ds.attrs.get("processing_stage") in {"spatial_regridded","fused","downscaled"})
            or not field.attrs.get("physical_variable") or not field.attrs.get("units")
            or ds.attrs.get("crs")!="EPSG:4326" or (not (live_mean or live_idw) and (field.attrs.get("spatial_semantics")!="cell_mean"
            or uses_unverified_centre_support(ds,context.variable)))):
        raise DAGError("Native hourly recovery requires original identified WGS84 cell means, not a derived raster or a promoted station")
    if any(str(attrs.get(key,"")).strip().casefold() in PROTECTED
           for attrs in (ds.attrs,field.attrs) for key in ("split","source_role","data_role")):
        raise DAGError("Locked scoring fields cannot supply native hourly gap recovery")
    if native_subset:
        from .native_nearest_edk import _PROTECTED, _ROLE_LABELS, _protected

        if (_protected(ds.attrs,field.attrs) or any(
                np.isin(np.char.lower(np.char.strip(ds[key].values.astype(str))),list(_PROTECTED)).any()
                for key in _ROLE_LABELS if key in ds)):
            raise DAGError("Protected time rows cannot enter original hourly subset recovery")
    if (field.dtype.kind!="f" or field.size>MAX_NATIVE_VALUES or field.sizes["time"]<3
            or any(field.sizes[a]<2 for a in ("lat","lon"))):
        raise DAGError("Native hourly recovery is limited to bounded floating point grids of at least 3 hours and 2×2 cells")
    UnitEngine().parse(field.attrs["units"])
    for axis in (() if live_mean or live_idw else ("lat","lon")):
        coord=field.coords.get(axis)
        if coord is None or coord.dims!=(axis,) or not (coord.attrs.get("bounds") or coord.encoding.get("bounds")):
            raise DAGError("Native hourly recovery requires explicit actual fixed cell bounds")
        bounds=grid_edges(ds,axis)
        if np.any(np.abs(bounds)>(90. if axis=="lat" else 180.)):
            raise DAGError("Native hourly recovery requires cell bounds within their actual WGS84 latitude or longitude range")
    time=field.coords.get("time")
    if time is None or time.dims!=("time",) or time.dtype.kind!="M" or np.isnat(time.values).any():
        raise DAGError("Native hourly recovery requires actual timestamp labels")
    utc={str(a[key]).strip().casefold() for a in (ds.attrs,field.attrs,time.attrs)
         for key in ("time_basis","timezone") if a.get(key)}
    temporal={str(a["temporal_semantics"]).strip().casefold() for a in (ds.attrs,field.attrs) if a.get("temporal_semantics")}
    if (not utc or not utc<={"utc","etc/utc","z","+00:00"} or not temporal
            or not temporal<={"instantaneous","instant","point_in_time"}
            or "time_bounds" in ds or time.attrs.get("bounds") or time.encoding.get("bounds")
            or not np.all(np.diff(time.values)==np.timedelta64(1,"h"))):
        raise DAGError("Native hourly recovery requires regular unique actual UTC instants; intervals are not hourly point labels")
    vals=field.values
    if np.isinf(vals).any():
        raise DAGError("Native hourly recovery cannot treat infinite values as genuine data or gaps")
    mask_name=field.attrs.get("recovery_mask",context.variable+"__recovered")
    mask=ds.get(mask_name)
    if ((mask is None and "recovery_mask" in field.attrs) or (mask is not None and (
            mask.dims!=DIMS or mask.dtype.kind not in "biu" or not np.isin(mask.values,[0,1]).all()))):
        raise DAGError("Native grid recovery mask must be binary on the exact original cube")
    return field,mask_name,mask


def complete_live_detail_hours(context,method):
    """Validate a no-op, never grant a derived/imported grid permission to run recovery."""
    if (not native_hourly_requested(context,method) or context.parameters.get("target_time_frequency") not in (None,"h","1h","1H")
            or any(context.parameters.get(key) is not None for key in
                   ("raster_target_times","raster_successor_target_timestamps","timestamps"))):
        return None
    from ecodata.core.exceptions import SchemaError

    try:
        field,_,_=verified_native_hourly(context,for_live_detail_noop=True)
    except (ValueError,TypeError,KeyError,DAGError,SchemaError):
        return None
    return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                reason="The actual live native Detail already has every original UTC hour and all values",
                reason_code="EXACT_NATIVE_HOURLY_GRID_COMPLETE",retained_values=int(field.size),
                actual_detail_receipt_preserved=True)


def preserved_centre_mean_phase(context,identifier):
    from .hourly_raster_station_successors import MEAN,NATIVE_MEAN,FFILL,IDW,NATIVE_IDW
    from .native_hourly_conservative import A as CONSERVATIVE,RECEIPT as NATIVE_AREA

    if identifier!=FFILL or context.parameters.get("_workflow_calendar_window") is None:
        return False
    source,=context.sources
    if len(source.history)!=1:
        return False
    event,=source.history
    return (event.method==MEAN and event.parameters.get(NATIVE_MEAN) is True
            or event.method==CONSERVATIVE and event.parameters.get(NATIVE_AREA) is True
            or event.method==IDW and event.parameters.get(NATIVE_IDW) is True
                and event.parameters.get("native_fixed_centres_forward_scope") is True)


def recover_native_hourly(context, method, identifier):
    field,mask_name,existing=verified_native_hourly(context,method=method)
    from .hourly_raster_station_successors import NATIVE_MEAN,NATIVE_IDW

    from .native_hourly_conservative import RECEIPT as NATIVE_AREA

    return recover_checked_hourly_grid(context, method, identifier, field, mask_name, existing,
                                       max_left_hours=2 if any(field.attrs.get(k) for k in (NATIVE_MEAN,NATIVE_AREA,NATIVE_IDW)) else None)


def recover_checked_hourly_grid(context,method,identifier,field,mask_name,existing,*,max_left_hours=None):
    """Kernel shared only after caller verified the exact fixed spatial/time support."""
    src=context.sources[0];dates=pd.DatetimeIndex(field.time.values)
    rows=field.values.reshape(field.sizes["time"],-1)
    values=rows.copy()
    filled=np.zeros_like(rows,dtype=bool)
    old=None if existing is None else existing.values.reshape(rows.shape)
    for cell in np.flatnonzero(np.isnan(rows).any(axis=0)):
        row=rows[:,cell]
        genuine=np.isfinite(row)
        if old is not None:
            genuine &= ~old[:,cell].astype(bool)
        anchors=np.flatnonzero(genuine)
        if len(anchors)<2:
            continue
        target=np.flatnonzero(np.isnan(row))
        target=target[(target>anchors[0]) & (target<anchors[-1])]
        if not target.size:
            continue
        if max_left_hours is not None:
            starts=np.r_[0,np.flatnonzero(np.diff(target)!=1)+1]
            stop=np.r_[starts[1:],len(target)]
            target=np.concatenate([target[i:j] for i,j in zip(starts,stop) if j-i<=max_left_hours]
                                  +[np.array([],dtype=int)])
        candidates=reconstruct(pd.Series(np.where(genuine,row,np.nan),index=dates),method).to_numpy()
        valid=target[np.isfinite(candidates[target])]
        values[valid,cell]=candidates[valid]
        filled[valid,cell]=True
    ds=src.dataset.copy(deep=False)
    ds[context.variable]=field.copy(data=values.reshape(field.shape))
    total=int(filled.sum())
    report=dict(method=method,native_hourly_grid=True,exact_hourly_UTC=True,per_original_cell=True,
        temporal_extrapolation=False,native_spatial_support=field.attrs["spatial_semantics"],
        retained_values_unchanged=True,filled=total,remaining_missing=int(np.isnan(values).sum()))
    if max_left_hours is not None:
        from .native_hourly_conservative import RECEIPT as NATIVE_AREA

        is_area=bool(field.attrs.get(NATIVE_AREA))
        report.update(live_nested_centre_mean=not is_area,maximum_interior_missing_hours=max_left_hours,
                      areal_mean_verified=is_area,temporally_estimated_areas_are_not_measurements=True)
    if src.history and src.history[-1].method=="bridge.select_time":
        report["actual_exact_original_hourly_subset"]=True
    if src.history and src.history[-1].method=="raster_task.nonnegative":
        report.update(actual_projected_hourly_parent=True,native_nonnegative_PM25_cell_hour_retained=True)
    if total:
        import xarray as xr
        now=xr.DataArray(filled.reshape(field.shape),dims=DIMS,coords=field.coords)
        all_recovered=filled if old is None else filled | old.astype(bool)
        ds[mask_name]=(DIMS,all_recovered.reshape(field.shape).astype("uint8"))
        ds[context.variable].attrs.update(recovery_mask=mask_name,source_role="model_estimate",
            ecodata_resource_provenance="model_estimate")
        ds.attrs.update(source_role_before_temporal_recovery=src.dataset.attrs["source_role"],
                        source_role="model_estimate",ecodata_resource_provenance="model_estimate")
        name=context.parameters.get("uncertainty_variable","uncertainty")
        sigma=src.dataset.get(name) if name!=context.variable else None
        if (sigma is not None and sigma.dims==DIMS and sigma.dtype.kind in "fiu"
                and sigma.attrs.get("uncertainty_kind")=="standard_deviation"
                and sigma.attrs.get("uncertainty_for_variable",context.variable)==context.variable):
            report.update(estimated_recovery_uncertainty=False,recovered_sigma_unknown=total,
                          stale_sigma_cleared=int((now & sigma.notnull()).sum()))
            ds[name]=sigma.where(~now).assign_attrs(sigma.attrs)
    record=TransformRecord(identifier,report,field.size,field.size)
    return AlgorithmResult(replace(src,dataset=ds,history=src.history+(record,)),identifier,report)


def retain_native_recovery_provenance(context, output):
    """Keep the original cell mask distinct from the newly computed footprint."""
    source=context.sources[0]
    if not source.history:
        return output,{}
    last=source.history[-1]
    if (last.method not in {"baseline.temporal_"+name for name in METHODS}
            or not last.parameters.get("native_hourly_grid") or not last.parameters.get("filled")):
        return output,{}
    var=context.variable
    name=source.dataset[var].attrs.get("recovery_mask")
    if name not in source.dataset or source.dataset[name].dims!=DIMS:
        raise DAGError("Missing exact original hourly recovery footprint before regridding")
    ds=output.dataset.copy(deep=False)
    inherited=var+"__native_temporal_recovery"
    mask=source.dataset[name].rename({"lat":"recovery_source_lat","lon":"recovery_source_lon"})
    # Input-cell evidence can be kept, but never under destination coordinates.
    ds[inherited]=mask.assign_attrs(provenance="original native-cell hourly recovery; not a destination grid mask",
                                     source_crs=source.dataset.attrs["crs"])
    meta=dict(ds[var].attrs)
    meta.pop("recovery_mask",None)
    meta["native_temporal_recovery_provenance"]=inherited
    ds[var].attrs=meta
    return replace(output,dataset=ds),dict(retained_input_cell_recovery_mask=inherited,
         recovery_mask_not_relabelled_to_destination=True)
