"""Actual supported native raster-linear anchors for a separately requested UTC axis."""
import numpy as np
import pandas as pd

TARGETS="raster_successor_target_timestamps"
KEY="_verified_raster_linear_native_baseline_successor"
BASELINES={"baseline.temporal_nearest","baseline.temporal_linear","baseline.temporal_ffill"}
MAX_VALUES=2_000_000
SPATIAL_BASELINES={
    "reconstruction.grid_gap_nearest":{"nearest","linear","ffill"},
    "reconstruction.grid_gap_cubic":{"nearest","linear","ffill"},
    "reconstruction.grid_gap_linear":{"nearest","linear","ffill"},
}
INTERIOR_SPATIAL_SUCCESSORS={("reconstruction.grid_gap_cubic","linear"),
                             ("reconstruction.grid_gap_linear","linear"),
                             ("reconstruction.grid_gap_linear","ffill"),
                             ("reconstruction.grid_gap_linear","nearest")}


def maintain_footprint(source,output):
    for axis in ("lat","lon"):
        key=source[axis].attrs.get("bounds") or source[axis].encoding.get("bounds")
        if key and key in source and np.array_equal(source[axis],output[axis]):
            output[key]=source[key]
            output[axis].attrs["bounds"]=key
    return output


def scope(context,method,*,identical_ok=False):
    from .raster_reconstruction_task import _utc_declared,grid_edges

    if method not in {"nearest","linear","ffill"} or len(context.sources)!=1:
        return None
    source=context.sources[0]
    values=context.parameters.get(TARGETS)
    history=source.history[-1] if source.history else None
    spatial=(history is not None and method in SPATIAL_BASELINES.get(history.method, ())
             and history.parameters.get("visible_values_preserved")
             and history.parameters.get("recovered_area_cells",0)>0)
    linear=(history is not None and method in {"nearest","linear","ffill"} and history.method=="temporal.raster_linear"
            and history.parameters.get("verified_bracketed_raster_anchors"))
    visible=(history is not None and method=="linear" and history.method=="fusion.visible_anchor_residual"
             and history.parameters.get("verified_native_visible_bracketing") is True)
    visible_ffill=(history is not None and method=="ffill" and history.method=="fusion.visible_anchor_residual"
                   and history.parameters.get("verified_bridge_fine_origin")=="bridge.select_time"
                   and history.parameters.get("verified_actual_utc_overlap_without_extrapolation") is True)
    raster_nearest=(history is not None and method in {"nearest","ffill"} and history.method=="temporal.raster_nearest"
                    and history.parameters.get("verified_native_nearest_anchors") is True)
    forest=(history is not None and method in {"nearest","ffill","linear"} and history.method=="reconstruction.prior_grid_forest"
            and history.parameters.get("visible_values_preserved") is True
            and type(history.parameters.get("forest_recovered_cells")) is int
            and history.parameters["forest_recovered_cells"]>0)
    measured_gp=(history is not None and method in {"nearest","ffill","linear"} and history.method=="fusion.gp_residual"
                 and history.parameters.get("temporally_interpolated_in_A") is False
                 and history.parameters.get("accuracy_assessed") is False
                 and type(history.parameters.get("verified_native_utc_frames")) is int)
    from .station_spatial_hourly_successor import PAIRS, RECEIPT

    station=(history is not None and "baseline.temporal_"+method in PAIRS.get(history.method,())
             and history.parameters.get(RECEIPT) is True)
    if not spatial and not linear and not visible and not visible_ffill and not raster_nearest and not forest and not measured_gp and not station:
        if values is not None:
            raise ValueError("A separate nearest/linear UTC request requires its actual verified raster-linear parent or the exact spatial-gap producer")
        return None
    if values is None:
        if spatial or forest or measured_gp:
            return None
        raise ValueError("The baseline needs a separate explicit requested UTC axis; do not reuse the preceding raster-linear clock")
    ds=source.dataset;field=ds[context.variable]
    if visible:
        identities=history.parameters.get("verified_native_visible_UTC_source_ids",())
        if (len(identities)!=2 or len(set(identities))!=2
                or ds.attrs.get("source_role")!="model_estimate" or history.parameters.get("coarse_background_fallback_cells")!=0
                or field.attrs.get("visible_nearest_input_mask")):
            raise ValueError("A separate native linear successor needs complete actually verified independent fine/coarse model anchors without unreviewed old recovery masks")
    if visible_ffill and (history.parameters.get("coarse_only_unsampled_fine_centres")!=0
            or history.parameters.get("coarse_background_fallback_cells")!=0
            or ds.attrs.get("source_role")!="model_estimate"
            or any(field.attrs.get(k) for k in ("recovery_mask","uncertainty_variable","ancillary_variables"))):
        raise ValueError("Visible forward fill needs complete real two-source UTC anchors without ambiguous prior recovery")
    if spatial:
        if ((history.method,method) in INTERIOR_SPATIAL_SUCCESSORS
                and history.parameters.get("boundary_nearest_cells")!=0):
            raise ValueError("A separate UTC request needs spatial recovery strictly inside the actual support, with no boundary extension")
        marker=history.parameters.get("areal_recovery_mask")
        mask=ds.get(marker)
        if (marker!="grid_gap_recovered" or mask is None or mask.dims!=field.dims or mask.dtype.kind not in "biu"
                or not np.isin(mask.values,[0,1]).all() or int(mask.sum())!=history.parameters["recovered_area_cells"]):
            raise ValueError("A separate UTC request needs the actual source spatial recovery mask")
    if forest:
        marker=field.attrs.get("prior_grid_forest_recovery_mask")
        mask=ds.get(marker)
        ended=pd.Timestamp(history.parameters.get("training_end"))
        signature=ds.attrs.get("prior_grid_fit_signature")
        if (marker!="prior_grid_forest_recovered" or mask is None or mask.dims!=field.dims
                or mask.dtype.kind not in "biu" or not np.isin(mask.values,[0,1]).all()
                or int(mask.sum())!=history.parameters["forest_recovered_cells"]
                or not isinstance(signature,str) or len(signature)!=64 or any(c not in "0123456789abcdef" for c in signature)
                or field.attrs.get("recovery_mask") not in {None,marker}
                or "grid_gap_recovered" in ds or context.variable+"__recovered" in ds
                or ds.attrs.get("source_role") not in {"model_estimate","simulation","forecast"}
                or not ds.attrs.get("source_id") or "time" not in field.coords
                or pd.isna(ended) or ended.tz is not None or not ended<pd.Timestamp(field.time.values.min())
                or type(history.parameters.get("training_grid_samples")) is not int
                or history.parameters["training_grid_samples"]<20 or history.parameters.get("reference_used") is not False):
            raise ValueError("A separate UTC request needs the actual earlier-only forest fit and its original recovered-cell mask")
    time=field.time
    if (field.dims!=("time","lat","lon") or field.dtype.kind not in "fiu" or set(field.coords)!=set(field.dims)
            or min(field.sizes[a] for a in ("lat","lon"))<2 or field.size>MAX_VALUES
            or ds.attrs.get("crs")!="EPSG:4326" or not _utc_declared(ds,field)
            or not field.attrs.get("physical_variable") or not field.attrs.get("units")
            or field.attrs.get("temporal_semantics")!="instantaneous" or time.dtype.kind!="M"
            or "time_bounds" in ds or time.attrs.get("bounds") or time.encoding.get("bounds")
            or not np.isfinite(field.values).all()):
        raise ValueError("A separate baseline query requires finite actual physical instantaneous UTC grids, not interval means or station data")
    if measured_gp:
        frames=history.parameters["verified_native_utc_frames"]
        rows=history.parameters.get("actual_independent_measured_rows")
        sigma=ds.get("residual_gp_std")
        if (field.sizes["time"]!=frames or frames<3 or frames>24 or field.size>180_000
                or type(rows) is not int or rows<3*frames or rows>250*frames
                or history.parameters.get("retained_fixed_spatial_axes")!=["lat","lon"]
                or ds.attrs.get("source_role")!="model_estimate" or field.attrs.get("source_role")!="model_estimate"
                or sigma is None or sigma.dims!=field.dims or sigma.dtype.kind not in "fiu"
                or not sigma.attrs.get("uncertainty_scope","").startswith("native same-instant conditional GP residual")
                or any(key not in ds or ds[key].dims!=field.dims for key in ("background_value","residual_correction"))):
            raise ValueError("A separate baseline query requires the actual independently measured GP fields and native UTC cohort evidence")
    if station:
        from ecodata.spatial.regridding import uses_unverified_centre_support

        proof=history.parameters
        recorded=proof.get("verified_spatial_fit_utc_and_input_counts",[])
        if (proof.get("temporal_estimates_in_A") is not False
                or proof.get("spatial_fit_count")!=field.time.size or len(recorded)!=field.time.size
                or [q[0] for q in recorded]!=[str(x) for x in field.time.values]
                or field.attrs.get("source_role")!="model_estimate" or not uses_unverified_centre_support(ds,context.variable)):
            raise ValueError("Temporal successor requires the actual live independently computed UTC station spatial estimates")
    for axis in (() if station else ("lat","lon")):
        key=ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")
        if not key or key not in ds:
            raise ValueError("A separate baseline query needs the original declared grid cell footprint")
        grid_edges(ds,axis)
    if not isinstance(values,(list,tuple)) or not values or any(not isinstance(x,str) or len(x)<13 or ":" not in x for x in values):
        raise ValueError("The baseline needs explicitly labelled separate UTC request instants")
    native=pd.DatetimeIndex(time.values);target=pd.DatetimeIndex(values)
    if (len(native)<3 or native.hasnans or not np.all(np.diff(native.values)==np.timedelta64(1,"h"))
            or target.tz is not None or target.hasnans or not target.is_unique or not target.is_monotonic_increasing
            or target[0]<native[0] or target[-1]>native[-1]
            or len(target)*field.sizes["lat"]*field.sizes["lon"]>MAX_VALUES):
        raise ValueError("Baseline requests must be unique supported UTC instants bracketed by actual hourly A anchors")
    equal=target.equals(native)
    if target.isin(native).all() and not (equal and identical_ok):
        raise ValueError("No new baseline UTC queries: use exact time selection for a strict native subset")
    if station and method=="nearest":
        right=native.searchsorted(target,side="left")
        if any(k>0 and native[k]-stamp==stamp-native[k-1] for k,stamp in zip(right,target)):
            raise ValueError("Hourly station nearest requires an unambiguous original UTC donor, not an equal-distance tie")
    return ds,field,native,target,equal


def _visible_ffill_latest_raw(history,anchor,pos,target):
    """The intermediate label alone is not a guarantee that future data was not used."""
    detail=history.parameters
    try:
        labels=pd.DatetimeIndex(detail["coarse_reference_query_utc"])
        fine_raw=np.asarray(detail["fine_target_donor_utc"],dtype="datetime64[ns]")
        coarse_raw=np.asarray(detail["coarse_reference_donor_utc"],dtype="datetime64[ns]")
        native=anchor.to_numpy(dtype="datetime64[ns]")
        queries=labels.to_numpy(dtype="datetime64[ns]")
        if (labels.tz is not None or labels.hasnans or not labels.is_unique or not labels.is_monotonic_increasing
                or not 2<=len(labels)<=8192 or fine_raw.shape!=(len(anchor),2) or coarse_raw.shape!=(len(labels),2)
                or np.isnat(fine_raw).any() or np.isnat(coarse_raw).any()
                or not np.all((fine_raw[:,0]<=native)&(native<=fine_raw[:,1]))
                or not np.all((coarse_raw[:,0]<=queries)&(queries<=coarse_raw[:,1]))):
            raise ValueError("Unusable actual Visible raw UTC donor evidence")
        where={t:i for i,t in enumerate(queries)}
        fine_latest=fine_raw[pos,1]
        coarse_latest=np.asarray([max(coarse_raw[where[t],1] for t in (native[i],*fine_raw[i]))
                                  for i in pos],dtype="datetime64[ns]")
    except (TypeError,ValueError,KeyError,OverflowError) as e:
        raise ValueError("Visible forward fill requires an actual per-source UTC donor proof") from e
    requested=target.to_numpy(dtype="datetime64[ns]")
    if (fine_latest>requested).any() or (coarse_latest>requested).any():
        raise ValueError("Visible forward fill requires both models' original raw UTC donors no later than the requested target")
    return fine_latest,coarse_latest


def evaluate(context,method,spec,scoped):
    import xarray as xr
    from scipy.interpolate import interp1d
    from ecodata.algorithms.open_source_spatial import finish
    from time import perf_counter

    start=perf_counter()
    ds,field,anchor,target,_=scoped
    units=(anchor-anchor[0]).total_seconds().to_numpy()
    query=(target-anchor[0]).total_seconds().to_numpy()
    history=context.sources[0].history[-1]
    spatial=history.method in SPATIAL_BASELINES
    forest=history.method=="reconstruction.prior_grid_forest"
    measured_gp=history.method=="fusion.gp_residual"
    # Same SciPy nearest/tie behavior and same left donor for forward fill
    # as the actual baseline, with no endpoint extension.
    if method=="ffill":
        pos=anchor.searchsorted(target,side="right")-1
        generated=field.values[pos]
    else:
        solver=interp1d(units,field.values,axis=0,kind=method,bounds_error=True,assume_sorted=True)
        generated=solver(query)
    attrs=dict(field.attrs,source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    out=xr.Dataset({context.variable:(field.dims,generated,attrs)},
        coords=dict(time=target,lat=field.lat,lon=field.lon),
        attrs=dict(ds.attrs,source_role="model_estimate",ecodata_resource_provenance="model_estimate"))
    out.time.attrs.update(time_basis="UTC",timezone="UTC")
    is_new=~target.isin(anchor)
    out["estimated_baseline_utc_query"]=("time",is_new.astype("uint8"))
    if method=="nearest":
        pos=interp1d(units,np.arange(len(anchor)),kind="nearest",bounds_error=True,assume_sorted=True)(query).astype(int)
        out["baseline_nearest_anchor_time"]=("time",anchor.values[pos])
        if history.method=="temporal.raster_nearest":
            donor=ds.get("raster_nearest_original_utc_donor")
            if (donor is None or donor.dims!=("time",) or donor.dtype.kind!="M" or np.isnat(donor.values).any()):
                raise ValueError("Second nearest calculation requires actual first raster nearest donor UTC evidence")
            out["baseline_nearest_original_utc_donor"]=("time",donor.values[pos],{"time_basis":"UTC"})
    elif method=="ffill":
        out["baseline_ffill_anchor_time"]=("time",anchor.values[pos])
        if history.method=="temporal.raster_nearest":
            donor=ds.get("raster_nearest_original_utc_donor")
            if (donor is None or donor.dims!=("time",) or donor.dtype.kind!="M" or np.isnat(donor.values).any()
                    or not np.array_equal(donor.time,field.time)
                    or (donor.values[pos]>target.values).any()):
                raise ValueError("A forward-fill request needs actual original nearest donors no later than its own UTC request")
            out["baseline_ffill_original_utc_donor"]=("time",donor.values[pos],{"time_basis":"UTC"})
        if history.method=="fusion.visible_anchor_residual":
            fine_latest,coarse_latest=_visible_ffill_latest_raw(history,anchor,pos,target)
            out["baseline_ffill_latest_raw_fine_utc"]=("time",fine_latest,{"time_basis":"UTC"})
            out["baseline_ffill_latest_raw_coarse_utc"]=("time",coarse_latest,{"time_basis":"UTC"})
    from .station_spatial_hourly_successor import RECEIPT as SPATIAL_FITS

    if history.parameters.get(SPATIAL_FITS) is True:
        if method=="linear":
            right=anchor.searchsorted(target,side="left")
            left=np.where(anchor.take(right)==target,right,right-1)
            out["baseline_linear_left_utc_anchor"]=("time",anchor.values[left],{"time_basis":"UTC"})
            out["baseline_linear_right_utc_anchor"]=("time",anchor.values[right],{"time_basis":"UTC"})
        out["original_spatial_fit_utc"]=("original_spatial_fit_utc",anchor.values,{"time_basis":"UTC"})
        out["original_spatial_fit_input_count"]=("original_spatial_fit_utc",np.asarray(
            [q[1] for q in history.parameters["verified_spatial_fit_utc_and_input_counts"]],dtype=np.int32))
        out.attrs.update(temporal_successor_producer=history.method,point_measurements_created=False)
    if spatial:
        time="spatial_recovery_anchor_time"
        name="spatial_recovery_original_anchor_cells"
        used="post_spatial_recovered_anchor_contribution"
        if any(v in ds or v in out for v in (time,name,used)):
            raise ValueError("A separate UTC request cannot overwrite earlier source recovery provenance")
        original=ds[history.parameters["areal_recovery_mask"]]
        out[name]=original.rename({"time":time}).astype("uint8")
        out[name].attrs["provenance"]="actual spatial recovery on A's original UTC axis"
        if method == "linear":
            right = anchor.searchsorted(target, side="left")
            left = np.where(anchor.take(right) == target, right, right-1)
            active = np.asarray(original.values, dtype=bool)
            contribution = active[left] | active[right]
        else:
            contribution = original.values[pos]
        out[used]=(field.dims,contribution.astype("uint8"))
        out[used].attrs["provenance"]="actual positive-weight spatially recovered model donor at this UTC output"
        attrs=out[context.variable].attrs
        old_mask=attrs.pop("recovery_mask",None)
        if old_mask:
            persisted="earlier_native_anchor_recovery_cells"
            original_mask=ds.get(old_mask)
            if (persisted in ds or persisted in out or original_mask is None or original_mask.dims!=field.dims
                    or original_mask.dtype.kind not in "biu" or not np.isin(original_mask.values,[0,1]).all()):
                raise ValueError("Earlier recovery evidence needs its exact original UTC axis and binary support")
            out[persisted]=original_mask.rename({"time":time}).astype("uint8")
            attrs["earlier_native_anchor_recovery_mask"]=persisted
        attrs.update(input_spatial_recovery_mask=name,spatial_recovery_contribution_mask=used)
    if forest:
        from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

        time="forest_original_anchor_time"
        name="forest_true_original_recovered_cells"
        used="forest_recovered_native_anchor_contribution"
        if any(n in ds or n in out for n in (time,name,used)):
            raise ValueError("A separate UTC request cannot overwrite original forest recovery provenance")
        original=ds["prior_grid_forest_recovered"]
        out[name]=original.rename({"time":time}).astype("uint8")
        out[name].attrs["provenance"]="actual earlier-only forest recovery on A's original UTC axis"
        if method=="linear":
            right=anchor.searchsorted(target,side="left")
            left=np.where(anchor.take(right)==target,right,right-1)
            active=np.asarray(original.values,dtype=bool)
            contribution=active[left]|active[right]
            out["baseline_linear_left_utc_anchor"]=("time",anchor.values[left],{"time_basis":"UTC"})
            out["baseline_linear_right_utc_anchor"]=("time",anchor.values[right],{"time_basis":"UTC"})
        else:
            contribution=original.values[pos]
        out[used]=(field.dims,contribution.astype("uint8"))
        out[used].attrs["provenance"]="positive-weight forest-recovered model donor at this UTC output"
        attrs=out[context.variable].attrs
        attrs.pop("prior_grid_forest_recovery_mask",None)
        attrs.pop("recovery_mask",None)
        support=dict(spatial_semantics="grid_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                     spatial_support_basis=f"{method} time estimate of original model including earlier-only forest estimates")
        attrs.update(support,input_forest_recovery_mask=name,forest_recovery_contribution_mask=used)
        out.attrs.update(support)
    if measured_gp:
        from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

        if method=="linear":
            right=anchor.searchsorted(target,side="left")
            left=np.where(anchor.take(right)==target,right,right-1)
            out["baseline_linear_left_utc_anchor"]=("time",anchor.values[left],{"time_basis":"UTC"})
            out["baseline_linear_right_utc_anchor"]=("time",anchor.values[right],{"time_basis":"UTC"})
        field_meta=out[context.variable].attrs
        for key in ("uncertainty_variable","uncertainty_scope","ancillary_variables"):
            field_meta.pop(key,None)
        support=dict(spatial_semantics="grid_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                     spatial_support_basis=f"{method} estimate of native measured-residual GP; not an areal observation")
        field_meta.update(support)
        out.attrs.update(support)
    out=maintain_footprint(ds,out)
    result=finish(context,spec,out,dict(method=method,strictly_prior_bracketed_raster_linear_history=history.method=="temporal.raster_linear",
        actual_spatial_gap_predecessor=history.method if spatial else None,
        verified_visible_anchor_source_ids=history.parameters.get("verified_native_visible_UTC_source_ids"),
        verified_actual_raster_nearest_predecessor=history.method=="temporal.raster_nearest",
        verified_earlier_forest_predecessor=forest,
        **({"verified_native_gp_predecessor":True,"conditional_gp_sigma_transferred":False} if measured_gp else {}),
        original_grid_footprint_preserved=True,independently_requested_b_utc_labels=len(target),
        new_baseline_queries=int(is_new.sum()),temporal_extrapolation=False),start)
    if measured_gp or (forest and method in {"ffill","linear"}):
        # A native GP conditional spread or forest input error does not
        # certify the new clock, nor should an inherited attr name a dropped field.
        metadata=result.data.dataset[context.variable].attrs
        for key in ("uncertainty_variable","uncertainty_scope","ancillary_variables"):
            metadata.pop(key,None)
    return result
    if measured_gp:
        # The old variance described a fit at the original instant, not the
        # new time.  finish() must not restore the detached parent pointer.
        for key in ("uncertainty_variable","uncertainty_scope","ancillary_variables"):
            result.data.dataset[context.variable].attrs.pop(key,None)
    return result
