"""Exact reviewed successors use charted UTC instants, not moved interval values."""
from dataclasses import replace

import numpy as np
import pandas as pd

from .raster_linear_instant_scope import checked_scope,KEY
from .raster_linear_baseline_successor import maintain_footprint

NEAREST_SWITCH="_verified_raster_nearest_native_baseline_successor"
NEAREST_RECEIPT="verified_native_nearest_anchors"
DQM_NEAREST_SWITCH="_verified_raster_nearest_dqm_instantaneous"


def _clock(context,targets,*,minimum=1):
    from .raster_reconstruction_task import grid_edges

    ds=context.sources[0].dataset
    field=ds[context.variable]
    if (field.dims!=("time","lat","lon") or set(field.coords)!=set(field.dims)
            or ds.attrs.get("crs")!="EPSG:4326" or not field.attrs.get("physical_variable")
            or not field.attrs.get("units")
            or any(k in field.attrs for k in ("recovery_mask","uncertainty_variable","ancillary_variables"))):
        raise ValueError("Separate UTC queries need the actual finite physical raster and supported native geometry")
    for axis in ("lat","lon"):
        attr=ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")
        if not attr or attr not in ds:
            raise ValueError("Separate UTC queries need the original native bounded spatial footprint")
        grid_edges(ds,axis)
    if any(not isinstance(x,str) or len(x)<13 or ":" not in x for x in targets):
        raise ValueError("Separate UTC queries need explicit actual datetime labels")
    attrs=checked_scope(replace(context,parameters=dict(context.parameters,**{KEY:True})),targets,min_targets=minimum)
    return ds, pd.DatetimeIndex(field.time.values),pd.DatetimeIndex(targets),attrs


def checked_pm_projection(context,targets,*,allow_exact=False):
    source=context.sources[0]
    event=source.history[-1] if source.history else None
    if event is None or event.method!="constraint.series_nonnegative":
        return None
    field=source.dataset[context.variable]
    if (context.model_constraints.get("nonnegative") is not True
            or source.dataset.attrs.get("source_role") not in {"simulation","forecast","model_estimate"}
            or field.attrs.get("physical_variable")!="mass_concentration_of_pm2p5_ambient_aerosol_in_air"
            or not event.parameters.get("clipped_values") or bool((field<0).any())):
        raise ValueError("Raster-linear after clipping needs an actual explicitly nonnegative native PM2.5 model with changed values")
    ds,raw,wanted,attrs=_clock(context,targets)
    new=int((~wanted.isin(raw)).sum())
    if not new and not (allow_exact and wanted.equals(raw)):
        raise ValueError("No new projected raster UTC instants; use the exact time selector for an existing subset")
    return ds,attrs,new


def checked_projected_pm_nearest(context, targets, *, allow_exact=False):
    """Select verified live modeled PM donors; never use nearest endpoint extension."""
    bundle,=context.sources
    event=bundle.history[-1] if bundle.history else None
    ds=bundle.dataset
    f=ds[context.variable]
    role={"simulation","forecast","model_estimate"}
    if (event is None or event.method!="constraint.series_nonnegative"
            or f.attrs.get("temporal_semantics",ds.attrs.get("temporal_semantics"))!="instantaneous"
            or f.attrs.get("physical_variable")!="mass_concentration_of_pm2p5_ambient_aerosol_in_air"):
        return None
    if (context.model_constraints.get("nonnegative") is not True
            or ds.attrs.get("source_role") not in role
            or f.attrs.get("source_role",ds.attrs.get("source_role")) not in role
            or not isinstance(ds.attrs.get("source_id"),str) or not ds.attrs["source_id"].strip()
            or f.attrs.get("units") not in {"ug/m3","µg/m³"}
            or type(event.parameters.get("clipped_values")) is not int
            or not 0 < event.parameters["clipped_values"] <= f.size or bool((f<0).any())):
        raise ValueError("PM2.5 nearest requires the actual authorized finite nonnegative projection on native model values")
    proof=_clock(context,targets)
    source,native,wanted,_=proof
    keep={context.variable}
    for axis in ("lat","lon"):
        keep.add(source[axis].attrs.get("bounds") or source[axis].encoding.get("bounds"))
    if set(source.data_vars)-keep:
        raise ValueError("Projected PM2.5 nearest cannot move unrelated quality lines or a pre-projection uncertainty array")
    if wanted.isin(native).all():
        if allow_exact and native.equals(wanted):
            return proof
        raise ValueError("No new projected PM2.5 UTC labels; use exact existing time selection for that subset")
    hi=native.searchsorted(wanted,side="left").clip(1,len(native)-1)
    lo=hi-1
    elapsed=native.as_unit("ns").asi8
    query=wanted.as_unit("ns").asi8
    if np.any(query-elapsed[lo]==elapsed[hi]-query):
        raise ValueError("Projected PM2.5 nearest cannot silently choose between tied donors")
    return proof


def checked_native_median_nearest(context,targets):
    """A verified spatial-only median changes values, never time support."""
    bundle=context.sources[0]
    event=bundle.history[-1] if bundle.history else None
    if event is None or event.method!="spatial.median_filter":
        return None
    field=bundle.dataset[context.variable]
    if (field.attrs.get("temporal_semantics",bundle.dataset.attrs.get("temporal_semantics"))
            in {"mean","interval_mean","accumulation","interval_total"}):
        return None  # The existing exact interval selector independently verifies this.
    if (event.parameters.get("original_verified_native_utc_instants") is not True
            or event.parameters.get("temporal_mixing") is not False
            or event.parameters.get("independent_spatial_planes")!=field.sizes["time"]):
        raise ValueError("Spatial median to nearest needs a live spatial-only median of actual UTC instants")
    try:
        scope=_clock(context,targets)
    except (ValueError,TypeError,KeyError) as error:
        raise ValueError("Spatial median to nearest needs finite UTC anchors bracketing every requested instant") from error
    source,_,_,_=scope
    keep={context.variable}
    for axis in ("lat","lon"):
        keep.add(source[axis].attrs.get("bounds") or source[axis].encoding.get("bounds"))
    if set(source.data_vars)-keep:
        raise ValueError("Spatial median to nearest cannot discard unrelated or unreconciled measurements")
    return scope


def checked_nearest_producer(context,targets,*,allow_exact=False):
    if context.parameters.get(NEAREST_SWITCH) is not True:
        if context.parameters.get(DQM_NEAREST_SWITCH) is not True:
            return None
        source = context.sources[0].dataset
        field = source[context.variable]
        if field.attrs.get("temporal_semantics", source.attrs.get("temporal_semantics")) in {
            "mean", "interval_mean", "accumulation", "interval_total"}:
            return None  # Exact interval selection is verified independently; it may never move the UTC bounds.
    ds,native,desired,attrs=_clock(context,targets,minimum=3)
    if not np.all(np.diff(desired.values)==np.timedelta64(1,"h")):
        raise ValueError("Second nearest query needs the first raster product's verified exact hourly anchors")
    if desired.isin(native).all() and not (allow_exact and desired.equals(native)):
        raise ValueError("No new first raster-nearest UTC labels; select existing instants without resampling")
    return ds,native,desired,attrs


def record_nearest_producer(out,scope,variable):
    ds,native,desired,attrs=scope
    hi=native.searchsorted(desired,side="left").clip(1,len(native)-1)
    lo=hi-1
    raw_utc=native.as_unit("ns").asi8
    requested_utc=desired.as_unit("ns").asi8
    pos=np.where(requested_utc-raw_utc[lo] <= raw_utc[hi]-requested_utc,lo,hi)
    if not np.array_equal(out[variable].values,ds[variable].values[pos]):
        raise ValueError("First raster nearest engine did not use the verified original UTC donors")
    result=maintain_footprint(ds,out)
    result.time.attrs.update(attrs)
    result["raster_nearest_original_utc_donor"]=("time",native.values[pos],{"time_basis":"UTC"})
    from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

    had_area = ds[variable].attrs.get("spatial_semantics") in {"cell_mean","flux"}
    for meta in (result.attrs,result[variable].attrs):
        meta.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
        if had_area:
            meta.update(areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                        spatial_support_basis="Modeled nearest estimates at new UTC instants; not independently verified areal values")
    return result
