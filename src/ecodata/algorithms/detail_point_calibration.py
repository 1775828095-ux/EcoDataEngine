"""Three point-trained consumers of one genuinely selected original Detail snapshot."""
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT, uses_unverified_centre_support
from .detail_weather_forest import TEMPERATURES
from .gp_observation_interpolation_parent import RESOURCE
from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import _selection_context, grid_edges
from .station_rf_native_roles import _is_surface

DETAIL = "fusion.spatiotemporal_detail"
SELECT = "bridge.select_time"
GP = "fusion.gp_residual"
AFFINE = "bias.station_affine"
JOINT = "fusion.station_rf_joint"
CALIBRATORS = {GP, AFFINE, JOINT}


def bind(context, method, *, is_live):
    if len(context.sources)!=1:
        return context,None
    bundle,=context.sources
    ds=bundle.dataset
    attrs=ds.attrs
    if not is_live:
        if attrs.get("data_role")=="spatiotemporal_reconstruction" or any(
                t.method==DETAIL for t in bundle.history[-2:]):
            raise SchemaError("Point calibration requires actual live selected Detail at one original UTC; not an archive or an entire time series")
        return context,None
    from .station_rf_model_feature import _checked_raw_station

    if tuple(h.method for h in bundle.history[-2:])!=(DETAIL,SELECT):
        raise SchemaError("Point calibration requires actual live selected Detail, not a detached background")
    detail,selection=(event.parameters for event in bundle.history[-2:])
    known=detail.get("native_detail_sources_for_selected_quality")
    original=ds.get(context.variable)
    if (not isinstance(known,(tuple,list)) or len(known)!=4 or len(set(known))!=4
            or detail.get("coarse_constraint")!="exact declared cell-mean operator"
            or detail.get("reference_used") is not False
            or selection.get("selected_steps")!=1 or selection.get("interpolated") is not False
            or attrs.get("data_role")!="spatiotemporal_reconstruction"
            or attrs.get("crs")!="EPSG:4326" or not _identity(ds)
            or original is None or original.attrs.get("physical_variable") not in TEMPERATURES
            or original.attrs.get("units")!="K" or original.attrs.get("spatial_semantics")!="cell_mean"
            or uses_unverified_centre_support(ds,context.variable) or _protected(attrs,original.attrs)
            or original.size>4096 or not np.isfinite(original.values).all()):
        raise SchemaError("Point calibration needs the verified actual live selected Detail temperature with its unprotected original area support")
    c=_selection_context(context)
    ds=c.sources[0].dataset
    f=ds[context.variable]
    if not _is_surface(ds,f):
        raise SchemaError("Point calibration needs a live bounded original surface temperature at one same exact UTC, not a layer or interval")
    for axis in ("lat","lon"):
        bounds=ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")
        if not bounds or bounds not in ds:
            raise SchemaError("Point calibration cannot sample an alleged actual live selected Detail area without original bounds")
        grid_edges(ds,axis)
    raw=(c.parameters.get(RESOURCE) if method==GP else
         c.parameters.get("calibration_observations") if method==AFFINE else c.observations)
    if isinstance(raw,xr.Dataset):
        from ecodata.io.structures import table_frame
        table=table_frame(raw);table.attrs.update(raw.attrs);raw=table
    basis={"utc","z","etc/utc","+00:00"}
    clocks=({str(raw.attrs[k]).strip().casefold() for k in ("time_basis","timezone") if raw.attrs.get(k)}
            if isinstance(raw,pd.DataFrame) else set())
    if (not _checked_raw_station(raw,f) or not clocks or not clocks<=basis
            or sha256(_identity(raw).encode()).hexdigest() in known
            or any(not np.isfinite(raw[key].to_numpy(dtype=float)).all() for key in ("latitude","longitude","value"))):
        raise SchemaError("Detail point calibration needs independent valid original unprotected measured thermometers on the actual surface")
    when=pd.DatetimeIndex(pd.to_datetime(raw.time,utc=True,errors="coerce")).tz_localize(None)
    if when.hasnans or not np.all(when.values==f.time.values):
        raise SchemaError("Detail point calibration needs independent stations at the same exact UTC")
    for col,axis in (("latitude","lat"),("longitude","lon")):
        if not raw[col].between(float(f[axis].min()),float(f[axis].max()),inclusive="both").all():
            raise SchemaError("Detail point calibration needs all independent stations inside actual native model centre support, no extrapolation")
    params={**c.parameters,"observation_crs":"EPSG:4326"}
    if method==GP:
        # The named independent resource is already verified here. A generic
        # interpolation GP reader must not bind the resource again.
        params.pop(RESOURCE,None)
    if method in {GP,AFFINE} and c.auxiliaries:
        raise SchemaError("Detail point calibration only uses actual Detail and its independent thermometers; undeclared alternate predictors are not allowed")
    if method==JOINT:
        if (len(c.auxiliaries)!=1 or not _identity(c.auxiliaries[0])
                or sha256(_identity(c.auxiliaries[0]).encode()).hexdigest() in known
                or c.auxiliaries[0].attrs.get("source_role") not in {"forecast","simulation","model_estimate"}):
            raise SchemaError("Detail joint forest needs separate independent original forecast weather at the same UTC")
    c=replace(c,observations=raw,parameters=params)
    return c,dict(selected_live_detail_trained_on_distinct_original_same_utc_surface=True,
                  selected_live_detail_input_support="cell_mean",
                  point_sampling_is_not_an_areal_observation_operator=True,
                  selected_live_detail_UTC=str(f.time.values))


def output(result, context, receipt):
    if receipt is None:
        return result
    z=result.data.dataset.copy(deep=False)
    attrs=dict(spatial_semantics="grid_estimate",source_role="model_estimate",
               data_role="point_conditioned_model_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
               ecodata_resource_provenance="model_estimate",
               physical_definition="station-conditioned model centre estimate; not a measured value or a cell-mean product")
    z=z.assign_attrs(attrs)
    z[context.variable]=z[context.variable].assign_attrs(**attrs,source_spatial_semantics="cell_mean",
                                                          cell_methods="lat: lon: point time: point")
    z["time"].attrs.update(time_basis="UTC",timezone="UTC")
    return replace(result,data=EcoDataBundle(z,result.data.history),report={**result.report,**receipt,
                                                                           "destination_area_statistic_verified":False})
