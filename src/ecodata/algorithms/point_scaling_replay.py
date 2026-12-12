"""Exact two-parent grid sampling replay with a surveyed, nonnumerical geometry input."""
import numpy as np
import xarray as xr
from pyproj import CRS

GRID_TO_POINTS = "bridge.grid_to_points"
POINT_SCALING = "bias.xsdba_scaling"
POINT_QDM = "bias.xsdba_qdm"
POINT_RATIO = "bias.prior_series_ratio"
POINT_AFFINE = "bias.prior_series_affine"
POINT_MONTHLY_RATIO = "bias.prior_series_monthly_ratio"
POINT_SERIES_CONSUMERS = frozenset({POINT_RATIO, POINT_AFFINE, POINT_MONTHLY_RATIO})
SURVEY_REPLAY_CONSUMERS = POINT_SERIES_CONSUMERS | {POINT_SCALING, POINT_QDM}
_VERIFIED_SURVEY_QDM = object()
_VERIFIED_SURVEY_QDM_KEY = "_verified_survey_qdm"
SURVEYED_ROLE = "surveyed_geometry"
SURVEYED_ID = "surveyed_location_id"
_MAX_SITES = 1000


def _index(row):
    name = row["parameters"]["source"]
    if not name.startswith("source") or not name[6:].isdigit():
        raise ValueError("Surveyed point replay requires explicitly bound original sources")
    return int(name[6:])


def compile_point_prefix(records, key):
    """The 2nd parent is one immutable geometry source, not another working field."""
    row = records[key]
    if row["operation"] not in SURVEY_REPLAY_CONSUMERS or len(row["parents"]) != 1:
        return None
    sink, = row["parents"]
    spatial = records[sink]
    if spatial["operation"] != GRID_TO_POINTS or len(spatial["parents"]) != 2:
        return None
    physical, geo = spatial["parents"]
    if (physical == geo or any(records[edge]["operation"] != "source" for edge in (physical, geo))
            or set(spatial["parameters"]) - {"method"}
            or spatial["parameters"].get("method", "linear") not in {"nearest", "linear"}):
        raise ValueError("Surveyed point history replay requires one direct grid source, one immutable surveyed geometry and one approved sampler")
    if (row["operation"] in (POINT_SERIES_CONSUMERS | {POINT_QDM}) and spatial["parameters"].get("method", "linear") != "linear"):
        raise ValueError("Surveyed QDM and prior series replay are verified only with the linear sampler")
    return dict(root_index=_index(records[physical]), geometry_index=_index(records[geo]), sink=sink,
                algorithm=row["operation"], records={
                    sink:spatial,
                    physical:dict(records[physical],parameters={"source":"source0"}),
                    geo:dict(records[geo],parameters={"source":"source1"})})


def _site_labels(geometry, size):
    available = [name for name in (SURVEYED_ID, "station_id") if name in geometry]
    if not available or not all(geometry[name].dims == ("point",) for name in available):
        raise ValueError("Surveyed geometry requires its fixed station IDs on the ordered point axis")
    vals = np.array([str(value).strip() for value in geometry[available[0]].values])
    if (vals.size != size or len(set(vals)) != size or set(vals) & {"","None","nan","NaT","UNKNOWN"}
            or any(not np.array_equal(geometry[name].values.astype(str), vals) for name in available)):
        raise ValueError("Surveyed point identities must be unique, fixed and unambiguous")
    return vals


def prepare_surveyed_points(raw, historical, reference, geometry, application, bundle, variable, method):
    """Bind actual active coordinates to the same independently surveyed historical sites."""
    from .prior_graph_replay import _field, _meta, _RESERVED

    geometry_tags = [geometry.attrs, *(field.attrs for field in geometry.variables.values())]
    if (geometry.attrs.get("source_role") != SURVEYED_ROLE or not geometry.attrs.get("source_id")
            or geometry.attrs.get("source_id") in {raw.attrs.get("source_id"), reference.attrs.get("source_id")}
            or set(geometry.data_vars) - {SURVEYED_ID}
            or set(geometry.coords) - {"point","lat","lon","station_id"}
            or set(geometry.dims) != {"point"}
            or any(str(attrs.get(attr, "")).strip().casefold() in _RESERVED
                   for attrs in geometry_tags for attr in ("split","role","source_role","ecodata_resource_role","ecodata_resource_provenance"))
            or any(str(attrs.get("protected","")).strip().casefold() in {"true","1"} for attrs in geometry_tags)):
        raise ValueError("Surveyed point historical replay needs separate immutable surveyed geometry, with no measured or held values")
    if not all(ds.attrs.get("crs") for ds in (raw,historical,reference,geometry,application)):
        raise ValueError("Matching declared CRS required on both forecast periods, survey and measured points")
    declared = CRS.from_user_input(geometry.attrs["crs"])
    if (not declared.is_geographic or any(
            not CRS.from_user_input(ds.attrs["crs"]).equals(declared) for ds in (raw,historical,reference,application))):
        raise ValueError("Surveyed point replay is limited to one matching declared geographic CRS")
    shape = geometry.sizes["point"]
    ids = _site_labels(geometry, shape)
    gauge_ids = _site_labels(reference, shape)
    if not 1 <= shape <= _MAX_SITES or not np.array_equal(ids, gauge_ids):
        raise ValueError("Independent training gauge station IDs differ from the actual surveyed point order")
    for ds in (raw,historical):
        field = _field(ds, variable)
        if (field.dims != ("time","lat","lon") or ds.attrs.get("source_role") not in {"forecast","simulation","model_estimate"}
                or _meta(ds,variable,"spatial_semantics") != "grid_estimate"
                or _meta(ds,variable,"data_kind") != "continuous"):
            raise ValueError("Surveyed point replay requires explicitly identified uncalibrated continuous forecast grid estimates")
        if not np.isfinite(field.values).all():
            raise ValueError("Surveyed point replay needs complete finite original forecast fields")
    for ds in (reference,application):
        if _field(ds,variable).dims != ("time","point") or _meta(ds,variable,"spatial_semantics") != "point":
            raise ValueError("Surveyed point replay requires original point observations and the true sampled model point product")
        if not np.array_equal(ds.point.values, np.arange(shape)) or not np.isfinite(ds[variable]).all():
            raise ValueError("Surveyed point replay requires exact ordered point support and complete numeric pairs")
    coords = {}
    for axis, limits in (("lat",(-90,90)),("lon",(-180,180))):
        if (axis not in geometry.coords or geometry[axis].dims != ("point",)
                or axis not in reference.coords or reference[axis].dims != ("point",)
                or axis not in application.coords or application[axis].dims != ("point",)):
            raise ValueError("Surveyed point replay needs actual labeled surveyed point coordinates")
        labels = np.asarray(geometry[axis].values,dtype=float)
        grid = np.asarray(raw[axis].values,dtype=float)
        if (not np.isfinite(labels).all() or not np.isfinite(grid).all() or raw[axis].dims != (axis,)
                or not np.all(np.diff(grid)>0) or len(grid)<2
                or np.any((labels<limits[0]) | (labels>limits[1])) or np.any((labels<grid.min()) | (labels>grid.max()))):
            raise ValueError("Surveyed point replay may not extrapolate outside the finite declared grid centers")
        if (not np.array_equal(labels, application[axis].values)
                or not np.array_equal(labels, reference[axis].values)):
            raise ValueError("Surveyed point replay point coordinates differ from the independently surveyed locations")
        coords[axis] = ("point", labels)
    if len(set(zip(coords["lat"][1],coords["lon"][1]))) != shape:
        raise ValueError("Surveyed point replay requires distinct surveyed locations")
    steps = [event for event in bundle.history if event.method == GRID_TO_POINTS]
    if (len(steps)!=1 or steps[0].parameters.get("point_count") != shape
            or steps[0].parameters.get("method") != method):
        raise ValueError("Surveyed point replay requires the actual upstream point sampling receipt for the approved method")
    sanitized = xr.Dataset(coords=dict(point=np.arange(shape), **coords),attrs={"crs":geometry.attrs["crs"]})
    return sanitized, ids, dict(survey_source_id=geometry.attrs["source_id"],site_count=shape,
                                 site_ids=ids.tolist(),sampling_method=method,no_extrapolation=True,geometry_used_measurements=False)


def attach_survey_id(sampled, clean_geometry, ids, variable):
    for name in ("lat","lon","point"):
        if not np.array_equal(sampled[name].values,clean_geometry[name].values):
            raise ValueError("Historical point sampler lost exact surveyed coordinates")
    out = sampled.assign_coords(station_id=("point",ids))
    out[variable].attrs = dict(sampled[variable].attrs, source_role="model_estimate")
    return out



def verify_qdm_temperature_scope(raw, earlier, measured, variable, context, site_count):
    """Bound QDM to continuous daily mean air temperature on a small surveyed network."""
    import pandas as pd

    from .prior_graph_replay import _meta
    from .station_series import _intervals, _regular_times

    if context.parameters.get("adjustment_kind","+") != "+":
        raise ValueError("Surveyed daily temperature QDM is verified only for additive adjustment")
    if site_count > 32:
        raise ValueError("Surveyed QDM requires a bounded network of no more than 32 checked locations")
    day = np.timedelta64(1,"D")
    for dataset in (raw, earlier, measured):
        if (_meta(dataset,variable,"units") != "K" or _meta(dataset,variable,"physical_variable") != "air_temperature"
                or _meta(dataset,variable,"temporal_semantics") != "interval_mean"
                or np.any(dataset[variable].values <= 0.0)):
            raise ValueError("Surveyed QDM requires positive daily mean air temperature in explicit kelvin")
        times = _regular_times(dataset,dataset[variable],day)
        _, bounds, label = _intervals(dataset,times,day,required=True)
        if label != 0 or not np.array_equal(times,times.astype("datetime64[D]")):
            raise ValueError("Surveyed QDM requires contiguous actual 24-hour UTC midnight-start intervals")
        if dataset is earlier:
            begin,end = map(pd.Timestamp,(bounds.values[0,0],bounds.values[-1,1]))
            years = pd.DatetimeIndex(times).year
            if not any(begin <= pd.Timestamp(int(year),1,1) and end >= pd.Timestamp(int(year)+1,1,1)
                       for year in np.unique(years)):
                raise ValueError("Surveyed QDM requires at least one complete earlier year")


def verify_qdm_paired_variation(transformed, measured, variable, nquantiles):
    """Require adequate distinct earlier data at every actual retained survey site."""
    if nquantiles not in {10,20,50}:
        raise ValueError("Surveyed QDM uses only the registered quantiles configuration")
    for dataset in (transformed,measured):
        if any(len(np.unique(values)) < 2*nquantiles for values in dataset[variable].transpose("point","time").values):
            raise ValueError("Surveyed QDM needs enough distinct paired earlier samples at each point")


def verify_prior_rain_site_scope(raw, earlier, measured, variable, site_count):
    """One independently surveyed daily rain station; no areal or model-as-truth shortcut."""
    import pandas as pd

    from .prior_graph_replay import _meta
    from .station_series import _intervals, _regular_times

    if site_count != 1:
        raise ValueError("Surveyed prior rain calibration is verified at exactly one actual independent gauge")
    day = np.timedelta64(1,"D")
    for dataset in (raw,earlier,measured):
        if (_meta(dataset,variable,"units") != "mm/day"
                or _meta(dataset,variable,"physical_variable") != "precipitation_amount"
                or _meta(dataset,variable,"temporal_semantics") not in {"accumulation","interval_mean","rate"}
                or not _meta(dataset,variable,"physical_definition")
                or np.any(dataset[variable].values < 0)):
            raise ValueError("Surveyed rain calibration requires actual nonnegative daily precipitation in mm/day, with matched 24-hour physical support")
        clock = _regular_times(dataset,dataset[variable],day)
        _, bounds, label = _intervals(dataset,clock,day,required=True)
        if label != 0 or not np.array_equal(clock,clock.astype("datetime64[D]")):
            raise ValueError("Surveyed rain calibration requires contiguous verified 24-hour UTC midnight-start support")
        if dataset is earlier:
            start,stop=map(pd.Timestamp,(bounds.values[0,0],bounds.values[-1,1]))
            if not any(start <= pd.Timestamp(int(year),1,1) and stop >= pd.Timestamp(int(year)+1,1,1)
                       for year in np.unique(pd.DatetimeIndex(clock).year)):
                raise ValueError("Surveyed rain calibration requires at least one complete earlier UTC year")
