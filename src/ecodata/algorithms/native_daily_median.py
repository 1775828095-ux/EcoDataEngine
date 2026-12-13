"""Spatial-only median on a genuine complete daily UTC model series."""
import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import median_filter

from ecodata.core.exceptions import SchemaError
from .raster_reconstruction_task import _utc_declared
from .open_source_spatial import finish
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT


def actual_daily_median(context):
    if len(context.sources)!=1:
        return None
    b=context.sources[0]
    ds=b.dataset
    f=ds.get(context.variable)
    if (f is not None and f.dims == ("time", "lat", "lon") and f.sizes["time"] >= 3
            and f.attrs.get("temporal_semantics") in {"interval_total", "accumulation"}
            and context.semantic_type == "continuous" and not b.history
            and min(f.sizes["lat"], f.sizes["lon"]) >= 3):
        from .daily_model_native_missing import checked_whole_missing_day
        whole = checked_whole_missing_day(ds, context.variable, context.parameters.get("verified_station_target"),
                                         allow_spatial_holes=False)
        if whole is not None:
            return ds
    if (f is None or f.dims!=("time","lat","lon") or f.sizes["time"]<3
            or ds.attrs.get("source_role") not in {"model_estimate","simulation","forecast"}
            or f.attrs.get("temporal_semantics") not in {"interval_mean","instantaneous"}):
        return None
    if b.history:
        live=b.history[-1]
        verified_bias = {"bias.xsdba_scaling": "Scaling", "bias.xsdba_dqm": "DetrendedQuantileMapping",
                         "bias.xsdba_eqm": "EmpiricalQuantileMapping", "bias.xsdba_qdm": "QuantileDeltaMapping"}
        if live.method in verified_bias:
            if (ds.attrs.get("bias_adjustment_applied") != live.method
                    or live.parameters.get("method") != verified_bias[live.method]
                    or live.parameters.get("application_samples") != f.sizes["time"]
                    or live.parameters.get("training_application_overlap") != 0
                    or live.parameters.get("test_used_for_fitting") is not False
                    or f.attrs.get("temporal_semantics") != "interval_mean"
                    or f.attrs.get("physical_variable") != "air_temperature" or f.attrs.get("units") != "K"):
                raise SchemaError("Daily spatial median requires the actual Kelvin daily-mean prior fit receipt")
            if live.method != "bias.xsdba_scaling":
                _check_quantile_daily_pair(context, ds, f, verified_bias[live.method])
        elif live.method == "reconstruction.grid_gap_linear":
            expected=live.parameters.get("bounded_interior_cells_estimated",0)
            recovered=ds.get("grid_gap_recovered")
            if (not expected or live.parameters.get("visible_values_preserved") is not True
                    or live.parameters.get("boundary_nearest_cells")!=0 or recovered is None
                    or recovered.dims!=f.dims or recovered.dtype.kind not in "biu"
                    or not np.isin(recovered.values,[0,1]).all() or int(recovered.sum())!=expected):
                raise SchemaError("Daily spatial median needs the actual original bounded interior linear grid recovery mask")
        else:
            return None
    clock=f.time
    bounds=clock.attrs.get("bounds") or clock.encoding.get("bounds")
    if (context.semantic_type!="continuous" or f.size>2_000_000 or min(f.sizes["lat"],f.sizes["lon"])<3
            or not _utc_declared(ds,f) or clock.dtype.kind!="M" or np.isnat(clock.values).any()
            or not np.all(clock.values[1:]>clock.values[:-1]) or not all(f.attrs.get(key) for key in ("units","physical_variable"))
            or not np.isfinite(f).all()):
        raise SchemaError("Daily spatial median needs finite contiguous actual UTC daily fields and matching physical units")
    if f.attrs["temporal_semantics"]=="interval_mean":
        if not bounds or bounds not in ds:
            raise SchemaError("Daily spatial median needs the actual native UTC bounds")
        edges=ds[bounds]
        if edges.shape!=(clock.size,2) or edges.dims[0]!="time" or edges.dtype.kind!="M":
            raise SchemaError("Daily spatial median needs confirmed actual UTC windows, not inferred dates")
        start,end=edges.values.T
        if (np.isnat(edges).any() or not np.array_equal(clock.values,start) or not np.array_equal(start,start.astype("datetime64[D]"))
                or not np.all(end-start==np.timedelta64(1,"D")) or not np.array_equal(start[1:],end[:-1])):
            raise SchemaError("Daily spatial median needs true continuous midnight-to-midnight UTC mean windows")
    elif bounds or {"time_bounds","time_bnds"}&set(ds.variables):
        raise SchemaError("Spatial median for a true UTC instant series cannot carry interval bounds")
    for name in ("lat","lon"):
        if f[name].dims!=(name,) or not np.isfinite(f[name]).all() or not np.all(np.diff(f[name].values)>0):
            raise SchemaError("Daily spatial median needs ordered actual rectilinear spatial coordinates")
    return ds


def _check_quantile_daily_pair(context, application, field, method):
    """See the original CF intervals actually fitted, not just same-sized prior data."""
    from .prior_graph_replay import _bounds, _training_only

    c = context.parameters
    sources = c.get("prior_resources", {})
    var = context.variable
    forecast_id = application.attrs.get("source_id")
    if not isinstance(sources, dict) or not forecast_id or c.get("calibration_source_id") != forecast_id:
        raise SchemaError(f"{method} daily spatial median needs explicitly matched original earlier model and measured daily resources")
    earlier, truth = (sources.get(role) for role in ("historical_simulation", "training_reference"))
    if (not isinstance(earlier, xr.Dataset) or not isinstance(truth, xr.Dataset)
            or earlier.attrs.get("source_id") != forecast_id or not truth.attrs.get("source_id")
            or truth.attrs.get("source_id") == forecast_id):
        raise SchemaError(f"{method} daily spatial median needs distinctly identified earlier model and measured daily resources")
    previous = []
    for role, ds in (("historical_simulation", earlier), ("training_reference", truth)):
        actual = ds.get(var)
        fitted = c.get(role)
        try:
            _training_only(ds, var, role)
            edges = _bounds(ds, var)
        except (ValueError, TypeError, KeyError) as exc:
            raise SchemaError(str(exc)) from exc
        if (not isinstance(fitted, xr.DataArray) or actual is None or not actual.equals(fitted)
                or actual.dims != field.dims or actual.time.size < 20 or not _utc_declared(ds, actual)
                or any(not actual[d].equals(field[d]) for d in field.dims if d != "time")
                or actual.attrs.get("units") != "K" or actual.attrs.get("temporal_semantics") != "interval_mean"
                or actual.attrs.get("physical_variable") != "air_temperature"
                or not np.isfinite(actual).all() or (actual <= 0).any()
                or edges is None or not np.array_equal(actual.time.values, edges[:, 0])
                or not np.array_equal(edges[:, 0], edges[:, 0].astype("datetime64[D]"))
                or not np.all(edges[:, 1] - edges[:, 0] == np.timedelta64(1, "D"))
                or not np.array_equal(edges[1:, 0], edges[:-1, 1])
                or edges[-1, 1] > field.time.values[0]):
            raise SchemaError(f"{method} daily spatial median needs the actual fitted earlier UTC Kelvin midnight-to-midnight native means")
        previous.append(edges)
    if not np.array_equal(*previous):
        raise SchemaError(f"{method} daily spatial median earlier model and measured daily interval bounds differ")


def daily_median_result(context,spec,ds,started,*,hourly=False):
    out=ds.copy(deep=True)
    name=context.variable
    o=out[name]
    interval_amount = o.attrs["temporal_semantics"] in {"interval_total", "accumulation"}
    unknown = np.isnan(o.values).all(axis=(1, 2)) if interval_amount else np.zeros(o.sizes["time"], dtype=bool)
    # Only filter actual complete source planes, never interpret a missing
    # interval as zero rainfall or mix neighbouring temporal bins.
    values = o.values.copy()
    values[~unknown] = median_filter(values[~unknown], size=(1,3,3), mode="reflect")
    o.values = values
    role=dict(spatial_semantics="grid_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,source_role="model_estimate",
        ecodata_resource_provenance="model_estimate",spatial_support_basis="independent local 3x3 centre median; not an areal statistic")
    out.attrs.update(role);o.attrs.update(role)
    mask=o.attrs.pop("recovery_mask",None)
    live=context.sources[0].history
    if live and live[-1].method=="reconstruction.grid_gap_linear":
        mask="grid_gap_recovered"
    if mask:
        if mask not in out or out[mask].dims!=o.dims:
            raise SchemaError("Daily spatial median cannot retain a misaligned original recovery marker")
        o.attrs["before_spatial_median_recovery_mask"]=mask
    remove=[n for n, a in out.data_vars.items() if n != name and a.dims==o.dims and (
        (n=="uncertainty" or "uncertainty_kind" in a.attrs)
        and a.attrs.get("uncertainty_for_variable",name)==name)]
    out=out.drop_vars(remove)
    moment=o.attrs["temporal_semantics"]=="instantaneous"
    return finish(context,spec,out,dict(source_utc_daily_support=not moment and not hourly, temporal_mixing=False,
                         **({"source_utc_hourly_support":True} if hourly else {}),
                         original_verified_native_utc_instants=moment,
                         destination_area_statistic_verified=False, excluded_uncertainty=remove,
                         native_bounded_daily_model_amount=interval_amount,
                         unknown_model_days_preserved=int(unknown.sum()),
                         independent_spatial_planes=int((~unknown).sum())),started)
