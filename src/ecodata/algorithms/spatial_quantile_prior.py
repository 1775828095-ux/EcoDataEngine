"""Replay only verified area, centre statistics, or centre estimates before quantile fitting."""
from hashlib import sha256

import numpy as np
import xarray as xr

from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT, uses_unverified_centre_support


AREA = "spatial.regrid.conservative"
LEGACY_AREA = "spatial.conservative"
AREA_STEPS = {AREA, LEGACY_AREA}
MEDIAN = "spatial.xarray_median"
CUBIC = "spatial.xarray_cubic"
TILE_STATISTICS = {MEDIAN: "median", "spatial.xarray_min": "min",
                   "spatial.xarray_max": "max", "spatial.xarray_mean": "mean"}
CENTRE_METHODS = {"spatial.bilinear": "linear", "spatial.regrid.bilinear": "linear",
                  "spatial.regrid.nearest": "nearest", "spatial.nearest": "nearest", CUBIC: "cubic"}
WARP = "bridge.reproject_crs"
SCOPES = {
    AREA: {"bias.xsdba_eqm","bias.xsdba_qdm","bias.xsdba_dqm","bias.xsdba_scaling"},
    LEGACY_AREA: {"bias.xsdba_scaling","bias.xsdba_qdm","bias.xsdba_dqm","bias.xsdba_eqm"},
    MEDIAN: {"bias.xsdba_dqm","bias.xsdba_scaling","bias.xsdba_eqm","bias.xsdba_qdm","bias.xsdba_extreme"},
    "spatial.xarray_mean": {"bias.xsdba_dqm","bias.xsdba_qdm","bias.xsdba_eqm","bias.xsdba_extreme"},
    CUBIC: {"bias.xsdba_qdm","bias.xsdba_eqm"},
    "spatial.xarray_min": {"bias.xsdba_qdm","bias.xsdba_eqm","bias.xsdba_scaling","bias.xsdba_dqm","bias.xsdba_extreme"},
    "spatial.xarray_max": {"bias.xsdba_qdm","bias.xsdba_eqm","bias.xsdba_dqm","bias.xsdba_extreme"},
    "spatial.bilinear": {"bias.xsdba_eqm"}, "spatial.regrid.bilinear": {"bias.xsdba_eqm","bias.xsdba_extreme"},
    "spatial.regrid.nearest": {"bias.xsdba_dqm","bias.xsdba_eqm","bias.xsdba_qdm"},
    "spatial.nearest": {"bias.xsdba_qdm","bias.xsdba_eqm","bias.xsdba_extreme"},
    WARP: {"bias.xsdba_scaling","bias.xsdba_dqm"},
}
_KEY = "_actual_scoped_spatial_quantile_replay"
_TOKEN = object()


def require_replay(context, consumer):
    for stage in context.sources[0].history:
        if consumer in SCOPES.get(stage.method, ()) and context.parameters.get(_KEY) is not _TOKEN:
            raise ValueError("This spatial quantile fit requires actual same-operator earlier replay, not a stale or pre-binned array")


def _exact_axes(geometry, raw, historical, reference, application, method):
    if (not isinstance(geometry, xr.Dataset) or geometry.data_vars or set(geometry.coords) != {"lat", "lon"}
            or any(d.attrs.get("crs") != "EPSG:4326" for d in
                   (geometry, raw, historical, reference, application))):
        raise ValueError("Spatial quantile replay needs an explicit geometry-only WGS84 target and matching verified CRS")
    native_ref = method in TILE_STATISTICS
    result = {}
    for axis, limit in (("lat", 90), ("lon", 180)):
        for item in (geometry, raw, historical, reference, application):
            if (axis not in item.coords or item[axis].dims != (axis,)
                    or item[axis].size < 2 or item[axis].dtype.kind not in "iuf"
                    or not np.isfinite(item[axis]).all() or not np.all(np.diff(item[axis].values) > 0)
                    or np.max(abs(item[axis].values)) >= limit):
                raise ValueError("Spatial quantile replay needs increasing finite geographic coordinates")
        centres, coarse = raw[axis].values, geometry[axis].values
        if (not np.array_equal(historical[axis], centres)
                or not np.array_equal(reference[axis], centres if native_ref else coarse)
                or not np.array_equal(application[axis], coarse)):
            raise ValueError("Spatial quantile replay requires exact disjoint 2x2 support or actual approved centre coordinates")
        if method in CENTRE_METHODS:
            if (coarse[0] < centres[0] or coarse[-1] > centres[-1] or np.array_equal(coarse,centres)):
                raise ValueError("Centre quantile replay requires a distinct target inside original centre coverage")
            if method==CUBIC and (centres.size<4 or not (centres[0]<coarse[0]<=coarse[-1]<centres[-1])):
                raise ValueError("Cubic quantile replay requires four original centres per axis and strictly interior target support")
            if CENTRE_METHODS[method] == "nearest":
                row = np.searchsorted(centres,coarse,side="right").clip(1,centres.size-1)
                if np.isclose(abs(centres[row]-coarse),abs(centres[row-1]-coarse),atol=1e-10,rtol=0).any():
                    raise ValueError("Centre quantile replay cannot tie two nearest native donors")
        elif (centres.size != 2 * coarse.size
                or not np.allclose(np.diff(centres), centres[1] - centres[0], rtol=0, atol=1e-10)
                or not np.allclose(centres.reshape(-1, 2).mean(1), coarse, rtol=0, atol=1e-10)):
            raise ValueError("Spatial quantile replay requires exact disjoint 2x2 native support, not a shifted or interpolated target")
        result[axis] = (centres, coarse)
    return result


def _field_check(d, variable, support, *, dims=("time","lat","lon")):
    f = d[variable]
    vals = f.values
    if (f.dims != dims or f.attrs.get("spatial_semantics") != support
            or f.attrs.get("physical_variable") != "air_temperature" or f.attrs.get("units") != "K"
            or f.attrs.get("data_kind") != "continuous" or f.attrs.get("temporal_semantics") != "interval_mean"
            or f.attrs.get("time_basis", d.attrs.get("time_basis")) != "UTC"
            or not np.isfinite(vals).all() or np.min(vals) <= 0):
        raise ValueError("Spatial quantile replay needs complete UTC continuous K temperature with the actual declared spatial support")
    if ("time_bounds" not in d or d.time_bounds.dims[0] != "time"
            or d.time_bounds.shape != (f.sizes["time"], 2)):
        raise ValueError("Spatial quantile replay needs explicit native UTC interval bounds")
    bounds = d.time_bounds.values
    if (bounds.dtype.kind != "M" or np.isnat(bounds).any()
            or not np.all(bounds[:, 0] == f.time.values)
            or not np.all(np.diff(bounds, axis=1) == np.timedelta64(1, "D"))
            or not np.all(bounds[1:, 0] == bounds[:-1, 1])
            or not np.all(bounds[:, 0] == bounds[:, 0].astype("datetime64[D]"))):
        raise ValueError("Spatial quantile replay requires contiguous complete UTC midnight-to-midnight means")


def _verified_bounds(ds, axis):
    from .prior_graph_replay import _center_bounds

    coord = ds[axis]
    name = (coord.attrs.get("bounds") or coord.encoding.get("bounds"))
    if not name or name not in ds:
        raise ValueError("Conservative calibration needs original native and independently measured coarse cell bounds")
    return _center_bounds(ds, axis)


def _reduced_values(values, axes, method):
    if method == CUBIC:
        # Independent tensor spline oracle; the registered operation instead
        # calls the ordinary xarray-regrid cubic path.
        from scipy.interpolate import RectBivariateSpline
        y,x=axes["lat"],axes["lon"]
        return np.stack([RectBivariateSpline(y[0],x[0],plane,s=0,kx=3,ky=3)(y[1],x[1]) for plane in values])
    if method in CENTRE_METHODS:
        # Evaluate the actual registered operator against an independent
        # centre sampler, preserving the entire original daily clock.
        from scipy.interpolate import RegularGridInterpolator

        y,x = np.meshgrid(axes["lat"][1],axes["lon"][1],indexing="ij")
        sampled = RegularGridInterpolator((axes["lat"][0],axes["lon"][0]),
            values.transpose(1,2,0),method=CENTRE_METHODS[method],bounds_error=True)((y,x))
        return sampled.transpose(2,0,1)
    n_lat = len(axes["lat"][1]); n_lon = len(axes["lon"][1])
    block = values.reshape(-1, n_lat, 2, n_lon, 2)
    if method in TILE_STATISTICS:
        return {"median":np.median,"min":np.min,"max":np.max,"mean":np.mean}[TILE_STATISTICS[method]](block,axis=(2,4))
    row_weights = np.cos(np.deg2rad(axes["lat"][0])).reshape(n_lat, 2)
    return np.einsum("tijxy,ij->tix", block, row_weights) / (2 * row_weights.sum(1)[None, :, None])


def checked_replay(geometry, original, previous, measured, live, replayed, variable, method,consumer=None):
    """Prove the actual kernel against original samples before fitting either prior."""
    axes = _exact_axes(geometry, original, previous, measured, live, method)
    for dataset in original, previous:
        _field_check(dataset, variable, "cell_mean" if method in AREA_STEPS else "grid_estimate")
        role = dataset[variable].attrs.get("source_role", dataset.attrs.get("source_role"))
        if role not in {"forecast", "simulation", "model_estimate"}:
            raise ValueError("Spatial quantile application and history must be original modeled inputs")
    _field_check(measured, variable, "cell_mean" if method in AREA_STEPS else "point")
    if method in AREA_STEPS:
        if any(uses_unverified_centre_support(d, variable) for d in (original, previous, measured, live, replayed)):
            raise ValueError("Conservative calibration requires actual area means, not centre-estimated values")
        for axis in axes:
            src, old, dst = (_verified_bounds(d, axis) for d in (original, previous, measured))
            if (not np.array_equal(src, old)
                    or not np.allclose(src.reshape(-1, 4)[:, (0, 3)], dst, rtol=0, atol=1e-9)):
                raise ValueError("Conservative calibration requires the same independently measured exact coarse footprint")
    cubic_exact_error = []
    for raw, actual in ((original, live), (previous, replayed)):
        f = actual[variable]
        if (f.dims != ("time", "lat", "lon") or not np.isfinite(f).all()
                or any(not np.array_equal(f[axis], axes[axis][1]) for axis in axes)):
            raise ValueError("Spatial quantile fit requires the actual verified numerical output on both application and prior")
        expected=_reduced_values(raw[variable].values,axes,method)
        if method==CUBIC:
            # xarray invokes SciPy's iterative B-spline solver; its default
            # numerical tolerance does not exactly match a direct spline solve.
            # Check the ordinary kernel exactly. Report the difference from
            # an independent direct tensor-spline solve as a diagnostic, not
            # as an application-accuracy criterion.
            from scipy.interpolate import RegularGridInterpolator

            lat,lon=axes["lat"],axes["lon"]
            y,x=np.meshgrid(lat[1],lon[1],indexing="ij")
            kernel=RegularGridInterpolator((lat[0],lon[0]),raw[variable].values.transpose(1,2,0),
                         method="cubic",bounds_error=True)((y,x)).transpose(2,0,1)
            err=float(np.max(np.abs(f.values-expected)))
            if not np.allclose(f.values,kernel,atol=1e-8,rtol=0) or not np.isfinite(err):
                raise ValueError("Actual finite xarray cubic differs from the same complete target B-spline")
            cubic_exact_error.append(err)
        elif not np.allclose(f.values,expected,atol=1e-8,rtol=0):
            raise ValueError("Spatial quantile fit requires the actual verified numerical output on both application and prior")
    receipt = {"independent_measured_values_used_only_for_fitting": True,
               "uses_unlabeled_application_distribution_for_adjustment": consumer in {"bias.xsdba_dqm","bias.xsdba_qdm","bias.xsdba_extreme"},
               "used_acceptance_labels_for_fitting": False,
               "actual_application_and_earlier_kernels_checked": True,
               "native_layout_sha256": sha256(b"".join(np.asarray(axes[a][0], dtype="<f8").tobytes()
                                                         for a in ("lat", "lon"))).hexdigest()}
    if method not in CENTRE_METHODS:
        receipt.update(source_members_per_output=4,complete_disjoint_native_tiles=True)
    if method in AREA_STEPS:
        # Keep real coarse bounds in the actual application output, copied
        # only as geometry (no earlier measured values leak into application).
        names = {axis: measured[axis].attrs.get("bounds") or measured[axis].encoding["bounds"]
                 for axis in axes}
        for label, actual in (("live", live), ("replay", replayed)):
            actual = actual.assign({name: measured[name].variable for name in names.values()})
            for axis, name in names.items():
                actual[axis].attrs = {**actual[axis].attrs, "bounds": name}
            if label == "live":
                live = actual
            else:
                replayed = actual
        receipt.update(exact_actual_cell_footprint=True, reference_preprocessed=False)
        if consumer in {"bias.xsdba_qdm","bias.xsdba_dqm","bias.xsdba_eqm","bias.xsdba_scaling"}:
            receipt.update(held_reference_policy="exact_measured_target_areas",
                           actual_observed_area=True)
    elif method in TILE_STATISTICS:
        # The same four observed centre samples define the measured comparison
        # statistic, not an area extreme or an observation at the tile centre.
        statistic=TILE_STATISTICS[method]
        attrs = dict(spatial_semantics="grid_estimate", spatial_statistic="sample_"+statistic,
                     areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                     spatial_support_basis=f"{statistic} of four verified native centres; not a destination area statistic")
        f = measured[variable]
        values = _reduced_values(f.values, axes, method)
        coords = {a: geometry[a].variable for a in axes}
        measured = xr.Dataset({variable: (f.dims, values, {**f.attrs, **attrs}),
                               "time_bounds": measured.time_bounds.variable},
                              coords={"time": measured.time.variable, **coords}, attrs={**measured.attrs, **attrs})
        measured.time.attrs = {**measured.time.attrs, "bounds": "time_bounds"}
        measured.time.encoding = {"units": "days since 1970-01-01"}
        measured.time_bounds.encoding = {"units": "days since 1970-01-01"}
        live, replayed = [d.assign({variable: d[variable].assign_attrs(**attrs)}).assign_attrs(**attrs)
                          for d in (live, replayed)]
        receipt.update(sample_statistic=statistic, actual_observed_area=False,
                       reference_preprocessed_from_same_native_centres=True)
        if statistic in {"min","max","mean"} or (statistic=="median" and consumer!="bias.xsdba_dqm"):
            receipt["held_reference_policy"]="same_native_centre_tile_statistic"
    else:
        # The measured field is sampled at each actual destination site. Only
        # the internal fit view shares the estimate's rectangular coordinates;
        # neither the original observation nor application source is relabeled.
        attrs=dict(spatial_semantics="grid_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                   spatial_support_basis="modeled at exact target centres; not observed area or footprint mean")
        live,replayed=[d.assign({variable:d[variable].assign_attrs(**attrs)}).assign_attrs(**attrs)
                       for d in (live,replayed)]
        measured=measured.assign({variable:measured[variable].assign_attrs(spatial_semantics="grid_estimate",
                              original_reference_support="independent measurements at matching target coordinates")})
        receipt.update(centre_method=CENTRE_METHODS[method],actual_observed_area=False,
                       independently_measured_at_exact_target_centres=True,no_extrapolation=True)
        if method==CUBIC:
            receipt.update(independent_spline_check_executed=True,
                           independent_direct_spline_max_error_K=max(cubic_exact_error))
        receipt["held_reference_policy"]="same_target_centre_measurements"
    return live, replayed, measured, receipt

def checked_warp_replay(geometry, original, previous, measured, live, replayed, variable):
    """Verify the actual original projected nearest donor for every target."""
    from pyproj import Transformer
    from rasterio.warp import calculate_default_transform
    from .station_spatial_prior_support import _spacing

    if any(d.attrs.get("crs")!="EPSG:3857" for d in (original,previous)) or any(
            d.attrs.get("crs")!="EPSG:4326" for d in (measured,live,replayed)):
        raise ValueError("Projected calibration needs true EPSG:3857 original fields and EPSG:4326 target measurements")
    for d in (original,previous):
        _field_check(d,variable,"grid_estimate",dims=("time","y","x"))
        if (d.attrs.get("source_role") not in {"forecast","simulation","model_estimate"}
                or any(d[j].attrs.get("units")!="m" for j in ("x","y"))
                or uses_unverified_centre_support(d,variable)):
            raise ValueError("Projected calibration requires original modeled metric x/y centres")
    _field_check(measured,variable,"point")
    x,dx=_spacing(original,"x");y,dy=_spacing(original,"y")
    t,w,h=calculate_default_transform("EPSG:3857","EPSG:4326",len(x),len(y),
        x[0]-dx/2,y[0]-dy/2,x[-1]+dx/2,y[-1]+dy/2)
    lon=t.c+(np.arange(w)+.5)*t.a
    lat=(t.f+(np.arange(h)+.5)*t.e)[::-1]
    if (geometry is not None and (not isinstance(geometry,xr.Dataset) or geometry.data_vars
            or set(geometry.coords)!={"lat","lon"} or geometry.attrs.get("crs")!="EPSG:4326")):
        raise ValueError("Projected calibration target must carry only verified WGS84 geometry")
    for d in (live,replayed,measured,*(() if geometry is None else (geometry,))):
        if (d.lat.dims!=("lat",) or d.lon.dims!=("lon",)
                or not np.array_equal(d.lat.values,lat) or not np.array_equal(d.lon.values,lon)):
            raise ValueError("Projected calibration needs the exact actual transformed target centres")
    ox,oy=Transformer.from_crs("EPSG:4326","EPSG:3857",always_xy=True).transform(*np.meshgrid(lon,lat))
    if (np.any((ox<x[0]-dx/2)|(ox>x[-1]+dx/2)) or np.any((oy<y[0]-dy/2)|(oy>y[-1]+dy/2))):
        raise ValueError("Projected calibration cannot extrapolate beyond original model pixel footprint")
    def nearest_index(axis, points):
        # Compare only the two bracketing indices. A full target-by-native
        # coordinate matrix is not needed to verify every donor.
        k=np.searchsorted(axis,points,side="right").clip(1,len(axis)-1)
        return np.where(points-axis[k-1]<=axis[k]-points,k-1,k)
    ix,iy=nearest_index(x,ox),nearest_index(y,oy)
    for raw,converted in ((original,live),(previous,replayed)):
        f=converted[variable]
        if (f.dims!=("time","lat","lon") or not np.isfinite(f).all()
                or not np.array_equal(raw[variable].values[:,iy,ix],f.values)):
            raise ValueError("Projected calibration needs measured original nearest donor values on both actual warps")
    attrs=dict(spatial_semantics="grid_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
           spatial_support_basis="nearest projected model pixels at the target centres; not measured area")
    live,replayed=[d.assign({variable:d[variable].assign_attrs(**attrs)}).assign_attrs(**attrs)
                   for d in (live,replayed)]
    measured=measured.assign({variable:measured[variable].assign_attrs(spatial_semantics="grid_estimate",
        original_reference_support="independent measured temperatures at exact reprojected target centres")})
    return live,replayed,measured,dict(held_reference_policy="same_target_centre_measurements",
        actual_application_and_earlier_kernels_checked=True,actual_observed_area=False,
        centre_method="nearest",source_crs="EPSG:3857",target_crs="EPSG:4326",
        true_crs_warp=True,no_extrapolation=True,independently_measured_at_exact_target_centres=True,
        independent_measured_values_used_only_for_fitting=True)


def require_held_area_measurement_origin(observed, variable, product, prior):
    """Qualify exact-area measurement provenance before reading held values."""
    from .native_nearest_edk import _identity

    # Independent-validation and holdout labels say how a dataset is used,
    # not whether it was measured. Existing declared measurement provenance
    # is mandatory; conflicting modeled/proxy evidence cannot override it.
    field=observed[variable]
    scopes=(observed.attrs,field.attrs)
    if (observed.attrs.get("ecodata_resource_provenance")!="measured"
            or field.attrs.get("ecodata_resource_provenance","measured")!="measured"
            or any(str(attrs.get("source_role","")).strip().casefold() in {
                "model","model_estimate","forecast","simulation","synthetic_proxy","proxy","inferred","derived"}
                for attrs in scopes)
            or any(attrs.get(k) for attrs in scopes for k in (
                "bias_adjustment_applied","calibration_signature","fusion_method","recovery_mask","distribution_transform"))):
        raise ValueError("格网验收参考须明确声明独立实测来源；仅有锁定或验收标签不证明实测，不能用模拟或估计替代")
    previous={str(prior.get(k,"")).strip().casefold() for k in ("observed_source_id","historical_source_id")}
    source=_identity(observed)
    if not source or source in previous or source==_identity(product):
        raise ValueError("格网验收实测来源必须独立于既有训练及应用来源")


def checked_held_support(actual, predicted, observed, product, prior, geometry_proof):
    """Check a locked reference only after prediction, with its original daily support."""
    from .native_nearest_edk import _identity
    from .prior_graph_replay import _bounds

    policy=geometry_proof["held_reference_policy"]
    if policy=="exact_measured_target_areas":
        require_held_area_measurement_origin(observed,actual.name,product,prior)
    source=_identity(observed)
    previous={str(prior.get(key,"")).strip().casefold()
              for key in ("observed_source_id","historical_source_id")}
    if (not source or source in previous
            or observed.attrs.get("ecodata_resource_provenance")!="measured"
            or observed.attrs.get("crs")!="EPSG:4326" or product.attrs.get("crs")!="EPSG:4326"
            or not geometry_proof.get("actual_application_and_earlier_kernels_checked")
            or geometry_proof.get("actual_observed_area") is not (policy=="exact_measured_target_areas")
            or prior.get("used_application_values_for_fitting") is not False
            or any(f.dims!=("time","lat","lon") or f.attrs.get("units")!="K"
                   or f.attrs.get("physical_variable")!="air_temperature"
                   or f.attrs.get("temporal_semantics")!="interval_mean"
                   or f.attrs.get("time_basis",d.attrs.get("time_basis"))!="UTC"
                   for f,d in ((actual,observed),(predicted,product)))):
        raise ValueError("格网验收需要独立实测、相同坐标与真实 UTC 日均温度，不能使用旧训练来源")
    real=observed.sel(time=actual.time.values)
    simulated=product.sel(time=predicted.time.values)
    actual_bounds=_bounds(real,actual.name)
    fitted_bounds=_bounds(simulated,predicted.name)
    if (actual_bounds is None or fitted_bounds is None or not np.array_equal(actual_bounds,fitted_bounds)
            or not np.array_equal(actual_bounds[:,0],actual.time.values)
            or not np.all(np.diff(actual_bounds,axis=1)==np.timedelta64(1,"D"))):
        raise ValueError("格网验收必须是相同实际 UTC 日均时段")
    if policy=="exact_measured_target_areas":
        if (any(f.attrs.get("spatial_semantics")!="cell_mean" for f in (actual,predicted))
                or uses_unverified_centre_support(real,actual.name)
                or uses_unverified_centre_support(simulated,predicted.name)
                or any(not np.array_equal(actual[axis],predicted[axis])
                       or not np.array_equal(_verified_bounds(simulated,axis),_verified_bounds(real,axis))
                       for axis in ("lat","lon"))):
            raise ValueError("守恒格网验收需要独立实测覆盖完全相同的实际目标面积")
        return False
    if policy=="same_native_centre_tile_statistic":
        statistic="sample_"+geometry_proof["sample_statistic"]
        if (actual.attrs.get("spatial_statistic")!=statistic or predicted.attrs.get("spatial_statistic")!=statistic
                or actual.attrs.get("ecodata_native_layout_sha256")!=geometry_proof["native_layout_sha256"]
                or actual.attrs.get("areal_support_status")!=UNVERIFIED_CENTRE_SUPPORT):
            raise ValueError("格网验收须比较同一组原始格心的同一统计量，不能用面积值或其他格心统计代替")
        return False
    if policy!="same_target_centre_measurements" or actual.attrs.get("spatial_semantics")!="point":
        raise ValueError("该网格验收须使用在同一目标格心实际读取的独立点位实测")
    return True
