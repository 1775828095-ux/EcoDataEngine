"""Exact finite native daily model-centre cubic covariate, never measured or areal."""
import numpy as np
import xarray as xr

A="spatial.xarray_cubic"
B=frozenset({"fusion.station_grid_affine","fusion.station_grid_ratio","fusion.station_grid_monthly_ratio"})
RECEIPT="verified_native_daily_cubic_centres"
_CAP=250_000


def reject_protected_clock(raw, *, method="Cubic"):
    """The bound interval and its axis can veto a top-level train label."""
    from .native_nearest_edk import _protected,_PROTECTED

    t=raw.coords.get("time")
    if t is None:
        return  # Normal exact clock/shape validation reports absence.
    names={"time_bounds",t.attrs.get("bounds"),t.encoding.get("bounds")}
    # Check both declared aliases and the conventional interval before
    # canonicalization can replace the alias or strip supporting metadata.
    groups=[t.attrs,*[raw[name].attrs for name in names if isinstance(name,str) and name in raw]]
    for attrs in groups:
        if (_protected(attrs) or str(attrs.get("protected","")).strip().casefold() in {"true","1"}
                or any(str(attrs.get(k,"")).strip().casefold() in
                       _PROTECTED | {"reference","validation_reference"}
                       for k in ("role","partition","validation_role","data_role","ecodata_resource_role"))):
            raise ValueError(f"{method} daily time or interval is reserved for independent evaluation")


def checked_geometry(raw,geo,variable):
    from .native_nearest_edk import _identity,_protected,_ROLE_LABELS,_PROTECTED
    from .station_grid_fusion import _daily,canonical_daily_bounds,declared_utc_day

    if (not isinstance(geo,xr.Dataset) or set(geo.coords)!={"lat","lon"} or geo.data_vars
            or geo.attrs.get("crs")!="EPSG:4326" or _protected(geo.attrs)
            or any(_protected(c.attrs) for c in geo.coords.values())):
        raise ValueError("Cubic station model needs approved separate same-CRS centre geometry only, not values or dates")
    reject_protected_clock(raw)
    f=raw[variable]
    roles={str(a[k]).strip().casefold() for a in (raw.attrs,f.attrs)
           for k in ("source_role","ecodata_resource_provenance") if a.get(k)}
    if (not _identity(raw) or raw.attrs.get("crs")!="EPSG:4326" or
            not roles or not roles<={"simulation","forecast","model","historical_simulation","model_estimate"}
            or _protected(raw.attrs,f.attrs)
            or any(label in raw and np.isin(np.char.lower(np.char.strip(raw[label].values.astype(str))),list(_PROTECTED)).any()
                   for label in _ROLE_LABELS)
            or any(m.get(k) for m in (raw.attrs,f.attrs) for k in ("recovery_mask","calibration_signature",
                  "distribution_transform","bias_adjustment_applied","fusion_method","algorithm_id","areal_support_status"))
            or f.dims!=("time","lat","lon") or set(f.coords)!=set(f.dims) or f.size>_CAP
            or f.attrs.get("spatial_semantics")!="grid_estimate" or f.attrs.get("spatial_statistic")
            or f.attrs.get("physical_variable")!="precipitation_amount" or f.attrs.get("units")!="mm/day"
            or f.attrs.get("temporal_semantics")!="accumulation" or not f.attrs.get("physical_definition")):
        raise ValueError("Cubic station model needs original bounded modeled daily rain at native centres, not areal, processed, or measured values")
    # Upstream may apply either axis first. Bound both possible dense mixed
    # cubes (skinny crossed footprints can otherwise hide huge intermediates).
    n,sy,sx=(f.sizes[k] for k in ("time","lat","lon"))
    ty,tx=(geo.sizes.get(k,0) for k in ("lat","lon"))
    if n*max(ty*tx,sy*tx,ty*sx)>_CAP:
        raise ValueError("Cubic target or intermediate exceeds the reviewed native cell budget")
    if not bool(np.isfinite(f).all()) or bool((f<0).any()):
        raise ValueError("Cubic station model needs complete finite nonnegative original rain")
    for k,limit in (("lat",90.),("lon",180.)):
        x,y=raw[k],geo[k]
        if (x.dims!=(k,) or y.dims!=(k,) or x.size<4 or y.size<2
                or not np.isfinite(x).all() or not np.isfinite(y).all()
                or np.any(np.diff(x)<=0) or np.any(np.diff(y)<=0)
                or abs(x).max()>limit or float(y.min())<=float(x.min()) or float(y.max())>=float(x.max())
                or x.attrs.get("bounds") or x.encoding.get("bounds")
                or y.attrs.get("bounds") or y.encoding.get("bounds")):
            raise ValueError("Cubic station model needs real finite strictly interior target centres, at least four native centres per axis, and no area bounds or extrapolation")
    original=canonical_daily_bounds(raw)
    _daily(original,variable)
    declared_utc_day(original,variable)
    return original


def checked_output(raw,result,gauge,geo,variable,*,application):
    f,a=raw[variable],result[variable]
    if (result.attrs.get("algorithm_id")!=A or result.attrs.get("source_id")!=raw.attrs.get("source_id")
            or f.dims!=a.dims or not np.array_equal(f.time,a.time)
            or not np.array_equal(raw.time_bounds,result.time_bounds)
            or any(a.attrs.get(k)!=f.attrs.get(k) for k in ("spatial_semantics","units","physical_variable",
                                                          "physical_definition","temporal_semantics"))
            or not bool(np.isfinite(a).all()) or bool((a<0).any())):
        raise ValueError("Actual cubic background must stay physical finite model-centre daily rain, with the original source identity and UTC clock")
    for k in ("lat","lon"):
        xy=float(gauge[k].item())
        if not np.array_equal(result[k],geo[k]) or np.count_nonzero(np.isclose(result[k],xy,rtol=0,atol=1e-9))!=1:
            raise ValueError("Station location must match a unique actual cubic target centre; no fabricated measurement or support")
    if not np.array_equal(gauge.time_bounds,result.time_bounds) or not np.array_equal(gauge.time,result.time):
        raise ValueError("True cubic model and independent station must have the same actual UTC day intervals")
    if not bool(gauge[variable].isnull().any()) and application:
        raise ValueError("Cubic station route cannot alter any already recorded original measurements")
    return dict(days=a.sizes["time"],native_centres=[f.sizes[k] for k in ("lat","lon")],
                target_centres=[a.sizes[k] for k in ("lat","lon")],scope="same native centre lattice, no extrapolation",
                model_covariate_only=True)
