"""Proof of bounded cubic or linear model-grid recovery for station historical replay."""
import numpy as np
from pyproj import CRS, Transformer
from pyproj.exceptions import CRSError
from scipy.interpolate import CloughTocher2DInterpolator, LinearNDInterpolator

from .station_grid_fusion import _daily, canonical_daily_bounds, declared_utc_day

CUBIC_GAP = "reconstruction.grid_gap_cubic"
LINEAR_GAP = "reconstruction.grid_gap_linear"
PARAMETERS = {"grid_gap_recovery": True, "grid_gap_interior_only": True}
_MODELS = {"model", "simulation", "historical_simulation", "forecast", "model_estimate"}


def check_route(prefix, operators, sampling, *, method="cubic"):
    algorithm, consumers = ((LINEAR_GAP, {"fusion.station_grid_affine", "fusion.station_grid_ratio", "fusion.station_grid_monthly_ratio"})
                            if method == "linear" else (CUBIC_GAP, {"fusion.station_grid_ratio", "fusion.station_grid_affine", "fusion.station_grid_monthly_ratio"}))
    return (operators == [algorithm] and prefix["consumer"] in consumers
            and len(prefix["historical_indices"]) == 1 and sampling == "nearest"
            and prefix["records"][prefix["sink"]]["parameters"] == PARAMETERS)


def check_native(source, variable, *, method="cubic", live_monthly=False):
    from .raster_gap_prediction import isolated_interior_grid_gaps

    f = source[variable]
    if (f.dims != ("time","lat","lon") or f.sizes["lat"] * f.sizes["lon"] > 4096
            or f.size > 2_000_000):
        raise ValueError(f"Bounded {method} model recovery exceeds the native tile/work budget")
    if f.attrs.get("spatial_semantics") != "grid_estimate" or not isolated_interior_grid_gaps(source, variable):
        raise ValueError(f"Bounded {method} recovery requires modeled grid estimates and sparse isolated interior gaps")
    raw = canonical_daily_bounds(source)
    _daily(raw, variable)
    declared_utc_day(raw, variable)
    if (f.attrs.get("physical_variable") != "precipitation_amount" or f.attrs.get("units") != "mm/day"
            or f.attrs.get("temporal_semantics") != "accumulation" or not f.attrs.get("physical_definition")):
        raise ValueError(f"Bounded {method} replay only accepts explicitly declared UTC daily precipitation amounts")
    claims = {str(attrs[key]).strip().casefold() for attrs in (raw.attrs,f.attrs)
              for key in ("source_role","ecodata_resource_provenance","resource_provenance") if attrs.get(key)}
    if (not claims or not claims <= _MODELS or not raw.attrs.get("source_id")
            or any(raw.attrs.get(k) for k in ("fusion_method","bias_adjustment_applied"))
            or (raw.attrs.get("calibration_signature") and not (
                live_monthly and raw.attrs["calibration_signature"] == "prior_series_monthly_ratio"))
            or "grid_gap_recovered" in raw):
        raise ValueError(f"Bounded {method} recovery requires original modeled values, not observations or already corrected values")
    try:
        wgs84 = CRS.from_user_input(raw.attrs.get("crs")) == CRS.from_epsg(4326)
    except CRSError as error:
        raise ValueError(f"Bounded {method} recovery needs an explicit geographic CRS") from error
    if not wgs84:
        raise ValueError(f"Bounded {method} recovery needs original EPSG:4326 model coordinates")
    values=f.values
    if np.any(values[np.isfinite(values)]<0):
        raise ValueError(f"Bounded {method} rainfall recovery cannot alter existing negative values")
    missing=np.isnan(values)
    diagonal=(missing[:,:-2,:-2] | missing[:,:-2,2:] | missing[:,2:,:-2] | missing[:,2:,2:])
    if np.any(missing[:,1:-1,1:-1] & diagonal):
        raise ValueError(f"Bounded {method} recovery needs sparse isolated interior gaps including diagonal neighbors")
    active=np.flatnonzero(missing.any(axis=(1,2)))
    if len(active)>64:
        raise ValueError(f"Bounded {method} model recovery exceeds the gapped-plane work budget")
    xx,yy=np.meshgrid(raw.lon.values,raw.lat.values)
    z=np.floor((xx+180)/6).astype(int)+1
    if (len(np.unique(z))!=1 or (yy.min()<0<yy.max()) or not 1<=z.flat[0]<=60
            or yy.min()<-80 or yy.max()>84):
        raise ValueError(f"Bounded {method} model recovery needs one checked geographic zone/hemisphere")
    epsg=int(z.flat[0])+(32600 if yy.mean()>=0 else 32700)
    x,y=Transformer.from_crs("EPSG:4326",epsg,always_xy=True).transform(xx,yy,errcheck=True)
    return raw, values, active, np.column_stack([x.ravel(),y.ravel()]), epsg


def gap_proof(raw, output, variable, gauge, *, application, method="cubic"):
    raw, source, active, xy, epsg = check_native(raw,variable,method=method)
    a,b=raw[variable],output[variable]
    missing=np.isnan(source)
    result=b.values
    marker=output.get("grid_gap_recovered")
    if (a.dims!=b.dims or not a.coords.equals(b.coords)
            or raw.attrs["source_id"]!=output.attrs.get("source_id")
            or b.attrs.get("spatial_semantics")!="grid_estimate"
            or not np.array_equal(output.time_bounds,raw.time_bounds)
            or not np.isfinite(result).all() or np.any(result<0)
            or not np.array_equal(result[~missing],source[~missing])
            or marker is None or marker.dims!=a.dims or not np.array_equal(marker,missing)):
        raise ValueError(f"{method.capitalize()} station replay needs exact same-grid/day estimates and preservation of all originals")
    site=[np.flatnonzero(np.isclose(raw[k].values,float(gauge[k].item()),rtol=0,atol=1e-8)) for k in ("lat","lon")]
    if any(len(q)!=1 for q in site):
        raise ValueError(f"{method.capitalize()} station replay requires the gauge at one verified native model centre")
    row,col=(int(q[0]) for q in site)
    at_site=missing[:,row,col]
    indexes=raw.indexes["time"].get_indexer(gauge.time.values)
    if ((indexes<0).any() or not np.array_equal(raw.time_bounds.values[indexes],gauge.time_bounds)
            or (application and not np.any(at_site[indexes] & np.isnan(gauge[variable].values[:,0,0])))
            or (not application and not np.any(at_site[indexes]))):
        raise ValueError(f"{method.capitalize()} recovery needs real same-UTC-day application and earlier gaps at the exact gauge centre")
    for day in active:
        good=~missing[day].ravel()
        oracle = LinearNDInterpolator if method == "linear" else CloughTocher2DInterpolator
        expected=oracle(xy[good],source[day].ravel()[good])(xy[~good])
        if not np.isfinite(expected).all() or not np.allclose(result[day].ravel()[~good],expected,rtol=1e-11,atol=1e-10):
            raise ValueError(f"{method.capitalize()} replay does not match the verified interior model estimates (no nearest fallback)")
    return dict(recovered_model_cells=int(missing.sum()),site_days=int(at_site[indexes].sum()),
                boundary_nearest_cells=0,visible_values_preserved=True,projection=f"EPSG:{epsg}",
                modeled_grid_estimate_not_observation=True)
