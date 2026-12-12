"""Proof that a station covariate used a bounded same-day model grid gap estimate."""
from __future__ import annotations

import numpy as np
from pyproj import CRS, Transformer
from scipy.spatial import cKDTree

from .raster_gap_prediction import isolated_interior_grid_gaps

NEAREST_GAP = "reconstruction.grid_gap_nearest"
_REPLAYABLE_CONSUMERS = {"fusion.station_grid_ratio", "fusion.station_grid_affine",
                         "fusion.station_grid_monthly_ratio"}
_MODELS = {"model", "simulation", "historical_simulation", "forecast", "model_estimate"}


def check_route(prefix, operators, sampling):
    return (operators == [NEAREST_GAP] and prefix.get("consumer") in _REPLAYABLE_CONSUMERS
            and len(prefix["historical_indices"]) == 1
            and prefix["records"][prefix["sink"]]["parameters"] == {"grid_gap_recovery": True}
            and sampling == "nearest")


def gap_proof(raw, output, variable, gauge, *, application):
    a,b=raw[variable],output[variable]
    if (a.attrs.get("spatial_semantics")!="grid_estimate" or b.attrs.get("spatial_semantics")!="grid_estimate"
            or str(raw.attrs.get("source_role","")).strip().casefold() not in _MODELS
            or not raw.attrs.get("crs") or CRS.from_user_input(raw.attrs["crs"]) != CRS.from_epsg(4326)
            or not isolated_interior_grid_gaps(raw,variable)
            or not a.coords.equals(b.coords) or a.dims!=b.dims
            or not np.isfinite(b.values).all() or raw.attrs.get("source_id")!=output.attrs.get("source_id")):
        raise ValueError("Nearest station replay needs actual same-grid modeled centre values and bounded isolated interior gaps")
    source=a.values
    result=b.values
    missing=np.isnan(source)
    if np.any(source[~missing]<0) or not np.array_equal(source[~missing],result[~missing]):
        raise ValueError("Nearest station replay must preserve every visible nonnegative original grid value")
    site=[np.flatnonzero(np.isclose(raw[axis].values,float(gauge[axis].item()),atol=1e-8,rtol=0))
          for axis in ("lat","lon")]
    if any(len(q)!=1 for q in site):
        raise ValueError("Nearest station replay requires the actual gauge at one verified native model centre")
    yy,xx=(int(q[0]) for q in site)
    at_site=missing[:,yy,xx]
    if application and not np.any(at_site & np.isnan(gauge[variable].values[:,0,0])):
        raise ValueError("No actual model grid recovery occurs at a true missing station day")
    if not application and not at_site.any():
        raise ValueError("Earlier replay needs at least one actual recovered model day at the same station centre")
    lon,lat=np.meshgrid(raw.lon.values,raw.lat.values)
    zones=np.floor((lon+180)/6).astype(int)+1
    if (len(np.unique(zones))!=1 or np.any(np.abs(lat)>80)
            or (lat.min()<0<lat.max()) or not (1<=zones.flat[0]<=60)):
        raise ValueError("Nearest gap replay needs one checked geographic zone and hemisphere")
    utm=int(zones.flat[0])+(32600 if lat.mean()>=0 else 32700)
    tx=Transformer.from_crs("EPSG:4326",utm,always_xy=True)
    x,y=tx.transform(lon,lat,errcheck=True)
    xy=np.column_stack((x.ravel(),y.ravel()))
    for day in np.flatnonzero(missing.any(axis=(1,2))):
        keep=~missing[day].ravel()
        distances, donors=cKDTree(xy[keep]).query(xy[~keep],k=2)
        if (np.any(np.isclose(distances[:,0],distances[:,1],rtol=1e-10,atol=1e-7))
                or not np.array_equal(result[day].ravel()[~keep],source[day].ravel()[keep][donors[:,0]])):
            raise ValueError("Nearest station replay requires one unique verified same-day native-cell donor per gap")
    return dict(recovered_model_cells=int(missing.sum()),site_days=int(at_site.sum()),
                visible_values_preserved=True,projected_donor_distance_crs=f"EPSG:{utm}",
                model_estimate_is_not_station_observation=True)
