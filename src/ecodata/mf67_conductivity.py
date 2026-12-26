"""Match field measurements to an individual MODFLOW cell without promoting point K to cell K."""
from math import isfinite, floor
from collections.abc import Mapping

from pyproj import CRS, Transformer


def ncat_height(receipt, latitude, longitude, land_m):
    """Read only a matching, metre-based NOAA NGVD29 -> NAVD88 receipt."""
    required = {"srcVertDatum": "NGVD29", "destVertDatum": "NAVD88",
                "srcDatum": "NAD83(2011)", "destDatum": "NAD83(2011)", "heightUnits": "m"}
    for key, value in required.items():
        if receipt.get(key) != value:
            raise ValueError(f"Invalid NOAA datum or units at {key}")
    for key, ref, tolerance in (("srcLat", latitude, 1e-8), ("srcLon", longitude, 1e-8),
                                ("srcOrthoht", land_m, 0.00051)):
        if not abs(float(receipt[key]) - ref) <= tolerance:
            raise ValueError("NOAA receipt belongs to another position or elevation")
    height, sigma = float(receipt["destOrthoht"]), float(receipt["sigOrthoht"])
    if not all(map(isfinite, (height, sigma))) or sigma < 0:
        raise ValueError("Invalid converted height or uncertainty")
    return height, sigma


def screen_k(records, *, crs, west, north, dx, dy, active, top, bottom, primary, aquifer,
             material, vertical_datum, reserved=()):
    """Project registered WGS84 wells and return per-record decisions and sparse cell pairs.

    The four 2D arrays describe a single explicitly selected model layer in metres.
    Validation wells may be reserved by ID. A point result is never treated as a
    verified effective cell value without evidence supplied by the data provider.
    """
    if not all(map(isfinite, (dx, dy, west, north))) or min(dx, dy) <= 0:
        raise ValueError("Check grid dimensions")
    if not aquifer or not material or not vertical_datum or len(active.shape) != 2:
        raise ValueError("Layer identification and datum are required")
    if any(a.shape != active.shape for a in (top, bottom, primary)):
        raise ValueError("Different model grids")
    grid_crs = CRS.from_user_input(crs)
    if not grid_crs.is_projected or any(a.unit_conversion_factor != 1 for a in grid_crs.axis_info[:2]):
        raise ValueError("Grid must use projected metres")
    transform = Transformer.from_crs(4326, grid_crs, always_xy=True)
    rows, by_cell, seen = [], {}, set()
    for rec in records:
        well = rec["well"]
        if not isinstance(well, str) or not well.strip() or well in seen:
            raise ValueError("Missing or duplicated well")
        seen.add(well)
        lon, lat = float(rec["longitude"]), float(rec["latitude"])
        if not (-180 <= lon <= 180 and -90 <= lat <= 90):
            raise ValueError("Invalid WGS84 position")
        x, y = transform.transform(lon, lat, errcheck=True)
        r, c = floor((north-y)/dy), floor((x-west)/dx)
        issues = []
        row = dict(well=well, row0=r, col0=c, reasons=issues)
        rows.append(row)
        if well in reserved:
            issues.append("reserved_well")
        if not isinstance(rec.get("source"), str) or not rec["source"].strip():
            issues.append("no_source")
        if rec.get("aquifer") != aquifer or rec.get("material") != material:
            issues.append("wrong_or_unknown_aquifer")
        if rec.get("vertical_datum") != vertical_datum:
            issues.append("vertical_datum")
        scale = {"ft/d": 0.3048, "m/d": 1.0, "m/s": 86400.0}.get(rec.get("unit"))
        value = float(rec.get("k") if rec.get("k") is not None else "nan")
        if not scale or not isfinite(value * scale) or value <= 0:
            issues.append("invalid_k_or_units")
        else:
            row["k_m_day"] = value * scale
        if not (0 <= r < active.shape[0] and 0 <= c < active.shape[1] and active[r,c] == 1):
            issues.append("outside_active_grid")
        else:
            hi, lo, base = map(float, (top[r,c], bottom[r,c], primary[r,c]))
            if not all(map(isfinite, (hi,lo,base))) or hi <= lo or base <= 0:
                issues.append("invalid_model_cell")
            else:
                row.update(top_m=hi, bottom_m=lo, model_k_m_day=base)
                z0, z1, uncertainty = (rec.get(k) for k in ("screen_bottom_m", "screen_top_m", "uncertainty_m"))
                if not (all(v is not None and isfinite(v) for v in (z0,z1,uncertainty))
                        and uncertainty >= 0 and lo <= z0-uncertainty and z0 < z1 and z1+uncertainty <= hi):
                    issues.append("screen_not_contained")
        row["point_match"] = not issues
        offset_x, offset_y = (x-west) % dx, (north-y) % dy
        margin = min(offset_x, dx-offset_x, offset_y, dy-offset_y)
        row["edge_distance_m"] = margin
        radius = rec.get("position_uncertainty_m")
        if radius is None or not isfinite(radius) or not 0 <= radius < margin:
            issues.append("ambiguous_cell")
        evidence = rec.get("effective_horizontal_k_evidence")
        if not evidence:
            issues.append("point_scale_only")
        elif (not isinstance(evidence, Mapping)
              or evidence.get("reviewed") is not True
              or not isinstance(evidence.get("source"), str) or not evidence["source"].strip()
              or any(evidence.get(key) != expected for key, expected in (
                  ("well", well), ("row0", r), ("col0", c), ("dx_m", dx), ("dy_m", dy),
                  ("aquifer", aquifer), ("material", material), ("axis", "horizontal"),
                  ("k_m_day", row.get("k_m_day"))))):
            issues.append("unverified_effective_k")
        if not issues:
            by_cell.setdefault((r,c), []).append(row)

    accepted = []
    for matches in by_cell.values():
        if len(matches) > 1:
            for m in matches:
                m["reasons"].append("unresolved_cell_overlap")
        else:
            accepted.append(matches[0])
    return dict(records=rows, accepted=accepted,
                status="ready_for_review" if accepted else "no_verified_auxiliary")
