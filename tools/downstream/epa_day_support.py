"""Verify local standard days for the AirData PM2.5 replay only.

The upstream readers select WGS84, complete 24-HR BLK AVG rows for 88101
and preserve Date Local. A shared calendar label alone does not prove that
the target and both donors measured the same 24 hours.
"""
from datetime import date

import numpy as np
import pandas as pd


class IncompatibleLocalDay(ValueError):
    """Validated stations whose local daily intervals do not coincide."""


def read_sites(path):
    """Read EPA AirData aqs_sites.zip, preserving leading zeros and blank close dates."""
    widths = {"State Code": 2, "County Code": 3, "Site Number": 4}
    columns = [*widths, "Latitude", "Longitude", "Datum", "GMT Offset",
               "Site Established Date", "Site Closed Date", "Extraction Date"]
    table = pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False)
    if table.empty:
        raise ValueError("Empty EPA site inventory")
    for field, width in widths.items():
        # The EPA inventory also contains four nonnumeric CC state codes.
        pattern = r"(?:[0-9]{2}|CC)" if field == "State Code" else r"[0-9]{%d}" % width
        if not table[field].str.fullmatch(pattern).all():
            raise ValueError(f"Invalid EPA {field}")
    ids = table["State Code"] + table["County Code"] + table["Site Number"]
    if not ids.is_unique:
        raise ValueError("Duplicate EPA station identity")
    return table.set_index(ids.rename("aqs"))


def utc_offset(frame, sites):
    """Return the common integer offset from UTC of three verified AQS sites."""
    if frame.attrs.get("pollutant") != "PM25":
        raise ValueError("Expected EPA PM25 daily means")
    triple = frame.attrs.get("sites")
    if not isinstance(triple, (tuple, list)) or len(triple) != 3:
        raise ValueError("Expected one target and two EPA donors")
    if ("grid_time" not in frame or frame.empty
            or not pd.api.types.is_datetime64_any_dtype(frame["grid_time"])):
        raise ValueError("Missing local EPA dates")
    if "station" in frame and (frame.station.isna().any() or frame.station.nunique() != 1):
        raise ValueError("Expected one EPA target across all paired dates")
    dates = pd.DatetimeIndex(frame["grid_time"])
    if (dates.tz is not None or dates.hasnans or not dates.is_unique
            or not dates.is_monotonic_increasing or not dates.equals(dates.normalize())):
        raise ValueError("Expected unique, ordered local standard dates at midnight")
    first, last = dates[0].date(), dates[-1].date()
    offsets = {}
    for position, item in enumerate(triple):
        try:
            identifier, (lat, lon) = item
            raw = str(identifier)
            if not (raw.isascii() and raw.isdigit() and 1 <= len(raw) <= 9):
                raise ValueError("Invalid AQS identifier")
            key = raw.zfill(9)
            if key in offsets or key not in sites.index:
                raise ValueError(f"Missing or repeated EPA site {key}")
            row = sites.loc[key]
            if not isinstance(row, pd.Series) or row["Datum"] != "WGS84":
                raise ValueError(f"Ambiguous site or wrong datum at {key}")
            xy = np.array([lat, lon], dtype=float)
            known = np.array([row["Latitude"], row["Longitude"]], dtype=float)
            if (not np.isfinite(xy).all() or np.any(np.abs(xy) > [90., 180.])
                    or not np.allclose(xy, known, rtol=0, atol=1e-8)):
                raise ValueError(f"Location mismatch at {key}")
            if position == 0 and ("latitude" in frame or "longitude" in frame):
                actual = frame[["latitude", "longitude"]].to_numpy(dtype=float)
                if not np.allclose(actual, known, rtol=0, atol=1e-8):
                    raise ValueError(f"Target coordinates differ at {key}")
            start = date.fromisoformat(row["Site Established Date"])
            close = row["Site Closed Date"]
            extracted = date.fromisoformat(row["Extraction Date"])
            if first < start or last > extracted or (close != "" and last > date.fromisoformat(close)):
                raise ValueError(f"Dates outside site inventory at {key}")
            offset = float(row["GMT Offset"])
            if not offset.is_integer() or not -12 <= offset <= 14:
                raise ValueError(f"Invalid GMT offset at {key}")
            offsets[key] = int(offset)
        except (KeyError, TypeError, OverflowError) as error:
            raise ValueError(f"Incomplete EPA metadata at position {position}") from error
    if len(set(offsets.values())) != 1:
        raise IncompatibleLocalDay(f"EPA local days differ across GMT offsets {offsets}")
    return next(iter(offsets.values()))


def add_bounds(frame, sites):
    """Add half-open local-standard intervals without relabelling local dates as UTC."""
    offset = utc_offset(frame, sites)
    if frame.attrs.get("epa_gmt_offset_hours", offset) != offset:
        raise ValueError("Conflicting EPA GMT offset")
    result = frame.copy()
    result.attrs["epa_gmt_offset_hours"] = offset
    start = frame["grid_time"]
    for name, value in (("interval_start", start), ("interval_end", start + pd.Timedelta(days=1)),
                        ("temporal_semantics", "mean")):
        if name in frame and (frame[name].isna().any() or not frame[name].eq(value).all()):
            raise ValueError(f"Conflicting EPA {name}")
        result[name] = value
    return result
