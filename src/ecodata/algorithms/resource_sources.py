"""Acquire strictly scoped retained observations from configured sources."""
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd
from pyproj import CRS
import xarray as xr

NCEI_CLOCK = "GHCN-Daily station-local observation date"
PROVIDER = "noaa_ncei_ghcnd"
ENDPOINT = "https://www.ncei.noaa.gov/access/services/data/v1"
MAX_BYTES = 4 * 1024 * 1024


def _decode(raw, station, start, end, latitude, longitude, minimum):
    payload = json.loads(raw)
    if not isinstance(payload, list) or not payload:
        raise ValueError("NCEI returned no daily records")
    seen = set()
    records = {}
    counts = dict.fromkeys(range(1, 13), 0)
    for row in payload:
        if not isinstance(row, dict) or row.get("STATION") != station:
            raise ValueError("NCEI response has an incorrect station")
        day = pd.Timestamp(row["DATE"])
        if day != day.normalize() or day in seen or not start <= day <= end:
            raise ValueError("NCEI dates are duplicated or outside the retained window")
        seen.add(day)
        lat, lon = float(row["LATITUDE"]), float(row["LONGITUDE"])
        if (not np.isfinite([lat, lon]).all()
                or abs(lat - latitude) > 0.00005 or abs(lon - longitude) > 0.00005):
            raise ValueError("NCEI coordinates disagree with the confirmed station")
        flags = str(row.get("PRCP_ATTRIBUTES", "")).split(",")
        if "PRCP" not in row or len(flags) < 3 or flags[1] or flags[0] not in {"", "T"}:
            continue
        value = float(row["PRCP"])
        if np.isfinite(value) and value >= 0:
            records[day] = value
            counts[day.month] += 1
    if min(counts.values()) < minimum:
        raise ValueError("NCEI daily precipitation did not meet the retained minimum per calendar month")
    return records, counts


def _retrieve(url, cache, decode, allow_network):
    rejected = False
    if cache and cache.is_file():
        try:
            with cache.open("rb") as stream:
                raw = stream.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                raise ValueError("Cached response exceeds size budget")
            return raw, decode(raw), "history_cache"
        except (OSError, ValueError, KeyError, TypeError):
            rejected = True
    if not allow_network:
        raise ValueError(("Cached response failed validation" if rejected else "No matching historical cache")
                         + "; external retrieval is disabled")
    with urlopen(url, timeout=12) as response:
        if response.geturl() != url:
            raise ValueError("Unexpected NCEI resource redirect")
        raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("NCEI response exceeds size budget")
    decoded = decode(raw)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        staging = None
        try:
            with NamedTemporaryFile(dir=cache.parent, delete=False) as stream:
                staging = Path(stream.name)
                stream.write(raw)
            staging.replace(cache)
        finally:
            if staging is not None:
                staging.unlink(missing_ok=True)
    return raw, decoded, "external_service"


def _ncei_training_reference(context, policy):
    from .resource_preparation import _clock

    if not context.parameters.get("allow_training") or len(context.sources) != 1:
        raise ValueError("Retained retrieval requires training permission and one actual station")
    source = context.sources[0].dataset
    field = source[context.variable]
    station = source.attrs.get("entity_id") or source.attrs.get("station_id")
    if not isinstance(station, str) or not re.fullmatch(r"[A-Z]{2}[A-Z0-9]{9}", station):
        raise ValueError("A confirmed GHCN-Daily station identifier is required")
    required = dict(units="mm/day", physical_variable="precipitation_amount",
                    spatial_semantics="point", temporal_semantics="accumulation", interval_seconds=86400)
    if (any(field.attrs.get(key) != value for key, value in required.items())
            or field.attrs.get("time_basis", source.attrs.get("time_basis")) != NCEI_CLOCK
            or field.attrs.get("physical_definition", source.attrs.get("physical_definition")) is not None
            or "time_bounds" in source):
        raise ValueError("NCEI requires explicit compatible daily amount, station-local date labels and interval support")
    if (field.dims != ("time", "lat", "lon") or source.sizes["lat"] != 1 or source.sizes["lon"] != 1
            or not source.attrs.get("crs") or not CRS.from_user_input(source.attrs["crs"]).equals(CRS.from_epsg(4326))):
        raise ValueError("NCEI requires one confirmed WGS84 station point")
    times = _clock(field)
    if (len(times) < 2 or not times.equals(times.normalize())
            or not np.all(np.diff(times.values) == np.timedelta64(1, "D"))):
        raise ValueError("NCEI requires regular station-local daily date labels")
    cutoff = policy.get("application_cutoff")
    first_day = min(times[0], pd.Timestamp(cutoff).normalize()) if cutoff is not None else times[0]
    end = first_day - pd.Timedelta(days=1)
    start = end - pd.DateOffset(years=1) + pd.Timedelta(days=1)
    minimum = policy.get("minimum_per_month", 10)
    if type(minimum) is not int or not 10 <= minimum <= 28:
        raise ValueError("minimum_per_month must be an integer between 10 and 28")
    url = ENDPOINT + "?" + urlencode(dict(dataset="daily-summaries", stations=station,
        startDate=start.date().isoformat(), endDate=end.date().isoformat(), dataTypes="PRCP",
        units="metric", format="json", includeAttributes="true", includeStationLocation="true"))
    cache_dir = policy.get("cache_directory")
    cache = Path(cache_dir) / (sha256(url.encode()).hexdigest() + ".json") if cache_dir else None

    def decode(raw):
        return _decode(raw, station, start, end, float(source.lat[0]), float(source.lon[0]), minimum)

    raw, (records, counts), method = _retrieve(url, cache, decode, policy.get("allow_network") is True)
    dates = sorted(records)
    data = xr.Dataset(
        {context.variable: (("time", "lat", "lon"), np.array([records[day] for day in dates])[:, None, None],
                            dict(required, data_kind="continuous"))},
        coords=dict(time=pd.DatetimeIndex(dates), lat=source.lat.values, lon=source.lon.values),
        attrs=dict(source_id=station, entity_id=station, crs="EPSG:4326", time_basis=NCEI_CLOCK,
                   split="train", resource_provenance="measured", resource_provider=PROVIDER))
    receipt = dict(status="ACQUIRED", method=method, provider=PROVIDER, resource_url=url,
                   sha256=sha256(raw).hexdigest(), training_start=dates[0].date().isoformat(),
                   training_end=dates[-1].date().isoformat(), station=station, units="mm/day",
                   records=len(dates), samples_by_month=counts,
                   quality="NCEI QFLAG blank and daily measurement flag supported")
    return data, receipt


_TRAINING_SOURCES = {PROVIDER: _ncei_training_reference}


def acquire_training_reference(context, policy):
    """Dispatch an explicitly configured training resource provider."""
    name = policy.get("provider")
    provider = _TRAINING_SOURCES.get(name) if isinstance(name, str) else None
    if provider is None:
        raise ValueError("No supported provider is configured for the missing training reference")
    return provider(context, policy)
