"""Observable features and bounded tail coverage. Never pass targets or errors here."""
import re

import numpy as np
import pandas as pd


def is_pm25(variable):
    normalized = str(variable).casefold().translate(str.maketrans("₂₅", "25"))
    return "".join(ch for ch in normalized if ch.isalnum()) in {"pm25", "pm2p5"}


def is_particulate(variable):
    return is_pm25(variable) or str(variable).strip().casefold() == "pm10"


def family(variable):
    if is_pm25(variable):
        return "pollution"
    name = re.sub(r"[^a-z0-9一-鿿]", "", str(variable).lower())
    if any(s in name for s in ("precip", "rainfall", "降水", "降雨")) or name in {
            "pr", "prcp", "rain", "rainc", "rainnc", "tp"}:
        return "rain"
    if any(s in name for s in ("pm25", "pm10", "ozone", "颗粒物", "污染物", "concentration")) or name in {
            "o3", "no2", "so2", "co", "nox", "pm1", "pm2p5"}:
        return "pollution"
    return None


def levels(values, variable, unit):
    """Keep accumulated amounts distinct from rates. Never infer duration from spacing."""
    kind = family(variable)
    if kind == "rain":
        unit = str(unit).lower().replace(" ", "").replace("−", "-").replace("^", "")
        scales = {"mm/h": 1., "mm/hr": 1., "mmh-1": 1., "mm/day": 1/24,
                  "mmd-1": 1/24, "kgm-2s-1": 3600., "kg/m2/s": 3600., "mm/s": 3600.}
        data = {"rain_level": values, "wet": (values > 0).astype(float)}
        if unit in scales:
            data["rain_mm_per_hour"] = values * scales[unit]
        return data
    if kind == "pollution":
        return {"pollutant_level": values}
    return {}


def station_signals(rows, clock, background, variable, unit):
    """Only the past at this station. Duplicate timestamps do not create a history."""
    values = np.asarray(background, dtype=float)
    data = levels(values, variable, unit)
    station = np.asarray(rows["station"]) if "station" in rows else np.zeros(len(values))
    frame = pd.DataFrame(dict(key=station, time=clock, value=values))
    ordered = frame.drop_duplicates(["key", "time"], keep=False).sort_values("time")
    series = ordered.groupby("key", sort=False)
    delta = series.value.diff().reindex(frame.index).to_numpy()
    hours = series.time.diff().dt.total_seconds().reindex(frame.index).to_numpy() / 3600.
    valid = (hours > 0) & np.isfinite(delta)
    data["history_hours"] = np.where(valid, hours, 0.)
    data["change_per_hour"] = np.divide(delta, hours, out=np.zeros(len(values)), where=valid)
    data["temporal_change"] = np.where(valid, np.abs(delta), 0.)
    if "pollutant_level" in data:
        data["pollutant_rise"] = np.where(valid, np.maximum(delta, 0.), 0.)
    if "rain_level" in data and "rain_mm_per_hour" not in data and str(unit).lower() == "mm" and (
            "interval_start" in rows and "interval_end" in rows):
        start, end = (pd.to_datetime(rows[k], errors="coerce", utc=True)
                      for k in ("interval_start", "interval_end"))
        duration = (end-start).dt.total_seconds().to_numpy()/3600.
        if np.all(duration > 0):
            data["rain_mm_per_hour"] = values/duration
    return data


def grid_signals(first, second, index, variable, unit):
    """Maximum cardinal contrast per grid step, on matching 2-D or time x y x x arrays."""
    if first.shape != second.shape or first.ndim not in (2, 3):
        raise ValueError("Environmental grid features require aligned frames")
    h, w = first.shape[-2:]
    row, col = (index // w) % h, index % w
    gradient = np.zeros(len(index))
    anomaly = np.zeros(len(index))
    for field in (first, second):
        center = np.asarray(field.flat[index], float)
        total = np.zeros(len(index))
        count = np.zeros(len(index), dtype=int)
        for step, valid in ((-w, row > 0), (w, row+1 < h), (-1, col > 0), (1, col+1 < w)):
            other = field.flat[np.where(valid, index+step, index)]
            valid &= np.isfinite(other)
            gradient = np.maximum(gradient, np.where(valid, np.abs(center-other), 0.))
            total += np.where(valid, other, 0.)
            count += valid
        mean = np.divide(total, count, out=center.copy(), where=count > 0)
        anomaly = np.maximum(anomaly, center-mean)
    data = levels(np.maximum(first.flat[index], second.flat[index]), variable, unit)
    data["spatial_gradient"] = gradient
    if "pollutant_level" in data:
        data["pollutant_peak"] = anomaly
    return data


def anchors(features, eligible, limit):
    """Reserve tail exemplars, then dry and positive-intensity strata, within a fixed cap."""
    picks = []
    for key in ("rain_level", "pollutant_level", "pollutant_peak", "pollutant_rise",
                "spatial_gradient", "temporal_change"):
        if key not in features or not len(eligible):
            continue
        x = np.asarray(features[key], float)[eligible]
        ok = np.flatnonzero(np.isfinite(x))
        if not len(ok) or np.ptp(x[ok]) == 0:
            continue
        picks.append(eligible[ok[x[ok].argmax()]])
        if key in ("rain_level", "pollutant_level"):
            if key == "rain_level":
                dry = np.flatnonzero(x == 0)
                if len(dry):
                    picks.append(eligible[dry[0]])
                ok = ok[x[ok] > 0]
            if len(ok):
                for q in (.5, .95, .1):
                    k = int((len(ok)-1)*q)
                    picks.append(eligible[ok[np.argpartition(x[ok], k)[k]]])
    return list(dict.fromkeys(map(int, picks)))[:limit]


def cover_events(plan, eligible, features, blocks=None):
    """Protect scarce events in the pilot while keeping the original block budget."""
    if features is None or not len(plan):
        return plan
    wanted = anchors(features, eligible, min(8, max(1, len(plan)//4)))
    if not wanted:
        return plan
    if blocks is None:
        return np.asarray(list(dict.fromkeys(wanted + list(plan)))[:len(plan)], dtype=int)
    # Spend at most one new slot per priority signal. Prefer replacing
    # another draw from the same block or band. Keep pilot and reserve unique.
    block = np.asarray(blocks)
    result = np.asarray(plan, dtype=int).copy()
    _, first = np.unique(block[result], return_index=True)
    bands = np.array_split(np.unique(block[eligible]), len(first))
    protected = set()
    for pos in wanted:
        same = np.flatnonzero(block[result] == block[pos])
        if not len(same):
            band = next(group for group in bands if block[pos] in group)
            same = np.flatnonzero(np.isin(block[result], band))
        available = [i for i in same if result[i] not in protected]
        if not available:
            continue
        slot = available[0]
        existing = np.flatnonzero(result == pos)
        if len(existing):
            result[existing[0]] = result[slot]
        result[slot] = pos
        protected.add(pos)
    return result


def discovery_frames(days, sealed):
    from .dynamic_regime_selection import split_honest_blocks
    return split_honest_blocks(np.asarray(days).astype(str),
                               confirmation_mask=sealed, seed=20261205)["discovery"]


def panel_positions(inputs, truth, plan, discovery, variable, unit):
    """Only the support mask may come from the reference. Audit locations stay blind."""
    mask = np.isfinite(truth) & np.isfinite(inputs[0]) & np.isfinite(inputs[1])
    chosen = np.asarray(plan)[mask.flat[plan]]
    if len(chosen) < len(plan):
        spare = mask.copy()
        spare.flat[chosen] = False
        pool = np.flatnonzero(spare)
        extra = np.linspace(0, len(pool)-1, min(len(pool), len(plan)-len(chosen)), dtype=int)
        chosen = np.r_[chosen, pool[extra]]
    if not discovery or not family(variable) or not len(chosen):
        return chosen
    # Search only bounded observable chunks. Include the most intense event
    # in this window even if it was not in the initial spatial draw.
    peaks = {}
    for start in range(0, truth.size, 65536):
        ix = np.flatnonzero(mask.flat[start:start+65536]) + start
        if not len(ix):
            continue
        values = grid_signals(*inputs, ix, variable, unit)
        for name in ("rain_level", "pollutant_level", "pollutant_peak", "spatial_gradient"):
            if name in values:
                j = values[name].argmax()
                if name not in peaks or peaks[name][0] < values[name][j]:
                    peaks[name] = (values[name][j], ix[j])
    seeds = [pos for v, pos in peaks.values() if v > 0]
    return np.asarray(list(dict.fromkeys(seeds + chosen.tolist()))[:len(chosen)], dtype=int)
