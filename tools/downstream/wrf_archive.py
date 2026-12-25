"""Offline audit of archived WRF fields. Never labels archived output as a native rerun."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
from netCDF4 import Dataset, chartostring, num2date

SITES = ("USW00003822", "USW00013737", "USW00013748", "USW00013880", "USW00013889", "USW00013894")
LEGACY = {"313", "314", "315", "322", "335", "343", "344", "346"}
GOOD_SOURCE = {"220", "221", "222", "223", "347", "348"}
CASES = {
    "W00": (datetime(2000, 1, 24, 12), 24, "real4jan00.tar.gz", "wrfout_jan00.tar.gz"),
    "W08": (datetime(2008, 2, 5, 12), 6, "wrfinput_d01", None),
    "W23": (datetime(2023, 3, 31), 24, "severe_outbreak_2023_output.tar.gz",
            "severe_outbreak_2023_output.tar.gz"),
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archive_files(path, prefix):
    if not path.name.endswith(".tar.gz"):
        if path.name != prefix:
            raise ValueError("WRF file identity mismatch")
        yield path.read_bytes()
        return
    # Keep the archive read-only. WRF names with ':' also cannot be extracted on Windows.
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if member.isfile() and member.name.startswith(prefix):
                if member.size > 256 * 1024**2:
                    raise ValueError("archive member too large for this pilot")
                yield archive.extractfile(member).read()
                if prefix == "wrfinput_d01":
                    return


def numeric(var, index):
    return np.ma.asarray(var[index], dtype=float).filled(np.nan)


def frames(path, prefix, start):
    for raw in archive_files(path, prefix):
        with Dataset("archive", memory=raw) as ds:
            if datetime.fromisoformat(ds.START_DATE) != start:
                raise ValueError("wrong initialization time")
            for key, units in [("SST", "K"), ("T2", "K"), ("U10", "m s-1"), ("V10", "m s-1")]:
                if ds[key].units != units:
                    raise ValueError(f"unexpected units for {key}")
            for i, label in enumerate(chartostring(ds["Times"][:])):
                keys = ["XLAT", "XLONG", "LANDMASK", "SEAICE", "SST", "T2", "U10", "V10"]
                vals = {k: numeric(ds[k], i) for k in keys}
                if not np.isin(vals["LANDMASK"], [0, 1]).all():
                    raise ValueError("invalid land mask")
                if not (np.isfinite(vals["XLAT"]).all() and np.isfinite(vals["XLONG"]).all()):
                    raise ValueError("invalid coordinates")
                yield datetime.fromisoformat(str(label)), dict(vals, dx=float(ds.DX), title=ds.TITLE.strip())


def check_grid(a, b):
    for name in ("XLAT", "XLONG"):
        if a[name].shape != b[name].shape or not np.allclose(a[name], b[name], rtol=0, atol=1e-5):
            raise ValueError("grid mismatch")


def oisst_lookup(path, start, frame):
    return lookup_day(path, start - timedelta(days=1), frame)


def lookup_day(path, source_day, frame):
    """Look up a daily field without relabelling its valid time as the forecast time."""
    with Dataset(path) as ds:
        times = num2date(ds["time"][:], ds["time"].units)
        if len(times) != 1 or times[0].strftime("%Y%m%d%H%M%S") != source_day.strftime("%Y%m%d120000"):
            raise ValueError("unexpected OISST day or centre time")
        if ds["sst"].units != "Celsius" or ds["sst"].dimensions != ("time", "zlev", "lat", "lon"):
            raise ValueError("unexpected OISST units or dimensions")
        lon, lat = ds["lon"][:], ds["lat"][:]
        if not (np.array_equal(lon, np.arange(0.125, 360, .25)) and
                np.array_equal(lat, np.arange(-89.875, 90, .25))):
            raise ValueError("not a global 0.25 degree OISST grid")
        i = np.clip(np.floor((frame["XLAT"] + 90) * 4).astype(int), 0, len(lat) - 1)
        j = np.floor((frame["XLONG"] % 360) * 4).astype(int) % len(lon)
        aux = numeric(ds["sst"], (0, 0))[i, j] + 273.15
        ice = numeric(ds["ice"], (0, 0))[i, j]
        return aux, ice


def fixed_probe(frame, aux, ice):
    """In-memory contrast only. No WPS/REAL input is generated or overwritten."""
    bg = frame["SST"]
    water = (frame["LANDMASK"] == 0) & (frame["SEAICE"] == 0)
    # In these OISST files the ice field is sparse. Reject any reported positive ice.
    valid = water & np.isfinite(aux) & np.isfinite(bg) & ~(ice > 0)
    result = bg.copy()
    result[valid] = (bg[valid] + aux[valid]) / 2
    return result, valid


def observations(path, site, start, end):
    keep = {"blank": [], "passed": [], "additional_good": []}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="|"):
            if row["STATION"] != site:
                raise ValueError("station/file mismatch")
            stamp = datetime.fromisoformat(row["DATE"])
            if not start < stamp <= end + timedelta(minutes=10):
                continue
            keys = ["temperature", "wind_speed"]
            if not all(row[key] for key in keys):
                continue
            if all(row[k + "_Quality_Code"] == "" for k in keys):
                group = "blank"
            elif all(row[k + "_Quality_Code"] in ("1", "5") and row[k + "_Source_Code"] in LEGACY
                     for k in keys):
                group = "passed"
            elif all(row[k + "_Quality_Code"] == "1" and row[k + "_Source_Code"] in GOOD_SOURCE
                     for k in keys):
                group = "additional_good"
            else:
                continue
            t, w, lat, lon = (float(row[k]) for k in [*keys, "LATITUDE", "LONGITUDE"])
            if -100 <= t <= 70 and 0 <= w <= 150 and -90 <= lat <= 90 and -180 <= lon <= 180:
                keep[group].append((stamp, t, w, lat, lon))
    return keep


def nearest_observation(rows, stamp):
    options = [r for r in rows if abs(r[0] - stamp) <= timedelta(minutes=10)]
    return min(options, key=lambda r: (abs(r[0] - stamp), r[0]), default=None)


def pair(frame, stamp, obs):
    when, t, w, lat, lon = obs
    field = np.radians(frame["XLAT"])
    a = np.sin((field - np.radians(lat)) / 2)**2
    a += np.cos(field) * np.cos(np.radians(lat)) * np.sin(np.radians(frame["XLONG"] - lon) / 2)**2
    distance = 12742 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    distance[frame["LANDMASK"] != 1] = np.inf
    ij = np.unravel_index(np.argmin(distance), distance.shape)
    if distance[ij] > 0.8 * frame["dx"] / 1000:
        return None
    t2 = frame["T2"][ij] - 273.15
    wind = np.hypot(frame["U10"][ij], frame["V10"][ij])
    if not np.isfinite([t2, wind]).all():
        return None
    return dict(wrf_utc=stamp.isoformat(), obs_utc=when.isoformat(), lat=lat, lon=lon,
                offset_minutes=(when - stamp).total_seconds()/60, row=ij[0], col=ij[1],
                grid_lat=frame["XLAT"][ij], grid_lon=frame["XLONG"][ij],
                distance_km=distance[ij], obs_C=t, wrf_C=t2, obs_m_s=w, wrf_m_s=wind)


def summarize(case, label, rows, expected):
    out = dict(case=case, qc=label, stations=len({r["station"] for r in rows}),
               paired=len(rows), planned=expected, unpaired=expected - len(rows))
    for key in ["C", "m_s"]:
        values = [r["wrf_" + key] - r["obs_" + key] for r in rows]
        out["rmse_" + key] = round(float(np.sqrt(np.mean(np.square(values)))), 5) if values else None
    return out


def sst_delta(reference, field, support):
    """Measure changes on the original support without filtering out bad readbacks."""
    check_grid(reference, field)
    if not support.any():
        raise ValueError("empty SST support")
    land = reference["LANDMASK"] != field["LANDMASK"]
    ice = reference["SEAICE"] != field["SEAICE"]
    a, b = reference["SST"], field["SST"]
    if not (np.isfinite(a[support]).all() and np.isfinite(b[support]).all()):
        raise ValueError("missing SST at matched water cells")
    delta = np.abs(a[support] - b[support])
    outside = ~support & ~np.isclose(a, b, rtol=0, atol=1e-5, equal_nan=True)
    land_ice = (reference["LANDMASK"] == 1) & (reference["SEAICE"] > 0)
    return dict(matched=int(support.sum()), mask_diff=int(land.sum()),
                mask_diff_matched=int(land[support].sum()), ice_diff=int(ice.sum()),
                ice_diff_matched=int(ice[support].sum()), sst_max_abs_K=float(delta.max()),
                changed=int((delta > 1e-5).sum()), changed_outside=int(outside.sum()),
                changed_outside_land_ice=int((outside & land_ice).sum()))


def run_case(case, source, readback=None):
    start, hours, raw, history = CASES[case]
    stamp, initial = next(frames(source / raw, "wrfinput_d01", start))
    if stamp != start:
        raise ValueError("wrong initial frame")
    previous = (start - timedelta(days=1)).strftime("%Y%m%d")
    oisst = source / f"oisst-avhrr-v02r01.{previous}.nc"
    aux, ice = oisst_lookup(oisst, start, initial)
    fixed, valid = fixed_probe(initial, aux, ice)
    row = dict(case=case, start_utc=start.isoformat(), input=initial["title"],
               oisst_day=previous, water=int(np.sum((initial["LANDMASK"] == 0) & (initial["SEAICE"] == 0))),
               matched=int(valid.sum()), changed=int((valid & (np.abs(fixed-initial["SST"]) > 1e-5)).sum()),
               archive=None, mask_diff=None, mask_diff_matched=None, sst_max_abs_K=None, native_run="NOT_RUN")
    files = {oisst, source/raw}
    end = start + timedelta(hours=hours)
    records = {}
    for site in SITES:
        path = source / f"GHCNh_{site}_{start.year}.psv"
        records[site] = observations(path, site, start, end)
        files.add(path)
    row["stations_with_qc_rows"] = sum(bool(g["passed"] or g["additional_good"]) for g in records.values())
    if not history:
        return row, [], [], files
    files.add(source/history)
    found, pairs = set(), []
    wanted = {start + timedelta(hours=h) for h in range(0, hours+1, 3)}
    for when, field in frames(source/history, "wrfout_d01_", start):
        if when not in wanted:
            continue
        if when in found:
            raise ValueError("repeated output frame")
        found.add(when)
        changes = sst_delta(initial, field, valid)
        if readback is not None:
            readback.append(dict(case=case, utc=when.isoformat(), lead_h=int((when-start).total_seconds()/3600),
                                 source="archived_wrfinput_to_wrfout", **changes))
        if when == start:
            row.update(archive=field["title"], **{key: changes[key] for key in
                       ("sst_max_abs_K", "mask_diff", "mask_diff_matched")})
            continue
        for station, groups in records.items():
            for label, rows in groups.items():
                obs = nearest_observation(rows, when)
                if obs is not None:
                    matched = pair(field, when, obs)
                    if matched is not None:
                        pairs.append(dict(case=case, station=station, qc=label, **matched))
    if found != wanted:
        raise ValueError(f"{case} missing output frames {wanted-found}")
    metrics = [summarize(case, q, [r for r in pairs if r["qc"] == q], len(SITES)*hours//3)
               for q in ("blank", "passed", "additional_good")]
    return row, pairs, metrics, files


def write_rows(dest, rows):
    with dest.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases, pairs, metrics, files, readback = [], [], [], set(), []
    for case in CASES:
        result, obs, stats, used = run_case(case, args.source, readback)
        cases.append(result)
        pairs.extend(obs)
        metrics.extend(stats)
        files.update(used)
    args.out.mkdir(parents=True, exist_ok=False)
    write_rows(args.out / "case_inventory.csv", cases)
    write_rows(args.out / "archived_pairing.csv", metrics)
    if readback:
        write_rows(args.out / "archived_sst.csv", readback)
    if pairs:
        write_rows(args.out / "station_pairs.csv", pairs)
    hashes = {f.name: sha(f) for f in sorted(files)}
    (args.out / "sha256.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
