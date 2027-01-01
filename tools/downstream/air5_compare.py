"""Cross-season reference from published site outputs only, never a new native solver run."""
import argparse
import calendar
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Proj

if __package__:
    from . import air5_reference as ref, tx19_series5 as tx
    from .equates_hourly5 import targets
else:
    import air5_reference as ref
    import tx19_series5 as tx
    from equates_hourly5 import targets

GRID = Proj(proj="lcc", R=6370000, lon_0=-97., lat_0=40., lat_1=33., lat_2=45.)
OFFSET = -6  # Texas monitors in the locked roster, local standard time, no DST.
MODELS = ("CMAQ_532", "CAMx_720")
HOUR = pd.Timedelta(hours=1)
HERE = ref.HERE / "air5"
ID = ["window", "site", "utc"]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


# The prepared panels come from the two frozen, hash-checked EPA ZIPs. CSV is LF.
PANELS = {"2018": "1453b00ceed419798f49c4bf842901fead84adc41edd50dd09d6a4bcf807a12a",
          "2019": "3d21b6f954423d5b4efd767c6d385ebe05bfbe8a75e8ba24b1f23bc330a9fb43"}


def observation_panel(cache, year):
    path = cache / f"aqs{year}.csv"
    if digest(path) != PANELS[year]:
        raise ValueError("Prepared AQS samples changed. Rebuild from the locked observation archives.")
    return pd.read_csv(path, parse_dates=["start_utc"])


def check_sources(rows):
    """Lock source objects and extracted data, independent of download order and range count."""
    expected = json.loads((HERE / "archive.json").read_bytes())["sources"]

    def identity(items):
        return {(obj["url"], obj["sha256"], obj.get("etag")) for obj in items}

    if len(rows) != 39 or len(identity(rows)) != len(rows) or identity(rows) != identity(expected):
        raise ValueError("Published site data changed. Review the new archive as a separate experiment.")


def grid(lon, lat, model):
    x, y = GRID(lon, lat)
    if model == MODELS[0]:
        return (x+2556000)/12000, (y+1728000)/12000
    if model != MODELS[1]:
        raise ValueError("Unknown model")
    return (x+324000)/4000, (y+1584000)/4000


def footprint(i, j, model):
    # Containing cell (CMAQ SITE CMP) or the four cell centres (TCEQ bilinear).
    shift = 0.5 if model == MODELS[1] else 0.
    return (int(np.floor(i-shift)), int(np.floor(j-shift)))


def position(lon, lat, aqs_lon, aqs_lat, model):
    a = grid(lon, lat, model)
    b = grid(aqs_lon, aqs_lat, model)
    metres = (12000 if model == MODELS[0] else 4000) * np.hypot(a[0]-b[0], a[1]-b[1])
    return round(float(metres), 2), footprint(*a, model) == footprint(*b, model)


def read_cmaq_month(cache, month):
    p = cache / "equates" / (month+".csv")
    meta = json.loads(p.with_suffix(".json").read_bytes())
    if digest(p) != meta["sha256"] or f"/{month[:4]}/{month[4:]}/" not in meta["url"]:
        raise ValueError("Published comparison input changed")
    data = pd.read_csv(p, encoding="latin1", dtype={"SiteId": str})
    if len(data) != meta["records"] or not data.POCode.eq(1).all():
        raise ValueError("Changed POC or length")
    start, end = [pd.to_datetime(data[k], format="%m/%d/%Y %H:%M", utc=True)
                  for k in ("Time On", "Time Off")]
    if (not (end-start).eq(pd.Timedelta(minutes=59)).all() or not start.dt.minute.eq(0).all()
            or data.duplicated(["SiteId", "Time On"]).any()):
        raise ValueError("Duplicate or invalid EQUATES sampling interval")
    data["utc"] = start - OFFSET * HOUR
    return data, meta


def read_cmaq(cache, month):
    data, meta = read_cmaq_month(cache, month)
    start = ref.STARTS[month]
    data = data[data.utc.between(start, start+24*HOUR, inclusive="left")]
    return data, meta


def read_camx(cache, month, code, registry, obs, path):
    p = cache / "tx" / path.split("/")[-1]
    item = json.loads(p.read_bytes())
    header = item["header"]
    site = obs["sites"][code]
    name = registry[code]
    s = item[name]
    n = calendar.monthrange(int(month[:4]), int(month[4:]))[1]
    if (header["siteList"] != [name] or site["Model_Code"] != name or
            (header["cell_size_x"], header["cell_size_y"], header["origin_x"], header["origin_y"],
             header["cell_number_x"], header["cell_number_y"]) != (4, 4, -324, -1584, 189, 234)
            or site["GMT_Offset"] != OFFSET or s["gmt_offset"] != OFFSET
            or obs["dataType"] != "1h" or any(doc["dateStart"] != month+"01" or
               doc["dateEnd"] != month+str(n) for doc in (obs, header))):
        raise ValueError("TCEQ date, site, offset or grid mismatch")
    x, y = grid(s["longitude"], s["latitude"], MODELS[1])
    if (abs(x-s["i"]) > .005 or abs(y-s["j"]) > .005 or
            (s["latitude"], s["longitude"]) != (site["Latitude"], site["Longitude"])):
        raise ValueError("TCEQ published coordinates disagree")
    a = s["data"]["O3"]["bilinear"]
    b = obs["data"]["O3"][name]
    if len(a) != 24*n or len(b) != 24*n:
        raise ValueError("Incomplete TCEQ month")
    utc = pd.date_range(month+"01", periods=n*24, freq="h", tz="UTC") - OFFSET * HOUR
    data = pd.DataFrame(dict(utc=utc, O3_mod=a, O3_ob=b, Latitude=s["latitude"], Longitude=s["longitude"]))
    t = ref.STARTS[month]
    return data[data.utc.between(t, t+24*HOUR, inclusive="left")], dict(url=tx.ROOT+path, sha256=digest(p))


class MissingEndpoint(ValueError):
    """A paired hour is unavailable, as distinct from a corrupt input."""


class ObservationMismatch(ValueError):
    """The archive observation disagrees with the locked EPA record."""


def align(model, window, code, frame, sim):
    return align_day(model, window, code, frame, sim, ref.STARTS[window])


def align_day(model, window, code, frame, sim, start):
    """Apply the archive crosswalk to one predeclared 24-hour assessment interval."""
    if frame.empty:
        return None, dict(offset_m=None, status="no_observation")
    if sim.empty:
        return None, dict(offset_m=None, status="no_model_row")
    if (not frame.role.eq("holdout").all() or not frame.site.eq(code).all()
            or frame.start_utc.duplicated().any() or sim.utc.duplicated().any()
            or len(frame[["longitude", "latitude"]].drop_duplicates()) != 1
            or len(sim[["Longitude", "Latitude"]].drop_duplicates()) != 1):
        raise ValueError("Ambiguous station or role")
    r = frame.iloc[0]
    s = sim.iloc[0]
    dist, same = position(s.Longitude, s.Latitude, r.longitude, r.latitude, model)
    if model == MODELS[0]:
        g = footprint(*grid(s.Longitude, s.Latitude, model), model)
        if not sim.Column.eq(g[0]+1).all() or not sim.Row.eq(g[1]+1).all():
            raise ValueError("CMAQ published cell mismatch")
    merged = frame.merge(sim, left_on="start_utc", right_on="utc", how="inner", validate="1:1")
    values = merged[["o3_ppb", "O3_mod", "O3_ob"]].astype(float)
    if not np.isfinite(values).all().all() or values.le(-900).any().any():
        raise MissingEndpoint("Nonfinite/sentinel in matching hours")
    # Never substitute observations in the archived series for the EPA verification panel.
    paired = values.O3_ob if model == MODELS[0] else np.trunc(values.O3_ob)
    if not np.allclose(values.o3_ppb, paired, rtol=0, atol=1.e-6):
        raise ObservationMismatch("Observation crosswalk failed")
    reference = pd.date_range(start, periods=24, freq="h")
    if not merged.utc.isin(reference).all():
        raise ValueError("Outside fixed window")
    status = "spatial_mismatch" if not same else "complete" if len(merged) == 24 else "incomplete"
    if status != "complete":
        return None, dict(offset_m=dist, status=status)
    result = pd.DataFrame(dict(window=window, model=model, site=code, utc=merged.utc,
                               observed_ppb=merged.o3_ppb, modeled_ppb=merged.O3_mod))
    return result, dict(offset_m=dist, status=status)


def metrics(pairs):
    if pairs.empty or pairs.duplicated(ID+["model"]).any():
        raise ValueError("Empty or repeated station hour")
    cells = []
    for (model, day, site), g in pairs.groupby(["model", "window", "site"]):
        g = g.sort_values("utc")
        t = pd.to_datetime(g.utc, utc=True)
        if not pd.DatetimeIndex(t).equals(pd.date_range(ref.STARTS[str(day)], periods=24, freq="h")):
            raise ValueError("Need 24 consecutive hourly intervals")
        a, b = g.observed_ppb.to_numpy(), g.modeled_ppb.to_numpy()
        if not np.isfinite([a, b]).all():
            raise ValueError("Incomplete endpoints")
        cells.append(dict(model=model, window=str(day), site=site, hours=24,
                          rmse=np.sqrt(np.mean((b-a)**2)), mae=np.mean(abs(b-a)), bias=np.mean(b-a),
                          peak_ae=abs(b.max()-a.max()), peak_time_ae=abs(b.argmax()-a.argmax())))
    per_site = pd.DataFrame(cells)
    common = per_site.groupby(["window", "site"]).model.transform("nunique").eq(2)
    totals = []
    for sample, table in (("eligible", per_site), ("common", per_site[common])):
        for (model, day), g in table.groupby(["model", "window"]):
            totals.append(combine(sample, model, day, g))
        for (model, year), g in table.groupby(["model", table.window.str[:4]]):
            totals.append(combine(sample, model, year, g))
    if common.any():
        same = pairs[pairs.duplicated(ID, keep=False)]
        if not same.groupby(ID).observed_ppb.nunique().eq(1).all():
            raise ValueError("Mismatched observation values")
    return per_site, pd.DataFrame(totals)


def combine(sample, model, day, g):
    return dict(sample=sample, model=model, window=day, sites=g.site.nunique(), station_days=len(g),
                hours=int(g.hours.sum()), rmse=np.sqrt((g.rmse**2).mean()),
                **g[["mae","bias","peak_ae","peak_time_ae"]].mean().to_dict())


def run(cache, dest):
    paths = [tx.RUNS, tx.STATIONS, *[tx.obs_path(m) for m in tx.DATES]]
    manifest = [dict(url=tx.ROOT+p, sha256=digest(cache/"tx"/p.split("/")[-1])) for p in paths]
    roster = tx.names(cache/"tx")
    runlog = tx.load(cache/"tx", tx.RUNS)
    pairs, audit = [], []
    for month, t in ref.STARTS.items():
        raw = observation_panel(cache, month[:4])
        raw = raw.loc[raw.start_utc.between(t, t+24*HOUR, inclusive="left") & raw.role.eq("holdout")]
        cmaq, meta = read_cmaq(cache, month)
        manifest.append(meta)
        if month in tx.DATES:
            obs = tx.load(cache/"tx", tx.obs_path(month))
            files = tx.urls(runlog, month, roster)
        for code in targets():
            site = "TX-"+code[2:5]+"-"+code[5:]
            data = raw[raw.site == site]
            inputs = {MODELS[0]: cmaq[cmaq.SiteId == code]}
            if month in tx.DATES:
                inputs[MODELS[1]], meta = read_camx(cache, month, code, roster, obs, files[code])
                manifest.append(meta)
            for model, sim in inputs.items():
                matched, reason = align(model, month, site, data, sim)
                audit.append(dict(model=model, window=month, site=site, observed_hours=len(data),
                                  matched_hours=len(set(data.start_utc) & set(sim.utc)), **reason))
                if matched is not None:
                    pairs.append(matched)
    check_sources(manifest)
    data = pd.concat(pairs, ignore_index=True).sort_values(ID+["model"])
    station, scores = metrics(data)
    dest.mkdir(parents=True, exist_ok=True)
    for name, frame in (("coverage",pd.DataFrame(audit)), ("paired",data), ("station",station), ("summary",scores)):
        frame.to_csv(dest/(name+".csv"), index=False, lineterminator="\n")
    receipt = dict(original_zip=ref.SHA, official_archive_only=True, native_runs=0, sources=manifest)
    (dest/"archive.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    print(scores.round(4).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache",type=Path)
    cli.add_argument("dest",type=Path)
    run(**vars(cli.parse_args()))
