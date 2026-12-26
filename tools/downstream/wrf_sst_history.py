"""Historical pre-cycle SST evidence. No WRF runs and no GHCNh files here."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
import time

from netCDF4 import Dataset
import numpy as np
import requests

if __package__:
    from .wrf_cycle import REVIEW_DAYS as TRIALS
    from . import wrf_asof as asof, wrf_archive as archive, wrf_gfs as gfs
else:
    from wrf_cycle import REVIEW_DAYS as TRIALS
    import wrf_asof as asof, wrf_archive as archive, wrf_gfs as gfs


START = datetime(2023, 4, 17, tzinfo=timezone.utc)
SPLIT = {"selection": [datetime(2022, 9, d) for d in range(17, 29)],
         "confirmation": [datetime(2022, 10, d) for d in range(17, 29)]}
SITES = ("41001 41002 41004 41008 41009 41010 41012 41013 41025 41046 41047 41048 "
         "41064 41065 41067 41068 41070 41076 41080 41081 41083 41086 41088 41089 "
         "42003 42036 42039 42098 42099 44008 44009 44014 44017 44025 44065 44066 "
         "44089 44091 44097 44099 44100 44095 44056 44086 44088").split()
NDBC = "https://dods.ndbc.noaa.gov/thredds/fileServer/data/stdmet/{}/{}h2022.nc"
GFS = "https://noaa-gfs-bdp-pds.s3.us-east-1.amazonaws.com/gfs.{}/00/atmos/gfs.t00z.pgrb2.0p25.f000"


def obtain(path, url, cutoff, *, section=None, limit=8_000_000):
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt = path.with_suffix(path.suffix+".json")
    if path.exists():
        meta = json.loads(receipt.read_text(encoding="utf8"))
        if meta["url"] != url or meta["range"] != section or meta["sha256"] != archive.sha(path):
            raise ValueError("unexpected archive entry " + path.name)
    else:
        headers = {"Range": "bytes="+section} if section else {}
        for attempt in range(3):
            try:
                with requests.get(url, headers=headers, timeout=(12, 40), stream=True) as r:
                    r.raise_for_status()
                    if section and (r.status_code != 206 or
                                    not r.headers["Content-Range"].startswith("bytes "+section+"/")):
                        raise ValueError("GFS range mismatch")
                    stamp = parsedate_to_datetime(r.headers["Last-Modified"]).astimezone(timezone.utc)
                    raw = r.raw.read(limit+1)
                    if not raw or len(raw) > limit:
                        raise ValueError("unexpected data size")
                    meta = dict(url=url, range=section, sha256=hashlib.sha256(raw).hexdigest(),
                                server_last_modified=stamp.isoformat(), bytes=len(raw))
                    with path.open("xb") as handle:
                        handle.write(raw)
                    receipt.write_text(json.dumps(meta, indent=2)+"\n", encoding="utf8")
                    break
            except requests.RequestException as exc:
                if attempt == 2 or (exc.response is not None and exc.response.status_code == 404):
                    raise
                time.sleep(attempt+1)
    if datetime.fromisoformat(meta["server_last_modified"]) >= cutoff:
        raise ValueError("source timestamp not prior to issue: " + path.name)
    return meta


def daily(root, when):
    day = when - timedelta(days=asof.LAG_DAYS)
    path = root/f"oisst-avhrr-v02r01.{day:%Y%m%d}.nc"
    url = asof.SOURCE + day.strftime("%Y%m/") + path.name
    info = obtain(path, url, when.replace(tzinfo=timezone.utc))
    return path, info


def retrieve(root, key):
    if key in SITES:
        path = root/"buoys"/f"{key}.nc"
        return obtain(path, NDBC.format(key,key), START)
    when = datetime.strptime(key, "%Y%m%d")
    path, meta = daily(root/"sst", when)
    if key in TRIALS:
        return meta
    base, url = root/"gfs"/key, GFS.format(key)
    index = base/"f000.idx"
    obtain(index, url+".idx", START, limit=250000)
    rows = [row.split(":") for row in index.read_text(encoding="ascii").splitlines()]
    fields = {"TMP","LAND","ICEC"}
    for row, nxt in zip(rows,rows[1:]):
        field = row[3]
        if row[4] != "surface" or field not in fields:
            continue
        if row[2] != f"d={key}00" or row[5] != "anl":
            raise ValueError("unexpected forecast hour")
        a,b = int(row[1]),int(nxt[1])-1
        if not 0 <= a < b < 600_000_000 or b-a > 6000000:
            raise ValueError("invalid GRIB index offsets")
        target = base/(field+".grb2")
        obtain(target,url,START,section=f"{a}-{b}",limit=b-a+1)
        gfs.check_message(target.read_bytes(),0,start=when)
        fields.remove(field)
    if fields:
        raise ValueError("missing surface fields")
    return meta


def fetch(root):
    keys = [*TRIALS,*[d.strftime("%Y%m%d") for part in SPLIT.values() for d in part],*SITES]
    def attempt(key):
        try:
            return dict(key=key, status="AVAILABLE", source=retrieve(root,key))
        except (ValueError, KeyError, OSError, requests.RequestException) as exc:
            return dict(key=key, status="NOT_AVAILABLE", reason=str(exc)[:250])
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = []
        for item in pool.map(attempt,keys):
            print(item["key"],item["status"],item.get("reason",""),flush=True)
            records.append(item)
    # Preserve the Windows line endings recorded in this experiment's frozen inventory hash.
    (root/"inventory.json").write_text(json.dumps(records,indent=2)+"\n",encoding="utf8",newline="\r\n")


def buoy(path, dates):
    """Use archived NDBC sea temperature only, never air temperature or inferred truth."""
    with Dataset(path) as ds:
        t, temp = ds["time"], ds["sea_surface_temperature"]
        if (str(ds.station) != path.stem or "QC" not in ds.quality
                or t.units != "seconds since 1970-01-01 00:00:00 UTC"
                or temp.units != "degree_Celsius" or temp.standard_name != "sea_surface_temperature"
                or temp.dimensions != ("time","latitude","longitude")
                or temp.shape[1:] != (1,1)):
            raise ValueError("unrecognized buoy series " + path.stem)
        times = t[:].astype("int64")
        values = np.ma.filled(temp[:,0,0],np.nan).astype(float)
        lon, lat = float(ds["longitude"][0]),float(ds["latitude"][0])
    obs, offsets = [], []
    for day in dates:
        offset = times - int(day.replace(tzinfo=timezone.utc).timestamp())
        idx = np.flatnonzero((np.abs(offset) <= 600) & np.isfinite(values))
        if not len(idx):
            obs.append(np.nan)
            offsets.append(None)
            continue
        i = min(idx,key=lambda j:(abs(offset[j]),offset[j]))
        if not np.all(values[idx[offset[idx] == offset[i]]] == values[i]):
            raise ValueError("ambiguous buoy time")
        obs.append(values[i] + 273.15)
        offsets.append(int(offset[i]))
    return lon,lat,obs,offsets


def inputs(root, day, xy):
    import rasterio
    path, meta = daily(root/"sst",day)
    with Dataset(path) as ds:
        dates = asof.check_times({k:getattr(ds,k,None) for k in asof.TIMES},day)
        if (datetime.fromisoformat(dates["date_modified"]) > datetime.fromisoformat(meta["server_last_modified"])
                or ds["ice"].dimensions != ds["sst"].dimensions):
            raise ValueError("invalid NOAA SST chronology or ice grid")
    peer, ice = archive.lookup_day(path,day-timedelta(days=asof.LAG_DAYS),dict(XLONG=xy[:,0],XLAT=xy[:,1]))
    fields = {}
    for field in ("TMP","LAND","ICEC"):
        file = root/"gfs"/day.strftime("%Y%m%d")/(field+".grb2")
        with rasterio.open(file) as src:
            attrs = src.tags(1)
            expected = int(day.replace(tzinfo=timezone.utc).timestamp())
            if (src.shape != (721,1440) or attrs["GRIB_ELEMENT"] != field
                    or attrs["GRIB_SHORT_NAME"] != "0-SFC"
                    or int(attrs["GRIB_VALID_TIME"]) != expected or int(attrs["GRIB_REF_TIME"]) != expected
                    or attrs["GRIB_UNIT"] != ("[C]" if field=="TMP" else "[Proportion]")
                    or src.bounds != (-180.125,-90.125,179.875,90.125)):
                raise ValueError("unexpected GFS field")
            rows, cols = rasterio.transform.rowcol(src.transform,xy[:,0],xy[:,1])
            fields[field] = src.read(1)[rows,cols]
    valid = (fields["LAND"] == 0) & (fields["ICEC"] == 0) & ~(ice>0) & np.isfinite(peer)
    return np.where(valid,fields["TMP"]+273.15,np.nan), np.where(valid,peer,np.nan)


def history_sources(root):
    """Compare every SST and buoy archive and the exact GFS message slices used for review."""
    inventory = json.loads((root/"inventory.json").read_text(encoding="utf8"))
    keys = [*TRIALS,*[d.strftime("%Y%m%d") for phase in SPLIT.values() for d in phase],*SITES]
    if [r["key"] for r in inventory] != keys:
        raise ValueError("weather history inventory changed")
    messages = {}
    for row in inventory:
        if row["status"]!="AVAILABLE":
            continue
        key = row["key"]
        if retrieve(root,key) != row["source"]:
            raise ValueError("mismatched source provenance for "+key)
        if key in SITES or key in TRIALS:
            continue
        sources = {}
        for field in ("f000.idx","TMP.grb2","ICEC.grb2","LAND.grb2"):
            receipt = json.loads((root/"gfs"/key/(field+".json")).read_text(encoding="utf8"))
            sources[field] = {k:receipt[k] for k in ("range","sha256","server_last_modified")}
        messages[key] = sources
    return dict(inventory=inventory,gfs=messages)


def cohorts(root, grid):
    """Restrict old buoy measurements to this domain, partition by coordinates only."""
    from ecodata.models.wrf_sst_review import temperature
    from ecodata.algorithms.spatial_selection_protocol import spatial_blocks
    from scipy.spatial import cKDTree
    import pandas as pd

    sources = history_sources(root)
    pinned = Path(__file__).resolve().parents[2]/"docs/validation/downstream/wrf/platform_history.json"
    if sources != json.loads(pinned.read_text(encoding="utf8")):
        raise ValueError("the archived training inputs have changed")
    inventory = sources["inventory"]
    available = {r["key"] for r in inventory if r["status"]=="AVAILABLE"}
    dates = [d for phase in SPLIT.values() for d in phase if d.strftime("%Y%m%d") in available]
    rows, issues = [], {}
    def unit(x,y):
        a,b=np.deg2rad(x),np.deg2rad(y)
        return np.stack((np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b)),axis=-1)
    tree = cKDTree(unit(grid["XLONG"].ravel(),grid["XLAT"].ravel()))
    for key in SITES:
        if key not in available:
            issues[key]="missing archive"
            continue
        lon,lat,obs,offsets = buoy(root/"buoys"/(key+".nc"),dates)
        if tree.query(unit(lon,lat))[0]*6371 > 24:
            issues[key]="outside W23"
            continue
        rows.append(dict(station=key,longitude=lon,latitude=lat,offset_seconds=offsets,obs=obs))
    if not rows:
        raise ValueError("no eligible NDBC sites")
    xy = np.array([[row["longitude"],row["latitude"]] for row in rows])
    raw, peer = [], []
    for when in dates:
        a,b = inputs(root,when,xy)
        raw.append(a)
        peer.append(b)
    a,b = np.array(raw),np.array(peer)
    y = np.array([row.pop("obs") for row in rows]).T
    dates = pd.DatetimeIndex(dates)
    ok = np.isfinite(a+b).all(axis=0) & np.isfinite(y).any(axis=0)
    for j in np.flatnonzero(~ok):
        issues[rows[j]["station"]]="incomplete common ocean support or no valid buoy temperature"
    meta = pd.DataFrame(rows).loc[ok].copy()
    if len(meta)<2:
        raise ValueError("insufficient distinct buoy locations")
    # Alternate assignments within precomputed geographic blocks. No score enters the partition.
    meta["block"] = spatial_blocks(meta)
    ordered = meta.sort_values(["block","latitude","longitude","station"]).index.values
    result = []
    for i, phase in enumerate(SPLIT):
        subset = dates.isin(SPLIT[phase])
        idx = ordered[i::2]
        coords = dict(time=dates[subset],site=meta.loc[idx,"station"].tolist(),
                      lon=("site",xy[idx,0]),lat=("site",xy[idx,1]))
        aa,bb,yy = [temperature(v[subset][:,idx],coords,("time","site")) for v in (a,b,y)]
        yy.attrs.update(spatial_semantics="point",split=("search_validation","independent_validation")[i])
        result.append((aa,bb,yy))
    return (*result,dict(source_inventory_sha256=archive.sha(root/"inventory.json"),sources=rows,
                         excluded=issues,valid_dates=dates.strftime("%Y%m%d").tolist(),
                         max_offset_seconds=600,operator="nearest GFS surface over ocean, containing OISST cell"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    fetch(parser.parse_args().root)
