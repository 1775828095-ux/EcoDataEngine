"""Check the SST actually read by REAL against 2023 buoys after the review is frozen."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import requests

if __package__:
    from . import wrf_archive as archive, wrf_reviewed as runner
    from . import wrf_sst_history as history, wrf_cycle as cycle
else:
    import wrf_archive as archive, wrf_reviewed as runner
    import wrf_sst_history as history, wrf_cycle as cycle


NDBC = history.NDBC.replace("h2022.nc","h2023.nc")


def retrieve(root, key):
    if key not in history.SITES:
        raise ValueError("station outside predeclared NDBC inventory")
    target = root/"verification"/(key+".nc")
    # These are diagnostic labels, never a real-time input.
    return history.obtain(target, NDBC.format(key,key), datetime.now(timezone.utc))


def fetch(root):
    runner.locked_decision()
    def attempt(key):
        try:
            return dict(key=key, status="AVAILABLE", source=retrieve(root,key))
        except (ValueError, KeyError, OSError, requests.RequestException) as exc:
            return dict(key=key, status="NOT_AVAILABLE", reason=str(exc)[:250])
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = []
        for record in pool.map(attempt,history.SITES):
            print(record["key"],record["status"],record.get("reason",""),flush=True)
            rows.append(record)
    runner.save(root/"verification/inventory.json",rows)


def nearest(frame, lon, lat):
    field = np.radians(frame["XLAT"])
    a = np.sin((field - np.radians(lat)) / 2)**2
    a += np.cos(field)*np.cos(np.radians(lat))*np.sin(np.radians(frame["XLONG"]-lon)/2)**2
    distance = 12742 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    row,col = np.unravel_index(np.argmin(distance), distance.shape)
    if distance[row,col] > 24:
        return None
    return row,col,float(distance[row,col])


def frames(root, previous, day):
    """Validate the precise REAL files approved by the weather readback."""
    from datetime import timedelta
    import tarfile
    from netCDF4 import Dataset,chartostring

    folder = root/day/"review"
    metrics = folder/"metrics"
    approval = json.loads((metrics/"platform.json").read_text(encoding="utf8"))
    replay = approval["prior_solve"] is not None
    if replay and (day in cycle.REVIEW_DAYS or approval["changed"]):
        raise ValueError("illegal weather replay")
    path = (previous/day if replay else folder)/"model/run.tar"
    if (archive.sha(path) != approval["solver_archive_sha256"]
            or archive.sha(metrics/"update.json") != approval["evidence_sha256"]):
        raise ValueError("unverified REAL archive")
    audit = json.loads((metrics/"update.json").read_text(encoding="utf8"))
    if audit["issues"]:
        raise ValueError("unresolved solver issues")
    when = datetime.strptime(day,"%Y%m%d")
    records = {}
    with tarfile.open(path,"r:") as tar:
        for arm in (runner.ARMS[:2] if replay else runner.ARMS):
            raw = tar.extractfile(arm+"/wrfinput_d01").read()
            if runner.retro.digest(raw) != audit["cases"][arm]["sha256"]["wrfinput_d01"]:
                raise ValueError("unexpected REAL input")
            with Dataset("wrf",memory=raw) as ds:
                if (list(map(str,chartostring(ds["Times"][:]))) != [when.strftime("%Y-%m-%d_%H:%M:%S")]
                        or ds["SST"].units.strip() != "K"):
                    raise ValueError("WRF SST time or unit changed")
                records[arm] = {k:archive.numeric(ds[k],0) for k in (
                    "SST","XLONG","XLAT","LANDMASK","LAKEMASK","SEAICE")}
    frame = records["single"]
    if any(not np.array_equal(other[k],frame[k]) for other in records.values() for k in frame if k!="SST"):
        raise ValueError("grid or mask changed")
    if runner.geometry(frame) != runner.locked_decision()["grid"]:
        raise ValueError("wrong WRF domain")
    date = when - timedelta(days=runner.asof.LAG_DAYS)
    folder_sst = previous/"oisst" if day in cycle.CYCLES else root/"review/sst"
    path_sst = folder_sst/f"oisst-avhrr-v02r01.{date:%Y%m%d}.nc"
    if archive.sha(path_sst) != json.loads(runner.PIN.read_text(encoding="utf8"))[day]["sha256"]:
        raise ValueError("wrong OISST archive")
    peer,ice = archive.lookup_day(path_sst,date,frame)
    support = ((frame["LANDMASK"]==0) & (frame["SEAICE"]==0) & (frame["LAKEMASK"]==0)
               & np.isfinite(peer) & ~(ice>0))
    trial = None
    review = runner.locked_decision()["decision"]
    if all(x["status"]=="TRIAL_AVAILABLE" for x in review["checks"].values()):
        with Dataset(folder/"trial_only_sst.nc") as ds:
            if (ds.role!="TRIAL_AVAILABLE_ONLY" or ds.default_delivery!=review["default"]
                    or ds.gfs_fraction!=review["selected_share"] or ds["SST"].units.strip()!="K"
                    or ds.cycle_utc!=when.isoformat()+"Z"
                    or any(not np.array_equal(ds[k][:],frame[k]) for k in ("XLAT","XLONG"))):
                raise ValueError("mismatched trial-only receipt")
            trial = archive.numeric(ds["SST"],np.s_[:,:])
        share = review["selected_share"]
        expected = share*frame["SST"]+(1-share)*peer.astype("f4").astype(float)
        if not np.allclose(trial[support],expected[support],rtol=0,atol=5e-5):
            raise ValueError("trial file differs from the frozen proposal")
    return frame, support, {arm:r["SST"] for arm,r in records.items()}, trial


def summarize(root, previous, destination):
    from collections import Counter

    inventory = root/"verification/inventory.json"
    files = json.loads(inventory.read_text(encoding="utf8"))
    if [r["key"] for r in files] != history.SITES:
        raise ValueError("buoy sampling changed")
    days = [*cycle.CYCLES,*cycle.REVIEW_DAYS]
    dates = [datetime.strptime(day,"%Y%m%d") for day in days]
    missing = {}
    references = {}
    for item in files:
        key = item["key"]
        if item["status"] != "AVAILABLE":
            missing[key] = item["reason"]
            continue
        if retrieve(root,key)!=item["source"]:
            raise ValueError("buoy archive changed")
        references[key] = history.buoy(root/"verification"/(key+".nc"),dates)
    results, details, trial_metrics = [], [], []
    for i,day in enumerate(days):
        frame, support, source, trial = frames(root,previous,day)
        rows = []
        skipped = Counter()
        for key,(lon,lat,obs,offsets) in references.items():
            point = nearest(frame,lon,lat)
            if point is None:
                skipped["distance"]+=1
                continue
            row,col,distance = point
            if not support[row,col]:
                skipped["support"]+=1
                continue
            if not np.isfinite(obs[i]):
                skipped["missing"]+=1
                continue
            cells = {arm+"_K":float(src[row,col]) for arm,src in source.items()}
            rows.append(dict(day=day,station=key,lat_deg=lat,lon_deg=lon,row=row,col=col,
                             distance_km=distance,offset_seconds=offsets[i],observed_K=obs[i],
                             single_K=cells["single_K"],fixed_K=cells["fixed_K"],
                             platform_K=cells.get("platform_K",""),
                             unadopted_trial_K=float(trial[row,col]) if trial is not None else ""))
        details.extend(rows)
        if trial is not None:
            errors = np.array([r["unadopted_trial_K"]-r["observed_K"] for r in rows])
            trial_metrics.append(dict(day=day,role="TRIAL_FILE_ONLY",used_in_solver=False,paired=len(rows),
                                      RMSE_K=round(float(np.mean(errors**2)**.5),5) if len(rows) else ""))
        for arm in source:
            errors = np.array([r[arm+"_K"]-r["observed_K"] for r in rows])
            results.append(dict(day=day,arm=arm,paired=len(rows),distinct_cells=len({(r["row"],r["col"]) for r in rows}),
                                missing_archive=len(missing),distance=skipped["distance"],
                                invalid_support=skipped["support"],missing_temp=skipped["missing"],
                                RMSE_K=round(float(np.mean(errors**2)**.5),5) if len(rows) else "",
                                bias_K=round(float(np.mean(errors)),5) if len(rows) else ""))
    destination.mkdir(exist_ok=True,parents=True)
    archive.write_rows(destination/"platform_sst_metrics.csv",results)
    if details:
        archive.write_rows(destination/"platform_sst_pairs.csv",details)
    if trial_metrics:
        archive.write_rows(destination/"platform_trial.csv",trial_metrics)
    (destination/"platform_buoy_sources.json").write_text(
        json.dumps(files,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="mode",required=True)
    cmd.add_parser("fetch").add_argument("root",type=Path)
    sub = cmd.add_parser("score")
    for key in ("root","previous","destination"):
        sub.add_argument(key,type=Path)
    options = vars(parser.parse_args())
    (fetch if options.pop("mode")=="fetch" else summarize)(**options)
