"""Prepare and audit the W23 platform-delivered arm against GFS and a fixed control."""
from __future__ import annotations

import argparse
from datetime import timedelta, timezone, datetime
import hashlib
import tarfile
import json
from pathlib import Path
import zipfile

from netCDF4 import Dataset
import numpy as np

if __package__:
    from . import wrf_archive as archive, wrf_asof as asof, wrf_baseline as baseline
    from . import wrf_sst_history as history, wrf_retro as retro, wrf_update as update
    from .wrf_cycle import DAY, REVIEW_DAYS, FOLLOWUP_DAYS, EXTRA_DAYS, EXPANSION_DAYS
else:
    import wrf_archive as archive, wrf_asof as asof, wrf_baseline as baseline
    import wrf_sst_history as history, wrf_retro as retro, wrf_update as update
    from wrf_cycle import DAY, REVIEW_DAYS, FOLLOWUP_DAYS, EXTRA_DAYS, EXPANSION_DAYS

ARMS = ("single","fixed","platform")
DOC = Path(__file__).resolve().parents[2]/"docs/validation/downstream/wrf"
LOCK = DOC/"platform_review.json"
PIN = DOC/"platform_origins.json"
LOCK_SHA256 = "d8d61e6370b0d928080ec36f9862802d119e83cad5cb13057f023cf351e80790"


def locked_decision():
    raw = LOCK.read_bytes()
    if hashlib.sha256(raw).hexdigest() != LOCK_SHA256:
        raise ValueError("frozen pre-cycle WRF review changed")
    return json.loads(raw)


def save(path,data):
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")


def geometry(frame):
    h = hashlib.sha256()
    for name in ("XLAT","XLONG"):
        h.update(frame[name].astype("<f4").tobytes())
    return h.hexdigest()


def calibrate(source,folder,out):
    """Once, on pre-2023 SST only. Reproduction checks against the frozen record."""
    from ecodata.models import wrf_sst_review as platform
    grid = baseline.read_run(baseline.files(source))[2]
    dev, held, audit = history.cohorts(folder,grid)
    frozen = platform.select(dev,held,history.START)
    save(out,dict(grid=geometry(grid),history=audit,decision=frozen))


def fields(source,aux):
    from ecodata.algorithms.spatial_fusion_task import blend_fields
    from ecodata.models import wrf_sst_review as platform

    raw = baseline.files(source)
    initial = baseline.read_run(raw)[2]
    when = baseline.START
    day = when - timedelta(days=asof.LAG_DAYS)
    lock = locked_decision()
    if lock["grid"] != geometry(initial):
        raise ValueError("WRF domain changed since SST review")
    origins = DOC/"trial_origins.json" if DAY in FOLLOWUP_DAYS else PIN
    if DAY in EXTRA_DAYS:
        origins = DOC/"trial_extra_origins.json"
    if DAY in EXPANSION_DAYS:
        origins = DOC/"expand_origins.json"
        if not origins.is_file():
            origins = DOC/"expand_first.json"
    pin = json.loads(origins.read_text(encoding="utf8"))[DAY]
    if DAY in EXPANSION_DAYS and pin["status"] != "ACCEPTED":
        raise ValueError("third-cohort OISST screen not passed")
    if (aux.name != f"oisst-avhrr-v02r01.{day:%Y%m%d}.nc" or archive.sha(aux)!=pin["sha256"]
            or aux.stat().st_size!=pin["bytes"] or pin["source"]!=asof.SOURCE+day.strftime("%Y%m/")+aux.name):
        raise ValueError("OISST field does not match pinned review")
    with Dataset(aux) as ds:
        dates = asof.check_times({k:getattr(ds,k,None) for k in asof.TIMES},when)
        if ds["ice"].dimensions != ds["sst"].dimensions:
            raise ValueError("SST and ice grids differ")
    if not (datetime.fromisoformat(dates["date_modified"]) <= datetime.fromisoformat(pin["server_last_modified"])
            < when.replace(tzinfo=timezone.utc)):
        raise ValueError("NOAA version not prior to cycle")
    peer,ice = archive.lookup_day(aux,day,initial)
    if archive.sha(aux)!=pin["sha256"]:
        raise ValueError("changed OISST")
    ocean = ((initial["LANDMASK"]==0) & (initial["LAKEMASK"]==0) & (initial["SEAICE"]==0)
             & np.isfinite(peer) & ~(ice>0))
    base = initial["SST"].astype("f4")
    held = np.where(ocean,peer,base).astype("f4")
    fixed = blend_fields(base.astype(float),held.astype(float),.5).astype("f4")
    valid = ocean & (base!=held)
    if not valid.any() or not np.any(fixed != base):
        raise ValueError("no effective control contrast")
    dims = ("y","x")
    coords = dict(lon=(dims,initial["XLONG"]),lat=(dims,initial["XLAT"]))
    left,right = [platform.temperature(v,coords,dims) for v in (base,held)]
    delivered, decision = platform.apply_locked(lock["decision"],when.replace(tzinfo=timezone.utc),
                                                 left,right,valid)
    decision.update(cycle_utc=when.isoformat()+"Z",origin=pin,source_dates=dates,lag_days=asof.LAG_DAYS,
                    lock_sha256=LOCK_SHA256,initial_sha256=retro.digest(raw["wrfinput_d01"]),
                    role="new_weather_process" if DAY in (*REVIEW_DAYS, *FOLLOWUP_DAYS, *EXTRA_DAYS, *EXPANSION_DAYS) else "engineering_replay")
    trial = base.copy()
    trial[valid] = platform.predict(left,right,decision["selected_share"]).values[valid]
    return raw,dict(single=base,fixed=fixed,platform=delivered,trial=trial),valid,decision


def readback(raw,targets,decision,folder):
    handoff=json.loads((folder/"writeback/handoff.json").read_text(encoding="utf8"))
    if handoff["status"]!="PROJECT_UPDATED" or not handoff["native_writeback_verified"]:
        raise ValueError("native SST product was not verified")
    project = folder/"project.zip"
    expected = decision["default"]=="platform_fusion"
    with zipfile.ZipFile(project) as z:
        if json.loads(z.read("_ecodata/sst_review.json")) != decision:
            raise ValueError("unmatched platform receipt")
        for name in retro.CONTROLS:
            if z.read("project/"+name)!=raw[name]:
                raise ValueError("WRF control changed")
        output = z.read("project/wrfinput_d01")
    _,actual,_,audit = retro.audit_update(raw["wrfinput_d01"],output,require_change=expected)
    with Dataset(folder/"reviewed_sst.nc") as ds:
        if not np.array_equal(archive.numeric(ds["SST"],0),actual):
            raise ValueError("delivered SST differs from native file")
    if not np.array_equal(actual,targets["platform"]) or audit["changed"]!=decision["changed_cells"]:
        raise ValueError("unexpected platform delivery")
    targets["platform"] = actual
    return dict(native_sha256=retro.digest(output),archive_sha256=archive.sha(project),audit=audit,
                review=decision)


def prepare(source,aux,folder):
    from ecodata.models.wrf_sst_review import writeback
    from ecodata.interface.engineering_upload import LocalUpload
    raw,targets,valid,decision = fields(source,aux)
    folder.mkdir(parents=True)
    upload = folder/"source.zip"
    with zipfile.ZipFile(upload,"x") as z:
        for name in (*retro.CONTROLS,"wrfinput_d01"):
            z.writestr("project/"+name,raw[name])
    archive_name = writeback([LocalUpload(upload.name,upload)],"project/wrfinput_d01",targets["platform"],
                             decision,folder)
    (folder/"project.zip").write_bytes(archive_name.read_bytes())
    result = readback(raw,targets,decision,folder)
    save(folder/"delivery.json",result)
    trial_artifact(folder,targets,decision)
    update.write_seed(source,targets,valid,folder/"inputs",ARMS)


def trial_artifact(folder,targets,decision):
    if decision["default"] != "original_GFS" or not all(
            r["status"] == "TRIAL_AVAILABLE" for r in decision["checks"].values()):
        return
    path = folder/"trial_only_sst.nc"
    if not path.exists():
        with Dataset(folder/"reviewed_sst.nc") as src, Dataset(path,"w",format="NETCDF3_CLASSIC") as dst:
            dst.role="TRIAL_AVAILABLE_ONLY"
            dst.default_delivery="original_GFS"
            dst.gfs_fraction=decision["selected_share"]
            dst.cycle_utc=decision["cycle_utc"]
            for k in ("south_north","west_east"):
                dst.createDimension(k,len(src.dimensions[k]))
            for k in ("XLAT","XLONG","SST"):
                value = dst.createVariable(k,"f4",("south_north","west_east"))
                value.units=src[k].units
                value[:] = targets["trial"] if k=="SST" else src[k][0]
    with Dataset(path) as ds:
        if (ds.role!="TRIAL_AVAILABLE_ONLY" or ds.default_delivery!=decision["default"]
                or ds.gfs_fraction!=decision["selected_share"] or ds.cycle_utc!=decision["cycle_utc"]
                or ds["SST"].units.strip()!="K" or not np.array_equal(ds["SST"][:],targets["trial"])):
            raise ValueError("unverified trial field")
        with Dataset(folder/"reviewed_sst.nc") as src:
            if any(not np.array_equal(ds[k][:],src[k][0]) for k in ("XLAT","XLONG")):
                raise ValueError("trial field coordinates changed")


def identical_inputs(new, prior):
    """Reuse a solver result only with byte-for-byte identical staged model inputs."""
    def manifest(path,arm):
        found = {}
        with tarfile.open(path,"r:") as tar:
            for item in tar:
                if not item.name.startswith(arm+"/"):
                    continue
                key = item.name.split("/",1)[1]
                if key in found or not item.isfile() or item.size > 10*1024**2:
                    raise ValueError("invalid WRF input archive")
                raw=tar.extractfile(item).read()
                found[key] = retro.digest(raw)
        if not {"geo_em.d01.nc","namelist.wps","namelist.input",*baseline.MET} <= found.keys():
            raise ValueError("incomplete WRF input archive")
        return found
    evidence = {}
    for name in ARMS:
        control = "single" if name=="platform" else name
        current, previous = manifest(new,name),manifest(prior,control)
        if current != previous:
            raise ValueError("prior WRF input differs from "+name)
        evidence[name] = dict(prior_arm=control,sha256=current)
    return evidence


def verify(source,aux,folder,weather,*,previous=None):
    raw,targets,valid,decision = fields(source,aux)
    evidence = readback(raw,targets,decision,folder)
    if evidence != json.loads((folder/"delivery.json").read_text(encoding="utf8")):
        raise ValueError("platform delivery changed since staging")
    reuse = None
    if previous is not None:
        if DAY in (*REVIEW_DAYS, *FOLLOWUP_DAYS, *EXTRA_DAYS, *EXPANSION_DAYS) or decision["changed_cells"] or decision["default"]!="original_GFS":
            raise ValueError("only an unchanged development control can reuse a prior solve")
        reuse = identical_inputs(folder/"inputs/seed.tar",previous/"updated/seed.tar")
    model = (previous if previous is not None else folder)/"model"
    trial_artifact(folder,targets,decision)
    run = model/"run.tar"
    if "GUEST_EXIT=0" not in (model/"run.log").read_text(errors="replace").splitlines():
        raise ValueError("guest incomplete")
    accepted = decision["default"]=="platform_fusion"
    metrics = folder/"metrics"
    arms = ARMS[:2] if reuse else ARMS
    update.verify_targets(raw,targets,valid,run,weather,metrics,arms,reviewed=accepted)
    result = json.loads((metrics/"update.json").read_text(encoding="utf8"))
    comparison = result["cases"]["single" if reuse else "platform"]["vs_single"]
    if not accepted and any(v["nonzero"] for frame in comparison.values() for v in frame.values()):
        raise ValueError("rejected solution unexpectedly changed WRF")
    for name in ARMS:
        outcome = baseline.files(run,reuse[name]["prior_arm"] if reuse else name)
        frames = baseline.read_run(outcome)
        for n,stamp in enumerate(("real","start","end")):
            frame = frames[n+2]
            if not np.array_equal(frame["SST"][valid],targets[name][valid]):
                raise ValueError(f"{name} {stamp}: actual WRF SST is not the target")
    save(metrics/"platform.json",dict(reviewed_default=decision["default"],adopted=accepted,
         prior_solve=reuse,solver_archive_sha256=archive.sha(run),
         changed=decision["changed_cells"],role=decision["role"],same_pair_checks=True,
         physical_response={k:v["nonzero"] for k,v in comparison["end"].items()},
         delivery_sha256=archive.sha(folder/"delivery.json"),evidence_sha256=archive.sha(metrics/"update.json"),
         scores_sha256=archive.sha(metrics/"update_metrics.csv")))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command",required=True)
    for key,fields_ in dict(calibrate=("source","folder","out"),prepare=("source","aux","folder"),
                            verify=("source","aux","folder","weather")).items():
        cmd = commands.add_parser(key)
        for name in fields_:
            cmd.add_argument(name,type=Path)
    cmd.add_argument("--previous",type=Path)
    args=vars(parser.parse_args())
    {"calibrate":calibrate,"prepare":prepare,"verify":verify}[args.pop("command")](**args)
