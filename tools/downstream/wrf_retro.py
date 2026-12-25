"""Retrospective W23 SST sensitivity. No recipe selection or forecast skill claim."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

from netCDF4 import Dataset
import numpy as np

if __package__:
    from . import wrf_archive as archive
    from . import wrf_baseline as baseline
    from .wrf_cycle import DAY, PREVIOUS, LABEL, HOLDOUT_DAY, REVIEW_DAYS
else:
    import wrf_archive as archive
    import wrf_baseline as baseline
    from wrf_cycle import DAY, PREVIOUS, LABEL, HOLDOUT_DAY, REVIEW_DAYS

CONTROLS = ("namelist.input", "wrfbdy_d01")
DAYS = (PREVIOUS, DAY)
VARIANTS = ("fixed", "replacement")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def public_writeback(data, oisst, folder):
    from ecodata.algorithms.automatic_preparation import prepare_uploads
    from ecodata.interface.engineering_upload import LocalUpload

    folder.mkdir(parents=True)
    packaged = folder/"wrf_data.zip"
    with zipfile.ZipFile(packaged, "x") as stream:
        for name in (*CONTROLS, "wrfinput_d01"):
            stream.writestr("project/" + name, data[name])
        stream.write(oisst, oisst.name)
    stage = folder/"stage"
    stage.mkdir()
    # No target observations enter the upload. This uses the project binder.
    result = prepare_uploads([LocalUpload(packaged.name, packaged)], "wrf", stage)
    print(oisst.name, result["manifest"]["status"])


def grid_evidence(initial, source):
    """Check the native support contract without manufacturing cell-mean semantics."""
    import xarray as xr
    from ecodata.evaluation.fusion_protocol import fixed_recipe_cohort
    from existing_air_converters.wrf_bundle_pipeline import _oisst

    with xr.open_dataset(io.BytesIO(initial), decode_times=False) as ds:
        primary = ds[["SST"]].rename({"Time": "time", "SST": "sst"})
        primary = primary.assign_coords(time=[np.datetime64(baseline.START)])
        aux = _oisst(source.read_bytes())
        protocol, cohort = fixed_recipe_cohort([primary, aux], primary, "sst")
        return dict(eligible=cohort is not None, accuracy_established=protocol["accuracy_established"],
                    missing_evidence=protocol["missing_evidence"],
                    common_timestamps=len(np.intersect1d(primary.time.values, aux.time.values)))


def audit_update(initial, updated, *, require_change=True):
    with Dataset("original", memory=initial) as a, Dataset("changed", memory=updated) as b:
        if (set(a.variables) != set(b.variables) or set(a.ncattrs()) != set(b.ncattrs())
                or any(not np.array_equal(a.getncattr(k), b.getncattr(k)) for k in a.ncattrs())):
            raise ValueError("source and product metadata differ")
        for name, x in a.variables.items():
            y = b[name]
            if (x.dimensions != y.dimensions or x.dtype != y.dtype or set(x.ncattrs()) != set(y.ncattrs())
                    or any(not np.array_equal(x.getncattr(k), y.getncattr(k)) for k in x.ncattrs())):
                raise ValueError("metadata changed for " + name)
            if name != "SST" and not np.array_equal(x[:], y[:]):
                raise ValueError("non-SST change in " + name)
        if a["SST"].units.strip() != "K":
            raise ValueError("unexpected SST unit")
        before, after = archive.numeric(a["SST"], 0), archive.numeric(b["SST"], 0)
        land, ice, lake = [archive.numeric(a[name], 0) for name in ("LANDMASK", "SEAICE", "LAKEMASK")]
        if not all(np.isin(x, [0, 1]).all() for x in (land, lake)) or not ((ice >= 0) & (ice <= 1)).all():
            raise ValueError("invalid masks")
        allowed = (land == 0) & (ice == 0) & (lake == 0)
        if not np.isfinite(before).all() or not np.isfinite(after).all():
            raise ValueError("invalid sea temperature")
        changed = after != before
        if np.any(changed & ~allowed) or require_change != bool(changed.any()):
            raise ValueError("missing update or change outside the ice-free ocean")
        return before, after, changed, dict(land=int(land.sum()), lake=int(lake.sum()), ice=int((ice > 0).sum()),
                                           eligible=int(allowed.sum()), changed=int(changed.sum()),
                                           max_abs_K=float(np.abs(after-before).max()))


def prepare(source, previous, daily, folder):
    if DAY in (HOLDOUT_DAY, *REVIEW_DAYS):
        raise ValueError("held-out cycle cannot use retrospective OISST, use wrf_asof.py")
    os.environ["ECODATA_DS_MAX_CALLS"] = "0"
    from ecodata.algorithms.spatial_fusion_task import blend_fields

    data = baseline.files(source)
    baseline.read_run(data)
    initial = data["wrfinput_d01"]
    report = dict(scope="retrospective_writeback_only", reviewed_fusion=False, days={})
    for day, path in zip(DAYS, (previous, daily)):
        if path.name != f"oisst-avhrr-v02r01.{day}.nc":
            raise ValueError("wrong OISST day")
        work = folder/("testplan_" + day)
        public_writeback(data, path, work)
        with zipfile.ZipFile(work/"wrf_data.zip") as upload:
            if (any(upload.read("project/" + key) != data[key] for key in (*CONTROLS, "wrfinput_d01"))
                    or upload.read(path.name) != path.read_bytes()):
                raise ValueError("stale project or OISST")
        stage = work/"stage/wrf_meteorology"
        plan = json.loads((stage/"plan.json").read_text(encoding="utf8"))
        handoff, = (work/"stage").rglob("handoff.json")
        receipt = json.loads(handoff.read_text(encoding="utf8"))
        task, = plan["tasks"]
        src, = plan["sources"]
        if (task["variable"] != "SST" or task["accuracy_gain"] != "NOT_EVALUATED"
                or src["resource"]["sha256"] != archive.sha(path)):
            raise ValueError("unexpected source or operation")
        report["days"][day] = dict(status=receipt["status"], start=src["start"], end=src["end"],
                                   task=task["status"], cells=task["processed_cells"],
                                   accuracy_gain=task["accuracy_gain"], oisst_sha256=archive.sha(path),
                                   grid_protocol=grid_evidence(initial, path))
    if (report["days"][DAYS[0]]["task"] != "NO_VALID_OVERLAP"
            or report["days"][DAYS[0]]["cells"] != 0 or receipt["status"] != "PROJECT_UPDATED"
            or not receipt["native_writeback_verified"]):
        raise ValueError("unexpected platform decision for the W23 pilot")
    with zipfile.ZipFile(stage/"writeback_0/EcoData-updated-project.zip") as project:
        for key in CONTROLS:
            if project.read("project/"+key) != data[key]:
                raise ValueError("control file changed")
        replacement = project.read("project/wrfinput_d01")
    before, after, changed, report["mask"] = audit_update(initial, replacement)
    with Dataset(stage/"product_0.nc") as product:
        if (not np.array_equal(after, archive.numeric(product["SST"], 0))
                or int(changed.sum()) != task["processed_cells"]):
            raise ValueError("product and project disagree")
    # Freeze the exact same daily support as the public replacement. The fixed arm
    # uses the platform's standard arithmetic blend, without running a search.
    fixed = blend_fields(before, after, .5).astype("f4")
    for arm in VARIANTS:
        case = folder/arm
        case.mkdir()
        for key in CONTROLS:
            (case/key).write_bytes(data[key])
        target = case/"wrfinput_d01"
        target.write_bytes(initial if arm == "fixed" else replacement)
        if arm == "fixed":
            with Dataset(target, "r+") as ds:
                ds["SST"][0] = fixed
        _, saved, _, stats = audit_update(initial, target.read_bytes())
        if not np.array_equal(saved, fixed if arm == "fixed" else after):
            raise ValueError("writeback mismatch")
        report[arm] = dict(stats, sha256=archive.sha(target))
    report["initial_sha256"] = digest(initial)
    (folder/"writeback.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


def same_pairs(reference, rows):
    """Never drop edge cells, missing forecasts, or cases that deteriorate."""
    def identity(row):
        return tuple(row[k] for k in ("station", "qc", "wrf_utc", "obs_utc", "row", "col", "obs_C", "obs_m_s"))

    if not reference or [identity(r) for r in reference] != [identity(r) for r in rows]:
        raise ValueError("station, observation or grid-cell match changed")


def response(init, frame, control, support):
    measured = archive.sst_delta(init, frame, support)
    for field in ("LANDMASK", "LAKEMASK", "SEAICE"):
        if not np.array_equal(init[field], frame[field]) or not np.array_equal(frame[field], control[field]):
            raise ValueError("changed mask " + field)
    if measured["changed"]:
        raise ValueError("SST not retained by the solver")
    delta = archive.sst_delta(control, frame, support)
    if delta["changed_outside"] or delta["changed"] != int(support.sum()):
        raise ValueError("solver SST differs from the intended support")
    changes = {}
    for field in ("TSK", "T2", "U10", "V10"):
        diff = np.abs(frame[field] - control[field])
        changes[field] = dict(nonzero=int((diff != 0).sum()), max_abs=float(diff.max()))
    return dict(input_sst_residual_K=measured["sst_max_abs_K"], changed_sst=delta["changed"],
                max_abs_sst_K=delta["sst_max_abs_K"],
                sst_minus_tsk_max_abs_K=float(np.abs(frame["SST"] - frame["TSK"])[support].max()),
                differences_to_single=changes)


def score(source, prepared, runs, weather, out):
    data = baseline.files(source)
    _, _, _, start, end = baseline.read_run(data)
    inputs = json.loads((prepared/"writeback.json").read_text(encoding="utf8"))
    original = data["wrfinput_d01"]
    if inputs["initial_sha256"] != digest(original):
        raise ValueError("different REAL run")
    pairs, metrics = baseline.station_pairs(end, weather, LABEL + "_GFS")
    all_pairs = pairs.copy()
    report = dict(scope="retrospective_development_only", reviewed_fusion=False, forecast_skill=False,
                  effective=baseline.settings(data["namelist.output"]),
                  shared_stages=list(baseline.STAGES[:-1]), exits=data["exits.txt"].decode().splitlines(),
                  single_history=digest(data[baseline.HISTORY]),
                  writeback=archive.sha(prepared/"writeback.json"), arms={})
    before, replacement, support, _ = audit_update(original, (prepared/"replacement/wrfinput_d01").read_bytes())
    for arm in VARIANTS:
        result = baseline.files(runs, arm)
        baseline.check_stages(result, ("wrf",))
        if baseline.settings(result["namelist.output"]) != report["effective"]:
            raise ValueError("effective SST settings changed")
        for key in CONTROLS:
            if result[key] != data[key]:
                raise ValueError("namelist or boundaries changed")
        saved = result["wrfinput_d01"]
        if digest(saved) != inputs[arm]["sha256"] or saved != (prepared/arm/"wrfinput_d01").read_bytes():
            raise ValueError("unverified initial condition for " + arm)
        _, actual, changed, _ = audit_update(original, saved)
        target = ((before + replacement) * .5).astype("f4") if arm == "fixed" else replacement
        if not np.array_equal(actual, target) or not np.array_equal(support, changed):
            raise ValueError("wrong arm or support")
        init, t0, t3 = baseline.read_fields(result, ("wrfinput_d01", baseline.HISTORY))
        if t3["title"] != end["title"]:
            raise ValueError("different solver version")
        report["arms"][arm] = dict(exits=result["exits.txt"].decode().splitlines(),
                                    start=response(init, t0, start, support),
                                    end=response(init, t3, end, support),
                                    sha256={k: digest(v) for k,v in sorted(result.items())})
        rows, values = baseline.station_pairs(t3, weather, LABEL + "_" + arm)
        same_pairs(pairs, rows)
        all_pairs.extend(rows)
        metrics.extend(values)
    out.mkdir(parents=True, exist_ok=False)
    (out/"retrospective.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    archive.write_rows(out/"retro_metrics.csv", metrics)
    archive.write_rows(out/"retro_pairs.csv", all_pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="mode", required=True)
    prep = command.add_parser("prepare")
    for arg in ("source", "previous", "daily", "folder"):
        prep.add_argument(arg, type=Path)
    check = command.add_parser("score")
    for arg in ("source", "prepared", "runs", "weather", "out"):
        check.add_argument(arg, type=Path)
    options = vars(parser.parse_args())
    action = options.pop("mode")
    if action == "prepare":
        prepare(**options)
    else:
        score(**options)
