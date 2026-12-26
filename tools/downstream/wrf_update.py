"""Post-metgrid engineering diagnostic. Inject a tagged SST field before REAL.

Raw WPS files and official SST-only initial conditions are read-only. The new
met_em files are local diagnostic inputs, never treated as WPS deliveries.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import io
import json
from pathlib import Path
import tarfile

import numpy as np
from netCDF4 import Dataset, chartostring

if __package__:
    from . import wrf_archive as archive
    from . import wrf_baseline as baseline
    from . import wrf_retro as retro
    from . import wrf_skin as skin
else:
    import wrf_archive as archive
    import wrf_baseline as baseline
    import wrf_retro as retro
    import wrf_skin as skin

ARMS = ("single", "fixed", "replacement")


def update_config(raw):
    old = b"sst_update = 0,"
    point = b" input_from_file = .true.,"
    if (raw.count(old) != 1 or raw.count(point) != 1 or b"auxinput4" in raw.lower()
            or b"sst_skin" in raw.lower()):
        raise ValueError("unexpected namelist")
    extra = (b" auxinput4_inname = 'wrflowinp_d<domain>', auxinput4_interval = 180,\n"
             b" auxinput4_end_h = 3, io_form_auxinput4 = 2,\n")
    return raw.replace(old, b"sst_update = 1,").replace(point, extra + point)


def inputs(data, prepared):
    receipt = json.loads((prepared/"writeback.json").read_text(encoding="utf8"))
    original = data["wrfinput_d01"]
    if receipt["initial_sha256"] != retro.digest(original):
        raise ValueError("mismatched project")
    targets = {}
    for arm in retro.VARIANTS:
        changed = (prepared/arm/"wrfinput_d01").read_bytes()
        if retro.digest(changed) != receipt[arm]["sha256"]:
            raise ValueError("stale input")
        base, actual, support, _ = retro.audit_update(original, changed)
        targets[arm] = actual
    if not np.array_equal(targets["fixed"], ((base + targets["replacement"])*.5).astype("f4")):
        raise ValueError("wrong fixed control")
    targets["single"] = base
    return targets, support


def add_sst(path, raw, target, support):
    with path.open("xb") as stream:
        stream.write(raw)
    with Dataset(path, "r+") as ds:
        if "SST" in ds.variables or "FLAG_SST" in ds.ncattrs():
            raise ValueError("unexpected independent SST")
        old = ds["SKINTEMP"]
        new = ds.createVariable("SST", old.dtype, old.dimensions)
        new.setncatts({k: old.getncattr(k) for k in old.ncattrs() if k != "_FillValue"})
        new.description = "Sea surface temperature (post-metgrid diagnostic)"
        ds.FLAG_SST = np.int32(1)
        field = archive.numeric(old, 0)
        field[support] = target[support]
        new[0] = field


def seed(source, prepared, output):
    data = baseline.files(source)
    baseline.read_run(data)
    targets, support = inputs(data, prepared)
    write_seed(source, targets, support, output, ARMS)


def write_seed(source, targets, support, output, arms):
    common = skin.wps_seed(source)
    common["namelist.input"] = update_config(common["namelist.input"])
    output.mkdir(parents=True)
    with tarfile.open(output/"seed.tar", "x", format=tarfile.GNU_FORMAT) as dest:
        for arm in arms:
            (output/arm).mkdir()
            for name, raw in common.items():
                if name in baseline.MET:
                    path = output/arm/name.replace(":", "_")
                    add_sst(path, raw, targets[arm], support)
                    raw = path.read_bytes()
                item = tarfile.TarInfo(arm + "/" + name)
                item.size = len(raw)
                dest.addfile(item, io.BytesIO(raw))


def compare_fields(original, diagnostic, allow=()):
    with Dataset("a", memory=original) as a, Dataset("b", memory=diagnostic) as b:
        names = set(a.variables) | set(b.variables)
        return sorted(k for k in names if k not in allow and (
            k not in a.variables or k not in b.variables or a[k].dimensions != b[k].dimensions
            or not np.array_equal(a[k][:], b[k][:])))


def state(source, name):
    with Dataset("case", memory=source) as ds:
        return archive.numeric(ds[name], 0)


def compare_flow(data, met, support):
    with Dataset("flow", memory=data["wrflowinp_d01"]) as ds:
        times = [datetime.fromisoformat(str(t)) for t in chartostring(ds["Times"][:])]
        if times != [baseline.START, baseline.END] or ds["SST"].units.strip() != "K":
            raise ValueError("bad auxiliary stream")
        return [float(np.abs(archive.numeric(ds["SST"], i) - met[i]["SST"])[support].max())
                for i in (0, 1)]


def verify(source, prepared, run, weather, out):
    raw = baseline.files(source)
    targets, support = inputs(raw, prepared)
    verify_targets(raw,targets,support,run,weather,out,ARMS)


def verify_targets(raw, targets, support, run, weather, out, arms, *, reviewed=False, trial_run=None):
    if ("trial" in arms) != (trial_run is not None) or (trial_run is not None and reviewed):
        raise ValueError("trial requires a separate diagnostic archive and cannot be marked adopted")
    evidence = dict(scope="unadopted_trial_diagnostic" if trial_run else ("reviewed_SST_delivery" if "platform" in arms else "post_metgrid_diagnostic_only"),
                    reviewed_fusion=reviewed,
                    support=int(support.sum()), cases={}, issues=[])
    all_rows, metrics = [], []
    control = baseline.files(run, "single")
    first = baseline.read_run(control)
    observations = baseline.site_observations(weather)
    pairs, _ = baseline.station_pairs(first[-1], weather, "single", observations=observations)
    for arm in arms:
        data = baseline.files(trial_run if arm == "trial" else run, arm)
        met0, met3, real, t0, t3 = baseline.read_run(data)
        options = baseline.settings(data["namelist.output"])
        if (options != {"SST_UPDATE": 1, "SST_SKIN": 0}
                or data["namelist.input"] != update_config(raw["namelist.input"])):
            raise ValueError("uncontrolled physics")
        met_delta = []
        for name, frame in zip(baseline.MET, (met0, met3)):
            if frame["FLAG_SST"] != 1 or compare_fields(raw[name], data[name], ("SST",)):
                raise ValueError("non-SST forcing change")
            target = state(raw[name], "SKINTEMP")
            target[support] = targets[arm][support]
            if not np.array_equal(frame["SST"], target):
                raise ValueError("met_em SST mismatch")
            met_delta.append(archive.sst_delta(first[len(met_delta)], frame, support))
        boundary = compare_fields(control["wrfbdy_d01"], data["wrfbdy_d01"])
        flow = compare_fields(control["wrflowinp_d01"], data["wrflowinp_d01"])
        init = compare_fields(control["wrfinput_d01"], data["wrfinput_d01"])
        residual = compare_flow(data, (met0, met3), support)
        if boundary or set(flow) - {"SST"} or max(residual) > 1e-5:
            evidence["issues"].append(arm + ": boundary changes or unexpected auxiliary forcing")
        measured = {label: archive.sst_delta(met0, current, support)
                    for label, current in (("real", real), ("start", t0), ("end", t3))}
        if any(d["changed"] or d["mask_diff"] or d["ice_diff"] for d in measured.values()):
            evidence["issues"].append(arm + ": SST or mask discrepancy after REAL")
        delta = {}
        for label, ref, frame in (("real", first[2], real), ("start", first[3], t0), ("end", first[4], t3)):
            delta[label] = {}
            for name in ("SST", "TSK", "T2", "U10", "V10"):
                diff = np.abs(frame[name] - ref[name])
                delta[label][name] = dict(nonzero=int((diff != 0).sum()), max_abs=float(diff.max()))
            if archive.sst_delta(ref, frame, support)["changed_outside"]:
                evidence["issues"].append(arm + ": SST changed outside support")
        rows, scores = baseline.station_pairs(t3, weather, baseline.LABEL + "_update_" + arm,
                                              observations=observations)
        retro.same_pairs(pairs, rows)
        all_rows.extend(rows)
        metrics.extend(scores)
        evidence["cases"][arm] = dict(exits=data["exits.txt"].decode().splitlines(),
            effective=options, met_vs_single=met_delta, original_met_non_sst_changes=[],
            wrfbdy_changes=boundary, wrflowinp_changes=flow, real_changes=init,
            wrflowinp_residual_K=residual, sst_transfer=measured, vs_single=delta,
            sha256={k: retro.digest(v) for k, v in sorted(data.items())})
    out.mkdir(parents=True)
    (out/"update.json").write_text(json.dumps(evidence, indent=2, allow_nan=False)+"\n", encoding="utf8")
    archive.write_rows(out/"update_pairs.csv", all_rows)
    archive.write_rows(out/"update_metrics.csv", metrics)
    if evidence["issues"]:
        raise ValueError("physical consistency checks failed, see update.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="mode", required=True)
    for name, arguments in [("seed", ("source", "prepared", "output")),
                            ("verify", ("source", "prepared", "run", "weather", "out"))]:
        sub = cmd.add_parser(name)
        for arg in arguments:
            sub.add_argument(arg, type=Path)
    options = vars(parser.parse_args())
    mode = options.pop("mode")
    (seed if mode == "seed" else verify)(**options)
