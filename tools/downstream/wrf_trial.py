"""Run only a frozen, unadopted W23 proposal, isolated from the default project."""
from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

from netCDF4 import Dataset
import numpy as np

if __package__:
    from . import wrf_reviewed as reviewed, wrf_reviewed_report as report
    from .wrf_cycle import DAY, START, REVIEW_DAYS, FOLLOWUP_DAYS, EXTRA_DAYS, EXPANSION_DAYS
else:
    import wrf_reviewed as reviewed, wrf_reviewed_report as report
    from wrf_cycle import DAY, START, REVIEW_DAYS, FOLLOWUP_DAYS, EXTRA_DAYS, EXPANSION_DAYS

archive, baseline, update = reviewed.archive, reviewed.baseline, reviewed.update
ARMS = (*reviewed.ARMS, "trial")
PROTOCOL = reviewed.DOC/"trial_protocol.md"
ORIGINS = reviewed.DOC/"trial_origins.json"


def require_trial(decision):
    if (decision["default"] != "original_GFS" or decision["changed_cells"] != 0
            or decision["selected_share"] != .75 or not decision["checks"]
            or any(c["status"] != "TRIAL_AVAILABLE" or c["recommended"]
                   for c in decision["checks"].values())):
        raise ValueError("requires the frozen, unadopted trial")


def inputs(root):
    if DAY not in (*REVIEW_DAYS, *FOLLOWUP_DAYS, *EXTRA_DAYS, *EXPANSION_DAYS):
        raise ValueError("outside the trial protocol")
    if (archive.sha(PROTOCOL) != "5a9a58114b0c569a0ef03ccf9a2737f6912a25854c4121ba65e9d00097d23dca"
            or archive.sha(ORIGINS) != "03e9d4b341044002aae8af303112ffd074db370849112634843b94130d7e75a6"):
        raise ValueError("changed trial protocol or source pins")
    if DAY in EXTRA_DAYS and (
            archive.sha(reviewed.DOC/"trial_extra_protocol.md") != "b3b75d3aa1352730651c650f6d7e1ac21bd0260d3d1b4ee72c54f2cbbc125872"
            or archive.sha(reviewed.DOC/"trial_extra_origins.json") != "4875b8f2f5a3c1da15e085ca725f38554a3d2741273d1fe8b790d48e4d77d1ef"):
        raise ValueError("changed extension protocol or source pins")
    cycle = root/DAY
    folder = cycle/"review"
    date = START - timedelta(days=reviewed.asof.LAG_DAYS)
    daily = root/("review/sst" if DAY in REVIEW_DAYS else "sst")/f"oisst-avhrr-v02r01.{date:%Y%m%d}.nc"
    source = cycle/"single/run.tar"
    raw, targets, support, decision = reviewed.fields(source, daily)
    require_trial(decision)
    delivery = reviewed.readback(raw, targets, decision, folder)
    if delivery != report.read_json(folder/"delivery.json"):
        raise ValueError("default delivery changed")
    path = folder/"trial_only_sst.nc"
    trial_hash = archive.sha(path)  # refuse a missing file before calling the artifact checker
    if DAY in REVIEW_DAYS:
        old = report.read_json(reviewed.DOC/"platform_runs.json")["cases"][DAY]
        if (trial_hash != old["trial_only_sha256"]
                or decision["initial_sha256"] != old["initial_sha256"]):
            raise ValueError("not the archived trial")
    reviewed.trial_artifact(folder, targets, decision)
    with Dataset(path) as ds:
        targets["trial"] = archive.numeric(ds["SST"], np.s_[:, :])
    if (not np.array_equal(targets["platform"], targets["single"])
            or not np.any(targets["trial"] != targets["single"])
            or not np.array_equal(targets["trial"][~support], targets["single"][~support])):
        raise ValueError("unexpected default or trial contrast")
    record = dict(cycle=DAY, role="paired_diagnostic" if DAY in REVIEW_DAYS else "new_weather_process",
                  protocol_sha256=archive.sha(PROTOCOL), decision_sha256=reviewed.LOCK_SHA256,
                  default=decision["default"], adopted=False, gfs_fraction=decision["selected_share"],
                  archive_sha256=archive.sha(source), project_sha256=delivery["archive_sha256"],
                  trial_only_sha256=trial_hash, origin=decision["origin"], dates=decision["source_dates"])
    if DAY in EXTRA_DAYS:
        record["extra_protocol_sha256"] = archive.sha(reviewed.DOC/"trial_extra_protocol.md")
    if DAY in EXPANSION_DAYS:
        record["expansion_protocol_sha256"] = archive.sha(reviewed.DOC/"expand_protocol.md")
        if record["expansion_protocol_sha256"] != "c627c2ca25ebe14ea14c428933fc80e07f829a31eadf6f8a0cba3917a894d246":
            raise ValueError("unexpected expansion protocol")
    return source, raw, targets, support, record


def prepare(root, output):
    source, _, targets, support, record = inputs(root)
    update.write_seed(source, targets, support, output/"inputs", ("trial",))
    reviewed.save(output/"staged.json", dict(record, seed_sha256=archive.sha(output/"inputs/seed.tar")))

def check_guest(folder, mode, count):
    log = (folder/"run.log").read_text(errors="replace").splitlines()
    key = f"EDE_WRF_DAY {DAY} mode {mode} script SHA256 "
    if (not log[0].startswith(key) or log.count("GUEST_EXIT=0") != 1
            or (mode != "single" and any(log.count("Completed "+s) != count for s in ("real", "wrf")))):
        raise ValueError("missing native completions or wrong run")
    return dict(mode=mode, real_wrf_runs=count, guest_exit=0,
                log_sha256=archive.sha(folder/"run.log"), solver_script_sha256=log[0][len(key):],
                run_sha256=archive.sha(folder/"run.tar"))


def buoy_pairs(folder, reference, initial, support):
    if __package__:
        from . import wrf_input_audit as audit
    else:
        import wrf_input_audit as audit

    inventory = report.read_json(folder/"verification/inventory.json")
    if (inventory != report.read_json(reviewed.DOC/"platform_buoy_sources.json")
            or [r["key"] for r in inventory] != reviewed.history.SITES):
        raise ValueError("different buoy inventory")
    rows = []
    for item in inventory:
        if item["status"] != "AVAILABLE":
            continue
        station = item["key"]
        path = folder/"verification"/(station+".nc")
        if archive.sha(path) != item["source"]["sha256"]:
            raise ValueError("buoy archive changed")
        lon, lat, obs, offset = reviewed.history.buoy(path, [START])
        point = audit.nearest(reference, lon, lat)
        if point is None or not np.isfinite(obs[0]):
            continue
        row, col, distance = point
        if not support[row, col]:
            continue
        cells = {k+"_K": float(initial[k]["SST"][row, col]) for k in ARMS}
        rows.append(dict(cycle=DAY, station=station, lat_deg=lat, lon_deg=lon, row=row, col=col,
                         distance_km=distance, offset_seconds=offset[0], observed_K=obs[0], **cells))
    if DAY in REVIEW_DAYS:
        prior = [r for r in report.read_rows(reviewed.DOC/"platform_sst_pairs.csv") if r["day"] == DAY]
        if (len(rows) != len(prior) or any(
                a["station"] != b["station"] or a["observed_K"] != float(b["observed_K"])
                or a["trial_K"] != float(b["unadopted_trial_K"]) for a, b in zip(rows, prior))):
            raise ValueError("sample or trial differs from previous file-only diagnostic")
    return rows


def verify(root, output, weather, buoys):
    source, raw, targets, support, record = inputs(root)
    record["seed_sha256"] = archive.sha(output/"inputs/seed.tar")
    if record != report.read_json(output/"staged.json"):
        raise ValueError("changed trial inputs")
    folder = root/DAY/"review"
    control, run = folder/"model/run.tar", output/"model/run.tar"
    approval = report.read_json(folder/"metrics/platform.json")
    if (approval["adopted"] or approval["changed"] or approval["prior_solve"] is not None
            or approval["solver_archive_sha256"] != archive.sha(control)
            or approval["delivery_sha256"] != archive.sha(folder/"delivery.json")
            or approval["evidence_sha256"] != archive.sha(folder/"metrics/update.json")):
        raise ValueError("unverified default archive")
    if DAY in REVIEW_DAYS:
        prior = report.read_json(reviewed.DOC/"platform_runs.json")["cases"][DAY]
        if approval["solver_archive_sha256"] != prior["solver_archive_sha256"]:
            raise ValueError("the original three solves have changed")
    runs = [check_guest(source.parent, "single", 1), check_guest(control.parent, "review", 3),
            check_guest(run.parent, "trial", 1)]
    metrics = output/"metrics"
    update.verify_targets(raw, targets, support, control, weather, metrics, ARMS, trial_run=run)
    checks = report.read_json(metrics/"update.json")
    if checks["issues"] or checks["reviewed_fusion"]:
        raise ValueError("unverified diagnostic")
    if any(v["nonzero"] for frame in checks["cases"]["platform"]["vs_single"].values()
           for v in frame.values()):
        raise ValueError("platform fallback unexpectedly changed WRF")
    initial = {}
    for arm in ARMS:
        outcome = baseline.files(run if arm == "trial" else control, arm)
        _, _, real, t0, t3 = baseline.read_run(outcome)
        initial[arm] = real
        for current in (real, t0, t3):
            if (not np.array_equal(current["SST"][support], targets[arm][support])
                    or any(not np.array_equal(current[k], initial["single"][k])
                           for k in ("LANDMASK", "SEAICE", "LAKEMASK", "XLAT", "XLONG"))):
                raise ValueError("solver input, output or mask mismatch")
        if max(checks["cases"][arm]["wrflowinp_residual_K"]) != 0:
            raise ValueError("auxiliary SST discrepancy")
    # The original buoy rule uses the full common ocean, including equal source values.
    date = START - timedelta(days=reviewed.asof.LAG_DAYS)
    daily = root/("review/sst" if DAY in REVIEW_DAYS else "sst")/f"oisst-avhrr-v02r01.{date:%Y%m%d}.nc"
    frame = initial["single"]
    peer, ice = archive.lookup_day(daily, date, frame)
    ocean = ((frame["LANDMASK"] == 0) & (frame["LAKEMASK"] == 0) & (frame["SEAICE"] == 0)
             & np.isfinite(peer) & ~(ice > 0))
    pairs = buoy_pairs(buoys, frame, initial, ocean)
    if pairs:
        archive.write_rows(metrics/"sst_pairs.csv", pairs)
    obs = {s: archive.sha(weather/f"GHCNh_{s}_2023.psv") for s in archive.SITES}
    forcing = []
    for hour in (0, 3):
        prefix = f"gfs.t00z.pgrb2.0p25.f{hour:03d}"
        folder = root/DAY/"forcing"
        info = report.read_json(folder/(prefix+".json"))
        if (len(info["records"]) != 171 or info["lead_hours"] != hour
                or f"/gfs.{DAY}/00/" not in info["url"]
                or archive.sha(folder/(prefix+".idx")) != info["index_sha256"]
                or archive.sha(folder/(prefix+".wps.grib2")) != info["selected_sha256"]):
            raise ValueError("different GFS forcing")
        forcing.append({k: v for k, v in info.items() if k != "records"})
    reviewed.save(metrics/"trial.json", dict(record, guests=runs, GHCNh_sha256=obs, GFS=forcing,
                  program=t3["title"], support=checks["support"], new_solver_runs=1 if DAY in REVIEW_DAYS else 5,
                  buoy_count=len(pairs), sha256={f.name: archive.sha(f) for f in sorted(metrics.iterdir())}))


def fetch(root, extra=False):
    """Reproduce the source-vintage screen, including rejected files, without reading labels."""
    from datetime import datetime, timezone

    pins = report.read_json(reviewed.DOC/"trial_extra_origins.json" if extra else ORIGINS)
    eligible = EXTRA_DAYS if extra else FOLLOWUP_DAYS
    for day, pin in pins.items():
        start = datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc)
        name = f"oisst-avhrr-v02r01.{start-timedelta(days=reviewed.asof.LAG_DAYS):%Y%m%d}.nc"
        path = root/"sst"/name
        when = datetime.fromisoformat(pin["server_last_modified"])
        try:
            data = reviewed.history.obtain(path, pin["source"], start)
        except ValueError as exc:
            if when < start or not str(exc).startswith("source timestamp not prior to issue:"):
                raise
            data = report.read_json(path.with_suffix(".nc.json"))
        if (data["url"] != pin["source"] or path.stat().st_size != pin["bytes"]
                or archive.sha(path) != pin["sha256"]
                or data["server_last_modified"] != pin["server_last_modified"]
                or (day in eligible) != (when < start)):
            raise ValueError("changed source vintage")
        if day in eligible:
            with Dataset(path) as ds:
                dates = reviewed.asof.check_times({k: getattr(ds, k, None) for k in reviewed.asof.TIMES}, start)
                if datetime.fromisoformat(dates["date_modified"]) > when:
                    raise ValueError("OISST file revision later than server metadata")
        print(day, "ACCEPTED" if day in eligible else "FAILED_OISST_VINTAGE", pin["sha256"])



def extra_inputs(root, destination):
    """Audit the extra seasonal data before solver allocation. Never score this inventory."""
    from datetime import datetime
    if __package__:
        from . import wrf_gfs as gfs
    else:
        import wrf_gfs as gfs

    fetch(root, extra=True)
    cases = {}
    for day, source in report.read_json(reviewed.DOC/"trial_extra_origins.json").items():
        case = dict(origin=source, status="FAILED_OISST_VINTAGE", GFS=[])
        if day in EXTRA_DAYS:
            start = datetime.strptime(day, "%Y%m%d")
            for lead in (0, 3):
                prefix = f"gfs.t00z.pgrb2.0p25.f{lead:03d}"
                folder = root/day/"forcing"
                info = report.read_json(folder/(prefix+".json"))
                data = folder/(prefix+".wps.grib2")
                if (len(info["records"]) != 171 or info["lead_hours"] != lead
                        or f"/gfs.{day}/00/" not in info["url"]
                        or archive.sha(folder/(prefix+".idx")) != info["index_sha256"]
                        or archive.sha(data) != info["selected_sha256"]):
                    raise ValueError("changed extra GFS data")
                with data.open("rb") as handle:
                    for item in info["records"]:
                        msg = handle.read(item["end"]-item["begin"]+1)
                        gfs.check_message(msg, lead, start=start)
                        if reviewed.retro.digest(msg) != item["sha256"]:
                            raise ValueError("changed GRIB message")
                    if handle.read(1):
                        raise ValueError("trailing bytes in GFS")
                case["GFS"].append(dict(records_checked=171, **{k:v for k,v in info.items() if k!="records"}))
            case["status"] = "INPUTS_VERIFIED"
        cases[day] = case
    reviewed.save(destination, dict(protocol_sha256=archive.sha(reviewed.DOC/"trial_extra_protocol.md"),
                                     review_sha256=reviewed.LOCK_SHA256, cases=cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inventory = commands.add_parser("extra-inputs")
    inventory.add_argument("root", type=Path)
    inventory.add_argument("destination", type=Path)
    selection = commands.add_parser("fetch")
    selection.add_argument("root", type=Path)
    selection.add_argument("--extra", action="store_true")
    for name in ("prepare", "verify"):
        command = commands.add_parser(name)
        command.add_argument("root", type=Path)
        command.add_argument("output", type=Path)
        if name == "verify":
            command.add_argument("weather", type=Path)
            command.add_argument("buoys", type=Path)
    options = vars(parser.parse_args())
    {"prepare": prepare, "verify": verify, "fetch": fetch, "extra-inputs": extra_inputs}[options.pop("command")](**options)
