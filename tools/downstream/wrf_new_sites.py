"""Post hoc spatial transfer within W23. Same weather, six different observation sites."""
from datetime import datetime, timedelta
from pathlib import Path
import argparse
import json
import tarfile

from netCDF4 import Dataset, chartostring
import numpy as np

import wrf_archive as wa
from wrf_published_audit import audit, FOLDER, ARMS, require

SITES = ("USW00013881", "USW00013722", "USW00013883", "USW00013740", "USW00013874", "USW00003813")


def fields(root, day, stamp, info, history):
    outputs = {}
    for mode, arms in (("review", ARMS[:3]), ("trial", ("trial",))):
        path = root/day/mode/"model"/"run.tar"
        if not path.exists() and mode == "review" and info["role"] == "paired_diagnostic":
            path = history/day/mode/"model"/"run.tar"
        guest, = [g for g in info["guests"] if g["mode"] == mode]
        require(guest["guest_exit"] == 0 and wa.sha(path) == guest["run_sha256"], "Changed WRF run")
        with tarfile.open(path) as archive:
            for arm in arms:
                filename = f"{arm}/wrfout_d01_{stamp:%Y-%m-%d}_00:00:00"
                entry, = [m for m in archive if m.name == filename and m.isfile()]
                require(entry.size <= 100*1024**2, "Unexpected forecast size")
                with Dataset("forecast", memory=archive.extractfile(entry).read()) as ds:
                    dates = [datetime.fromisoformat(str(x)) for x in chartostring(ds["Times"][:])]
                    require(dates == [stamp-timedelta(hours=3), stamp], "Unexpected forecast hours")
                    for key, unit in (("T2", "K"), ("U10", "m s-1"), ("V10", "m s-1")):
                        require(ds[key].units.strip() == unit, "Unit mismatch")
                    frame = {k: wa.numeric(ds[k], 1) for k in ("XLAT","XLONG","LANDMASK","T2","U10","V10")}
                    frame["dx"] = float(ds.DX)
                    if outputs:
                        wa.check_grid(outputs["single"], frame)
                        np.testing.assert_array_equal(frame["LANDMASK"], outputs["single"]["LANDMASK"])
                    outputs[arm] = frame
    for key in ("T2", "U10", "V10"):
        np.testing.assert_array_equal(outputs["platform"][key], outputs["single"][key])
    return outputs


def run(root, sources, output, history):
    coverage = []
    list(audit(FOLDER, final=True, coverage=coverage, changes=[]))
    require(not set(SITES).intersection(wa.SITES), "Old sites included")
    published = {}
    for batch in ("trial", "trial_extra", "expand"):
        published.update(json.loads((FOLDER/f"{batch}_runs.json").read_bytes()))
    obs, digests = {}, {}
    for site in SITES:
        path = sources/f"GHCNh_{site}_2023.psv"
        if path.exists():
            obs[site] = wa.observations(path, site, datetime(2023,1,1), datetime(2023,12,31,23))["passed"]
            digests[site] = wa.sha(path)
    require(bool(obs), "No additional station files")
    rows, ledger, metrics = [], [], []
    for item in coverage:
        day = item["cycle"]
        base = root/("wrf-expand" if (root/"wrf-expand"/day).exists() else "wrf")
        info = published[day]
        require(info["cycle"] == day and not info["adopted"], "Unexpected delivery")
        stamp = datetime.strptime(day,"%Y%m%d")+timedelta(hours=3)
        results = fields(base, day, stamp, info, history)
        grouped = {a: [] for a in ARMS}
        for site in SITES:
            point = wa.nearest_observation(obs.get(site, []), stamp)
            status = "missing_file" if site not in obs else "no_passing_observation"
            if point:
                pairs = {a: wa.pair(f, stamp, point) for a, f in results.items()}
                status = "unmatched"
                if all(pairs.values()):
                    require(len({(p["row"],p["col"]) for p in pairs.values()}) == 1, "Changed cell")
                    status = "paired"
                    for arm, pair in pairs.items():
                        row = dict(cycle=day, role=item["role"], station=site, arm=arm, **pair)
                        grouped[arm].append(row)
                        rows.append(row)
            ledger.append(dict(cycle=day, station=site, status=status))
        for arm, data in grouped.items():
            metrics.append(dict(role=item["role"], arm=arm, **wa.summarize(day,"passed",data,len(SITES))))
    require(bool(rows), "No aligned observations")
    output.mkdir(parents=True)
    for name, data in (("new_pairs",rows),("new_ledger",ledger),("new_metrics",metrics)):
        wa.write_rows(output/(name+".csv"), data)
    (output/"sources.json").write_text(json.dumps(digests,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root","sources","output","history"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
