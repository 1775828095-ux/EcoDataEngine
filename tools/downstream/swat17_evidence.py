"""Read back the actual SWAT+ outputs, frozen weather decisions and USGS pairs."""
import argparse
import json
from pathlib import Path

import pandas as pd

from swat17_extend import FOLLOW, RAIN, check_roster, expansion
from swat_arms import ARMS
from swat_expand import check_frozen, row_binding, stage
from swat_native import ENGINE, digest
from swat_results import score_basin
from swat_round3 import inspect_weather, rows, table


def replay(work, row, calibration_hash):
    h, binding = row_binding(row)
    result = work / "expand/results" / h
    folder = work / "swat" / h
    if (stage(work, h) != "done" or check_frozen(work, h) != binding
            or digest(work / "expand.parquet") != RAIN):
        raise ValueError(f"Not complete or changed enrollment: {h}")
    checks = json.loads((result / "complete.json").read_bytes())
    if checks != {f.name: digest(f) for f in result.glob("*.csv")}:
        raise ValueError(f"Changed records: {h}")
    score, runs = score_basin(work, h, binding, verify_pairs=True)
    if (list(r["arm"] for r in runs) != list(ARMS)
            or any(r["n"] != int(row["eligible_days"]) for r in score)):
        raise ValueError("Incomplete comparison or changed USGS dates")
    recorded = pd.read_csv(result / "metrics.csv", dtype={"site": str, "huc": str})
    pd.testing.assert_frame_equal(pd.DataFrame(score), recorded, atol=1e-9, rtol=1e-10)
    policy = folder / "policy/decisions.json"
    plans = json.loads(policy.read_bytes())
    for rec in runs:
        root = folder / rec["run"]
        if (rec["exit"] or rec["engine_sha256"] != ENGINE
                or digest(root / "calibration.cal") != calibration_hash
                or any(b"successfully completed" not in p.read_bytes().lower()
                       for p in (root.with_suffix(".log"), root / "success.fin"))):
            raise ValueError(f"Unverified execution: {root}")
        rec.update(policy_sha256=digest(policy), project_sha256=digest(work / "basins" / (h + ".zip")),
                   atmo_sha256=digest(root / "atmo.cli"), command=h + "_swat.exe")
    weather = pd.read_csv(result / "weather_review.csv", dtype={"zone": str, "huc": str})
    paths = inspect_weather(work, h, weather, work / "development_only.parquet")
    network = []
    for zone in paths:
        plan = plans[zone["zone"]]
        if zone["connected"]:
            network.append(dict(huc=h, zone=zone["zone"], reference=plan["reference"] or "",
                                donors="|".join(sorted(plan["donors_km"])), changed=zone["changed_days"],
                                direct=zone["aux_amount_days"]))
        zone.update(lat=plan["lat"], lon=plan["lon"], policy_code_sha256=plan["program"])
    pairs = pd.read_csv(folder / "pairs.csv", dtype=str, keep_default_na=False)
    return score, runs, paths, network, pairs.assign(huc=h, site=binding[0])


def verify_prior(rows_, prior, h):
    """Verify published receipts or scores separately from the new cohort."""
    expected = [r for r in rows(prior) if r["huc"] == h]
    if (len(expected) != len(ARMS)
            or any(any(str(current[k]) != v for k, v in record.items())
                   for record, current in zip(expected, rows_, strict=True))):
        raise ValueError(f"Changed previous evidence: {h} {prior}")


def export(third, fourth, work):
    out = work / "report"
    selected = {r["huc"] for r in check_roster(work)}
    all_cases = expansion()
    calibration = {r["huc"]: r for r in rows(out / "calibration.csv")}
    if set(calibration) != {r["huc"] for r in all_cases}:
        raise ValueError("Missing calibration records")
    older = {r["huc8"]: (third, FOLLOW / "swat3") for r in rows(FOLLOW / "swat3/cases.csv")}
    older.update({r["huc8"]: (fourth, FOLLOW / "swat4/2019") for r in rows(FOLLOW / "swat4/2019/cases.csv")})
    scores, receipts, weather, network, pairs = [], [], [], [], []
    for r in all_cases:
        h = r["huc"]
        base, prior = older.get(h, (work, None))
        if digest(base / "development_only.parquet") != digest(third / "development_only.parquet"):
            raise ValueError(f"Different GHCN development archive: {h}")
        s, runs, paths, links, days = replay(base, r, calibration[h]["calibration_sha256"])
        if h in selected:
            scores.extend(s)
            receipts.extend(runs)
            weather.extend(paths)
        else:
            verify_prior(s, prior / "scores.csv", h)
            verify_prior(runs, prior / "receipts.csv", h)
        network.extend(links)
        pairs.append(days)
        print(h, "verified", flush=True)
    for name in ("cases", "upstream_proxy", "weather_review"):
        table(out / (name + ".csv"), [r for h in sorted(selected)
              for r in rows(work / "expand/results" / h / (name + ".csv"))])
    for name, data in (("scores", scores), ("receipts", receipts), ("weather_paths", weather),
                       ("rain_network", network)):
        table(out / (name + ".csv"), data)
    pd.concat(pairs, ignore_index=True).to_csv(out / "daily.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("third", "fourth", "work"):
        parser.add_argument(name, type=Path)
    export(**vars(parser.parse_args()))
