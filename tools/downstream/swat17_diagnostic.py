"""Counterfactual routing check in a fresh folder. Never replace original NAM runs."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import pandas as pd

from swat17_summary import check_days, read
from swat17_extend import FOLLOW, OLD, rows, table
from swat17_routing import gauge_bindings, inspect, network, ancestors
from swat_arms import ARMS
from swat_calendar import freeze_reference
from swat_expand import wait_for_memory
from swat_native import ENGINE, digest, launch
from swat_results import read_run, score_basin


def replace_links(raw, edges, reverse):
    """Replace exactly one outlet per verified inflow, preserving the total and flow fraction."""
    targets = {e["source"]: e["channel_in_key"] for e in edges}
    if (not targets or len(edges) != len(targets) or not all(e["diagnostic"] is True for e in edges)):
        raise ValueError("Unconfirmed or duplicate edge")
    graph = defaultdict(set, {k: set(v) for k, v in reverse.items()})
    lines = raw.splitlines(keepends=True)
    seen = set()
    for i in range(2, len(lines)):
        line = lines[i]
        r = line.decode("ascii").split()
        if not r or r[0] not in targets:
            continue
        src = ("sdc", r[0])
        outlet = ("out", r[14])
        if (r[0] in seen or r[12:14] != ["1", "out"] or r[15:] != ["tot", "1"]
                or src not in graph[outlet]):
            raise ValueError("Not a unique full-flow outlet")
        graph[outlet].remove(src)
        graph["sdc", targets[r[0]]].add(src)
        r[13:15] = ["sdc", targets[r[0]]]
        lines[i] = (" ".join(r)).encode("ascii") + line[len(line.rstrip(b"\r\n")):]
        seen.add(r[0])
    if seen != set(targets):
        raise ValueError("Missing route")
    for source, dest in targets.items():
        if ("sdc", dest) in ancestors(graph, ("sdc", source)):
            raise ValueError("Counterfactual would create a cycle")
    return b"".join(lines)


def plan(data, calendar, third, work, cache, h):
    """Freeze the original release, USGS days and platform policy before any diagnostic run."""
    previous = h in {r["huc8"] for r in rows(OLD / "cases.csv")}
    evidence = OLD.parent / "calendar/2019" if previous else FOLLOW / "swat3"
    archive = data if previous else third
    records = {r["arm"]: r for r in rows(evidence / "receipts.csv") if r["huc"] == h}
    case, = [r for r in rows((OLD if previous else evidence) / "cases.csv") if r["huc8"] == h]
    binding = case["station_id"], int(case["comid"]), int(case["channel"])
    project = archive / "basins" / (h + ".zip")
    checked, conflicts = inspect(project, gauge_bindings()[h], cache)
    chosen = [e for e in conflicts if e["diagnostic"]]
    expected = [e for e in rows(FOLLOW / "swat17/edges.csv") if e["huc"] == h and e["diagnostic"] == "True"]
    release, = [r for r in rows(FOLLOW / "swat17/routing.csv") if r["huc"] == h]
    if (checked["archive_sha256"] != release["archive_sha256"]
            or not expected or len(expected) != len(conflicts) or len(chosen) != len(expected)
            or any(any(str(edge[k]) != v for k, v in ref.items())
                   for edge, ref in zip(chosen, expected, strict=True))):
        raise ValueError("Flowline evidence or routing changed")
    with ZipFile(project) as z:
        original = z.read("chandeg.con")
        adjusted = replace_links(original, chosen, network(z)[0])
    folder = work / "swat" / h
    origin = (calendar if previous else third) / "swat" / h
    policy = origin / "policy/decisions.json"
    if any(r["policy_sha256"] != digest(policy) for r in records.values()):
        raise ValueError("Policy changed since original experiment")
    freeze_reference(archive, work, case, 2019)
    target = folder / "policy"
    target.mkdir(exist_ok=True, parents=True)
    for path in [policy] + [policy.parent / (zone + ".csv") for zone in json.loads(policy.read_bytes())]:
        copy_locked(path, target / path.name)
    (folder / "diagnostic.json").write_text(json.dumps(dict(archive=checked, overrides=chosen,
        evaluation="routing sensitivity only, exclude from original sample"), indent=2), encoding="utf8")
    return records, binding, project, original, adjusted, origin, folder


def copy_locked(source, dest):
    if not dest.exists():
        shutil.copyfile(source, dest)
    if digest(source) != digest(dest):
        raise ValueError("Changed diagnostic input")


def compare_pairs(h, site, origin, folder, actual):
    """Reproduce both sets of metrics on the very same dates. No re-selection."""
    previous = OLD.parent / "calendar/2019" if h in {r["huc8"] for r in rows(OLD / "cases.csv")} else FOLLOW / "swat3"
    official = read(previous / "scores.csv")
    official = official[official.huc.eq(h)].set_index("arm", verify_integrity=True)
    contrast = pd.DataFrame(actual).set_index("arm", verify_integrity=True)
    original = read(origin / "pairs.csv").assign(huc=h, site=site)
    changed = read(folder / "pairs.csv").assign(huc=h, site=site)
    constant = ["date", "eligible", "observed"]
    if not changed[constant].equals(original[constant]):
        raise ValueError("Routing diagnostic cannot change observed flows or the evaluation calendar")
    for pairs, values in [(original, official), (changed, contrast)]:
        pairs["date"] = pd.to_datetime(pairs.date)
        check_days(pairs, values, site, int(official.loc["single", "n"]))
    for row in actual:
        before = official.loc[row["arm"]]
        if any(row[k] != before[k] for k in ("checked_rain_days", "changed_rain_days", "max_rain_error_mm")):
            raise ValueError("Routing diagnostic cannot change precipitation inputs")
        row.update(original_rmse=before.rmse, original_pbias=before.pbias,
                   original_upstream_changes=before.upstream_changes,
                   original_vs_single=before.rmse - official.loc["single", "rmse"],
                   diagnostic_vs_single=row["rmse"] - contrast.loc["single", "rmse"])
    return changed


def replay(data, calendar, third, work, cache, h, *, prepare_only=False):
    records, binding, project, original, adjusted, origin, folder = plan(data, calendar, third, work, cache, h)
    for arm in ARMS:
        prior = records[arm]
        base = data / "swat" / h if prior.get("previous_verified_control") == "True" else origin
        src, old = read_run(base, h, arm)
        if (src.name != prior["run"] or old["inputs"][h + "_swat.exe"] != ENGINE
                or old["archive_sha256"] != digest(project) or (src / "chandeg.con").read_bytes() != original
                or digest(src.with_suffix(".log")) != prior["log_sha256"]):
            raise ValueError(f"Different original run: {h} {arm}")
        if arm != src.name:
            if not prepare_only:
                match = json.loads((folder / (src.name + ".json")).read_bytes())
                record = dict(arm=arm, huc=h, reused=src.name, inputs=match["inputs"],
                              success=match["success"], command=None, exit=None)
                (folder / (arm + ".json")).write_text(json.dumps(record, indent=2), encoding="utf8")
            continue
        root = folder / arm
        (root / "SWIFT").mkdir(exist_ok=True, parents=True)
        for name in old["inputs"]:
            if Path(name).name != name:
                raise ValueError("Unexpected filename in solver input")
            dest = root / name
            if name == "chandeg.con":
                if not dest.exists():
                    dest.write_bytes(adjusted)
                if dest.read_bytes() != adjusted:
                    raise ValueError("Changed route")
            else:
                copy_locked(src / name, dest)
        receipt = folder / (arm + ".json")
        if not prepare_only and not receipt.exists():
            if {p.name for p in root.iterdir() if p.is_file()} != set(old["inputs"]):
                raise ValueError("Unexpected input in fresh directory")
            wait_for_memory("single")
            print(h, arm, "start", flush=True)
            launch(root / (h + "_swat.exe"), arm, project, timeout=7200)
        if not prepare_only:
            _, actual = read_run(folder, h, arm)
            changed = {k for k, v in actual["inputs"].items() if old["inputs"].get(k) != v}
            if changed != {"chandeg.con"} or actual["inputs"].keys() != old["inputs"].keys():
                raise ValueError("Only river routing should change")
    if prepare_only:
        return
    scores, proof = score_basin(work, h, binding)
    changed = compare_pairs(h, binding[0], origin, folder, scores)
    for rec in proof:
        prior = records[rec["arm"]]
        if rec["observations_sha256"] != prior["observations_sha256"]:
            raise ValueError("Source observations changed")
        rec.update(original_log_sha256=prior["log_sha256"],
                   original_LSU_sha256=prior["LSU_sha256"], policy_sha256=prior["policy_sha256"],
                   routing_sha256=digest(folder / rec["run"] / "chandeg.con"))
    print(h, "verified", flush=True)
    return scores, proof, changed


def run(data, calendar, third, work, cache, prepare_only=False):
    cases = sorted({e["huc"] for e in rows(FOLLOW / "swat17/edges.csv") if e["diagnostic"] == "True"})
    scores, receipts, daily = [], [], []
    for h in cases:
        result = replay(data, calendar, third, work, cache, h, prepare_only=prepare_only)
        if result:
            scores.extend(result[0])
            receipts.extend(result[1])
            daily.append(result[2])
    if scores:
        table(work / "diagnostic_scores.csv", scores)
        table(work / "diagnostic_receipts.csv", receipts)
        pd.concat(daily, ignore_index=True).to_csv(work / "diagnostic_daily.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("data", "calendar", "third", "work", "cache"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    run(**vars(parser.parse_args()))
