"""Recheck the WRF 2024 extension without altering selection, masks or scores."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

if __package__:
    from . import wrf17_run as batch, wrf8_audit as w, wrf_round3_audit as previous
else:
    import wrf17_run as batch, wrf8_audit as w, wrf_round3_audit as previous

require = w.require
W24 = previous.source.DOC


def read(folder, name):
    return pd.read_csv(folder / f"{name}.csv", dtype={"cycle": str, "station": str})


def save(frame, dest, name):
    frame.to_csv(dest / f"{name}.csv", index=False, lineterminator="\n")


def verified_cases(folder, *, partial=False):
    """Fail before computing a total if cases are skipped, repeated or relabelled."""
    calendar = tuple(batch.selected())
    records = previous.load(folder / "expand_runs.json")
    target = calendar[:len(records)] if partial else calendar
    require(target and tuple(records) == target and not set(records).intersection(w.roster()),
            "Missing or repeated WRF date")
    cases = read(folder, "expand_cases")
    require(tuple(cases.cycle) == calendar and cases.screen.eq("ACCEPTED").all()
            and tuple(cases.loc[cases.status.eq("COMPLETE"), "cycle"]) == target
            and cases.counted.eq(cases.status.eq("COMPLETE").astype(int)).all(), "Incorrect queue status")
    manifest = previous.load(folder / "templates.json")
    for name in batch.prior.TEMPLATES:
        path = batch.prior.HERE / name
        batch.prior.pin(path, manifest[name]["original"])
        if name != "wrf_expand_batch.py":  # This private script embeds the absolute checkout path.
            code = batch.adapt(name, path.read_text("utf8"), calendar)
            require(hashlib.sha256(code).hexdigest() == manifest[name]["dated"], "Changed WRF script")
    batch.prior.pin(W24 / "weather.json", batch.prior.WEATHER_HASH)
    batch.prior.pin(W24 / "inventory.json", batch.prior.BUOY_HASH)
    inputs = [previous.published.read(folder, "expand", key) for key in ("pairs", "sst_pairs", "metrics")]
    for day, info in records.items():
        previous.verify_native(day, info, W24, protocol_hash=batch.PROTOCOL_HASH, templates=manifest)
        previous.published.validate_cycle(day, info, *[[r for r in rows if r["cycle"] == day] for rows in inputs])
    return dict(sorted(records.items()))


def source_audit(records):
    rows = []
    for day, record in sorted(records.items()):
        pin = record["origin"]
        margin = previous.published.validate_vintage(day, pin, record["dates"])
        rows.append(dict(cycle=day, coverage_start=record["dates"]["time_coverage_start"],
                         modified=record["dates"]["date_modified"], server=pin["server_last_modified"],
                         seconds_before_issue=margin))
    return pd.DataFrame(rows)


def site_response(pairs):
    """Count a changed station forecast only as a response, independent of skill."""
    rows = []
    for (panel, site), sample in pairs.groupby(["panel", "station"]):
        require(sample[["row", "col"]].drop_duplicates().shape[0] == 1, "Station cell changed")
        for unit in ("C", "m_s"):
            pred = sample.pivot(index="cycle", columns="arm", values="wrf_" + unit)
            obs = sample.loc[sample.arm.eq("single")].set_index("cycle")["obs_" + unit]
            require(pred.notna().all().all() and pred.single.equals(pred.platform), "Incomplete weather arm")
            for arm in ("fixed", "trial"):
                delta = (pred[arm] - obs).abs() - (pred.single - obs).abs()
                rows.append(dict(panel=panel, station=site, row=sample.row.iloc[0], col=sample.col.iloc[0],
                                 unit=unit, arm=arm, pairs=len(pred),
                                 no_response=int(pred[arm].eq(pred.single).sum()),
                                 ae_smaller=int((delta < 0).sum()), ae_larger=int((delta > 0).sum())))
    return pd.DataFrame(rows)


def unseen_buoys(new, days):
    """A diagnostic subset only. Preserve every weather cycle even without a new buoy."""
    decision = previous.load(batch.prior.OLD.DOC / "platform_review.json")["decision"]
    reviewed = set(decision["selection_sites"]) | set(decision["confirmation_sites"])
    all_buoys = pd.concat([w.historic_pairs()[1], new], ignore_index=True)
    all_buoys["station"] = all_buoys.station.astype(str)
    require(set(all_buoys.cycle) == set(days) and not all_buoys.duplicated(["station", "cycle"]).any(),
            "Incorrect buoy calendar or duplicated sites")
    rows = []
    for day, group in all_buoys.groupby("cycle"):
        subset = group[~group.station.isin(reviewed)]
        row = dict(cycle=day, total=len(group), held=len(subset),
                   stations="|".join(sorted(subset.station)))
        for arm in w.ARMS:
            row[arm + "_K"] = previous.published.rmse(subset.to_dict("records"), arm + "_K", "observed_K")
        rows.append(row)
    return pd.DataFrame(rows)


def merged(new_cycles, records):
    old = read(w.DOC, "cycles")
    all_cycles = pd.concat([old, new_cycles], ignore_index=True)
    return w.compare(all_cycles, days=set(records) | set(w.roster()))


def recheck(root, archive, temp, folder, *, partial=False):
    """ROOT contains the new queue. ARCHIVE contains the original round3-wrf and round4-wrf."""
    batch.prior.labels(archive / "round3-wrf")
    batch.prior.keep(folder / "templates.json", (root / "runner/templates.json").read_bytes())
    records = verified_cases(folder, partial=partial)
    buoys = read(folder, "expand_sst_pairs")
    raw_buoys = previous.read(folder / "expand_sst_pairs.csv")
    coverage, native = [], []
    inventory = previous.load(W24 / "inventory.json")
    for day, info in records.items():
        native.append(previous.native_receipt(root, day, info))
        matched = [row for row in raw_buoys if row["cycle"] == day]
        coverage.extend(previous.buoy_ledger(root, day, info, inventory, matched, archive=archive / "round3-wrf"))
    save(pd.DataFrame(coverage), folder, "buoy_coverage")
    save(pd.DataFrame(native), folder, "native")
    w.extract(archive, temp, cases=records, base=root)
    w.weather(archive, None, temp, cases=records)
    pairs, metrics = w.evaluate(temp, records, buoys)
    # Require the primary panel independently re-paired from 2024 GHCNh to match native scoring.
    original = read(folder, "expand_pairs").query("qc == 'passed'")
    found = pairs.query("lead == 3 and panel == 'primary'")
    ids = ["cycle", "station", "arm"]
    fields = ["wrf_utc", "obs_utc", "obs_C", "obs_m_s", "row", "col", "wrf_C", "wrf_m_s", "distance_km"]
    pd.testing.assert_frame_equal(found.set_index(ids)[fields].sort_index(),
                                  original.set_index(ids)[fields].sort_index(), rtol=0, atol=1e-10)
    batch.prior.keep(folder / "verified.csv", (temp / "verified.csv").read_bytes())
    save(metrics, folder, "cycles")
    save(pairs.query("lead == 0 or panel != 'primary'"), folder, "other_pairs")
    save(w.compare(metrics, days=records).round(7), folder, "comparisons")
    save(merged(metrics, records).round(7), folder, "combined")
    save(unseen_buoys(buoys, set(records) | set(w.roster())), folder, "unseen_buoys")
    save(source_audit({**w.roster(), **records}), folder, "vintages")
    historic = w.historic_pairs()[0]
    historic["panel"] = historic.station.map({s: k for k, sites in w.PANELS.items() for s in sites})
    sites = pd.concat([historic, pairs.query("lead == 3")], ignore_index=True)
    save(site_response(sites), folder, "response")
    if len(records) > 1:
        w.figure(metrics, pairs, buoys, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "archive", "temp", "folder"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--partial", action="store_true", help="inspect an unfinished prefix only")
    recheck(**vars(parser.parse_args()))
