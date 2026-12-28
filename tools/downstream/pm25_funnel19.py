"""Audit two finished pm25main runs. No fitting, policy selection or rescoring.

Usage: python tools/downstream/pm25_funnel19.py OLD/pm25main NEW/pm25main OUT
OUT must be new. The inputs are pm25_replay8 outputs with --trace-local --check-seal.
The decision funnel uses only recorded decisions. Future outcomes are used
afterwards to explain changes in actual delivery versus the original field.
"""
import argparse
from collections import Counter
from pathlib import Path

if __package__:
    from . import pm25_temporal_audit as audit
else:
    import pm25_temporal_audit as audit


GROUP_COUNTS = ("groups", "insufficient", "repair_rejected", "unverified", "pooled",
                "local_uniform", "failed_validation", "verified", "leaf_tested",
                "leaf_no_gain", "leaf_inconsistent", "leaf_risk", "leaf_eligible")
DETAIL = ("year", "route", "grouping_started", "risk_axis", "risk_candidate", "uniform_candidate",
          "feature", "initial", "pre_guard",
          "pruned", "local", "optimized", "freeze", "rescue", "split", "frozen", "active", "confirmation",
          "confirmed_methods", "review_global", "review_fixed", "review_dynamic",
          "review_boundary", "three_way", "verdict", "audit", "assessment", "trial",
          "product", "sealed_check")


def outcome(row):
    """One terminal reason per station. Uniform fallback is a separate decision."""
    if not audit.flag(row["grouping_started"]):
        return "not_triggered"
    if not audit.flag(row["split"]):
        if audit.flag(row["pre_guard"]):
            return "freeze_veto"
        return "validation_pruned" if audit.flag(row["initial"]) else "no_initial_partition"
    if row["three_way"] == "PRUNED_TO_GLOBAL":
        # A frozen rescue with several active IDs can reproduce one prediction.
        return "one_active_id" if int(row["active"]) <= 1 else "equivalent_prediction"
    if row["three_way"] == "FIXED_STRATUM_BETTER":
        return "fixed_better"
    if row["three_way"] == "KEEP_GLOBAL_DEFAULT":
        if (float(row["review_dynamic"]) < float(row["review_global"])
                and float(row["review_dynamic"]) <= float(row["review_fixed"])
                and audit.flag(row["review_boundary"])):
            return "boundary_only"
        return "no_control_win"
    audit.check(row["three_way"] == audit.DYNAMIC, row["aqs"], "Unknown comparison")
    if row["verdict"] != audit.DYNAMIC:
        return "final_audit_veto"
    if audit.flag(row["trial"]):
        return "dynamic_trial"
    return "dynamic_product" if audit.flag(row["product"]) else "dynamic_not_released"


def default(row):
    if not audit.flag(row["product"]):
        return "background"
    return "dynamic" if row["verdict"] == audit.DYNAMIC else "uniform"


def decisions(folder, version):
    # Match the stage, target/donor roster and actual export receipts by ID.
    receipts = audit.index(audit.routes(folder.parent, [folder.name]), "aqs")
    stages = audit.index(audit.read(folder / "stages.csv"), "aqs")
    _, _, sites, days = audit.load(folder)
    details, stops, counts = {}, Counter(), Counter()
    for sid, site in sorted(sites.items()):
        stage = stages[sid,]
        row = {**stage, **site}
        names = row["confirmation"].split("|")
        audit.check(stage["feature"] == site["feature"] and int(row["groups"]) == int(row["leaves"])
                    and len(set(names)) == int(row["active"]) and all(names),
                    sid, "Inconsistent stage trace")
        audit.check(row.get("sealed_check") == "OK", sid, "Seal check failed")
        audit.check(bool(stage["route"]) and (stage["delivery"] or "not_released") == site["assessment"],
                    sid, "Incomplete or conflicting decisions")
        if row["three_way"] != "PRUNED_TO_GLOBAL":
            audit.check(audit.flag(row["split"]) and len(names) >= 2, sid, "No active comparison")
        if row["verdict"] == audit.DYNAMIC:
            audit.check(row["three_way"] == audit.DYNAMIC, sid, "Missing comparison")
        end = outcome(row)
        dest = default(row)
        triggered = audit.flag(row["grouping_started"])
        detail = dict(version=version, aqs=sid, outcome=end, default=dest, artifact=receipts[sid,]["artifact"])
        detail.update({k: row.get(k, "") for k in DETAIL})
        detail.update({k: int(row[k]) for k in GROUP_COUNTS})
        details[sid] = detail
        stops[end] += 1
        counts["triggered"] += triggered
        counts["initial_partition"] += triggered and audit.flag(row["initial"])
        counts["frozen_split"] += triggered and audit.flag(row["split"])
        # "frozen" excludes the background. Separate trees already reduced
        # to background from a split not reached by confirmation inputs.
        only_background = end == "one_active_id" and not row["frozen"]
        audit.check(not only_background or names == [audit.BASE], sid, "Unexpected frozen leaf")
        counts["one_id_frozen_background"] += only_background
        counts["verified_then_all_background"] += only_background and int(row["verified"]) > 0
        counts["comparable"] += row["three_way"] != "PRUNED_TO_GLOBAL"
        counts["dynamic_comparison_win"] += row["three_way"] == audit.DYNAMIC
        counts["uniform_after_trigger"] += triggered and dest == "uniform"
        counts["dynamic_trial"] += end == "dynamic_trial"
        if triggered:
            counts.update({k: detail[k] for k in GROUP_COUNTS})
    return details, days, stops, counts


def transitions(sid, left, right, before, after):
    """Classify new losses by shift direction and separate high and ordinary dates."""
    rows = []
    for high in (True, False):
        a, b = [[r for r in sorted(days[sid], key=lambda r: r["day"]) if audit.flag(r["high"]) == high]
                for days in (left, right)]
        changes = audit.day_changes(a, b)
        row = dict(aqs=sid, band="high" if high else "ordinary", days=len(a),
                   old_default=before["default"], new_default=after["default"],
                   old_methods=before["confirmed_methods"] if audit.flag(before["product"]) else audit.BASE,
                   new_methods=after["confirmed_methods"] if audit.flag(after["product"]) else audit.BASE,
                   **changes)
        row.update(output_changed=0, improved_vs_old=0, worsened_vs_old=0, severe_added=0,
                   severe_removed=0, severe_common=0, added_above=0, added_below=0)
        for old, new in zip(a, b, strict=True):
            obs, base = float(old["observed"]), float(old["background"])
            first, last = float(old["delivered"]), float(new["delivered"])
            delta = abs(last - obs) - abs(first - obs)
            row["output_changed"] += abs(last - first) > audit.EPS
            row["improved_vs_old"] += delta < -audit.EPS
            row["worsened_vs_old"] += delta > audit.EPS
            if abs(first - obs) - abs(base - obs) <= audit.EPS < abs(last - obs) - abs(base - obs):
                row["added_above" if last > obs else "added_below"] += 1
            # The daily severity flag refers to the candidate.
            prior, now = [abs(v - obs) - abs(base - obs) > float(old["allowance"]) for v in (first, last)]
            row["severe_added"] += now and not prior
            row["severe_removed"] += prior and not now
            row["severe_common"] += now and prior
        audit.check(row["added_above"] + row["added_below"] == row["added"], sid, "Direction mismatch")
        rows.append(row)
    return rows


def run(before, after, dest):
    # Reuse the existing locked-control, paired-day, metric and non-leakage checks.
    entries = audit.compare("pm25main", before, after, set())
    summary, details, funnel, versions = [], [], [], []
    for folder, version in ((before, "old"), (after, "new")):
        scores = audit.aggregate(entries, "pm25main", version)
        audit.check(scores["windows"] == scores["controls_checked"] == scores["fingerprint_checked"]
                    == scores["uniform_id_checked"], "Missing frozen controls")
        sites, daily, stops, counts = decisions(folder, version)
        versions.append((sites, daily))
        details.extend(sites.values())
        summary.append({**scores, **counts})
        funnel.extend(dict(version=version, outcome=k, stations=n) for k, n in sorted(stops.items()))
        audit.check(stops["dynamic_product"] == scores["dynamic_products"], "Mismatched release count")
    (old, left), (new, right) = versions
    changes = [r for sid in old for r in transitions(sid, left, right, old[sid], new[sid])]
    bands = []
    for band in ("high", "ordinary"):
        subset = [r for r in changes if r["band"] == band]
        totals = {k: sum(r[k] for r in subset) for k, v in subset[0].items() if isinstance(v, int)}
        for prefix, metric in (("", "worse"), ("severe_", "severe")):
            for scores, status in zip(summary, ("removed", "added"), strict=True):
                audit.check(totals[prefix + status] + totals[prefix + "common"]
                            == scores[f"delivery_{band}_{metric}"], band, "Count mismatch")
        bands.append(dict(band=band, **totals))
    dest.mkdir(parents=True, exist_ok=False)
    for name, rows in (("summary", summary), ("funnel", funnel), ("decisions", details),
                       ("bands", bands), ("station_changes", changes)):
        audit.save(dest / (name + ".csv"), rows)
    for row in summary:
        print(row["version"], "triggered", row["triggered"], "comparable", row["comparable"],
              "dynamic approved", row["dynamic_products"], "total approved", row["products"],
              "delivery RMSE", row["delivery_rmse"])
    for row in bands:
        print(row["band"], "added", row["added"], "removed", row["removed"],
              "opposite direction", row["opposite"], "overshot", row["overshot"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("before", "after", "dest"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
