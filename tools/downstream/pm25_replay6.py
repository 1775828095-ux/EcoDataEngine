"""Matched PM2.5 replay on the released and unused EPA panel with review diagnostics."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from pm25_extension import YEARS, FOLDER, groups, evaluate_arm, digest
from check_pm25_transfer import extend, prepare, paired_regimes

NEXT = (2017, 2016, 2015, 2014, 2013)


def panel(prior, extra, historical):
    excluded = []
    old = json.loads((FOLDER / "sources.json").read_bytes())["panel"]
    # Rebuild the PM10 exclusion as well as the 95 target groups.
    from check_pm25_transfer import PRIOR
    for year in PRIOR:
        ids = []
        frames, _ = prepare(prior/f"daily_81102_{year}.zip", year=year, exclude=excluded,
                            identities=ids, allow_empty=year < 2022)
        extend(excluded, ids, len(frames))
    for year, frames, info in groups(prior, extra, YEARS):
        if info != old[str(year)]:
            raise ValueError("Original EPA archive changed")
        extend(excluded, [site for frame in frames for site in frame.attrs["sites"]], len(frames))
        yield year, frames, info
    for year in NEXT:
        ids = []
        path = historical/f"daily_88101_{year}.zip"
        frames, info = prepare(path, year=year, exclude=excluded, identities=ids,
                               allow_empty=True, variable="PM25")
        info.update(excluded=len(excluded), sha256=digest(path))
        extend(excluded, ids, len(frames))
        yield year, frames, info


def run(prior, extra, historical, dest):
    dest.mkdir(exist_ok=False, parents=True)
    panels, rows, roster = {}, [], []
    original = paired_regimes.evaluate
    traces = []

    def capture(*args, **kwargs):
        report, product = original(*args, **kwargs)
        local = report["group_optimization"]
        check = local["repair_comparison"]
        freeze = report["freeze_review"]
        audit = report["three_way_confirmation"]
        if audit["equal_sample_count"] != 60:
            raise ValueError("Changed confirmation sample")
        traces.append(dict(
            review_global=audit["global_best"]["RMSE"],
            review_fixed=audit["fixed_stratum"]["RMSE"],
            review_dynamic=audit["dynamic_regime"]["RMSE"],
            review_boundary=audit["boundary_audit"]["excessive"],
            active=len(report["active_candidates_on_confirmation"]),
            search=local["global_candidate"], uniform_id=freeze.get("uniform"),
            freeze_reason=freeze.get("reason"), risks=len(check.get("risk_groups", [])),
            decision=check.get("decision"), veto=check.get("veto"),
            returned_parent=sum(r["reason"]=="same_winner_no_split_need" and
                                r["node_id"] == report["before_freeze_review"]["node_id"] and
                                r["details"]["winner"] != report["before_freeze_review"]["candidate_id"]
                                for r in report["pruned_log"]),
            split=bool(report["frozen_tree"].get("condition")),
            independent_blocks=report["budget"]["min_independent_units"],
            leaf_samples=report["budget"]["min_leaf_samples"]))
        return report, product

    for year, frames, info in panel(prior, extra, historical):
        panels[year] = info
        for i, frame in enumerate(frames, 1):
            for role, (station, (lat, lon)) in zip(("target","first","second"), frame.attrs["sites"], strict=True):
                roster.append(dict(year=year, site=i, role=role, aqs=f"{station:09d}", latitude=lat, longitude=lon,
                    paired_days=len(frame), last_fit=str(frame.grid_time.iloc[59].date()),
                    first_confirmation=str(frame.grid_time.iloc[-120].date()),
                    first_evaluation=str(frame.grid_time.iloc[-60].date())))
            with patch.object(paired_regimes, "evaluate", capture):
                _, (row,) = evaluate_arm([frame], "auto", "combined")
            rows.append(dict(year=year, site=i, **row, **traces.pop()))
        print(year, len(frames), flush=True)
        pd.json_normalize(rows, sep="_").to_csv(dest/"sites.csv", index=False, lineterminator="\n")
        pd.DataFrame(roster).to_csv(dest/"roster.csv", index=False, lineterminator="\n")
        (dest/"sources.json").write_text(json.dumps(panels, indent=2)+"\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior","extra","historical","dest"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
