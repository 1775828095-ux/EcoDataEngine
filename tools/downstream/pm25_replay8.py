"""Repeat the frozen AirData PM2.5 experiment. Independent days are read for scoring only."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from pm25_days7 import diagnostic
from pm25_replay6 import panel, evaluate_arm, paired_regimes
from pm25_unused7 import FOLLOWUP, exclusions, digest, prepare, extend, panel as unused


def reserve(prior, extra, historical):
    """Revisit the original archives after excluding every prior triple."""
    blocked = exclusions(prior)
    targets = pd.read_csv(FOLLOWUP/"pm7/unused_roster.csv")
    extend(blocked, [(int(t.aqs), (float(t.latitude), float(t.longitude)))
                     for t in targets.itertuples()], 1)
    if len(blocked) != 504:
        raise ValueError("Previous roster incomplete")
    sources = json.loads((FOLLOWUP/"pm6/sources.json").read_bytes())
    for year in range(2025, 2012, -1):
        root = prior if year >= 2022 else extra if year >= 2018 else historical
        path = root/f"daily_88101_{year}.zip"
        if digest(path) != sources[str(year)]["sha256"]:
            raise ValueError("PM2.5 input changed")
        ids = []
        frames, info = prepare(path, year=year, exclude=blocked, identities=ids,
                               allow_empty=True, variable="PM25")
        info.update(excluded=len(blocked), sha256=digest(path))
        extend(blocked, ids, len(frames))
        yield year, frames, info


def group_trace(year, site, aqs, report):
    """Trace attrition without treating an ID in a tree as an actual delivery."""
    from collections import Counter

    def leaves(node):
        if not node.get("condition"):
            return {node["candidate_id"]}
        return leaves(node["left"]) | leaves(node["right"])

    recipes = report["group_optimization"].get("recipes", {})

    def method(key):
        # Distinct leaf IDs and blend coefficients do not imply different
        # algorithms. Compare transformations and their source methods.
        spec = recipes.get(key)
        if spec is None:
            return key.removeprefix("pm25.robust/")
        parents = sorted(method(p) for p in spec["parents"])
        return spec["operation"] + "(" + ",".join(parents) + ")"

    screen = report.get("specialist_screen", {})
    groups = report["group_optimization"]["groups"]
    chosen = {g["selected"] for g in groups}
    active = set(report["active_candidates_on_confirmation"])
    background = {"original_background"}
    stage = report["three_way_verdict"]
    reasons = Counter(g.get("rollback", "pooled") for g in groups if g["reason"] == "local_baseline_fallback")
    tested = Counter(t["reason"] for g in groups for t in g.get("specialist_trials", {}).values())
    return dict(year=year, site=site, aqs=f"{aqs:09d}", feature=report["initial_partition"]["feature"],
                leaf_tested=sum(tested.values()), leaf_eligible=tested["eligible"],
                leaf_no_gain=tested["no_discovery_gain"], leaf_inconsistent=tested["not_repeatable"],
                leaf_risk=tested["local_risk"],
                screened=len(screen.get("screened", [])), proposed=screen.get("cuts", 0),
                repeatable=screen.get("repeatable", 0), supported=screen.get("supported", 0),
                promoted=screen.get("promoted", False), groups=len(groups),
                insufficient=reasons["insufficient_group_support"], repair_rejected=reasons["repair_rejected"],
                unverified=reasons["unverified_substitute"], pooled=reasons["pooled"],
                local_uniform=sum(g["reason"] == "no_local_gain" for g in groups),
                failed_validation=sum(g["reason"] == "local_validation_failed" for g in groups),
                verified=sum(g["reason"] in ("verified_safe_substitute", "local_gain_verified") for g in groups),
                optimized="|".join(sorted(chosen - background)),
                frozen="|".join(sorted(leaves(report["frozen_tree"]) - background)),
                confirmation="|".join(sorted(active)),
                confirmed_methods="|".join(sorted({method(k) for k in active - background})),
                three_way=stage, verdict=report["verdict"],
                delivery=report.get("group_delivery_status", ""),
                interval_blocked=bool(report.get("graph_trials_unavailable")))


def run(prior, extra, historical, dest, new=None, reserve_panel=False):
    dest.mkdir(exist_ok=False, parents=True)
    trials, evidence, sources, roster = [], [], {}, []
    original = paired_regimes.evaluate
    reports, stages = [], []

    def capture(*args, **kwargs):
        report, artifact = original(*args, **kwargs)
        reports.append(report)
        return report, artifact

    if new and reserve_panel:
        raise ValueError("Choose one panel")
    samples = unused(new, prior) if new else (reserve if reserve_panel else panel)(prior, extra, historical)
    for year, frames, info in samples:
        sources[year] = info
        for site, frame in enumerate(frames, 1):
            def post(held, candidate, assignments, tree, delivered):
                data = diagnostic(frame, year, site, held, candidate, assignments)
                data["delivered"] = data.candidate if delivered else data.background
                data["product"] = bool(delivered)
                evidence.append(data)
            with patch.object(paired_regimes, "evaluate", capture):
                _, (result,) = evaluate_arm([frame], "auto", "combined", trace=post)
            report = reports.pop()
            stages.append(group_trace(year, site, frame.attrs["sites"][0][0], report))
            review = report["three_way_confirmation"]
            state = report.get("pm25_state", {})
            if result["candidate"]["severe"] != evidence[-1].severe.sum():
                raise ValueError("Changed severity definition")
            freeze = report["freeze_review"]
            trial_groups = report["group_optimization"]["groups"]
            rc = report["group_optimization"]["repair_comparison"]
            stability = report.get("discovery_stability", [])
            trials.append(dict(year=year,site=site,verdict=result["verdict"],product=result["product"],
                feature=report["initial_partition"]["feature"], initial=report["initial_partition"]["split"],
                pre_guard=bool(report["before_freeze_review"].get("condition")),
                pruned=result["pruning"], local=result["local_actions"], vetoes=result["veto_count"],
                leaves=len(trial_groups), unconvinced=sum(not a["stable"] for a in stability),
                repair=rc.get("decision"), repair_veto=rc.get("veto"), triggers=len(rc.get("risk_groups", [])),
                root_gain=result["root_gain"],
                fit=result["fit_rows"],
                trial=result["trial"],assessment=result["change_gate"],freeze=report["freeze_review"].get("reason"),
                audit=result.get("audit_reason"),split=bool(report["frozen_tree"].get("condition")),
                active=len(report["active_candidates_on_confirmation"]),
                control=report["global_best_candidate"],review_global=review["global_best"]["RMSE"],
                review_fixed=review["fixed_stratum"]["RMSE"],review_dynamic=review["dynamic_regime"]["RMSE"],
                review_boundary=review["boundary_audit"]["excessive"], cvar=report.get("batch_review",{}).get("tail_ok"),
                rows=state.get("rows"),scale=state.get("scale"),upper=state.get("upper"),
                applied=result["candidate"]["changed"],candidate_rmse=result["candidate"]["rmse"],
                candidate_severe=result["candidate"]["severe"],default_rule_rmse=result["default_rule"]["rmse"],
                default_rule_severe=result["default_rule"]["severe"],base_rmse=result["base"]["rmse"],
                idw_rmse=result["idw"]["rmse"],key=report["confirmation_fingerprint"]))
            for role, (station,(lat,lon)) in zip(("target","first","second"),frame.attrs["sites"],strict=True):
                roster.append(dict(year=year,site=site,role=role,aqs=f"{station:09d}",
                    latitude=lat,longitude=lon,paired_days=len(frame),last_fit=str(frame.grid_time.iloc[59].date()),
                    first_confirmation=str(frame.grid_time.iloc[-120].date()),first_evaluation=str(frame.grid_time.iloc[-60].date())))
        print(year, len(frames), flush=True)
    for name, table in (("sites",pd.DataFrame(trials)),("daily",pd.concat(evidence)),("roster",pd.DataFrame(roster))):
        table.to_csv(dest/(name+".csv"),index=False,lineterminator="\n")
    pd.DataFrame(stages).to_csv(dest/"stages.csv", index=False, lineterminator="\n")
    (dest/"sources.json").write_text(json.dumps(sources,indent=2)+"\n",encoding="utf8",newline="\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("prior","extra","historical","dest"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--new",type=Path)
    cli.add_argument("--reserve-panel",action="store_true")
    run(**vars(cli.parse_args()))
