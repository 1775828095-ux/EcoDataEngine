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


def catalogue_trace(report):
    """Count graph use by stage. Trial IDs by themselves are not a delivered method."""
    local = report["group_optimization"]
    recipes = local["recipes"]
    graphs = report.get("candidate_graphs", {})

    def sources(keys):
        expanded = set()
        stack = list(keys)
        while stack:
            key = stack.pop()
            if key not in expanded:
                expanded.add(key)
                stack.extend(recipes.get(key, {}).get("parents", []))
        return {key.removeprefix("pm25.robust/") for key in expanded} & graphs.keys()

    groups = local["groups"]
    tests = [t for g in groups for t in g.get("graph_trials", [])]
    choices = sources(g["selected"] for g in groups)
    active = sources(report["active_candidates_on_confirmation"])
    used = sources(k for k, count in report.get("deployed_candidate_counts", {}).items() if count > 0)
    independent = local["repair_comparison"].get("independent_review", {})
    return dict(graphs=len(graphs), trial_groups=sum(bool(g.get("graph_trials")) for g in groups),
                graph_attempts=len(tests), scored=sum(t["status"] == "SCORED" for t in tests),
                eligible=sum(t.get("leaf_review", {}).get("reason") == "eligible" for t in tests),
                local_graphs=len(choices), confirmed_graphs=len(active), delivered_graphs=len(used),
                retained_groups=len(independent.get("indices", [])) if independent.get("passed") else 0,
                graph_methods="|".join(sorted({node["algorithm"] for k in active for node in graphs[k]["nodes"]})))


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
            method_id = key.removeprefix("pm25.robust/")
            graph = report.get("candidate_graphs", {}).get(method_id)
            if graph:
                routes = report.get("graph_support", {}).get(method_id, {}).get("routes", [])
                actual = routes[0].get("graph") if len(routes) == 1 else None
                return "+".join(node["algorithm"] for node in (actual or graph)["nodes"])
            return {"supported_idw": "idw", "supported_ratio": "bias.prior_series_ratio"}.get(method_id, method_id)
        if spec["operation"] == "pm25.quiet_limit":
            # Limiting the shift does not create a distinct method.
            return method(spec["parents"][1])
        if key.startswith(("pm25_pooled/", "pm25_local_", "pm25_graph_blend_")) and spec["operation"] == "spatial.blend":
            return method(spec["parents"][1])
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
    guard = report["freeze_review"].get("quiet_review", {})
    rescue = report["freeze_review"].get("contrast_rescue", {})
    routing = report.get("uniform_routing", {})
    passed = [g for g in groups if g["reason"] in ("verified_safe_substitute", "local_gain_verified")]
    freeze = report["freeze_review"]
    partial = freeze.get("partial_extension", {})
    repair = report["group_optimization"].get("repair_comparison", {})
    return dict(year=year, site=site, aqs=f"{aqs:09d}", feature=report["initial_partition"]["feature"],
                route=routing.get("reason"), grouping_started=routing.get("launch_groups"),
                uniform_candidate=routing.get("candidate"), risk_axis=routing.get("risk", {}).get("axis"),
                risk_candidate=routing.get("risk", {}).get("candidate"),
                merged=len(report["group_optimization"].get("pooled_siblings", [])),
                development_risk_days=guard.get("adverse_dates"), quiet_action=guard.get("reason"),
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
                verified=len(passed),
                verified_background=sum(g["selected"] in background for g in passed),
                verified_adjustment=sum(g["selected"] not in background for g in passed),
                freeze_veto_count=len(freeze.get("local_vetoes", [])),
                processed_veto=freeze.get("reason"),
                substitute_rolled_back=sum(g["reason"] == "verified_safe_substitute"
                                           for g in repair.get("attempted_groups", [])),
                rescue_choice=rescue.get("choice"),
                stable_tested=rescue.get("training_attempts", 0) + partial.get("training_attempts", 0),
                stable_eligible=rescue.get("training_eligible", 0) + partial.get("training_eligible", 0),
                stable_proposed=len(rescue.get("training_leaves", [])) + sum(
                    bool(x.get("training_consensus")) for x in partial.get("candidates", [])),
                optimized="|".join(sorted(chosen - background)),
                frozen="|".join(sorted(leaves(report["frozen_tree"]) - background)),
                confirmation="|".join(sorted(active)),
                confirmed_methods="|".join(sorted({method(k) for k in active - background})),
                rescue=rescue.get("result"), rescue_feature=rescue.get("feature"),
                rescue_limit=rescue.get("limit"),
                rescue_vetoes="|".join(rescue.get("vetoes", {}).values()),
                screened_anchors="|".join(k for k,v in report.get("pm25_state", {}).get(
                    "support_vs_idw", {}).items() if not v),
                rescue_supported=rescue.get("supported"), rescue_qualified=rescue.get("qualified"),
                three_way=stage, verdict=report["verdict"],
                delivery=report.get("group_delivery_status", ""),
                interval_blocked=bool(report.get("graph_trials_unavailable")))


def local_trace(frame, report, product, station, folder, *, raw_predictors=None):
    """Read back the artifact and decompose the frozen errors. No fitting or selection."""
    import xarray as xr
    from ecodata.algorithms.paired_station_search import correction_coefficients
    from ecodata.desktop.result_summary import station_group_delivery
    from ecodata.desktop.station_recommendation import RATIO

    clock = pd.DatetimeIndex(frame.grid_time)
    base = frame.background.to_numpy()
    inputs = {"original_background": base, "idw": frame.idw.to_numpy(),
              RATIO: base * correction_coefficients(frame.iloc[:60])[1]}
    # Reuse only the raw graph inferences from the two separate application
    # blocks. Independently rebuild the station controls from the fitting prefix.
    for key in report.get("candidate_graphs", {}):
        if raw_predictors is None or key not in raw_predictors:
            raise ValueError(f"Missing replay for station graph {key}")
        values = raw_predictors[key]
        if np.shape(values) != base.shape or not np.array_equal(values[:60], base[:60]):
            raise ValueError("Station graph replay differs on the training prefix")
        inputs[key] = values
    features = paired_regimes.observable_features(frame.drop(columns="observed"), clock, base, "PM25", "ug/m3")
    policy = {k: report[k] for k in ("pm25_state", "frozen_tree", "pollutant_candidate_contrast") if k in report}
    policy["group_optimization"] = {"recipes": report["group_optimization"]["recipes"]}
    frozen = json.loads(json.dumps(policy, sort_keys=True))
    values, keys = paired_regimes.apply_delivery_policy(frozen, features, inputs, clock)
    aqs = f"{frame.attrs['sites'][0][0]:09d}"
    support = slice(-120, -60)
    obs = frame.observed.to_numpy()[support]
    control = report["global_best_candidate"]
    original = inputs[control][support]
    grouped = values[support]
    review = report["three_way_confirmation"]
    for label, series in [("dynamic_regime", grouped), ("global_best", original)]:
        np.testing.assert_allclose(np.mean((series-obs)**2)**.5, review[label]["RMSE"], rtol=0, atol=1e-10)
    routes = []
    for key in sorted(set(keys[support])):
        region = keys[support] == key
        squared = (grouped[region]-obs[region])**2
        fixed = (original[region]-obs[region])**2
        routes.append(dict(aqs=aqs, route=key, n=int(region.sum()), uniform=control,
                           grouped_rmse=squared.mean()**.5, uniform_rmse=fixed.mean()**.5,
                           extra_squared_error=float(squared.sum()-fixed.sum())))
    artifact = Path(product) if product else (folder / report["trial_artifact"] if report.get("trial_artifact") else None)
    if artifact is None:
        return routes, None
    with xr.open_dataset(artifact) as ds:
        if ds.PM25.attrs.get("units") != "ug/m3" or (not product and ds.attrs.get("delivery_status") != "TRIAL_ONLY"):
            raise ValueError("Unexpected PM2.5 artifact metadata")
        np.testing.assert_array_equal(ds.time, clock[:-60])
        np.testing.assert_array_equal(ds.PM25.values, values[:-60])
    # Use the original feature history at the chunk boundaries.
    for start in range(0, len(frame), 17):
        part = slice(start, start+17)
        chunk, assigned = paired_regimes.apply_delivery_policy(
            frozen, features.iloc[part].reset_index(drop=True), {k:v[part] for k,v in inputs.items()}, clock[part])
        np.testing.assert_array_equal(chunk, values[part])
        np.testing.assert_array_equal(assigned, keys[part])
    ablated, _ = paired_regimes.apply_delivery_policy(frozen, features, dict(inputs, idw=base), clock)
    steps = station_group_delivery(report, station, artifact.name)["steps"] if product else []
    return routes, dict(aqs=aqs, artifact=artifact.name, checked_rows=len(base)-60, replayed_rows=len(base),
                        future_dates=60, changed=int((np.abs(values[-60:]-base[-60:]) > 1e-6).sum()),
                        idw_impact=int((np.abs(values[-60:]-ablated[-60:]) > 1e-6).sum()), steps="|".join(steps))


def verify_seal(frame, report, *, site_table=None):
    """Perturb only the confirmation labels. A verdict may change but the proposal may not."""
    changed = frame.copy()
    changed.loc[changed.index[-120:-60], "observed"] = np.linspace(5., 50., 60)
    original = paired_regimes.evaluate
    checked = []

    def proposal(item):
        return (item.get("uniform_routing"), item["frozen_tree"], item["pm25_state"],
                item["group_optimization"]["recipes"],
                item["freeze_review"].get("contrast_rescue", {}), item["confirmation_fingerprint"],
                item.get("candidate_graphs"), item.get("graph_support"))

    def capture(*args, **kwargs):
        other, artifact = original(*args, **kwargs)
        checked.append(proposal(other))
        return other, artifact

    with patch.object(paired_regimes, "evaluate", capture):
        evaluate_arm([changed], "auto", "combined", site_table=site_table)
    if checked != [proposal(report)]:
        raise ValueError("Confirmation labels changed the pre-confirmation proposal")


def run(prior, extra, historical, dest, new=None, reserve_panel=False, trace_local=False, check_seal=False):
    dest.mkdir(exist_ok=False, parents=True)
    trials, evidence, sources, roster = [], [], {}, []
    original = paired_regimes.evaluate
    reports, stages, routes, exports = [], [], [], []

    def capture(*args, **kwargs):
        report, artifact = original(*args, **kwargs)
        reports.append(report)
        if trace_local:
            rows, file = local_trace(frame, report, artifact, args[1], args[3])
            routes.extend(rows)
            if file:
                exports.append(file)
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
            if check_seal:
                verify_seal(frame, report)
                stages[-1]["sealed_check"] = "OK"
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
    if trace_local:
        pd.DataFrame(routes).to_csv(dest/"confirmation_routes.csv", index=False, lineterminator="\n")
        if exports:
            pd.DataFrame(exports).to_csv(dest/"exports.csv", index=False, lineterminator="\n")
    (dest/"sources.json").write_text(json.dumps(sources,indent=2)+"\n",encoding="utf8",newline="\n")


def omit_component(name):
    """Diagnostic main panel only. Keep all the original controls and acceptance tests."""
    from ecodata.algorithms import group_optimization as go, pm25_local
    if name == "pool":
        return patch.object(pm25_local, "pool_sparse_siblings", lambda tree, *args: (tree, []))
    if name == "quiet":
        return patch.object(pm25_local, "guard_quiet_periods", return_value=(None, {}))
    if name != "anchors":
        raise ValueError("Unknown diagnostic arm")
    # Keep the data-only pooling decision, remove just the local offers.
    original = go.optimize

    def without_anchors(*args, **kwargs):
        return original(*args, **dict(kwargs, station_anchors=None))

    return patch.object(go, "optimize", without_anchors)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("prior","extra","historical","dest"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--new",type=Path)
    cli.add_argument("--reserve-panel",action="store_true")
    cli.add_argument("--trace-local", action="store_true", help="Audit confirmation routes, files and chunk replay")
    cli.add_argument("--check-seal", action="store_true", help="Check independence from confirmation labels")
    cli.add_argument("--omit", choices=["pool", "anchors", "quiet"], help="Offline main-panel ablation only")
    args = vars(cli.parse_args())
    omit = args.pop("omit")
    if omit:
        if args["new"] or args["reserve_panel"]:
            cli.error("--omit requires the main panel")
        with omit_component(omit):
            run(**args)
        (args["dest"] / "omitted.txt").write_text(omit + "\n", encoding="utf8")
    else:
        run(**args)
