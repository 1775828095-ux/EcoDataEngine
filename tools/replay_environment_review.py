"""Reproduce paired station holdouts. No network, no grid/gauge day matching."""
import argparse
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xarray as xr

YEARS = (2021, 2024)
# Four disjoint 8-degree boxes. Fixed before reading outcomes.
BOXES = [(34, -121), (36, -106), (35, -94), (35, -82)]


def prepare(source, work):
    """Filter in record batches. Exclude uncertain windows and moved stations."""
    f = pq.ParquetFile(source)
    used = set()
    cases = []
    for year in YEARS:
        parts = []
        for i in range(f.num_row_groups):
            stats = f.metadata.row_group(i).column(f.schema.names.index("time_utc")).statistics
            if stats and stats.has_min_max and not str(stats.min)[:4] <= str(year) <= str(stats.max)[:4]:
                continue
            a = f.read_row_group(i).to_pandas()
            a = a[(a.time_utc.astype(str).str[:4] == str(year)) & (a.observation_time_local == "0700")
                  & a.precipitation.ge(0) & np.isfinite(a.precipitation)]
            for j, (lat, lon) in enumerate(BOXES):
                keep = a.latitude.between(lat, lat+8) & a.longitude.between(lon, lon+8)
                parts.append(a[keep].assign(zone=j))
        df = pd.concat(parts, ignore_index=True)
        for zone, rows in df.groupby("zone"):
            grouped = rows.groupby("station_id")
            ok = ((grouped.time_utc.nunique() >= 320) &
                  (grouped.time_utc.nunique() == grouped.size()) &
                  (grouped.latitude.nunique() == 1) & (grouped.longitude.nunique() == 1))
            loc = grouped[["latitude","longitude"]].first().loc[ok]
            loc = loc.loc[~loc.index.isin(used)].sort_index()
            table = rows[rows.station_id.isin(loc.index)].pivot(
                index="time_utc", columns="station_id", values="precipitation")
            count = 0
            for station in loc.index:
                if station in used:
                    continue
                offset = loc.loc[~loc.index.isin(used)]-loc.loc[station]
                dist = np.hypot(offset.latitude, offset.longitude*np.cos(np.radians(loc.loc[station].latitude)))
                nearest = dist[(dist > 0) & (dist < .8)].nsmallest(4)
                if len(nearest) < 4:
                    continue
                values = table[[station,*nearest.index]].dropna().sort_index()
                if len(values) < 260:
                    continue
                w = nearest.to_numpy()**-2
                obs, bg = values.iloc[:,0], values.iloc[:,1]
                other = values.iloc[:,1:].to_numpy() @ (w/w.sum())
                if (obs.iloc[:60] == bg.iloc[:60]).all():
                    continue
                case = f"{year}-{zone}-{count}"
                frame = pd.DataFrame(dict(grid_time=values.index, station=case,
                    observed=obs, background=bg, idw=other,
                    latitude=loc.loc[station].latitude, longitude=loc.loc[station].longitude))
                frame.to_csv(work/(case+".csv"),index=False)
                used.update(values.columns)
                cases.append(case)
                count += 1
                if count == 6:
                    break
    (work/"cases.json").write_text(json.dumps(cases))
    print(len(cases),"cases",len(used),"unique stations including donors")


def score(actual, base, output):
    prior = np.abs(base-actual)
    err = np.abs(output-actual)
    ref = np.sqrt(np.mean(prior**2))
    return dict(n=len(err), rmse=float(np.sqrt(np.mean(err**2))),
                severe=int(np.sum(err-prior > .20*np.maximum(prior,ref))),
                changed=int(np.sum(np.abs(output-base)>1e-6)))


def _auxiliary_delta(assignments, predictions, features, recipes, state):
    """Numerical influence of the IDW input, conditional on the actual routing.

    Hold the selected branches, fitted weights and occurrence decisions fixed.
    Replace only the IDW amount by the primary amount. Do not credit a dry
    gate, a primary-only correction or a zero-weight recipe as a fusion.
    """
    base = predictions["original_background"]
    diff = predictions["idw"] - base
    deltas = dict(idw=diff)
    if state:
        from ecodata.algorithms import rain_regimes as rain
        if state["source_id"] != "idw":
            raise ValueError("This experiment freezes the four-donor IDW source")
        if hasattr(rain, "auxiliary_deltas"):
            deltas.update(rain.auxiliary_deltas(state, base, predictions["idw"]))
        else:
            share = state["auxiliary_share"]
            scale = state["disagreement_scale"]
            deltas[rain.GATED] = np.where(features["rain_probability"] >= .5, share*diff, 0.)
            deltas[rain.SHRUNK] = share * (scale / (scale + np.abs(diff))) * diff
            if hasattr(rain, "WET_ONLY") and rain.WET_ONLY in predictions:
                deltas[rain.WET_ONLY] = predictions[rain.WET_ONLY] - base

    def delta(key):
        if key in recipes and key not in deltas:
            left, right = recipes[key]["parents"]
            w = recipes[key]["weight"]
            deltas[key] = w*delta(left) + (1.-w)*delta(right)
        return deltas.get(key, 0.)

    out = np.zeros_like(diff)
    for key in set(assignments):
        mask = assignments == key
        out[mask] = np.broadcast_to(delta(key), out.shape)[mask]
    return out


def _idw_audit(confirm, request):
    """A separate, fixed comparator. Never expose its scores to the optimizer."""
    from ecodata.desktop import recipe_trials as rt
    bg, idw, truth = (confirm[key].to_numpy(float) for key in ("background", "idw", "observed"))
    labels = confirm.grid_time.dt.strftime("%Y-%m-%d").to_numpy()
    if len(set(labels)) != 60 or len(labels) != 60:
        raise ValueError("Require 60 distinct confirmation dates")

    def trial(i):
        one = slice(i, i+1)
        return labels[i], *rt.score(idw[one], bg[one], truth[one], "daily_holdout",
                                    retained=bg[one], request=request)

    result = rt.audit(len(labels), "independent_date", trial, paired=True, seed=13)
    audit = result["acceptance_sampling"]
    if audit["inspected"] != len(labels) or {r["unit"] for r in result["sampled_scores"]} != set(labels):
        raise ValueError("IDW control did not inspect the full confirmation panel")
    return dict(status=result["status"], basis=result["basis"], rule=audit["acceptance_rule"],
                reason=result.get("reason", ""), inspected=audit["inspected"], failed=audit["failed"],
                posterior=audit.get("posterior_probability"), risk=audit.get("risk"),
                pooled=audit.get("pooled_rmse"), pooled_increased=bool(audit.get("pooled_error_increased")))


def evaluate(case, work, mode, *, rain_diagnostics=False):
    from ecodata.desktop import paired_regimes as paired
    from ecodata.desktop.station_recommendation import RATIO
    from ecodata.algorithms.paired_station_search import correction_coefficients
    from ecodata.algorithms.dynamic_regime_selection import apply_frozen_policy
    from ecodata.algorithms.group_optimization import materialize
    frame = pd.read_csv(work/(case+".csv"),parse_dates=["grid_time"])
    fit, seal, stop = 60, len(frame)-120, len(frame)-60
    # Last 60 days never enter selection or delivery. Offline readout only.
    front = frame.iloc[:stop]
    future = frame.iloc[stop:]
    variable = "precipitation"
    with TemporaryDirectory(dir=work) as tmp:
        root = Path(tmp)
        for col, name in [("background","application_input.nc"), ("idw","idw.nc")]:
            series = xr.DataArray(front[col].to_numpy(), dims=["time"], coords={"time":front.grid_time.to_numpy()},
                                  attrs=dict(units="mm",physical_variable=variable, temporal_semantics="accumulation"))
            series.to_dataset(name=variable).to_netcdf(root/name, engine="h5netcdf")
        protocol = dict(train_times=list(frame.grid_time[:fit]),test_times=list(frame.grid_time[seal:stop]))
        station = dict(station=case,paired_protocol=protocol,candidate_product=root/"idw.nc",
                       candidate_frozen_before_confirmation=True,best=dict(key="idw",quality=dict(status="PASS")))
        req = dict(variable=variable,unit="mm",nonnegative=True,temporal_semantics="accumulation",
                   reference_basis="local_clock_gauge_holdout", recommendation_isolation=dict(status="RESERVED"),
                   regime_candidates=[dict(correction=RATIO, proposed_groups=[],steps=["ratio"])])
        if rain_diagnostics:
            req["sampling_absolute_tolerance"] = dict(
                unit="mm", value=.05, evidence="GHCN-Daily PRCP encoding, half of 0.1 mm increment")
        report, path = paired.evaluate(front,station,req,root,api_key=None)
        outcome = front.background.to_numpy().copy()
        if path:
            with xr.open_dataset(path) as data:
                if rain_diagnostics:
                    np.testing.assert_array_equal(data.time.values, front.grid_time.to_numpy())
                    if data[variable].attrs.get("units") != "mm":
                        raise ValueError("Unexpected delivered precipitation unit")
                outcome = data[variable].values.copy()
        bg = frame.background.to_numpy()
        ratio = correction_coefficients(frame.iloc[:fit])[1]
        preds = {"original_background": bg,"idw":frame.idw.to_numpy(),RATIO:bg*ratio}
        local = report["group_optimization"]
        clock = pd.DatetimeIndex(frame.grid_time)
        args = (frame, clock, bg)
        features = (paired.observable_features(*args,variable,"mm") if "variable" in
                    inspect.signature(paired.observable_features).parameters
                    else paired.observable_features(*args))
        rain_state = report.get("rain_regime_state")
        if rain_state:
            paired.extend_rain_predictions(rain_state, features, preds)
        materialize(preds,local["recipes"],local["recipes"])
        candidate, assigned = apply_frozen_policy(report["frozen_tree"],features,preds)
        chosen, chosen_keys = (paired.apply_delivery_policy(report, features, preds, clock)
                               if report.get("delivery_policy") else (candidate, assigned))
        before, _ = apply_frozen_policy(report.get("before_freeze_review", report["frozen_tree"]),features,preds)
        uniform = preds[report["global_best_candidate"]]
        panel = report.get("discovery_panel", {})
        review = report.get("freeze_review", {})
        initial = report.get("initial_partition", {})
        if path:
            np.testing.assert_array_equal(outcome, chosen[:stop])
        trial = report.get("trial_artifact")
        if trial:
            assert path is None and report["delivery_review"]["status"] == "TRIAL_AVAILABLE"
            with xr.open_dataset(root/trial) as trial_data:
                assert trial_data.attrs["delivery_status"] == "TRIAL_ONLY"
                np.testing.assert_array_equal(trial_data[variable].values, chosen[:stop])
        gate = report.get("delivery_review", {})
        observed, reference = future.observed.to_numpy(), bg[stop:]
        check = front.observed.to_numpy()[seal:]
        row = dict(case=case, mode=mode, origin=report["rule_origin"], verdict=report["verdict"],
                    rows=report["discovery_fit_rows"], repair=local.get("local_repair",False),
                    risks=len(local.get("repair_comparison",{}).get("risk_groups",[])),
                    product=bool(path), trial=bool(trial), final_gate=gate.get("status"),
                    confirmation_rmse_changes=[float(change["rmse_change"]) for change in
                                               gate.get("confirmation",{}).get("differences",[])],
                    available=report["split_blocks"]["discovery"],
                    initial_split=initial.get("split", bool(local["groups"])),
                    feature=initial.get("feature"), panel=panel.get("method"),
                    repair_decision=local.get("repair_comparison", {}).get("decision"),
                    uniform_risk=review.get("reason")=="uniform_risk",
                    local_vetoes=len(review.get("local_vetoes",[])),
                    frozen=report["frozen_tree"].get("candidate_id") if not report["frozen_tree"].get("condition") else "multiple",
                    uniform=score(observed,reference,uniform[stop:]),
                    before=score(observed,reference,before[stop:]),
                    candidate=score(observed,reference,candidate[stop:]),
                    baseline=score(observed,reference,reference),
                    delivered=score(check,bg[seal:stop],outcome[seal:]),
                    future=score(observed,reference,chosen[stop:] if path else reference))
        if rain_diagnostics:
            batch = report.get("batch_review") or {}
            veto = None if path else gate.get("status") or report["verdict"]
            kind = {"DYNAMIC_VALIDATED": "local", "UNIFORM_VALIDATED": "uniform", "FIXED_VALIDATED": "fixed"}.get(report["verdict"])
            if path and (not kind or not gate.get("recommended")):
                raise ValueError("Unexpected product without a verified delivery decision")
            candidate_delta = _auxiliary_delta(assigned, preds, features, local["recipes"], rain_state)
            exploratory = (np.abs(candidate - bg) > 1.e-6) & (np.abs(candidate_delta) > 1.e-6)
            delta = _auxiliary_delta(chosen_keys, preds, features, local["recipes"], rain_state)
            contributed = (np.abs(chosen - bg) > 1.e-6) & (np.abs(delta) > 1.e-6)
            actual = int(contributed[stop:].sum()) if path else 0
            confirmation_contribution = int(contributed[seal:stop].sum()) if path else 0
            planned = bool(report.get("delivery_policy") or path or trial)
            def counts(keys):
                names, sizes = np.unique(keys, return_counts=True)
                return dict(zip(names.tolist(), sizes.tolist()))
            actual_keys = chosen_keys if path else np.full(len(chosen_keys), "original_background", dtype=object)
            stages = {}
            for phase in ("selection", "confirmation"):
                if phase in gate:
                    step = gate[phase]
                    stages[phase] = dict(
                        stable=step["stable_gain"], aggregate=step["aggregate_gain"],
                        interval=step["uncertainty"].get("upper"),
                        risk=step["local_risk"]["status"],
                        occurrence=gate["precipitation_response"][phase]["passed"],
                        changes=[dict(rmse=d["rmse_change"], mae=d["mae_change"])
                                 for d in step["differences"]])
            row.update(idw=score(observed, reference, preds["idw"][stop:]),
                       idw_confirmation=_idw_audit(front.iloc[seal:stop], req),
                       # Same last-window comparator as check_acceptance_routes.py,
                       # logged only after the actual file has been chosen and checked.
                       idw_last_window_diagnostic=_idw_audit(future, req)["status"],
                       validation_kind=kind, blocked_by=veto, stages=stages,
                       freeze_reason=review.get("reason"),
                       uniform_screen=review.get("uniform_search", {}).get("reason"),
                       pruning_reasons=[p["reason"] for p in report.get("pruned_log", [])],
                       rain_fit_basis=rain_state.get("fit_basis") if rain_state else None,
                       confirmation_auxiliary_days=confirmation_contribution,
                       confirmation_candidates=counts(actual_keys[seal:stop]),
                       confirmation_proposed=counts(chosen_keys[seal:stop]) if planned else {},
                       batch_status=batch.get("status"), batch_reason=batch.get("reason"),
                       batch_risk=batch.get("risk"), rain_fitted=bool(rain_state),
                       netcdf_checked_rows=stop if path else 0,
                       netcdf_contributing_rows=int(contributed[:stop].sum()) if path else 0,
                       future_candidates=counts(actual_keys[stop:]),
                       future_research_candidates=counts(assigned[stop:]),
                       future_proposed=counts(chosen_keys[stop:]) if planned else {},
                       graph_trials_unavailable=report.get("graph_trials_unavailable"),
                       uncovered_groups=[r for r in report.get("daily_delivery", {}).get("confirmation_feature_coverage", [])
                                         if r["action"] == "uncovered_keep_background"],
                       candidate_auxiliary_days=int(exploratory[stop:].sum()),
                       three_way_verdict=report.get("three_way_verdict", report["verdict"]),
                       policy_kind=report.get("delivery_policy", {}).get("kind"),
                       eligible_options=[e["kind"] for e in report.get("daily_delivery", {}).get("candidates", [])
                                         if e["eligible"]],
                       uniform_diagnostics={r["candidate"]:r["reason"]
                                            for r in report.get("development_uniform_review", {}).get("candidates", [])},
                       default_auxiliary_days=actual, default_fusion=bool(path and confirmation_contribution),
                       future_default_kind=kind if path else "background")
        return row


def run(args):
    work = args.work
    work.mkdir(exist_ok=True, parents=True)
    if args.prepare:
        prepare(args.prepare, work)
        return
    if args.mode == "tree":
        from ecodata.desktop import paired_risk
        paired_risk.propose = lambda *a, **kw: None  # controlled tree-only ablation
    if args.panel != "production":
        # Separate processes per arm. Keep identical masks, candidate arrays,
        # ranking, pruning and confirmation; change discovery sampling only.
        from ecodata.algorithms import dynamic_regime_selection as dr
        def comparison(mask, blocks, budget, seed, features, *, paired=False):
            ix = np.flatnonzero(mask)
            if args.panel == "full":
                return ix, ix, ix, "all_discovery"
            n = min(4 * budget.min_leaf_samples, len(ix))
            if args.panel == "random":
                sample = np.random.default_rng(seed).choice(ix, size=n, replace=False)
                return sample, sample, sample, "random"
            from ecodata.algorithms.environment_features import anchors
            ordered, _pilot, _profile, _ = production(mask, blocks, budget, seed, features, paired=False)
            sample = ordered[:n]
            profile = np.union1d(sample, np.asarray(anchors(features, ix, 8), dtype=int))
            return sample, sample, profile, "balanced"
        production = dr.development_panel
        dr.development_panel = comparison
    cases = json.loads((work/"cases.json").read_text())
    result = [evaluate(c,work,args.mode) for c in cases]
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    from collections import Counter
    print(len(result),Counter(r["origin"] for r in result),Counter(r["verdict"] for r in result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--work",required=True,type=Path)
    cli.add_argument("--prepare",type=Path)
    cli.add_argument("--mode",choices=["auto","tree"],default="auto")
    cli.add_argument("--panel",choices=["production","random","balanced","full"],default="production")
    cli.add_argument("--output",type=Path)
    run(cli.parse_args())
