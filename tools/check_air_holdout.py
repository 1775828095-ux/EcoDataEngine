"""Real EPA AirData PM10 holdouts. Fixed support, sealed days and no network."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import xarray as xr

from replay_environment_review import score
from summarize_environment_review import pooled


def prepare(source, *, year=2023, exclude=(), identities=None, allow_empty=False, variable="PM10"):
    if variable == "PM10":
        code, standard, unit = 81102, "PM10 24-hour 2006", "Micrograms/cubic meter (25 C)"
    elif variable == "PM25":
        code, standard, unit = 88101, "PM25 24-hour 2012", "Micrograms/cubic meter (LC)"
    else:
        raise ValueError("Unsupported particulate matter variable")
    cols = ["Parameter Code", "Sample Duration", "Datum", "Pollutant Standard", "Units of Measure",
            "Event Type", "Observation Percent", "Arithmetic Mean", "Date Local", "State Code",
            "County Code", "Site Num", "POC", "Latitude", "Longitude", "Method Name"]
    rows, selected = 0, []
    with pd.read_csv(source, low_memory=False, keep_default_na=False, usecols=cols,
                     chunksize=50000) as reader:
        for raw in reader:
            rows += len(raw)
            selected.append(raw[(raw["Parameter Code"] == code) & raw["Sample Duration"].eq("24-HR BLK AVG")
                           & raw.Datum.eq("WGS84") & raw["Pollutant Standard"].eq(standard)
                           & raw["Units of Measure"].eq(unit)
                           & raw["Event Type"].isin(["None", "Included"])
                           & raw["Observation Percent"].eq(100) & raw["Arithmetic Mean"].ge(0)].copy())
    data = pd.concat(selected, ignore_index=True)
    del selected
    data["date"] = pd.to_datetime(data["Date Local"])
    assert data.date.dt.year.eq(year).all()
    data["site"] = data["State Code"] * 10**7 + data["County Code"] * 10000 + data["Site Num"]
    data = data[~data.duplicated(["site", "POC", "date"], keep=False)]
    by = data.groupby(["site", "POC"], sort=True)
    choices = by[["State Code","Latitude","Longitude"]].first()
    choices["count"] = by.size()
    stable = by[["Latitude","Longitude","Method Name"]].nunique().eq(1).all(axis=1)
    choices = choices[stable & choices["count"].ge(290)]
    picks = choices.sort_values("count", ascending=False, kind="stable").reset_index()
    picks = picks.drop_duplicates("site").drop_duplicates(["Latitude","Longitude"]).sort_values("site")
    if exclude:
        blocked_ids, blocked_coords = zip(*exclude)
        allowed = ~picks.site.isin(blocked_ids) & ~pd.MultiIndex.from_frame(
            picks[["Latitude", "Longitude"]]).isin(blocked_coords)
        picks = picks.loc[allowed]
    table = data.merge(picks[["site","POC"]], on=["site","POC"], validate="m:1").pivot(
        index="date", columns="site", values="Arithmetic Mean").sort_index()

    used, groups = set(), []
    for site, row in picks.set_index("site").iterrows():
        if site in used:
            continue
        free = picks[~picks.site.isin(used) & picks["State Code"].eq(row["State Code"])].set_index("site")
        lat, lon = np.deg2rad(free.Latitude), np.deg2rad(free.Longitude)
        phi, lam = np.deg2rad([row.Latitude, row.Longitude])
        a = np.sin((lat-phi)/2)**2 + np.cos(phi)*np.cos(lat)*np.sin((lon-lam)/2)**2
        km = 12742 * np.arcsin(np.sqrt(a))
        closest = km[km.between(.5, 100)].nsmallest(2)
        if len(closest) != 2:
            continue
        panel = table[[site, *closest.index]].dropna()
        if len(panel) < 250 or panel.iloc[:60,1].sum() <= 0:
            continue
        weights = closest.to_numpy()**-2
        means = panel.iloc[:,1:].to_numpy() @ (weights / weights.sum())
        frame = pd.DataFrame(dict(station=str(len(groups)), grid_time=panel.index, latitude=row.Latitude,
                                  longitude=row.Longitude, background=panel.iloc[:,1].to_numpy(),
                                  observed=panel.iloc[:,0].to_numpy(), idw=means,
                                  disagreement=np.abs(panel.iloc[:, 1].to_numpy()-panel.iloc[:, 2].to_numpy())))
        frame.attrs["sites"] = [(int(i), (float(free.at[i, "Latitude"]), float(free.at[i, "Longitude"])))
                                for i in panel.columns]
        frame.attrs["pollutant"] = variable
        groups.append((frame, row["State Code"], float(closest.max())))
        used.update(panel.columns)
    # Take a single group per state before taking a second one.
    sequence = Counter()
    indexed = []
    for frame, state, radius in groups:
        indexed.append((sequence[state], state, frame, radius))
        sequence[state] += 1
    selected = sorted(indexed, key=lambda item: item[:2])[:16]
    if not selected and allow_empty and exclude:
        return [], dict(raw=rows, filtered=len(data), eligible_sites=len(picks), targets=0,
                        states=0, donors=0, max_radius_km=None, paired_days=0)
    assert selected and (exclude or len(selected) == 16) and len(used) == 3 * len(groups)
    if identities is not None:
        identities.extend(item for _, _, f, _ in selected for item in f.attrs["sites"])
    return [f for _, _, f, _ in selected], dict(
        raw=rows, filtered=len(data), eligible_sites=len(picks), targets=len(selected),
        states=len({s for _, s, _, _ in selected}), donors=len(selected) * 2,
        max_radius_km=round(max(r for _, _, _, r in selected), 3),
        paired_days=sum(len(f) for _, _, f, _ in selected))


def evaluate(frame, *, difference=False, trace=None, site_table=None, replay_trace=None):
    from ecodata.algorithms.dynamic_regime_selection import apply_frozen_policy
    from ecodata.algorithms.group_optimization import materialize
    from ecodata.algorithms.paired_station_search import correction_coefficients
    from ecodata.desktop.station_recommendation import RATIO
    from ecodata.desktop import paired_regimes as paired

    variable, unit = frame.attrs.get("pollutant", "PM10"), "ug/m3"
    if site_table is not None:
        from downstream.epa_day_support import add_bounds
        frame = add_bounds(frame, site_table)
    train = frame.iloc[:60]
    front = frame.iloc[:-60]
    held = front.iloc[-60:]
    assert train.grid_time.max() < held.grid_time.min() < frame.grid_time.iloc[-60]
    assert np.isfinite(frame[["observed","idw","background"]]).all().all()
    assert (frame[["observed","idw","background"]] >= 0).all().all()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for column, path in [("background", "application_input.nc"), ("idw", "idw.nc")]:
            series = xr.DataArray(front[column].to_numpy(), dims=["time"],
                                  coords={"time": front.grid_time.to_numpy()},
                                  attrs=dict(units=unit, physical_variable=variable, temporal_semantics="mean"))
            dataset = series.to_dataset(name=variable)
            if site_table is not None:
                dataset["time_bounds"] = (("time", "bounds"), front[["interval_start", "interval_end"]].to_numpy())
                dataset.time.attrs["bounds"] = "time_bounds"
                dataset.time.encoding["units"] = f"days since {front.grid_time.iloc[0]:%Y-%m-%d}"
                dataset.attrs.update(time_basis="EPA local standard time",
                                     gmt_offset_hours=frame.attrs["epa_gmt_offset_hours"])
            dataset.to_netcdf(root / path, engine="h5netcdf")
        protocol = dict(train_times=list(train.grid_time), test_times=list(held.grid_time))
        if site_table is not None:
            protocol.update(intervals_verified=True, temporal_semantics="mean")
        station = dict(station=frame.station.iloc[0], paired_protocol=protocol,
                       candidate_product=root / "idw.nc", candidate_frozen_before_confirmation=True,
                       best=dict(key="idw", quality=dict(status="PASS")))
        request = dict(variable=variable, unit=unit, nonnegative=True, temporal_semantics="mean",
                       reference_basis="EPA_local_date_24h_mean_holdout",
                       recommendation_isolation=dict(status="RESERVED"),
                       regime_candidates=[dict(correction=RATIO, proposed_groups=[], steps=["ratio"])])
        if variable == "PM25":
            # Only the retrospective study driver opts into the experimental rule.
            import os
            study = os.environ.get("ECODATA_PM25_STUDY_POLICY", "repeatable")
            if study != "stable":
                request["pm25_local_policy"] = study
        if difference:
            request["pollutant_candidate_contrast"] = True
        report, product = paired.evaluate(front, station, request, root, api_key=None)
        bg = frame.background.to_numpy()
        ratio = correction_coefficients(train)[1]
        preds = {"original_background": bg, "idw": frame.idw.to_numpy(), RATIO: bg * ratio}
        if site_table is not None:
            from ecodata.algorithms.paired_station_search import predict_partition
            from ecodata.algorithms.registered_graph import graph_signature
            if report.get("graph_trials_unavailable"):
                raise ValueError(report["graph_trials_unavailable"])
            query = frame[["station", "grid_time", "background", "latitude", "longitude",
                           "interval_start", "interval_end", "temporal_semantics"]].copy()
            query = query.iloc[len(train):].reset_index(drop=True)
            from ecodata.core.exceptions import ValidationError
            # Distribution-dependent transforms must see exactly the same
            # application block at replay. Later inputs belong to another call.
            def predict(graph, block, support):
                index = pd.MultiIndex.from_frame(block[["station", "grid_time"]])
                values = predict_partition(graph, train, block.reset_index(drop=True), variable,
                                           unit, temporal_semantics="mean", nonnegative=True)
                routes = values.attrs.get("execution_routes", [])
                if not routes or routes != support["routes"]:
                    raise ValueError("Replay changed the resolved station graph")
                return values.reindex(index).to_numpy(float)
            future_rejected = set()
            # A replay starts from the serialized plan, not live fit objects.
            graphs, evidence = json.loads(json.dumps(
                [report["candidate_graphs"], report["graph_support"]], allow_nan=False))
            for key, graph in graphs.items():
                support = evidence[key]
                if (graph_signature(graph) != key or support["added_pairs"]
                        or support["training_pairs"] != len(train)
                        or support["fit_background_rows"] != len(train)
                        or support["application_rows"] != len(query) - 60):
                    raise ValueError("Unexpected graph or supplemental history")
                earlier = predict(graph, query.iloc[:-60], support)
                try:
                    later = predict(graph, query.iloc[-60:], support)
                except ValidationError as exc:
                    blocks = {c["id"] for c in (exc.report or {}).get("checks", [])
                              if c["status"] == "BLOCK"}
                    if blocks != {"output.nonnegative"}:
                        raise
                    # Do not discard a whole station because an unused graph
                    # failed. Below, explicitly reject any use of this placeholder.
                    future_rejected.add(key)
                    later = bg[-60:]
                preds[key] = np.r_[bg[:len(train)], earlier, later]
                if not np.isfinite(preds[key]).all() or (preds[key] < 0).any():
                    raise ValueError("Invalid graph replay on the frozen cohort")
        raw_predictors = dict(preds)
        local = report["group_optimization"]
        if report.get("pm25_state"):
            from ecodata.algorithms.pm25_local import extend
            extend(report["pm25_state"], preds)
        materialize(preds, local["recipes"], local["recipes"])
        features = paired.observable_features(frame.drop(columns="observed"), pd.DatetimeIndex(frame.grid_time),
                                              bg, variable, unit)
        if report.get("pm25_state"):
            from ecodata.algorithms.pm25_local import add_features
            add_features(report["pm25_state"], features, preds)
        if difference:
            features["abs_diff"] = np.abs(preds["idw"] - bg)
            assert report["pollutant_candidate_contrast"]["feature"] == "abs_diff"
        assert "pollutant_level" in features
        candidate, assignments = apply_frozen_policy(report["frozen_tree"], features, preds)
        state = report.get("pm25_state") or {}
        if state.get("calibration_version") == 2 or state.get("local_specialists"):
            # Also exercise the public replay path with only source values
            # and a sorted JSON round trip. No held-out measurements are passed.
            frozen = {k: report[k] for k in ("pm25_state", "frozen_tree",
                      "pollutant_candidate_contrast") if k in report}
            frozen["group_optimization"] = {"recipes": local["recipes"]}
            clock = pd.DatetimeIndex(frame.grid_time)
            inputs = features.drop(columns=["pm25_source_delta", "pm25_source_gap", "abs_diff"], errors="ignore")
            policy = json.loads(json.dumps(frozen, sort_keys=True))
            blocks = (slice(None, -60), slice(-60, None)) if site_table is not None else (slice(None),)
            for block in blocks:
                replay, routes = paired.apply_delivery_policy(
                    policy, inputs.iloc[block].reset_index(drop=True),
                    {k: v[block] for k, v in raw_predictors.items()}, clock[block])
                np.testing.assert_array_equal(replay, candidate[block])
                np.testing.assert_array_equal(routes, assignments[block])
        uniform_available = True
        if site_table is not None:
            review = report["three_way_confirmation"]
            required = set(assignments[-60:])
            # The fixed comparator is evaluated independently of the product.
            # If it is invalid in the future, publish no future score for it.
            uniform_available = report["global_best_candidate"] not in future_rejected
            recipes = local["recipes"]
            while True:
                parents = {p for k in required if k in recipes for p in recipes[k]["parents"]}
                if parents <= required:
                    break
                required.update(parents)
            from ecodata.algorithms.pm25_local import PREFIX
            required.update(state.get(k) for k in ("contrast_source", "live", "verified_idw_source",
                                                   "spatial_source") if state.get(k))
            required.add((report.get("pollutant_candidate_contrast") or {}).get("candidate", ""))
            if future_rejected & {key.removeprefix(PREFIX) for key in required}:
                raise ValueError("Selected graph failed future nonnegative check")
            evidence_rejected = len(future_rejected) - int(not uniform_available)
            for name, values in (("dynamic_regime", candidate), ("global_best", preds[report["global_best_candidate"]])):
                actual = np.sqrt(np.mean((values[-120:-60] - held.observed.to_numpy())**2))
                np.testing.assert_allclose(actual, review[name]["RMSE"], rtol=0, atol=1e-10)
        trial = report.get("trial_artifact")
        deployed = bg[:-60]
        if trial or product:
            assert not (trial and product)
            with xr.open_dataset(product or root / trial) as artifact:
                np.testing.assert_array_equal(artifact.time.values, front.grid_time.to_numpy())
                if site_table is not None:
                    if (artifact.time.attrs.get("bounds") != "time_bounds"
                            or artifact.attrs.get("time_basis") != "EPA local standard time"
                            or artifact.attrs.get("gmt_offset_hours") != frame.attrs["epa_gmt_offset_hours"]):
                        raise ValueError("Changed EPA local time metadata")
                    np.testing.assert_array_equal(artifact.time_bounds.values,
                                                  front[["interval_start", "interval_end"]].to_numpy())
                np.testing.assert_allclose(artifact[variable].values, candidate[:-60])
                if trial:
                    assert artifact.attrs["delivery_status"] == "TRIAL_ONLY"
                else:
                    deployed = artifact[variable].values.copy()
        observed = frame.observed.to_numpy()
        def future(values):
            return score(observed[-60:], bg[-60:], values[-60:])
        # Post hoc audit only. Preserve each site's full future reference scale;
        # recomputing it within strata would change the event counts.
        uniform = preds[report["global_best_candidate"]]
        high = frame.disagreement.to_numpy()[-60:] > train.disagreement.quantile(.75)
        err = np.abs(observed[-60:] - bg[-60:])
        evidence = {"unused_future_rejected": evidence_rejected} if site_table is not None else {}
        if uniform_available:
            excess = np.abs(observed[-60:] - uniform[-60:]) - err
            severe = excess > .2 * np.maximum(err, np.sqrt(np.mean(err**2)))
            assert int(severe.sum()) == future(uniform)["severe"]
            high_severe = int((high & severe).sum())
        else:
            evidence["control_unavailable"] = "output.nonnegative"
            high_severe = None
        if variable == "PM25":
            audit = report.get("batch_review", {})
            root_choice = report.get("frozen_uniform_candidate")
            routing = report.get("uniform_routing") or {}
            evidence.update(grouping_started=routing.get("launch_groups"),
                            routing_reason=routing.get("reason"),
                            partition=report["initial_partition"]["origin"])
            evidence.update(root_sent=root_choice or "", audit_status=audit.get("status", ""),
                            audit_reason=audit.get("reason", ""),
                            audit_count=audit.get("inspected", 0),
                            root_gain=bool(report["freeze_review"].get("verified_root")))
        if replay_trace is not None:
            # Keep the artifact alive for an independent policy replay. These
            # are raw source values, before guarded transforms and blends.
            replay_trace(frame, report, product, station, root, raw_predictors=raw_predictors)
        if trace is not None:
            # Post-selection diagnostics only. Never pass the future observations to the optimiser.
            trace(frame.iloc[-60:], candidate[-60:], assignments[-60:], report["frozen_tree"], bool(product))
        return dict(**evidence, pruning="|".join(item["reason"] for item in report["pruned_log"]),
                    local_actions="|".join(item["reason"] for item in local["groups"]),
                    frozen=report["frozen_tree"].get("candidate_id"),
                    veto_count=len(report["freeze_review"].get("local_vetoes", [])),
                    high_days=int(high.sum()), high_severe=high_severe,
                    fit_rows=int(report["discovery_fit_rows"]),
                    initial_feature=report["initial_partition"]["feature"],
                    change_gate=report.get("group_delivery_status", "not_released"),
                    origin=report["rule_origin"], verdict=report["verdict"], repaired=local["local_repair"],
                    trial=bool(trial), product=bool(product),
                    base=future(bg), idw=future(preds["idw"]), candidate=future(candidate),
                    uniform=future(uniform) if uniform_available else None,
                    confirmation=score(observed[-120:-60], bg[-120:-60], deployed[-60:]),
                    default_rule=future(candidate if product else bg))


def run(source):
    from ecodata.desktop import paired_risk
    frames, manifest = prepare(source)
    print(manifest, flush=True)
    with source.open("rb") as stream:
        manifest["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(manifest=manifest)
    original = paired_risk.propose
    try:
        for mode in ("auto", "tree"):
            if mode == "tree":
                paired_risk.propose = lambda *a, **kw: None
            rows = [evaluate(frame) for frame in frames]
            if mode == "tree":
                assert all(r["origin"] == "local_observable_tree" for r in rows)
            result[mode] = dict(origins=Counter(r["origin"] for r in rows),
                                decisions=Counter(r["verdict"] for r in rows),
                                repairs=sum(r["repaired"] for r in rows),
                                trial_files=sum(r["trial"] for r in rows),
                                products=sum(r["product"] for r in rows))
            for key in ("base", "idw", "uniform", "candidate", "confirmation", "default_rule"):
                result[mode][key] = pooled(rows, key)
            result[mode]["high_disagreement"] = dict(
                days=sum(r["high_days"] for r in rows), uniform_severe=sum(r["high_severe"] for r in rows))
            print(mode, result[mode], flush=True)
    finally:
        paired_risk.propose = original
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.write_text(json.dumps(run(args.source), indent=2, allow_nan=False) + "\n", encoding="utf8")
