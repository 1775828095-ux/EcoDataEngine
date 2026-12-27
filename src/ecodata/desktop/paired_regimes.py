"""Dispatch a frozen block-validated policy on the paired desktop output support."""

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms.dynamic_regime_selection import apply_frozen_policy
from ecodata.algorithms.platform_search import BlockedSearchValidation
from ecodata.evaluation.blocked_confirmation import apply_recommendation_isolation, review
from .recommendations import recommend_regime_plan


def observable_features(rows, clock, background, variable=None, unit=None):
    from ecodata.algorithms.environment_features import station_signals
    features = pd.DataFrame(dict(background=np.asarray(background), month=clock.month, hour=clock.hour))
    for coordinate in ('latitude', 'longitude'):
        if coordinate in rows:
            values = rows[coordinate].to_numpy(dtype=float)
            if np.isfinite(values).all():
                features[coordinate] = values
    for name, signal in station_signals(rows, clock, background, variable, unit).items():
        features[name] = signal
    return features


def extend_rain_predictions(state, features, predictions):
    """Rebuild the exact training-only rain inputs before evaluating any nested blends."""
    from ecodata.algorithms import rain_regimes
    columns, extra = rain_regimes.apply(
        state, predictions["original_background"], predictions[state["source_id"]])
    if predictions.keys() & extra.keys() or set(features.columns) & columns.keys():
        raise ValueError("Rain predictor name collision")
    for name, values in columns.items():
        features[name] = values
    predictions.update(extra)


def _pm_replay_inputs(report, features, predictions, clock):
    """Rebuild from raw predictors without mutating the caller's replay panel."""
    from ecodata.algorithms import pm25_local
    from ecodata.algorithms.group_optimization import materialize

    state = report["pm25_state"]
    parents = state["parents"]
    expected = {pm25_local.PREFIX + key for key in parents}
    expected.update(pm25_local.PREFIX + key for key in state.get("repair_sources", {}))
    if state.get("spatial_source"):
        expected.add(pm25_local.SPATIAL_CLIP)
    present = {key for key in predictions if key.startswith(pm25_local.PREFIX)}
    if present and present != expected:
        raise ValueError("Incomplete or unexpected protected PM2.5 predictions")
    base = pm25_local.BASE
    recipes = report.get("group_optimization", {}).get("recipes", {})
    if expected & recipes.keys() or set([base, *parents]) & recipes.keys():
        raise ValueError("Ambiguous PM2.5 blend identifier")
    raw = {key: value for key, value in predictions.items() if key not in present and key not in recipes}
    if len(clock) != len(features) or not {base, *parents}.issubset(raw):
        raise ValueError("Missing or misaligned PM2.5 replay inputs")
    if np.shape(raw[base]) != (len(features),) or (
            "background" in features and not np.array_equal(features["background"], raw[base])):
        raise ValueError("Misaligned PM2.5 background")
    restored = features.copy(deep=False)
    try:
        pm25_local.extend(state, raw)
        pm25_local.add_features(state, restored, raw)
        contrast = report.get("pollutant_candidate_contrast")
        if contrast:
            restored["abs_diff"] = np.abs(np.asarray(raw[contrast["candidate"]], float) - raw[base])
    except KeyError as exc:
        raise ValueError("Missing PM2.5 prediction or calibration field") from exc
    for name in ("pm25_source_delta", "abs_diff"):
        if name in features and not np.array_equal(restored[name], features[name]):
            raise ValueError(f"Inconsistent PM2.5 replay feature: {name}")
    # JSON key order is not the dependency order of nested blends.
    pending = set(recipes)
    while pending:
        ready = [k for k in pending if set(recipes[k]["parents"]).issubset(raw)]
        if not ready:
            raise ValueError("Unresolved PM2.5 blend parents")
        materialize(raw, recipes, ready)
        pending.difference_update(ready)
    for key in present | (recipes.keys() & predictions.keys()):
        if not np.array_equal(raw[key], predictions[key]):
            raise ValueError(f"Inconsistent PM2.5 replay prediction: {key}")
    return restored, raw


def apply_delivery_policy(report, features, predictions, clock):
    """Replay the rule chosen before confirmation, including calendar fallback."""
    if report.get("delivery_policy"):
        from ecodata.algorithms.rain_delivery import assign_policy
        return assign_policy(report["delivery_policy"], features, predictions, clock.quarter)
    if report.get("pm25_state"):
        features, predictions = _pm_replay_inputs(report, features, predictions, clock)
    return apply_frozen_policy(report["frozen_tree"], features, predictions)


def _frozen_pm_role(directory, candidate, cid, protocol):
    """Inspect the pre-confirmation candidate, never a fallback delivery graph."""
    import json
    from pathlib import Path
    from ecodata.algorithms.pm25_local import frozen_role
    search = directory / "search"
    if protocol.get("observation_update") or Path(candidate) != search / "product.nc":
        return None
    try:
        freeze = json.loads((search / "selection_freeze.json").read_text(encoding="utf8"))
        return frozen_role(cid, freeze)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _paired_idw_support(rows, clock, background, estimate):
    """Require a frozen same-date two-donor series, not just a graph name."""
    try:
        sites = rows.attrs["sites"]
        if (len(sites) != 3 or len({str(site) for site, _ in sites}) != 3
                or len({tuple(point) for _, point in sites}) != 3):
            return False
        colocated = rows.set_index("grid_time").loc[clock]
        if (not np.array_equal(colocated.idw, estimate)
                or not np.array_equal(colocated.background, background)):
            return False
        # The nearer donor is the raw comparator. Check the second donor's
        # contribution by distance and disagreement without reading target labels.
        lat, lon = np.deg2rad(np.asarray([point for _, point in sites], float)).T
        h = (np.sin((lat[1:] - lat[0])/2)**2 + np.cos(lat[0]) * np.cos(lat[1:])
             * np.sin((lon[1:] - lon[0])/2)**2)
        if not np.all((h > 0) & (h <= 1)):
            return False
        squared = np.arcsin(np.sqrt(h))**2
        return np.allclose(np.abs(estimate - background),
                           colocated.disagreement.to_numpy(float) * squared[0] / squared.sum(),
                           rtol=1.e-8, atol=1.e-10)
    except (KeyError, AttributeError, TypeError, ValueError):
        return False


def evaluate(frame, station, request, directory, *, api_key, progress=None, history=None):
    protocol = station["paired_protocol"]
    variable = request["variable"]
    if request.get("temporal_semantics", "instantaneous") not in ("instantaneous", "accumulation", "mean"):
        raise ValueError("Undefined time support")
    isolation = request.get("recommendation_isolation")
    if isolation and isolation.get("status") != "RESERVED":
        raise ValueError("Recommendation and confirmation lack an independent reserve")
    candidate = station.get("candidate_product")
    if not candidate or not station.get("candidate_frozen_before_confirmation"):
        raise ValueError("No candidate frozen on development data")
    if not station.get("best") or station["best"]["quality"]["status"] != "PASS":
        raise ValueError("Candidate has no passed numerical quality check")
    with xr.open_dataset(directory / "application_input.nc") as source, xr.open_dataset(candidate) as other:
        a, b = xr.align(source[variable], other[variable], join="exact")
        if (a.dims != b.dims or a.size != a.sizes["time"] or a.attrs["units"] != b.attrs["units"]
                or a.attrs["units"] != request["unit"]):
            raise ValueError("Candidate differs from point-series contract")
        base = source.load()
        bg, pred = a.values.reshape(-1).copy(), b.values.reshape(-1).copy()
    clock = pd.DatetimeIndex(base.time.values)
    rows = frame.loc[frame.station.astype(str) == str(station["station"])].copy()
    rows["grid_time"] = pd.to_datetime(rows.grid_time)
    obs = rows.set_index("grid_time").observed.reindex(clock).to_numpy(float)
    days = clock.strftime("%Y-%m-%d").to_numpy()
    sealed = clock.isin(pd.to_datetime(protocol["test_times"]))
    if len(np.unique(days[~sealed])) < 4 or len(np.unique(days[sealed])) < 2:
        raise ValueError("Too few independent dates for discovery, pruning and confirmation")
    if set(days[~sealed]) & set(days[sealed]):
        # The frozen cut may bisect a day. Retire the entire day from inference.
        eligible = ~np.isin(days, list(set(days[~sealed]) & set(days[sealed])))
    else:
        eligible = np.ones(len(clock), dtype=bool)
    features = observable_features(rows.set_index('grid_time').reindex(clock), clock, bg, variable, request['unit'])
    # Optional prospective diagnostic. Derive it from the two aligned, frozen
    # predictors only. Never trust a precomputed column from an observation table.
    contrast = request.get("pollutant_candidate_contrast") is True and "pollutant_level" in features
    if contrast:
        features["abs_diff"] = np.abs(pred.astype(float) - bg.astype(float))
        if not np.isfinite(features["abs_diff"]).all():
            raise ValueError("Nonfinite frozen predictor contrast")
    cid = str(station["best"]["key"])
    predictions = {"original_background": bg, cid: pred}
    if cid == "original_background" or np.array_equal(bg, pred):
        predictions = {"original_background": bg}
    rejected = {}
    training = rows[rows.grid_time.isin(pd.to_datetime(protocol["train_times"]))]
    from ecodata.algorithms.paired_station_search import correction_coefficients
    from .station_recommendation import RATIO
    from .station_grid import BIAS
    training_days = pd.DatetimeIndex(training.grid_time).normalize()
    if training_days.intersection(clock[sealed].normalize()).size:
        raise ValueError("拟合日期与封存日期重叠")
    eligible &= ~clock.normalize().isin(training_days)
    eligible &= np.isfinite(obs)
    offset, ratio = correction_coefficients(training)
    original_choices = request.get("regime_candidates", ())
    descriptions = {"original_background":"Unmodified model background",cid:station["best"].get("steps",cid)}
    for option in original_choices:
        correction = option.get("correction")
        if correction == BIAS:
            vals = bg + offset
        elif correction == RATIO and np.isfinite(ratio) and ratio >= 0 and (bg >= 0).all() and (training.observed >= 0).all() and (training.background >= 0).all():
            vals = bg * ratio
        else:
            continue
        if request.get("nonnegative") and np.any(vals < 0):
            rejected[correction] = "negative output"
            continue
        if not any(np.array_equal(vals, v) for v in predictions.values()):
            predictions[correction] = vals
            descriptions[correction] = dict(groups=option["proposed_groups"],steps=option["steps"])
    options = [*request.get("recommended_graphs", ()), *(o for o in original_choices if o.get("graph"))]
    from ecodata.algorithms.environment_features import is_particulate
    from ecodata.algorithms import pm25_local
    pm_state = None
    pm_roles = {}
    if (is_particulate(variable) and "pollutant_level" in features and cid != pm25_local.BASE
            and cid in predictions and np.isfinite([bg,pred]).all() and np.min([bg,pred]) >= 0
            and training_days.size and not training_days.hasnans
            and training_days.max() < clock[eligible].normalize().min()):
        # Cross-season review did not establish a deployment benefit.
        # Studies opt in before fitting. Do not choose a version from final scores.
        policy = request.get("pm25_local_policy", "stable")
        pm_state = pm25_local.fit(training.background, training.observed, training_days, policy=policy)
        if pm_state is not None and policy != "stable":
            pm_roles[cid] = ("idw" if cid == "idw" else
                             _frozen_pm_role(directory, candidate, cid, protocol))
            if RATIO in predictions and cid != RATIO:
                pm_roles[RATIO] = RATIO
    candidate_graphs, graph_support = {}, {}
    from ecodata.algorithms.paired_station_search import infer_nonnegative, predict_partition, station_training_minimum
    from ecodata.algorithms.registered_graph import graph_signature
    from ecodata.core.exceptions import EcoDataError
    from .group_graph_trials import GraphTrials, station_seeds
    from .station_recommendation import fit_graph_history
    from types import SimpleNamespace
    semantics = request.get("temporal_semantics", "instantaneous")
    positive = infer_nonnegative(variable, unit=request["unit"], explicit=request.get("nonnegative"))
    trials = None
    trial_unavailable = None
    if semantics != "instantaneous" and not (
            protocol.get("intervals_verified") and protocol.get("temporal_semantics") == semantics
            and {"interval_start", "interval_end"} <= set(rows)):
        trial_unavailable = "Grouped interval predictions require verified matching time support"
        if options:
            raise ValueError(trial_unavailable)
    elif not clock.isin(rows.grid_time).all():
        trial_unavailable = "Station graph input is missing application times"
        if options:
            raise ValueError(trial_unavailable)
    else:
        columns = ["station", "grid_time", "background"] + [c for c in ("latitude", "longitude", "lat", "lon", "unit") if c in rows]
        if semantics != "instantaneous":
            columns.extend(["interval_start", "interval_end"])
            if "temporal_semantics" in rows:
                columns.append("temporal_semantics")
        query = rows.set_index("grid_time").loc[clock].rename_axis("grid_time").reset_index()[columns]
        keys = pd.MultiIndex.from_frame(query[["station", "grid_time"]])
        seeds = list(station_seeds(positive))
        def execute(key, graph):
            guarded_key = None
            if pm_state is not None and "parents" in pm_state:
                guarded_key, key = key, key.removeprefix(pm25_local.PREFIX)
                if guarded_key != pm25_local.PREFIX + graph_signature(graph):
                    raise ValueError("Particulate graph identity mismatch")
            option = dict(graph=graph, time_matching=request.get("time_matching"))
            fit = fit_graph_history(SimpleNamespace(fitting_history=history or {}), training,
                                    dict(request, recommended_graphs=[option], recommended_recipes=[]),
                                    option, query, station_training_minimum)
            added = fit.loc[~fit.grid_time.isin(training.grid_time)]
            if not added.empty and (added.grid_time >= clock[eligible].min()).any():
                raise ValueError("Supplemental history overlaps scoring dates")
            if pd.DatetimeIndex(fit.grid_time).normalize().intersection(clock[eligible].normalize()).size:
                raise ValueError("Training overlaps validation or confirmation dates")
            series = predict_partition(graph, fit, query, variable, request["unit"],
                                       temporal_semantics=semantics, nonnegative=positive)
            values = series.reindex(keys).to_numpy(float)
            if not np.isfinite(values).all() or (positive and np.any(values < 0)):
                raise ValueError("Incomplete or physically invalid station graph output")
            if key in predictions and not np.array_equal(predictions[key], values):
                raise ValueError("Graph identity collision with frozen output")
            candidate_graphs[key] = graph
            predictions[key] = values
            descriptions[key] = [n["algorithm"] for n in graph["nodes"]]
            graph_support[key] = dict(training_pairs=len(fit), added_pairs=len(added),
                                      routes=series.attrs.get("execution_routes", []))
            if pm_state is not None and pm_state.get("calibration_version") == 2:
                pm_roles[key] = pm25_local.registered_role(key, graph, graph_support[key]["routes"])
            if guarded_key is not None:
                if pm_roles.get(key) == RATIO and key not in pm_state["historical_ratios"]:
                    pm_state["historical_ratios"].append(key)
                bounded = pm25_local.guarded(pm_state, key, predictions)
                predictions[guarded_key] = bounded
                if key not in pm_state["parents"]:
                    pm_state["parents"].append(key)
                return bounded[eligible], dict(graph_support[key], postprocess=pm25_local.METHOD, source=key)
            return values[eligible], graph_support[key]

        for option in options:
            graph = option["graph"]
            key = graph_signature(graph)
            if key in predictions or key in rejected:
                continue
            try:
                execute(key, graph)
            except (ValueError, KeyError, ImportError, RuntimeError, EcoDataError) as exc:
                rejected[key] = str(exc)
        trials = GraphTrials(variable, request["unit"], 1, execute, [*candidate_graphs.values(), *seeds],
                            positive=positive, api_key=api_key, progress=progress,
                            context=dict(temporal_semantics=semantics, role="station_background",
                                         training_pairs=len(training)))
    from ecodata.algorithms.precipitation_response import amount, enforce_response
    rain_state = rain_policy = None
    if (amount(variable, request.get("temporal_semantics")) and request["unit"] == "mm"
            and len(np.unique(days)) == len(clock)):
        from .recipe_trials import _absolute_margin
        from ecodata.algorithms import rain_regimes
        rain_policy = dict(absolute=_absolute_margin(request, "mm"))
        if (cid != "original_background" and cid in predictions
                and np.isfinite([bg, pred]).all() and np.all(bg >= 0) and np.all(pred >= 0)):
            train = clock.isin(training.grid_time)
            if train.any():
                rain_state = rain_regimes.fit(bg[train], pred[train], obs[train], source_id=cid)
            else:
                # Desktop station applications contain only post-training rows.
                # No synthetic historical second source or reuse of selection labels.
                rain_state = rain_regimes.fit_primary(
                    training.background.to_numpy(float), training.observed.to_numpy(float), source_id=cid)
            if rain_state is not None:
                extend_rain_predictions(rain_state, features, predictions)
                descriptions[rain_regimes.GATED] = "训练期干湿概率门控降水融合"
                descriptions[rain_regimes.SHRUNK] = "按两源降水分歧稳健收缩融合"
                descriptions[rain_regimes.WET_ONLY] = "两源均有降水时稳健融合"
    if len(predictions) < 2 and trials is None:
        raise ValueError("No distinct complete frozen candidates on this cohort")
    scored = {k: v[eligible] for k, v in predictions.items()}
    controls = None
    repair_sources = {}
    if pm_state is not None:
        if any(np.any(v < 0) or not np.isfinite(v).all() for v in predictions.values()):
            pm_state = None
        else:
            # Raw comparators remain unchanged, including the fixed strata.
            controls = scored
            pm_state["parents"] = [key for key in scored if key != pm25_local.BASE]
            if pm_state.get("calibration_version") == 2:
                # Any aligned frozen estimate may define a routing feature. Only a
                # known contemporaneous source can corroborate a historical change.
                pm_state["historical_ratios"] = [key for key in pm_state["parents"] if pm_roles.get(key) == RATIO]
                for key in pm_state["parents"]:
                    if pm_roles.get(key) == "idw" and _paired_idw_support(rows, clock, bg, predictions[key]):
                        pm_state["live"] = key
                        break
                if pm_state.get("live") != cid:
                    pm_state["contrast_source"] = cid
            params = pm25_local.fit_repair_sources(training.background, training.observed, offset)
            pm_state["repair_sources"] = {k: v for k, v in params.items() if k not in pm_state["parents"]}
            if str(variable).strip().casefold() == "pm10":
                from .paired_risk import PEAK_LIMIT
                pm_state["spatial_source"] = cid
                errors = np.abs(training.background - training.observed)
                typical = float(np.median(errors) or np.mean(errors))
                daily = errors.groupby(training_days).mean().sort_index()
                # Fit the cap on the quietest seven training dates in sequence.
                quiet = float(daily.rolling(7).mean().min())
                pm_state["spatial_cap"] = .5 * PEAK_LIMIT * typical
                pm_state["correction_cap"] = PEAK_LIMIT * min(typical, quiet or .5 * typical)
            pm25_local.extend(pm_state, predictions)
            pm25_local.add_features(pm_state, features, predictions)
            if "spatial_source" in pm_state:
                clipped = pm25_local.SPATIAL_CLIP
                repair_sources[clipped] = predictions[clipped][eligible]
            for source in pm_state["repair_sources"]:
                key = pm25_local.PREFIX + source
                repair_sources[key] = predictions[key][eligible]
            if trials is not None:
                trials.result_prefix = pm25_local.PREFIX

                def include_controls(extra):
                    # Global discovery retries only. Leaf trials stay local.
                    for guarded_key in extra:
                        source = guarded_key.removeprefix(pm25_local.PREFIX)
                        controls[source] = predictions[source][eligible]

                trials.include_controls = include_controls
            scored = {pm25_local.BASE: bg[eligible]}
            for key in pm_state["parents"]:
                guarded = pm25_local.PREFIX + key
                descriptions[guarded] = ["颗粒物稳健局部订正", descriptions[key]]
                scored[guarded] = predictions[guarded][eligible]
    report = recommend_regime_plan(
        features.loc[eligible].reset_index(drop=True), scored, obs[eligible], days[eligible],
        confirmation_mask=sealed[eligible], fixed_strata=np.asarray(clock.quarter)[eligible],
        variable=variable, task_id="paired_fusion", task_goal="按站点逐时或逐日估计同变量，比较冻结组合与原背景",
        candidate_descriptions={k:descriptions[k] for k in scored},
        station_controls=controls, station_repairs=repair_sources,
        initial_classification=request.get("initial_classification"),
        rain_local_search=rain_policy, rain_state=rain_state, graph_trials=trials,
        allow_verified_root=(not (station.get("post_mutation_acceptance") or {}).get("recommended")
                             and (not station.get("product") or station.get("delivery_status") == "BASELINE_RETAINED")),
        sampling_absolute_tolerance=request.get("sampling_absolute_tolerance"),
        baseline_id="original_background", review_unit=request["unit"], refine_groups=True, api_key=api_key, progress=progress)
    if pm_state is not None:
        report["pm25_state"] = pm_state
    if rain_state is not None:
        report["rain_regime_state"] = rain_state
    if contrast:
        report["pollutant_candidate_contrast"] = {"feature": "abs_diff", "candidate": cid}
    report["candidate_graph_key"] = cid
    report["candidate_steps"] = station["best"].get("steps") or [
        node["operation"] for node in station["best"].get("trace", ()) if node.get("operation") != "source"
        and node.get("operation") and not node["operation"].startswith("resource.")]
    report["candidate_graphs"] = candidate_graphs
    report["graph_support"] = graph_support
    if trial_unavailable:
        report["graph_trials_unavailable"] = trial_unavailable
    report["excluded_graphs"] = rejected
    report["reference_basis"] = request.get("reference_basis", "held_out_station_measurements")
    report["deployment_scope"] = "observed station locations and application timestamps only"
    product = None
    if report["verdict"] in ("DYNAMIC_VALIDATED", "UNIFORM_VALIDATED", "FIXED_VALIDATED"):
        from ecodata.algorithms.group_optimization import materialize
        mixes = report.get("group_optimization",{}).get("recipes",{})
        materialize(predictions,mixes,mixes)
        values, assignments = apply_delivery_policy(report, features, predictions, clock)
        counts = {k: int((assignments == k).sum()) for k in sorted(set(assignments))}
        report["reviewed_candidate_counts"] = counts
        output = base.copy(deep=True)
        output[variable] = output[variable].copy(data=np.asarray(values, float).reshape(output[variable].shape))
        metrics, references = [], []
        confirmation = eligible & sealed
        repair = report.get("station_repair")
        if repair is not None:
            confirmation &= ~np.isin(days, repair["diagnostic_dates"])
        for mask in (eligible & ~sealed, confirmation):
            truth = base[variable].isel(time=mask).astype(float).copy(deep=True)
            truth.values[:] = obs[mask].reshape(truth.shape)
            truth.attrs["split"] = "search_validation"
            references.append(truth)
            scorer = BlockedSearchValidation(truth, variable)
            metrics.extend([scorer(output.sel(time=truth.time)), scorer(base.sel(time=truth.time))])
        residuals = values[confirmation] - obs[confirmation]
        report["confirmation_metrics"] = dict(RMSE=float(np.sqrt(np.mean(residuals**2))),
                                              MAE=float(np.mean(np.abs(residuals))),
                                              count=int(confirmation.sum()))
        quality = bool(np.isfinite(values).all() and (not positive or (values >= 0).all()))
        gate = review(*metrics, quality_pass=quality,
                      risk_limits=request.get("review_risk_limits"))
        if amount(variable, request.get("temporal_semantics")):
            enforce_response(gate, output, base, references, variable)
        def additional_review(result, mask):
            if (pm_state is not None and "confirmed_severe_blocks" in report and quality
                    and (not isolation or isolation.get("status") == "RESERVED")):
                from .paired_risk import PEAK_LIMIT
                if (result["status"] == "TRIAL_AVAILABLE" and request.get("review_risk_limits") is None
                        and any(result[k]["local_risk"]["status"] == "UNASSESSED_TOLERANCE"
                                for k in ("selection", "confirmation"))):
                    # Use the existing peak fraction as an engineering screen,
                    # never as an inferred physical or user-supplied tolerance.
                    from ecodata.algorithms.group_optimization import _local_risk
                    pooled = report["frozen_tree"].get("reason") == "station_recovery"
                    from .paired_risk import cvar
                    for scope in (eligible & ~sealed, mask):
                        _, ids = np.unique(days[scope], return_inverse=True)
                        counts = np.bincount(ids)
                        def daily_errors(series):
                            sq = (series[scope]-obs[scope])**2
                            return np.sqrt(np.bincount(ids, weights=sq)/counts)
                        b, c = daily_errors(bg), daily_errors(values)
                        if (len(b) < 20
                                or not _local_risk(values[scope], bg[scope], obs[scope], days[scope],
                                                   PEAK_LIMIT)["safe"]):
                            return
                        if not pooled and cvar(c) > cvar(b):
                            return
                        if pooled:
                            from ecodata.algorithms.rain_risk import stable_error_gain
                            if stable_error_gain(b, c, counts) <= 0 or c.mean() >= b.mean():
                                return
                    result["daily_peak_recheck"] = True
                    if pooled and all(result[k]["sufficient"] and result[k]["aggregate_gain"]
                                      for k in ("selection", "confirmation")):
                        result.update(status="RECOMMENDED_WITHIN_OBSERVED_WINDOWS", recommended=True,
                                      candidate_trial_available=False, decision="RECOMMEND",
                                      prior_status="TRIAL_AVAILABLE", additional_review="paired_daily_net_gain")
                pm25_local.stable_delivery(result, bg[mask], values[mask], obs[mask], days[mask], PEAK_LIMIT)

        additional_review(gate, confirmation)
        apply_recommendation_isolation(gate, isolation)
        if repair is not None:
            full = eligible & sealed
            truth = base[variable].isel(time=full).astype(float).copy(deep=True)
            truth.values[:] = obs[full].reshape(truth.shape)
            truth.attrs["split"] = "search_validation"
            scorer = BlockedSearchValidation(truth, variable)
            full_gate = review(*metrics[:2], scorer(output.sel(time=truth.time)),
                               scorer(base.sel(time=truth.time)), quality_pass=quality,
                               risk_limits=request.get("review_risk_limits"))
            additional_review(full_gate, full)
            apply_recommendation_isolation(full_gate, isolation)
            repair["full_delivery_review"] = full_gate
            if not full_gate["recommended"] and gate["recommended"]:
                repair["independent_delivery_review"] = gate
                gate = full_gate
        report["delivery_review"] = gate
        report["group_delivery_status"] = gate["status"]
        trial = (gate["status"] == "TRIAL_AVAILABLE" and gate.get("candidate_trial_available")
                 and quality and all(item["passed"] for item in gate.get("precipitation_response", {}).values()))
        if gate["recommended"] or trial:
            path = directory / ("regime_product.nc" if gate["recommended"] else "regime_trial.nc")
            if trial:
                output.attrs["delivery_status"] = "TRIAL_ONLY"
            output.to_netcdf(path, engine="h5netcdf")
            with xr.open_dataset(path) as reread:
                xr.testing.assert_equal(output, reread)
            if gate["recommended"]:
                report["deployed_candidate_counts"] = counts
                product = str(path)
            else:
                report["trial_artifact"] = path.name
    return report, product
