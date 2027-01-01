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
    expected.update(pm25_local.supported_sources(state))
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
    for name in ("pm25_source_delta", "pm25_source_gap", "abs_diff"):
        if name in features and not np.array_equal(restored[name], features[name]):
            raise ValueError(f"Inconsistent PM2.5 replay feature: {name}")
    # JSON key order is not the dependency order of nested blends.
    from ecodata.algorithms.pm25_direction import DONOR_CONSENSUS
    for name, spec in recipes.items():
        if name == DONOR_CONSENSUS or spec.get("operation") == DONOR_CONSENSUS:
            live = state.get("verified_idw_source")
            if (not live or live not in parents or name != DONOR_CONSENSUS
                    or spec.get("operation") != name or spec["parents"] != [base, live]):
                raise ValueError("Inconsistent PM2.5 donor recipe")
        if name.startswith("pm25_transfer/") or spec.get("operation") == "pm25.station_transfer":
            live = state.get("verified_idw_source")
            if (not live or live not in parents or not name.startswith("pm25_transfer/")
                    or spec.get("operation") != "pm25.station_transfer" or spec["parents"] != [base, live]):
                raise ValueError("Inconsistent PM2.5 transfer source")
    transfer = state.get("transfer_routing") or report.get("freeze_review", {}).get("transfer", {})
    feature = (report.get("frozen_tree", {}).get("condition") or {}).get("feature")
    if feature in ("pm25_relative_gap", "pm25_donor_margin") and (
            transfer.get("result") != "frozen" or "models" not in transfer
            or transfer.get("feature") != feature or not state.get("verified_idw_source")):
        raise ValueError("Missing PM2.5 transfer routing parameters")
    if transfer.get("result") == "frozen" and "models" in transfer:
        from ecodata.algorithms.pm25_station_transfer import add_axes
        restored = add_axes(restored, raw[base], raw[state["verified_idw_source"]], transfer["models"])
        for name in ("pm25_relative_gap", "pm25_donor_margin"):
            if name in features and not np.array_equal(restored[name], features[name]):
                raise ValueError("Inconsistent PM2.5 transfer feature")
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


def _pm_confirmation_route(selection, *, require_stable_gain, selection_response=None):
    """Reserve one paired default using only the incumbent's development panel."""
    required = {"aggregate_gain", "sufficient", "stable_gain", "local_risk"}
    if not selection or not required.issubset(selection):
        return "incumbent"
    risk = selection["local_risk"]["status"]
    if (not selection["aggregate_gain"] or not selection["sufficient"]
            or (require_stable_gain and not selection["stable_gain"])
            or (selection_response or {}).get("passed") is False
            or risk in {"LIMIT_EXCEEDED", "UNASSESSED_TOLERANCE"}):
        return "group"
    return "incumbent"


def evaluate(frame, station, request, directory, *, api_key, progress=None, history=None):
    protocol = station["paired_protocol"]
    variable = request["variable"]
    if request.get("temporal_semantics", "instantaneous") not in ("instantaneous", "accumulation", "mean"):
        raise ValueError("Undefined time support")
    isolation = request.get("recommendation_isolation")
    if any(item and item.get("status") != "RESERVED"
           for item in (isolation, station.get("recommendation_isolation"))):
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
        quiet_ceiling = policy == "quiet_ceiling"
        if quiet_ceiling:
            policy = "stable"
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
        # Some particulate files also contain the fitting prefix. A graph
        # may forecast only the later application dates, never the fit rows.
        prefix = (clock.isin(training.grid_time) if pm_state is not None
                  else np.zeros(len(clock), dtype=bool))
        if prefix.any():
            query = query.loc[~prefix].reset_index(drop=True)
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
            values = np.asarray(bg, dtype=float).copy()
            values[~prefix] = series.reindex(keys).to_numpy(float)
            if not np.isfinite(values).all() or (positive and np.any(values < 0)):
                raise ValueError("Incomplete or physically invalid station graph output")
            if key in predictions and not np.array_equal(predictions[key], values):
                raise ValueError("Graph identity collision with frozen output")
            candidate_graphs[key] = graph
            predictions[key] = values
            descriptions[key] = [n["algorithm"] for n in graph["nodes"]]
            graph_support[key] = dict(training_pairs=len(fit), added_pairs=len(added),
                                      fit_background_rows=int(prefix.sum()), application_rows=len(query),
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
    early_recipes = {}
    station_calibration = None
    if pm_state is not None:
        if any(np.any(v < 0) or not np.isfinite(v).all() for v in predictions.values()):
            pm_state = None
        else:
            # Raw comparators remain unchanged, including the fixed strata.
            controls = scored
            pm_state["parents"] = [key for key in scored if key != pm25_local.BASE]
            if cid == "idw" and _paired_idw_support(rows, clock, bg, pred):
                pm_state["verified_idw_source"] = cid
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
            from ecodata.algorithms.environment_features import is_pm25
            if policy == "stable" and is_pm25(variable) and request.get("initial_classification") is None:
                # Recurrent features available on the application date. Their
                # presence does not certify the source as a spatial estimator.
                pm_state.update(contrast_source=cid, local_specialists=True)
                if quiet_ceiling:
                    # Preserve the separate, preselected sensitivity study.
                    pm_state["correction_cap"] = pm25_local.CORRECTION_SHARE * pm25_local.quiet_scale(
                        training.background, training.observed, training_days, pm_state["scale"])
                else:
                    from .paired_risk import PEAK_LIMIT
                    pm_state.update(pm25_local.training_guard(
                        training.background, training.observed, training_days, PEAK_LIMIT))
                    station_calibration = dict(anchors={}, limit=pm_state["quiet_date_limit"])
                    pm_state["use_live_ratio"] = cid != RATIO and RATIO in controls
                    if pm_state.get("verified_idw_source"):
                        train = clock.isin(training.grid_time)
                        # In some desktop runs the live input begins after fit.
                        # In that case it cannot veto historical corrections.
                        reliable = pm25_local.spatial_evidence(
                            bg[train], pred[train], obs[train], days[train], PEAK_LIMIT)
                        if (semantics == "mean" and not trial_unavailable
                                and rows.grid_time.is_unique and len(np.unique(days)) == len(clock)
                                and rows.grid_time.dt.normalize().eq(rows.grid_time).all()
                                and ("temporal_semantics" not in rows or rows.temporal_semantics.eq("mean").all())
                                and training.grid_time.max() < clock[eligible].min()
                                and rows.interval_start.eq(rows.grid_time).all()
                                and rows.interval_end.eq(rows.grid_time + pd.Timedelta(days=1)).all()):
                            station_calibration["verified_daily"] = True
                        station_calibration.update(live=cid, series=controls[cid], reliable_training_idw=reliable,
                                               paired_training=np.unique(days[train]).size >= 20)
                        # Fit dates were removed from every eligible panel above.
                        # Only the fitted coefficients enter the frozen recipe.
                        station_calibration["direction_fit"] = (
                            bg[train], pred[train], obs[train], days[train])
                        pm_state["reliable_training_idw"] = reliable
                        if reliable and pm25_local.supported_sources(pm_state):
                            pm_state["support_vs_idw"] = pm25_local.challenge_supported(
                                pm_state, bg[train], pred[train], obs[train], days[train], PEAK_LIMIT)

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
            for anchor in pm25_local.supported_sources(pm_state):
                station_calibration["anchors"][anchor] = predictions[anchor][eligible]
            if "spatial_source" in pm_state:
                clipped = pm25_local.SPATIAL_CLIP
                repair_sources[clipped] = predictions[clipped][eligible]
            for source in pm_state["repair_sources"]:
                key = pm25_local.PREFIX + source
                repair_sources[key] = predictions[key][eligible]
            if trials is not None:
                trials.result_prefix = pm25_local.PREFIX
                # Keep the original station comparators fixed. On verified
                # PM2.5 intervals, extra graphs belong to their proposing leaf.
                trials.local_only = bool(semantics == "mean" and pm_state.get("local_specialists"))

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
            if pm_state.get("local_specialists"):
                # These fits already exist before discovery. Score them in every
                # leaf, not just as a last resort after a risk veto. Do not add
                # them to the raw uniform/fixed benchmarks or fit on a held day.
                from ecodata.algorithms.group_optimization import materialize
                early_recipes = pm25_local.specialist_recipes(
                    pm_state, training=(station_calibration or {}).get("direction_fit"))
                if predictions.keys() & early_recipes.keys():
                    raise ValueError("Ambiguous PM2.5 specialist identifier")
                materialize(predictions, early_recipes, early_recipes)
                for key in repair_sources:
                    descriptions[key] = [pm25_local.METHOD, key.removeprefix(pm25_local.PREFIX)]
                for key, recipe in early_recipes.items():
                    repair_sources[key] = predictions[key][eligible]
                    descriptions[key] = recipe
    # The desktop mutation search also evaluates the same test dates. A
    # failed confirmation must not unlock a second chance on these dates.
    route = None
    if station.get("evaluation_protocol") == "blocked_confirmation_v1":
        incumbent = station.get("recommendation_review") or {}
        # The occurrence test has its own selection and confirmation records.
        # Only the former may reserve the dates for a different rain policy.
        response = ((incumbent.get("precipitation_response") or {}).get("selection")
                    if amount(variable, semantics) else None)
        route = _pm_confirmation_route(
            incumbent.get("selection"), selection_response=response,
            require_stable_gain=not (request.get("accept_declared_block_risk") is True
                                     and request.get("review_risk_limits")))
    allow_root = (route == "group" if route else
                  not (station.get("post_mutation_acceptance") or {}).get("recommended")
                  and (not station.get("product") or station.get("delivery_status") == "BASELINE_RETAINED"))
    report = recommend_regime_plan(
        features.loc[eligible].reset_index(drop=True), scored, obs[eligible], days[eligible],
        confirmation_mask=sealed[eligible], fixed_strata=np.asarray(clock.quarter)[eligible],
        variable=variable, task_id="paired_fusion", task_goal="按站点逐时或逐日估计同变量，比较冻结组合与原背景",
        candidate_descriptions={k:descriptions[k] for k in (*scored, *repair_sources) if k in descriptions},
        station_controls=controls, station_repairs=repair_sources, station_calibration=station_calibration,
        initial_classification=request.get("initial_classification"),
        rain_local_search=rain_policy, rain_state=rain_state, graph_trials=trials,
        allow_verified_root=allow_root,
        sampling_absolute_tolerance=request.get("sampling_absolute_tolerance"),
        baseline_id="original_background", review_unit=request["unit"], refine_groups=True, api_key=api_key, progress=progress)
    if pm_state is not None:
        transfer = report.get("freeze_review", {}).get("transfer", {})
        if transfer.get("result") == "frozen" and "models" in transfer:
            # Compact deployment files omit all the discovery and review evidence.
            pm_state["transfer_routing"] = {
                key: transfer[key] for key in ("result", "feature", "models")}
        report["pm25_state"] = pm_state
        if early_recipes and report.get("specialist_screen", {}).get("consensus_available"):
            local = report["group_optimization"]
            if early_recipes.keys() & local["recipes"].keys():
                raise ValueError("Duplicate PM2.5 recipe")
            local["recipes"] = {**early_recipes, **local["recipes"]}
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
    if route is not None:
        report["confirmation_route"] = route
        if route == "incumbent":
            report["group_delivery_status"] = "COMPARISON_ONLY"
            return report, None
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
        # A trial remains a trial. No station-specific post-processing may
        # promote it or overrule the blocked confirmation decision.
        apply_recommendation_isolation(gate, isolation)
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
