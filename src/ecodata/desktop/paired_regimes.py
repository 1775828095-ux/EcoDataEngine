"""Dispatch a frozen block-validated policy on the paired desktop output support."""
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms.dynamic_regime_selection import apply_frozen_policy
from ecodata.algorithms.platform_search import BlockedSearchValidation
from ecodata.evaluation.blocked_confirmation import apply_recommendation_isolation, review
from .recommendations import recommend_regime_plan


def observable_features(rows, clock, background):
    features = pd.DataFrame(dict(background=np.asarray(background), month=clock.month, hour=clock.hour))
    for coordinate in ('latitude', 'longitude'):
        if coordinate in rows:
            values = rows[coordinate].to_numpy(dtype=float)
            if np.isfinite(values).all():
                features[coordinate] = values
    return features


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
        if a.dims != b.dims or a.size != a.sizes["time"] or a.attrs["units"] != b.attrs["units"]:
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
    features = observable_features(rows.set_index('grid_time').reindex(clock), clock, bg)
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
    candidate_graphs = {}
    from ecodata.algorithms.paired_station_search import predict_partition
    from ecodata.algorithms.registered_graph import graph_signature
    from ecodata.core.exceptions import EcoDataError
    columns = ["station","grid_time","background"] + [c for c in ("latitude","longitude") if c in rows]
    semantics = request.get("temporal_semantics", "instantaneous")
    if semantics != "instantaneous":
        if not protocol.get("intervals_verified") or protocol.get("temporal_semantics") != semantics:
            raise ValueError("Grouped interval predictions require verified matching time support")
        columns.extend(["interval_start", "interval_end"])
        if "temporal_semantics" in rows:
            columns.append("temporal_semantics")
    query = rows.set_index("grid_time").loc[clock].rename_axis("grid_time").reset_index()[columns]
    keys = pd.MultiIndex.from_frame(query[["station","grid_time"]])
    from types import SimpleNamespace
    from .group_graph_trials import GraphTrials, station_seeds
    from .station_recommendation import fit_graph_history
    from ecodata.algorithms.paired_station_search import station_training_minimum, infer_nonnegative
    positive = infer_nonnegative(variable,unit=request["unit"],explicit=request.get("nonnegative"))
    seeds = list(station_seeds(positive))
    support = {}
    def execute(key, graph):
        option = dict(graph=graph,time_matching=request.get("time_matching"))
        fit = fit_graph_history(SimpleNamespace(fitting_history=history or {}),training,
            dict(request,recommended_graphs=[option],recommended_recipes=[]),option,query,station_training_minimum)
        if pd.DatetimeIndex(fit.grid_time).normalize().intersection(clock[sealed].normalize()).size:
            raise ValueError("Training supplement overlaps sealed dates")
        series = predict_partition(graph,fit,query,variable,request["unit"],
            temporal_semantics=semantics,nonnegative=positive)
        values = series.reindex(keys).to_numpy(float)
        if not np.isfinite(values).all() or (positive and (values<0).any()):
            raise ValueError("Missing or physically invalid station predictions")
        candidate_graphs[key] = graph
        predictions[key] = values
        support[key] = dict(training_pairs=len(fit),added_pairs=len(fit)-len(training),
                            routes=series.attrs.get("execution_routes",[]))
        return values[eligible],support[key]

    for option in [*options,*(dict(graph=g) for g in seeds[:2])]:
        graph = option["graph"]
        key = graph_signature(graph)
        if key in predictions or key in rejected:
            continue
        try:
            execute(key,graph)
            descriptions[key] = [n["algorithm"] for n in graph["nodes"]]
        except (ValueError,KeyError,ImportError,RuntimeError,EcoDataError) as exc:
            rejected[key] = str(exc)
    if len(predictions)<2:
        raise ValueError("No distinct complete frozen candidates on this cohort")
    trials = GraphTrials(variable,request["unit"],1,execute,[*candidate_graphs.values(),*seeds],
        positive=positive,api_key=api_key,progress=progress,
        context=dict(temporal_semantics=semantics,role="station_background",
                     training_pairs=len(training),additional_pairs_by_method={m:len(v) for m,v in (history or {}).items()}))
    scored = {k: v[eligible] for k, v in predictions.items()}
    report = recommend_regime_plan(
        features.loc[eligible].reset_index(drop=True), scored, obs[eligible], days[eligible],
        confirmation_mask=sealed[eligible], fixed_strata=np.asarray(clock.quarter)[eligible],
        variable=variable, task_id="paired_fusion", task_goal="按站点逐时或逐日估计同变量，比较冻结组合与原背景",
        candidate_descriptions={k:descriptions[k] for k in predictions},
        graph_trials=trials,initial_classification=request.get("initial_classification"),
        baseline_id="original_background", review_unit=request["unit"], refine_groups=True, api_key=api_key, progress=progress)
    report["candidate_graph_key"] = cid
    report["candidate_steps"] = station["best"].get("steps") or [
        row["operation"] for row in station["best"].get("trace", ()) if "operation" in row]
    report["candidate_graphs"] = candidate_graphs
    report["excluded_graphs"] = rejected
    report["graph_support"] = support
    report["reference_basis"] = request.get("reference_basis", "held_out_station_measurements")
    report["deployment_scope"] = "observed station locations and application timestamps only"
    product = None
    if report["verdict"] in {"DYNAMIC_VALIDATED", "GLOBAL_RETRY_VALIDATED"}:
        from ecodata.algorithms.group_optimization import materialize
        mixes = report.get("group_optimization",{}).get("recipes",{})
        materialize(predictions,mixes,mixes)
        values, assignments = apply_frozen_policy(report["frozen_tree"], features, predictions)
        report["deployed_candidate_counts"] = {k:int((assignments==k).sum()) for k in set(assignments)}
        output = base.copy(deep=True)
        output[variable].values[:] = values.reshape(output[variable].shape)
        metrics, references = [], []
        for mask in (eligible & ~sealed, eligible & sealed):
            truth = base[variable].isel(time=mask).copy(deep=True)
            truth.values[:] = obs[mask].reshape(truth.shape)
            truth.attrs["split"] = "search_validation"
            references.append(truth)
            scorer = BlockedSearchValidation(truth, variable)
            metrics.extend([scorer(output.sel(time=truth.time)), scorer(base.sel(time=truth.time))])
        gate = review(*metrics, quality_pass=bool(np.isfinite(values).all()),
                      risk_limits=request.get("review_risk_limits"))
        from ecodata.algorithms.precipitation_response import amount, enforce_response
        if amount(variable, request.get("temporal_semantics")):
            enforce_response(gate, output, base, references, variable)
        apply_recommendation_isolation(gate, isolation)
        report["delivery_review"] = gate
        if gate["recommended"]:
            difference = values.reshape(-1)[eligible & sealed] - obs[eligible & sealed]
            report["confirmation_metrics"] = dict(count=len(difference),
                RMSE=float(np.sqrt(np.mean(difference**2))), MAE=float(np.mean(np.abs(difference))))
            path = directory / "regime_product.nc"
            output.to_netcdf(path, engine="h5netcdf")
            with xr.open_dataset(path) as reread:
                xr.testing.assert_allclose(output, reread)
            product = str(path)
    return report, product
