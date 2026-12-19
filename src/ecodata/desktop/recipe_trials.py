"""Shared quality decision and finite-population gate for fixed local trials."""
import numpy as np
from . import paired_risk

from ecodata.algorithms.reliable_selection import aggregate, common_gain, make_policy
from ecodata.algorithms.spatial_fusion_task import blend_fields
from ecodata.algorithms.spatial_selection_protocol import error_metrics
from ecodata.core.exceptions import EcoDataError

from .sampling_risk import (BAYESIAN_CHECKPOINT, BAYESIAN_TARGET, evaluate_bayesian_recipe,
                            evaluate_revision_sample, sample_other_units, stratified_posterior)

FILL = "fusion.series_missing_fallback"
BLEND = "spatial.blend"
ARRAY_ROUTES = {"windowed_grid_recipe", "indexed_table_recipe"}
UNSCORED = {"insufficient_score_support", "insufficient_gap_score_support", "insufficient_fusion_score_support"}
SELF_REFERENCE = frozenset({
    "REDUCED_SCALE_PRODUCT_RECONSTRUCTION_PROXY",
    "MASKED_PRIMARY_GAP_RECONSTRUCTION_PROXY",
    "reduced_scale_grid_proxy",
    "masked_local_table_observations",
    "reconstructed_primary_table_proxy",
})


def require_external_reference(report):
    """Keep input-product reconstruction evidence outside the accuracy decision."""
    refs = {item.get("reference") for item in report.get("sampled_scores", ())}
    if not refs.intersection(SELF_REFERENCE):
        return report
    result = dict(report)
    if "acceptance_sampling" in result:
        result["diagnostic_sampling"] = result.pop("acceptance_sampling")
        result["diagnostic_basis"] = report.get("basis")
    result.update(status="pending", basis="external_accuracy_reference_required",
                  reason="现有评分使用输入来源自身的遮点或重建值，只能诊断重建表现。"
                         "正式精度验收需要独立实测或有来源证明的第三方参考。")
    return result


# Adapters below have a real public mutation path; this is not a ranking rule.
SEARCH_CONTINUATION_ROUTES = frozenset({
    "independent_grid_search", "windowed_grid_recipe", "station_grid", "indexed_table_recipe"})
PUBLIC_SEARCH_ROUTES=SEARCH_CONTINUATION_ROUTES | {'pair_processing','observation_gap_search','original_engineering','native_reference_search','local','station_search'}


def continuation_steps(task, rejected):
    """Only retain registered preparation, never the rejected fusion/correction."""
    if task.get("route") not in SEARCH_CONTINUATION_ROUTES:
        return None
    if task["route"] == "independent_grid_search":
        return ["spatial.source"]
    if task["route"] == "windowed_grid_recipe" and rejected.get('graph') is not None:
        return [rejected['alignment']]
    if task["route"] == "indexed_table_recipe" and rejected.get('graph') is not None:
        return []  # The public paired adapter joins the original keyed observations itself.
    steps = [step for step in rejected["steps"] if step not in {BLEND, "station.bias.holdout"}]
    if not steps:
        return None
    return steps


def required(task):
    return bool(task and (task.get("action") == "fusion" or task.get("route") == "independent_grid_search"
                         or task.get('route')=='station_grid'))


def review(scan, task_id, task, steps, *, model=None, independent=False):
    from . import independent_alignment, indexed_table_recipe, station_grid, windowed_grid_recipe
    from .local_search import model_request

    route = (task or {}).get("route")
    if not independent and task and task.get("holdout_lock_error"):
        return dict(status="pending", basis="holdout_overlap_unverified", count=0, checks=[],
                    reason=task["holdout_lock_error"])
    try:
        margin = task.get("sampling_absolute_tolerance") if task else None
        if route == "independent_grid_search":
            scoring = model_request(dict(task="multisource", variable="precipitation", unit="mm",
                                         semantic_type="continuous", sampling_absolute_tolerance=margin), model, daily_amount=True)
            return independent_alignment.review(scan, task_id, dict(task, scoring_request=scoring), steps,
                                                independent=independent)
        adapters = {"windowed_grid_recipe": windowed_grid_recipe.review,
                    "indexed_table_recipe": indexed_table_recipe.review, "station_grid": station_grid.review}
        if route in adapters:
            scoring = model_request(dict(task="multisource", variable=task["quantity"], unit=task["unit"],
                                         semantic_type="continuous", sampling_absolute_tolerance=margin), model)
            return adapters[route](scan, dict(task, scoring_request=scoring), steps, independent=independent)
    except indexed_table_recipe.IndexRequired as error:
        return dict(status="pending", basis="joint_recipe_index_required", count=0, checks=[], reason=str(error))
    except (EcoDataError, OSError, RuntimeError, ValueError, KeyError, TypeError, IndexError, ImportError) as error:
        return dict(status="pending", basis="joint_grid_holdout_unavailable", count=0, checks=[], reason=str(error))
    label = {"original_engineering": "原生工程端口", "native_reference_search": "原生网格参考",
             "pair_processing": "通用配对处理", "observation_gap_search": "观测缺口搜索"}.get(route)
    reason = (f"{label or '当前处理路线'}尚未接入完整的留出试跑与评分。"
              if task else "候选还缺少可用的本地处理入口。")
    return dict(status="pending", basis="joint_recipe_adapter_unavailable", count=0, checks=[], route=route, reason=reason)


def combine(aligned, variable, steps):
    from .grid_preparation import fill

    output, evidence = fill(aligned, 0, variable)
    if BLEND in steps:
        left, right = (ds[variable] for ds in aligned)
        paired = np.isfinite(left) & np.isfinite(right)
        output[variable] = blend_fields(left, right, .5).where(paired, output[variable])
        output[variable].attrs = dict(left.attrs)
    return output, evidence


# Fixed before inspection. This margin applies only to the per-unit defect count.
SAMPLING_RELATIVE_MARGIN = 0.01


def resolution_floor(variable, unit):
    variable = str(variable).lower()
    if "temperature" in variable and unit in ("K", "degC", "°C"):
        return 1e-6
    if ("precip" in variable or "rain" in variable) and unit in ("mm", "mm/day"):
        return 1e-8
    return 1e-12


def _absolute_margin(request, unit):
    spec = request.get("sampling_absolute_tolerance")
    if spec is None:
        return 0.
    if (not isinstance(spec, dict) or not unit or spec.get("unit") != unit
            or not isinstance(spec.get("evidence"), str) or not spec["evidence"].strip()):
        raise ValueError("抽检绝对容限须注明与任务一致的单位和观测精度或工程依据")
    value = spec.get("value")
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not np.isfinite(value) or value < 0):
        raise ValueError("抽检绝对容限须为有限非负数")
    return float(value)


def score(candidate, baseline, truth, reference, *, retained, request=None, sampling=True):
    from ecodata.evaluation.metrics import paired_score_arrays
    # Losses are normalized. Convert the measured dtype resolution to that
    # same scale, without changing any reported error or final quality gate.
    epsilon = max([np.finfo(float).eps] + [float(np.finfo(np.asarray(x).dtype).eps)
                  for x in (candidate,baseline,retained) if np.asarray(x).dtype.kind=="f"])
    candidate, _ = paired_score_arrays(candidate, truth)
    baseline, truth = paired_score_arrays(baseline, truth)
    if not np.isfinite(truth).any():
        return None, "insufficient_score_support"
    expected = np.isfinite(truth)
    if not (np.isfinite(candidate) | ~expected).all():
        return None, "recipe_output_missing_on_reference"
    if not (np.isfinite(baseline) | ~expected).all():
        return None, "insufficient_score_support"
    policy = make_policy(request or {}, retained)
    observed = [error_metrics(values, truth) for values in (candidate, baseline)]
    measured = [aggregate([dict(fold_id="group", status="PASS", metrics=metrics)], policy, ["group"])
                for metrics in observed]
    gain = common_gain(*measured, policy)
    variable = str((request or {}).get("variable","")).lower()
    unit = (request or {}).get("unit","")
    floor = resolution_floor(variable, unit)
    epsilon = min(epsilon,float(np.finfo(np.float32).eps))
    magnitude = float(np.linalg.norm(baseline[expected].astype(float))/np.sqrt(expected.sum()))
    absolute = max(floor,2*epsilon*magnitude)
    relative = max(2*epsilon,1e-9)*abs(gain["baseline_loss"])
    scale_factor = sum(w/policy["scales"][k] for k,w in policy["weights"].items())
    numeric = max(policy["roundoff_tolerance"], absolute * scale_factor + relative)
    tolerance = max(policy["delta"], numeric)
    if sampling:
        margin = _absolute_margin(request or {}, unit)
        tolerance = max(tolerance, margin * scale_factor, SAMPLING_RELATIVE_MARGIN * gain["baseline_loss"])
    result = dict(candidate=observed[0], baseline=observed[1], count=int(expected.sum()), reference=reference,
                  candidate_loss=gain["candidate_loss"], baseline_loss=gain["baseline_loss"],
                  baseline_median=float(np.median(baseline[expected])),
                  absolute_tolerance=absolute,relative_loss_tolerance=relative,
                  loss_tolerance=tolerance, scoring_rule=policy["version"], metric_weights=policy["weights"])
    if sampling:
        from ecodata.algorithms.precipitation_response import amount
        if unit == "mm" and amount(variable, (request or {}).get("temporal_semantics")):
            result["rain_amount_mm"] = True
        result.update(numeric_loss_tolerance=numeric, numerical_rmse_tolerance=numeric / scale_factor,
                      sampling_absolute_tolerance=margin, sampling_relative_margin=SAMPLING_RELATIVE_MARGIN,
                      practical_loss_tolerance=policy["delta"])
    from ecodata.evaluation.blocked_confirmation import block_error_change
    result["paired_error_change"] = block_error_change(*observed)
    failed = (gain["candidate_loss"] > gain["baseline_loss"] + tolerance
              if sampling else gain["gain"] < -tolerance)
    return result, "recipe_score_below_single_source" if failed else None


def check_pooled_error(report, scores):
    """Keep the unit margin out of the pooled RMSE comparison, including on recheck."""
    if report["status"] != "checked":
        return
    groups = {}
    for row in scores:
        if "numerical_rmse_tolerance" in row:
            groups.setdefault(row.get("assessment", "overall"), []).append(row)
    for label, rows in groups.items():
        counts = [r["count"] for r in rows]
        def rms(values):
            return float(np.sqrt(np.average(np.square(values), weights=counts)))
        base = rms([r["baseline"]["RMSE"] for r in rows])
        candidate = rms([r["candidate"]["RMSE"] for r in rows])
        numeric = rms([r["numerical_rmse_tolerance"] for r in rows])
        report.setdefault("pooled_rmse", {})[label] = dict(baseline=base, candidate=candidate, numerical=numeric)
        if candidate > base + numeric:
            report.update(status="failed", pooled_error_increased=True,
                          reason="已检记录的总体 RMSE 高于单源基准。")


def sample_acceptance(population, unit, check, *, scope=None, excluded=(), seed=None):
    if scope:
        return evaluate_revision_sample(population, unit, check, scope)
    return evaluate_bayesian_recipe(population, unit, check, excluded=excluded,seed=seed,expand=True)


def score_cohort(scope, index):
    if not scope:
        return {}
    if scope["mode"] == "census":
        label = "本批全部组"
    elif scope["mode"] == "development":
        label = "前轮已调组" if index in scope["previous"] else "本轮新增调参组"
    else:
        label = "已调组" if index in scope["previous"] or index in scope["development_new"] else "未调组"
    return dict(review_cohort=label)


def reference_positions(size, phase, seed, *, partitions=4):
    """Stable group-specific partitions shared by all candidates."""
    order = np.random.default_rng(seed).permutation(size)
    return np.sort(order[phase::partitions])


def audit(population, unit, trial, *, excluded=(), scope=None, seed=None, paired=False):
    excluded = set(excluded)
    if scope and excluded:
        raise ValueError("排除单元与锁定的分层回检不可混用")
    if any(not 0 <= i < population for i in excluded):
        raise ValueError("上一轮抽检单元与本轮数据总体不一致")
    if not population or len(excluded) == population:
        return dict(status="pending", basis="no_disjoint_partition", population=0, unit=unit, count=0, checks=[])
    scores = []
    compare = (paired or unit in {"independent_date", "withheld_station_times"}) and not (
        scope and scope["mode"] == "development")
    # Compatibility callers may not declare an objective. Only their first score
    # can determine a different protocol, and that trial must never run twice.
    first = {}
    signature = None

    def check(index):
        nonlocal signature
        if index in first:
            group, metrics, reason = first[index]
        else:
            group, metrics, reason = trial(index)
            if compare and not paired and not scores:
                first[index] = group, metrics, reason
        if metrics:
            items = metrics if isinstance(metrics, list) else [metrics]
            if compare and reason in (None, "recipe_score_below_single_source"):
                channels = {r.get("assessment", "overall"): (
                    r.get("metric_weights"), r.get("rain_amount_mm", False),
                    r.get("sampling_absolute_tolerance") if r.get("rain_amount_mm") else None
                ) for r in items}
                if signature is None:
                    signature = channels
                if (len(channels) != len(items) or channels != signature or
                        not all(paired_risk.valid_pair(r) for r in items)):
                    return dict(unit=str(group), rule="incomplete_paired_scores", unscored=True)
            tags = score_cohort(scope, index)
            if compare and scope and scope["mode"] == "census":
                used = index in scope["previous"] or index in scope["development_new"]
                tags["review_cohort"] = "已调组" if used else "未调组"
            scores.extend(dict(item, unit=str(group), **tags) for item in items)
            if unit == "independent_date":
                for row in scores[-len(items):]:
                    if row.get("rain_amount_mm"):
                        row["rain_date_review"] = True
        elif not reason or reason == "recipe_score_below_single_source":
            reason = "insufficient_score_support"
        if reason:
            return dict(unit=str(group), rule=reason, unscored=reason in UNSCORED)
        return None

    report = None
    if compare:
        report = paired_risk.review(population, unit, check, scores, seed, scope=scope,
                                    excluded=excluded, composite=paired)
    if report is None:
        compare = False
        scores.clear()
        report = sample_acceptance(population, unit, check, scope=scope, excluded=excluded, seed=seed)
    check_pooled_error(report, scores)
    if compare and scope and report["status"] == "checked":
        for label in ("已调组", "未调组"):
            cohort = dict(status="checked")
            check_pooled_error(cohort, [r for r in scores if r["review_cohort"] == label])
            if "pooled_rmse" in cohort:
                report.setdefault("cohort_pooled_rmse", {})[label] = cohort["pooled_rmse"]
            if cohort.get("pooled_error_increased"):
                report.update(status="failed", pooled_error_increased=True, reason=label + cohort["reason"])
    basis = ("joint_recipe_acceptance_passed" if report["status"] == "checked" else
             "recipe_numeric_rejected" if report["status"] == "failed" else
             "recipe_scoring_reference_insufficient" if report["unscored"] else
             "recipe_coverage_budget_insufficient")
    missing = {item["rule"] for item in report.get("unscored_units", ())}
    reasons = {"insufficient_gap_score_support": "缺少可用于模拟缺测的实测参考和单源基线",
               "insufficient_fusion_score_support": "缺少双源同时有效、参考值未进入融合输入的配对时刻",
               "insufficient_score_support": "缺少能在相同位置比较方案与单源基线的参考值"}
    report["feedback"] = audit_feedback(report, scores)
    return dict(status=report["status"], basis=basis, count=sum(item["count"] for item in scores),
                checks=["fixed_alignment_gap_fusion_trial"], acceptance_sampling=report, sampled_scores=scores,
                reason="；".join(reasons.get(code, "复核指标缺失或不一致") for code in sorted(missing)) if missing else report.get("reason", ""))


def audit_feedback(audit, scores):
    if audit.get("acceptance_rule") == paired_risk.RULE:
        if audit.get("unscored"):
            return dict(action="check_reference")
        if audit["status"] == "checked":
            return dict(action="accept")
        if audit["status"] == "pending":
            return dict(action="expand_sample", remaining=audit["remaining_after_review"])
        if audit.get("panel_risks"):
            panel = audit["risk"]["panel"]
            scores = [s for s in scores if " ".join(filter(None, (
                s.get("review_cohort"), s.get("assessment", "overall")))) == panel]
        return paired_risk.diagnose(scores) or dict(action="global_search")
    if audit.get("pooled_error_increased"):
        return dict(action="global_search")
    if audit.get("unscored"):
        return dict(action="check_reference",rules=sorted({r["rule"] for r in audit["unscored_units"]}))
    if audit.get("status")=="checked":
        return dict(action="accept")
    if not audit.get("failed") or (audit["failed"] < .05*audit["scored"]
            and (audit.get("best_possible_probability") or 0) >= BAYESIAN_TARGET):
        return dict(action="expand_sample",remaining=audit.get("remaining_after_review",0))
    failed = {str(r["unit"]) for r in audit["failures"]}
    # Only aggregate evidence is sent out. A date/tile is localized only
    # when the sampled denominator also contains contrasting support.
    units = {str(r["unit"]) for r in scores}
    for axis, label in ((0,"time"),(1,"region")):
        groups = {}
        for u in units:
            parts = u.split("/")
            if len(parts)<3:
                continue
            key = parts[0][:10] if axis==0 else tuple(parts[-2:])
            groups.setdefault(key,set()).add(u)
        if any(len(g & failed)>=max(2,.7*len(failed)) and len(g)<=.5*len(units) for g in groups.values()):
            return dict(action="local_search",axis=label)
    medians = {str(r["unit"]):r["baseline_median"] for r in scores if "baseline_median" in r}
    if len(medians)>=6:
        cuts = np.quantile(list(medians.values()),[1/3,2/3])
        for band in range(3):
            group = {k for k,v in medians.items() if np.searchsorted(cuts,v)==band}
            if len(group & failed)>=max(2,.7*len(failed)) and len(group)<=.5*len(units):
                return dict(action="local_search",axis="baseline_value",band=band)
    return dict(action="global_search")


def needs_revision(report):
    if report.get("basis") == "graph_execution_contract_failed":
        return True
    audit = report.get("acceptance_sampling", {})
    status = report.get("status", audit.get("status"))
    return bool(audit.get("inspected_indices") and
                (status == "failed" or (status == "pending" and audit.get("unscored"))))


def revision_scope(audit, previous_scope=None):
    from random import Random
    from secrets import randbits

    population = audit["population"]
    previous = set(audit["inspected_indices"]) | set(audit.get("excluded_indices", ()))
    if previous_scope:
        if previous_scope.get("population") != population:
            return None
        if previous_scope.get("unit") is not None and previous_scope["unit"] != audit.get("unit"):
            return None
        previous.update(previous_scope["previous"])
        previous.update(previous_scope["development_new"])
    if population < 1 or any(not 0 <= index < population for index in previous):
        return None
    # Keep enough untouched groups to match the participants whenever possible.
    target = min(population // 2, BAYESIAN_CHECKPOINT // 2)
    count = max(0, target - len(previous))
    new = sample_other_units(population, previous, count, Random(randbits(64)))
    participants = len(previous) + len(new)
    sizes = participants, population - participants
    quota = min(*sizes, BAYESIAN_CHECKPOINT // 2)
    if audit.get("acceptance_rule") == paired_risk.RULE:
        if not sizes[1]:
            return None  # No remaining independent group to confirm a new proposal.
        # The posterior never pre-screens a paired revision. Small lots can be checked in full.
        balanced = population > BAYESIAN_CHECKPOINT and quota > 0
    else:
        balanced = quota and stratified_posterior(sizes, (quota, quota), (0, 0)) >= BAYESIAN_TARGET
    if not balanced and population > BAYESIAN_CHECKPOINT:
        return None
    return dict(population=population, unit=audit.get("unit"), previous=tuple(sorted(previous)), development_new=tuple(new),
                seed=randbits(64), mode="stratified" if balanced else "census", mask_phase=3)


def revision_feedback(report):
    if report.get("basis") == "graph_execution_contract_failed":
        return dict(assessment=report["basis"], reason=report.get("reason"))
    audit = report.get("acceptance_sampling")
    if not audit:
        return None
    scores = report.get("unit_scores", report.get("sampled_scores", ()))

    def summarize(items):
        deltas = [entry["candidate"]["RMSE"] - entry["baseline"]["RMSE"] for entry in items]
        return dict(candidate_mean_bias=float(np.mean([entry["candidate"]["Bias"] for entry in items])) if items else None,
                    baseline_mean_bias=float(np.mean([entry["baseline"]["Bias"] for entry in items])) if items else None,
                    candidate_rmse_median=float(np.median([entry["candidate"]["RMSE"] for entry in items])) if items else None,
                    baseline_rmse_median=float(np.median([entry["baseline"]["RMSE"] for entry in items])) if items else None,
                    rmse_change_median=float(np.median(deltas)) if deltas else None,
                    rmse_change_worst=max(deltas, default=None))

    cohorts = [dict(item, **summarize([score for score in scores if score.get("review_cohort") == item["label"]]))
               for item in audit.get("strata", ())]
    diagnostics = {}
    if audit.get("posterior_diagnostic_only"):
        diagnostics = dict(acceptance_rule=audit["acceptance_rule"], posterior_diagnostic_only=True,
                           risk=audit["risk"], pooled_rmse=audit.get("pooled_rmse", {}),
                           cohort_pooled_rmse=audit.get("cohort_pooled_rmse", {}))
    return dict(population=audit["population"], inspected=audit["inspected"], scored=audit["scored"],
                failed=audit["failed"], posterior_probability=audit["posterior_probability"], **diagnostics,
                unscored=audit.get("unscored", 0), development_only=audit.get("development_only", False),
                feedback=audit.get("feedback"),assessment=report.get("basis"), reason=report.get("reason"),
                cohorts=cohorts, **summarize(scores),
                failure_rules=sorted({item["rule"] for item in audit["failures"]}))


def revision_configuration(option):
    return {key: option[key] for key in ("id", "steps", "parameters", "time_matching", "correction","graph","alignment")
            if key in option}


def revision_key(option):
    if option.get('graph') is None:return tuple(option['steps'])
    from ecodata.algorithms.registered_graph import graph_signature
    return 'graph',option.get('alignment') or option.get('time_matching'),graph_signature(option['graph'])


def request_revision(send, task_id, previous, feedback, options, comparisons, development, *, protocol=None,tried=()):
    payload = dict(stage="bayesian_revision", task=task_id, previous_recipe=previous["id"],
                   previous_configuration=revision_configuration(previous),
                   bias_evidence=feedback, previous_development_trials=comparisons,
                   current_development=development, allowed_recipes=options)
    by_id = {option["id"]: option for option in options}
    if protocol:
        from .recommendations import shared_algorithm_catalogue,validate_graph_option
        payload.update(graph_protocol=protocol,shared_algorithm_catalogue=shared_algorithm_catalogue())
    for _ in range(2):
        reply = send(payload)
        recipe = reply.get("recipe")
        if protocol and 'recipe' in reply and recipe is None:return None
        if protocol and recipe=='generated_graph':
            try:
                from .recommendations import recipe_name
                choice=validate_graph_option(reply,protocol,for_recommendation=True)
                if previous.get('time_matching') and previous.get('correction'):
                    choice.update(time_matching=previous['time_matching'],correction='generated_graph')
                choice.setdefault('name', recipe_name(choice.get('steps', ())) or 'DS修正图')
                if revision_key(choice) in tried:raise ValueError('Proposed graph and alignment already evaluated')
            except (ValueError,TypeError,KeyError) as exc:
                payload['reply_issue']=str(exc)
                continue
            return dict(choice,reason=str(reply.get('reason',''))[:600])
        if isinstance(recipe, str) and recipe in by_id:
            return dict(by_id[recipe], reason=str(reply.get("reason", ""))[:600])
        payload["reply_issue"] = ("请提出符合 graph_protocol 的新图，或返回 recipe:null。"
                                  if protocol else "上一回复未返回可用方案。请核对 allowed_recipes，只填写其中尚未试跑的编号。")
    return None


def tune_recipe(first, report, options, evaluate, send, progress, recoverable, *, protocol=None):
    """Send measured failures back and verify each new recipe until one passes."""
    history, comparisons = [], []
    current = first
    scope = None
    tried = {revision_key(first)}
    while needs_revision(report):
        remaining = [option for option in options if revision_key(option) not in tried]
        if not remaining and not protocol:
            return current, report, history, "no_new_recipe"
        if protocol and len(history)>=2:
            return current, report, history, "graph_revision_budget_reached"
        previous_feedback = revision_feedback(report)
        development = None
        before = None
        if report.get("acceptance_sampling"):
            scope = revision_scope(report["acceptance_sampling"], scope)
            if scope is None:
                return current, report, history, "insufficient_untouched_evidence"
            development = dict(scope, mode="development", mask_phase=1 + len(history) % 2)
            before = revision_feedback(evaluate(current, development))
        elif scope is not None:
            # The failed formal trial did not report which locked groups it inspected.
            return current, report, history, "scoring_unavailable"
        if progress:
            progress(f"第 {len(history)+1} 轮重荐：DeepSeek 正在根据上一轮初筛结果和偏差修改方案。")
        try:
            choice = request_revision(send, first["task"], current, previous_feedback, remaining, comparisons, before,
                                      protocol=protocol,tried=tried)
        except recoverable as error:
            if progress:
                progress(str(error))
            return current, report, history, "recommendation_unavailable"
        if choice is None:
            return current, report, history, "no_valid_new_recipe"
        choice["task"] = first["task"]
        tried.add(revision_key(choice))
        after = revision_feedback(evaluate(choice, development)) if development is not None else None
        if progress:
            progress(f"方案 {choice['id']} 已冻结，正在用原评分机制复跑初筛。")
        report = evaluate(choice, scope)
        evidence = revision_feedback(report)
        comparison = dict(previous_recipe=current["id"], recipe=choice["id"], before=before, after=after,
                          configuration=revision_configuration(choice), mask_phase=development["mask_phase"] if development else None,
                          formal_review=evidence)
        comparisons.append(comparison)
        history.append(dict(recipe=choice["id"], previous_formal_review=previous_feedback,
                            development_trial=comparison))
        current = choice
        if report.get("status", report.get("acceptance_sampling", {}).get("status")) == "checked":
            return current, report, history, "passed"
    return current, report, history, "scoring_unavailable" if history else "not_required"
