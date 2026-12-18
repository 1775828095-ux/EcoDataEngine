"""Single decision for the delivered data field, separate from native project acceptance."""
from math import sqrt


def supported(model_id):
    from .discovery import MODELS
    key = str(model_id).strip().casefold().replace(" ", "")
    return key in MODELS or key in {"swat", "swat+", "wrf_chem"}


def can_deliver(task, report, search, model_id, *, static=False):
    if (not supported(model_id) or task.get("action", "fusion") != "fusion"
            or task.get("validation_station_tasks") or task.get("holdout_lock_error")
            or (search or {}).get("delivery_status") != "BASELINE_RETAINED"
            or not (report.get("delivery_review") or {}).get("recommended")):
        return False
    if static:
        return (report.get("status") == "FROZEN" and report.get("accuracy_confirmed") is True
                and report.get("reference_basis") == "independent_spatial_reference")
    reserve = task.get("mutation_reservation") or {}
    return bool(reserve.get("status") == "RESERVED" and reserve.get("frozen_before_recommendation_review")
                and report.get("verdict") in {"DYNAMIC_VALIDATED", "GLOBAL_RETRY_VALIDATED"}
                and (report.get("batch_review") or {}).get("status") == "checked")


def pooled_metrics(blocks, side="candidate"):
    """Use the actual sealed observations for display, without changing equal-block selection."""
    rows = [b[side] for b in blocks if b.get(side)]
    count = sum(r["count"] for r in rows)
    if not count:
        return {}
    return dict(count=count, RMSE=sqrt(sum(r["RMSE"]**2*r["count"] for r in rows)/count),
                MAE=sum(r["MAE"]*r["count"] for r in rows)/count)


def used_steps(report):
    counts = report.get("assignment_counts") or report.get("deployed_candidate_counts") or {}
    graphs = report.get("candidate_graphs") or report.get("graphs") or {}
    recipes = (report.get("group_optimization") or {}).get("recipes", {})
    seen, steps = set(), []

    def visit(key):
        if key in seen or key == "outside_joint_support":
            return
        seen.add(key)
        if key in recipes:
            for parent in recipes[key]["parents"]:
                visit(parent)
            steps.append("spatial.blend")
        elif key in graphs:
            steps.extend(n["algorithm"] for n in graphs[key]["nodes"])
        elif key in {"primary_grid", "secondary_grid", "primary", "secondary", "original_background"}:
            steps.append("spatial.source")
        elif key == report.get("candidate_graph_key"):
            steps.extend(report.get("candidate_steps") or [])
        elif "." in key:
            steps.append(key)

    for key, count in counts.items():
        if count:
            visit(key)
    return list(dict.fromkeys(steps))


def accept(search, report, filename):
    """Keep the old search as evidence. Its winning row no longer describes the default."""
    gate = report["delivery_review"]
    steps = used_steps(report)
    metrics = report["confirmation_metrics"]
    key = "regime.dynamic_partition"
    family = report["delivered_family"]
    previous = {k:search.get(k) for k in ("best", "selected_graph", "delivery_status",
                                          "post_mutation_acceptance", "evidence")}
    previous["selected_key"] = next((r["key"] for r in search["rankings"] if r["selected"]), None)
    search["uniform_search"] = previous
    search["rankings"] = [dict(r, selected=False) for r in search["rankings"]]
    graph = dict(key=key, records={key:dict(operation=key, parents=[], parameters={})},
                 tree=report.get("frozen_tree") or report.get("tree"),
                 graphs=report.get("candidate_graphs") or report.get("graphs"),
                 recipes=(report.get("group_optimization") or {}).get("recipes", {}))
    status = "GROUP_POLICY_ACCEPTED"
    delivery = dict(status=status, steps=steps, metrics=metrics, family=family,
                    default_file=filename, basis=report["reference_basis"])
    evidence = dict(delivery_status=status, selected_family=family, delivered_graph_key=key,
                    recommendation_review=gate, reference_basis=delivery["basis"],
                    post_mutation_acceptance=gate)
    search.update(delivery_status=status, previous_delivery_status=previous["delivery_status"],
                  selected_graph=graph, best=dict(key=key, metrics=metrics, source_family=family),
                  delivered_graph=graph, delivered_best=dict(key=key, metrics=metrics, source_family=family),
                  group_policy=report, group_delivery=delivery, evidence=evidence,
                  post_mutation_acceptance=gate)
    return delivery
