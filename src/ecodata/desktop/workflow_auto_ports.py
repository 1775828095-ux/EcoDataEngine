"""Complete scoped graph and prior bindings from verified local catalogue metadata."""
from copy import deepcopy
from hashlib import sha256

from ecodata.algorithms.prior_graph_replay import (
    BIAS_ALGORITHMS, BILINEAR_QUANTILE_REPLAY_STEPS, DAILY_QUANTILE_RECEIPTS_BY_PREFIX, OPT_IN, STATION_AFFINE, STATION_MONTHLY_RATIO,
    STATION_SERIES_BRIDGE, EXTREME_DAILY, EXTREME_DAILY_STEPS, _ALLOWED, station_series_grid_replay_steps,
    PROJECTED_QUANTILE_METHODS, NONNEGATIVE_SERIES_PROJECTION,
)
from ecodata.algorithms.grid_gap_quantile_prior import (
    CONSUMERS as GRID_GAP_QUANTILES, OPERATION as GRID_GAP_LINEAR,
    CUBIC as GRID_GAP_CUBIC, CUBIC_CONSUMERS as GRID_GAP_CUBIC_QUANTILES,
    NEAREST as GRID_GAP_NEAREST, NEAREST_CONSUMERS as GRID_GAP_NEAREST_QUANTILES,
)
from ecodata.algorithms.timed_points_grid_prior import OPERATION as POINTS_TO_GRID
from ecodata.algorithms.semantic_quantile_prior import SCOPES as SEMANTIC_QUANTILE_SCOPES
from ecodata.algorithms.spatial_quantile_prior import SCOPES as SPATIAL_QUANTILE_SCOPES
from ecodata.algorithms.point_scaling_replay import GRID_TO_POINTS, SURVEY_REPLAY_CONSUMERS, SURVEYED_ROLE
from ecodata.algorithms.station_grid_fusion import STATION_GRID_ALGORITHMS
from ecodata.algorithms import spike_ratio_replay


MEASURED = {"measured", "observation", "observations", "station_observations"}
HISTORY_ROLES = ("historical_simulation", "training_reference")
UNVERIFIED_PRIOR = "当前上游包含多源或尚未验证可重放的处理；未自动重拟合，也未套用旧系数"


def identity(label):
    if not isinstance(label, str) or not label.strip():
        return None
    return sha256(label.strip().encode()).hexdigest()


def is_measured_station_parent(source):
    """Admission hint only; the local reader must still verify the observations."""
    role = source.get("resource_role")
    return (not source.get("protected") and not source.get("training_view")
            and role in (None, "observations")
            and (role == "observations" or str(source.get("role", "")).casefold() in MEASURED))


def _root_sources(ref, nodes, bindings, visiting=()):
    if ref in bindings:
        return (bindings[ref],)
    if ref in visiting or ref not in nodes:
        return ()
    return tuple({source["id"]: source for parent in nodes[ref]["parents"]
                  for source in _root_sources(parent, nodes, bindings, (*visiting, ref))}.values())


def _history_root(ref, nodes, bindings, *, exact_cubic_quantile=False):
    seen = set()
    while ref in nodes:
        node = nodes[ref]
        if (ref in seen or node.get("algorithm") not in _ALLOWED or len(node["parents"]) != 1
                or (node.get("algorithm") == GRID_GAP_CUBIC and not exact_cubic_quantile)):
            return None
        seen.add(ref)
        ref, = node["parents"]
    return bindings.get(ref) if seen else None


def _variable_matches(resource, roots):
    if len(roots) != 1:
        supported = set.intersection(*(_names(root) for root in roots)) if roots else set()
    else:
        supported = _names(roots[0])
    given = _names(resource) - {"value"}
    if given & supported:
        return True
    # A conventional observation value column without a header physical name
    # is only an eligibility hint; actual per-row physical quantity is checked locally.
    return resource["variable"] == "value" and not given and bool(supported)


def _names(source):
    profile = source.get("field_profile") or {}
    return {name for name in (source.get("variable"), profile.get("physical_variable"),
                             profile.get("standard_name"), source.get("ecodata_resource_variable"))
            if isinstance(name, str) and name}


def _linked(resource, roots):
    link = identity(resource.get("ecodata_resource_for"))
    if not link:
        return False
    return any(source.get("application_source_identity") == link for source in roots)


def complete(graph, sources, resource_bindings):
    """Never invent choices or change an existing explicit parent or resource."""
    graph = deepcopy(graph)
    resources = dict(resource_bindings)
    bindings = {src["id"]: src for src in sources}
    nodes = {node["id"]: node for node in graph["nodes"]}
    from .workflow_gp_station_roles import auto_bind as station_gp_roles
    report = list(station_gp_roles(graph,sources,resources))
    from .workflow_raster_idw_targets import bind_targets

    report.extend(bind_targets(graph,sources,resources))
    from .workflow_station_centre_targets import bind_targets as bind_ordinary_targets

    report.extend(bind_ordinary_targets(graph,sources,resources))
    from ecodata.algorithms.prior_affine_weighted import roots as prior_blend_roots

    if (scoped:=prior_blend_roots(graph)) and scoped[1] in bindings and scoped[2] in bindings and "fitted_state" not in resources:
        root=bindings[scoped[1]]
        states=[item for item in sources if not item.get("protected") and item.get("resource_role")=="fitted_state"
                and item.get("variable")=="affine_slope" and _linked(item,(root,)) and _variable_matches(item,(root,))]
        if len(states)>1:
            raise ValueError("Earlier areal affine has multiple linked states; no unverified blend resource chosen")
        if len(states)==1:
            resources["fitted_state"]=states[0]["field_id"]
            report.append(dict(node=scoped[0],role="earlier_fixed_areal_affine_for_modeled_blend",field=states[0]["field_id"]))
    from ecodata.algorithms import station_affine_measured_fallback as affine_backup

    if len(graph["nodes"])==2:
        out=nodes.get(graph["output"],{})
        next_nodes=out.get("parents",[])
        first=nodes.get(next_nodes[0],{}) if len(next_nodes)==1 else {}
        if (out.get("algorithm")==affine_backup.FALLBACK and first.get("algorithm")==affine_backup.AFFINE
                and len(first["parents"])==1 and first["parents"][0] in bindings
                and out["parameters"].get("primary_index",0)==0):
            original=bindings[first["parents"][0]]
            options=[x for x in sources if x["id"]!=original["id"] and is_measured_station_parent(x)
                     and x.get("resource_role")=="observations" and _linked(x,(original,)) and _variable_matches(x,(original,))
                     and (x.get("field_profile") or {}).get("spatial_semantics")=="point"]
            if len(options)!=1:
                raise ValueError("Station affine fallback needs one unambiguous original current measured station backup")
            out["parents"].append(options[0]["id"])
            out["parameters"]={**out["parameters"],"primary_index":0}
            report.append(dict(node=out["id"],role="independent_current_measured_backup",field=options[0]["field_id"]))
        if (pair:=affine_backup.public_pair(graph)) and all(x in bindings for x in pair[1:]):
            a,root,backup=pair
            if nodes[a]["parameters"].get(OPT_IN) is False or "fitted_state" in resources:
                raise ValueError("Station affine fallback requires independent retained earlier raw model and measurements")
            main=bindings[root]
            bound={}
            for role in HISTORY_ROLES:
                choices=[x for x in sources if x.get("resource_role")==role and not x.get("protected")
                         and _linked(x,(main,)) and _variable_matches(x,(main,))
                         and (role not in resources or x["field_id"]==resources[role])]
                if len(choices)!=1:
                    raise ValueError(f"Station affine fallback needs one explicitly matched earlier resource ({role})")
                bound[role]=choices[0]["field_id"]
            if len(set(bound.values()))!=2:
                raise ValueError("Prior original model and independent measured station cannot reuse a file field")
            resources.update(bound)
            nodes[a]["parameters"]={**nodes[a]["parameters"],OPT_IN:True}
            report.append(dict(node=a,role="earlier_affine_before_measured_fallback",fields=bound))
    for node in tuple(graph["nodes"]):
        algorithm = node.get("algorithm")
        if algorithm == "fusion.residual" and len(node["parents"]) == 1:
            ancestry = _root_sources(node["parents"][0], nodes, bindings)
            if not ancestry:
                continue  # Graph validation diagnoses malformed/cyclic inputs.
            used = {root["id"] for root in ancestry}
            options = [source for source in sources
                       if source["id"] not in used and is_measured_station_parent(source)
                       and _variable_matches(source, ancestry)]
            linked = [source for source in options if _linked(source, ancestry)]
            candidates = linked or [source for source in options if not source.get("ecodata_resource_for")
                                    and source.get("binding_use") != "supporting_resource_only"]
            if len(candidates) != 1:
                raise ValueError("残差融合需要一份明确匹配背景的已核验独立站点实测；"
                                 + ("没有找到合格资料" if not candidates else "找到多份，未自动选用"))
            station, = candidates
            node["parents"].append(station["id"])
            report.append(dict(node=node["id"], role="measured_station_parent", field=station["field_id"]))
        if algorithm in STATION_GRID_ALGORITHMS and len(node["parents"]) == 1:
            parent, = node["parents"]
            roots = _root_sources(parent, nodes, bindings)
            if not roots:
                continue
            upstream = nodes.get(parent, {})
            source_ids = {root["id"] for root in roots}
            upstream_algorithm = upstream.get("algorithm")
            derived_point = upstream_algorithm in STATION_GRID_ALGORITHMS or (
                upstream_algorithm in {"fusion.series_missing_fallback", "reconstruction.daily_nearest",
                                       "reconstruction.daily_ffill", "reconstruction.daily_linear"}
                and any(is_measured_station_parent(root) for root in roots))
            if derived_point:
                if upstream_algorithm in STATION_GRID_ALGORITHMS and len(upstream["parents"]) == 2:
                    background = upstream["parents"][0]
                else:
                    grids = [source for source in sources if source["id"] not in source_ids
                             and not source.get("protected") and not source.get("training_view")
                             and source.get("binding_use") != "supporting_resource_only"
                             and source.get("resource_role") is None
                             and (source.get("field_profile") or {}).get("spatial_semantics") in {"grid_estimate","cell_mean"}
                             and _variable_matches(source, roots)]
                    gauges = [root for root in roots if is_measured_station_parent(root)]
                    linked_grids = [grid for grid in grids if any(_linked(gauge,(grid,)) for gauge in gauges)]
                    if linked_grids:
                        grids = linked_grids
                    if len(grids) != 1:
                        raise ValueError("站点补缺需要明确且唯一的对应格网，未替换已有站点产物")
                    background = grids[0]["id"]
                node["parents"] = [background, parent]
                report.append(dict(node=node["id"], role="daily_grid_background", graph_parent=background))
            else:
                geometry_parent = (upstream["parents"][1] if upstream_algorithm == "bridge.grid_to_points"
                                   and len(upstream["parents"]) == 2 else None)
                numerical_roots = (_root_sources(upstream["parents"][0], nodes, bindings)
                                   if geometry_parent else roots)
                options = [source for source in sources
                           if (source["id"] not in source_ids or source["id"] == geometry_parent)
                           and is_measured_station_parent(source) and _variable_matches(source, numerical_roots)]
                if geometry_parent is not None:
                    options = [source for source in options if source["id"] == geometry_parent]
                candidates = [x for x in options if _linked(x, numerical_roots)] or [
                    x for x in options if not x.get("ecodata_resource_for")
                    and (x.get("binding_use") != "supporting_resource_only" or x["id"] == geometry_parent)]
                if len(candidates) != 1:
                    raise ValueError("站点格网日降水融合需要唯一实测站点和独立格网背景；未自动猜测")
                source, = candidates
                node["parents"].append(source["id"])
                report.append(dict(node=node["id"], role="daily_measured_station_parent", field=source["field_id"]))
                from ecodata.algorithms.station_grid_area_affine import A as AREA_AFFINE, CONSUMERS as AREA_CONSUMERS

                prior_areal_affine = upstream_algorithm == AREA_AFFINE and algorithm in AREA_CONSUMERS
                if (upstream_algorithm in {"bias.prior_series_ratio", "bias.prior_series_monthly_ratio"} or prior_areal_affine) \
                        and len(upstream.get("parents", ())) == 1 and upstream["parents"][0] in bindings and "fitted_state" not in resources:
                    # A fully checked NetCDF state contains both the numerical
                    # coefficient and its month axis. They are one resource,
                    # not two competing fitted models. Another file with a
                    # real monthly coefficient remains ambiguous and refused.
                    coefficient = ("affine_slope" if prior_areal_affine else
                                   "monthly_ratio" if upstream_algorithm == "bias.prior_series_monthly_ratio" else None)
                    states = [item for item in sources if not item.get("protected")
                              and item.get("resource_role") == "fitted_state"
                              and (coefficient is None or item.get("variable") == coefficient)
                              and _linked(item, numerical_roots) and _variable_matches(item, numerical_roots)]
                    if len(states) > 1:
                        raise ValueError("待回放的上游订正有多份固定历史状态；未自动选用")
                    if len(states) == 1:
                        resources["fitted_state"] = states[0]["field_id"]
                        report.append(dict(node=upstream["id"],
                                           role="earlier_fixed_areal_affine_state" if prior_areal_affine else "earlier_fixed_ratio_state",
                                           field=states[0]["field_id"]))
        if algorithm not in BIAS_ALGORITHMS or len(node["parents"]) != 1:
            continue
        params = node.get("parameters", {})
        parent = node["parents"][0]
        if not isinstance(params, dict) or parent not in nodes:
            # A bias correction directly enclosing the raw source uses the
            # existing non-replay protocol. Malformed references are diagnosed later.
            continue
        from ecodata.algorithms.two_original_station_affine import PEER, public_pair as two_model_affine

        if (pair := two_model_affine(graph)) and pair[0]==node["id"]:
            if params.get(OPT_IN) is False or "fitted_state" in resources:
                raise ValueError("Two-model station calibration requires checked earlier original simulations and independent measurements")
            _,first,second=pair
            bound={}
            for role,ref in (("historical_simulation",first),("training_reference",first),(PEER,second)):
                raw=bindings[ref]
                choices=[src for src in sources if src.get("resource_role")==role and not src.get("protected")
                         and _linked(src,(raw,)) and _variable_matches(src,(raw,))
                         and (role not in resources or src["field_id"]==resources[role])]
                if len(choices)!=1:
                    raise ValueError(f"Two-model station calibration needs one unambiguous earlier resource ({role}) for each original source")
                bound[role]=choices[0]["field_id"]
            if len(set(bound.values()))!=3:
                raise ValueError("Two-model station calibration inputs must be distinct file fields")
            resources.update(bound)
            node["parameters"]={**params, OPT_IN:True}
            evidence=("verified_actual_two_model_station_affine" if algorithm==STATION_AFFINE
                      else "verified_actual_two_model_station_ratio")
            report.append(dict(node=node["id"],role=evidence,fields=bound))
            continue
        survey_root = None
        candidate = nodes[parent]
        # MAD is not a general replayable operation. Reject other scopes
        # even before consumer-specific routes can reuse earlier bindings.
        exact_spike = spike_ratio_replay.public_prefix(graph, node)
        if not exact_spike and spike_ratio_replay.has_ancestor(nodes, (parent,), operation_key="algorithm"):
            raise ValueError(UNVERIFIED_PRIOR)
        if (algorithm in SURVEY_REPLAY_CONSUMERS and candidate["algorithm"] == GRID_TO_POINTS
                and len(candidate["parents"]) == 2):
            model_id, survey_id = candidate["parents"]
            survey = bindings.get(survey_id, {})
            if model_id != survey_id and not survey.get("protected") and survey.get("role") == SURVEYED_ROLE:
                survey_root = bindings.get(model_id)
        if algorithm == EXTREME_DAILY:
            if candidate["algorithm"] not in EXTREME_DAILY_STEPS:
                if params.get(OPT_IN) is True:
                    raise ValueError("极值历史重放目前只支持已核验的单步日最近、前向或有界干日线性补缺")
                continue
            if len(candidate["parents"]) != 1 or candidate["parents"][0] not in bindings:
                raise ValueError("极值历史重放只支持已核验单步和同一个原始模型源")
        if algorithm in {"bias.xsdba_eqm", "bias.xsdba_qdm"} and survey_root is None:
            step = nodes[parent]
            allowed = {"units.harmonize"} | {operation for operation, supported in
                       DAILY_QUANTILE_RECEIPTS_BY_PREFIX.items() if algorithm in supported}
            if algorithm == "bias.xsdba_eqm":
                allowed.update({"bridge.select_time", POINTS_TO_GRID})
            else:
                allowed.update(BILINEAR_QUANTILE_REPLAY_STEPS | {POINTS_TO_GRID})
            if algorithm in GRID_GAP_QUANTILES:
                allowed.add(GRID_GAP_LINEAR)
            if algorithm in GRID_GAP_CUBIC_QUANTILES:
                allowed.add(GRID_GAP_CUBIC)
            if algorithm in GRID_GAP_NEAREST_QUANTILES:
                allowed.add(GRID_GAP_NEAREST)
            if algorithm in PROJECTED_QUANTILE_METHODS:
                allowed.add(NONNEGATIVE_SERIES_PROJECTION)
            allowed.update(op for op, consumers in SEMANTIC_QUANTILE_SCOPES.items() if algorithm in consumers)
            allowed.update(op for op, consumers in SPATIAL_QUANTILE_SCOPES.items() if algorithm in consumers)
            if step["algorithm"] not in allowed:
                if params.get(OPT_IN) is True:
                    raise ValueError("当前 EQM/QDM 仅支持各自已核验的单步单位、选时、双线性、完整有界 UTC 聚合或短日缺口历史重放")
                continue
            if len(step["parents"]) != 1 or step["parents"][0] not in bindings:
                raise ValueError("EQM/QDM 的这类历史重放只支持单步处理和原始源；未套用旧历史")
        if params.get(OPT_IN) is False or "fitted_state" in resources:
            raise ValueError("偏差订正接在上游处理后，不能跳过同上游历史重放或直接沿用旧拟合系数")
        exact_cubic_quantile = (algorithm in GRID_GAP_CUBIC_QUANTILES and candidate["algorithm"] == GRID_GAP_CUBIC
                           and len(candidate["parents"]) == 1 and candidate["parents"][0] in bindings)
        root = bindings.get(candidate["parents"][0]) if exact_spike else (
            survey_root or _history_root(parent, nodes, bindings, exact_cubic_quantile=exact_cubic_quantile))
        if root is None:
            raise ValueError(UNVERIFIED_PRIOR)
        bound = {}
        for role in HISTORY_ROLES:
            if role in resources:
                bound[role] = resources[role]
                continue
            candidates = [src for src in sources
                          if src.get("resource_role") == role and not src.get("protected")
                          and _linked(src, (root,)) and _variable_matches(src, (root,))]
            if len(candidates) > 1:
                raise ValueError(f"找到多份匹配的先期资料（{role}），未自动选用")
            if len(candidates) == 1:
                bound[role] = candidates[0]["field_id"]
        if set(bound) != set(HISTORY_ROLES):
            missing = ", ".join(role for role in HISTORY_ROLES if role not in bound)
            raise ValueError(f"缺少与上游原始源匹配的先期资料（{missing}）；未沿用旧系数")
        if len(set(bound.values())) != 2:
            raise ValueError("历史模拟和独立实测参考不能使用同一个字段")
        # Insert only the reviewed daily precipitation estimator. Metadata is
        # an admission hint; the actual target, history and physical intervals
        # must still pass the numerical binder on both paths.
        first = nodes[parent]
        if (first["algorithm"] in station_series_grid_replay_steps(algorithm)
                and first["parents"] == [root["id"]]):
            checked_fields = {item["field_id"]:item for item in sources}
            model_profile = root.get("field_profile") or {}
            gauge = checked_fields.get(bound["training_reference"], {})
            gauge_profile = gauge.get("field_profile") or {}
            precipitation = {"precipitation_amount", "rainfall_amount"}
            if (model_profile.get("spatial_semantics") == "grid_estimate"
                    and gauge_profile.get("spatial_semantics") == "point"
                    and model_profile.get("physical_variable") in precipitation
                    and gauge_profile.get("physical_variable") == model_profile.get("physical_variable")):
                slot = ("affine" if algorithm == STATION_AFFINE else "monthly_ratio" if algorithm == STATION_MONTHLY_RATIO else "ratio")
                bridge_id = f"auto_{slot}_station"
                suffix = 1
                while bridge_id in nodes or bridge_id in bindings:
                    bridge_id = f"auto_{slot}_station_{suffix}"
                    suffix += 1
                bridge = dict(id=bridge_id, algorithm=STATION_SERIES_BRIDGE, parents=[parent],
                              parameters=dict(series_kind="daily_precipitation"))
                graph["nodes"].insert(graph["nodes"].index(node), bridge)
                nodes[bridge_id] = bridge
                node["parents"] = [bridge_id]
                report.append(dict(node=bridge_id, role=f"verified_station_{slot}_bridge", field=gauge["field_id"]))
        resources.update(bound)
        node["parameters"] = {**params, OPT_IN: True}
        report.append(dict(node=node["id"], role="same_upstream_prior", fields=bound))
    return graph, resources, report
