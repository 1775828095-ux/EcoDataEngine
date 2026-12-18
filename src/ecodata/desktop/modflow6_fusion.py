"""Projected static fields use the platform Registry, evidence agent and blocked review."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib

import numpy as np
import xarray as xr
from pyproj import Transformer
from scipy.spatial import cKDTree

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.fusion_agent_evidence import Evidence
from ecodata.algorithms.platform_search import BlockedReference, BlockedSearchValidation, platform_registry
from ecodata.algorithms.registered_graph import (execute_field_graph, graph_signature,
    run_evidence_agent, recommendation_session, validate)
from ecodata.core.exceptions import EcoDataError
from ecodata.core.schemas import EcoDataBundle
from ecodata.evaluation.blocked_confirmation import review, unavailable
from ecodata.evaluation.quality_gates import ResultQualityGate

ERRORS = (ValueError, KeyError, TypeError, RuntimeError, EcoDataError, ArithmeticError)
FILL = "fusion.series_missing_fallback"
WEIGHT = "fusion.primary_weighted_mean"


def _check(a, name):
    data = a.values
    if np.isinf(data).any() or (name == "hydraulic_conductivity" and (data <= 0).any()):
        raise ValueError(f"{name} 含无效值或非正传导系数")
    if name == "recharge" and (data < 0).any():
        raise ValueError("补给强度不能为负")
    if name.startswith("initial_concentration") and (data < 0).any():
        raise ValueError("初始溶质浓度不能为负")
    if name == "initial_temperature" and (data < -273.15).any():
        raise ValueError("初始温度低于绝对零度")


def supplement(job):
    """Join only same-source, non-conflicting cells before either holdout is frozen."""
    base, peer, ref, extra = job
    for f in (base, peer, *([ref] if ref else [])):
        _check(f.values, base.name)
    audit = []
    for f in extra:
        parent = next((p for p in (peer, base, ref) if p and p.source == f.source), None)
        if not parent or (parent is ref and parent.metadata["provenance"] != f.metadata.get("provenance")):
            raise ValueError("补样需要与原输入相同的 source_id 和参考来源属性")
        _check(f.values, base.name)
        a, b = parent.values, f.values
        joint = a.notnull() & b.notnull()
        if bool(((a != b) & joint).any()):
            raise ValueError(f"{f.path} 与已有 {f.source} 记录冲突")
        added = a.isnull() & b.notnull()
        audit.append(dict(file=f.path, role=parent.role, added=int(added.sum()), duplicates=int(joint.sum())))
        parent.values = a.where(~added, b)
    for left, right in [(base, peer)] + ([(base,ref),(peer,ref)] if ref else []):
        overlap = np.isfinite(left.values.values) & np.isfinite(right.values.values)
        if not overlap.any() or np.array_equal(left.values.values[overlap], right.values.values[overlap]):
            raise ValueError(f"{base.name} 没有可辨别的共同输入或参考为原场副本")
    return audit


def _nearest(a, xy):
    data = a.values.ravel().copy()
    valid = np.isfinite(data)
    if valid.sum()<4:
        raise ValueError("有效格点少于 4 个，不能构造空间对照")
    if not valid.all():
        _, indices = cKDTree(xy[valid]).query(xy[~valid])
        data[~valid] = data[valid][indices]
    return a.copy(data=data.reshape(a.shape))


def _graph(op, **params):
    return dict(nodes=[dict(id="combine", algorithm=op, parents=["source:0","source:1"],
                            parameters=params)], output="combine")


def _score_view(a, mask, ll, name):
    idx = np.flatnonzero(mask)
    return xr.DataArray(a.values.ravel()[idx], dims="site", name=name, attrs={"units":a.attrs["units"]},
                        coords={"site":idx, "lon":("site",ll[0][idx]), "lat":("site",ll[1][idx])})


def _metrics(score):
    return dict(rmse=score["RMSE"], mae=score["MAE"], points=score["denominator"],
                block_rmse=score["objective"], sufficient=score["block_support"]["sufficient"])


def fuse(grid, job, provider, progress, *, centers=None, scope=None):
    base, peer, ref, _ = job
    name = base.name
    unit = base.values.attrs["units"]
    before = int((base.values.notnull() & peer.values.notnull()).sum())
    additions = supplement(job)
    a, b = base.values, peer.values
    gap = ~np.isfinite(a.values)
    original = grid[name]
    x, y = np.meshgrid(grid.x, grid.y) if centers is None else centers
    xy = np.column_stack((x.ravel(), y.ravel()))
    ll = Transformer.from_crs(grid.attrs["crs"],4326,always_xy=True).transform(*xy.T)
    task = dict(field=name, unit=unit, supplements=additions, pairs_before=before,
                pairs_after=int((a.notnull() & b.notnull()).sum()), original_gaps=int(gap.sum()),
                basis=ref.metadata["provenance"] if ref else "masked_primary_recovery",
                default="single", candidates=[], provider="configured" if provider else "offline")
    progress(f"{name} 配对补样 {before} → {task['pairs_after']}，正在预留空间复核位置")
    baseline = _nearest(a, xy)
    if gap.any() and not ref and not (gap & np.isfinite(b.values)).any():
        task["review"] = unavailable("原缺口无辅助源覆盖，未采用双源融合")
        return baseline,task
    truth = ref.values if ref else a
    # Use all available points, not a cropped preview. Both masks precede any requests.
    if centers is None:
        row, col = np.indices(a.shape)
    else:
        row = np.argsort(np.lexsort((x,y)))
        col = np.zeros_like(row)
    eligible = np.isfinite(truth.values)
    if ref:
        select = eligible & ((row + 2*col) % 3 == 0)
        final = eligible & ((row + 2*col) % 3 == 1)
    else:
        select = eligible & ((row+2*col)%7 == 0)
        final = eligible & ((row+2*col)%7 == 3)
    task.update(selection_count=int(select.sum()), confirmation_count=int(final.sum()),
                overlap=int((select & final).sum()),
                confirmation_sha256=hashlib.sha256(np.packbits(final).tobytes()).hexdigest())
    if (not select.any() or not final.any() or not (eligible & ~(select | final)).any()
            or not ref and (eligible & ~(select | final)).sum()<4):
        task["review"] = unavailable("缺少足够的开发、选型或独立确认位置")
        return baseline, task
    selection = BlockedSearchValidation(_score_view(truth,select,ll,name).assign_attrs(split="search_validation"),
                                        name,axes=["space"])
    confirmation = BlockedReference(_score_view(truth,final,ll,name).assign_attrs(split="independent_validation"),
                                    name,axes=["space"])
    def score(field, validation, mask):
        return validation(_score_view(field, mask, ll, name).to_dataset())
    dev = a if ref else a.where(~(select | final))
    control = _nearest(dev, xy)
    comparator = score(control, selection, select)
    comparator_source = "primary"
    if ref:
        alternate = _nearest(b,xy)
        peer_score = score(alternate,selection,select)
        task["single_source_scores"] = dict(primary=_metrics(comparator),support=_metrics(peer_score))
        if peer_score["objective"] < comparator["objective"]:
            comparator_source = "support"
            comparator = peer_score
    task["comparison_source"] = comparator_source
    task["baseline"] = _metrics(comparator)
    registry = platform_registry()
    concentration = name.startswith("initial_concentration")
    nonnegative = concentration or name in {"hydraulic_conductivity","recharge"}
    attrs = dict(physical_variable=name, units=unit, data_kind="continuous",
                 spatial_semantics=a.attrs.get("spatial_semantics","grid_estimate"),
                 temporal_semantics=a.attrs.get("temporal_semantics","steady_state"))
    if scope and "period_origin" in scope:
        attrs.update(temporal_semantics="instantaneous", period_origin=scope["period_origin"])
        if concentration:
            attrs["solute_name"] = scope["solute_name"]
    def data(v):
        if centers is not None:
            return xr.Dataset({name:(("cell",),v.values,attrs)},
                              coords={"cell":a.cell,"x":("cell",x),"y":("cell",y)},
                              attrs=dict(crs=grid.attrs["crs"],structure="mesh"))
        return xr.Dataset({name:(("y","x"),v.values,attrs)},coords={"x":x[0],"y":y[:,0]},
                          attrs=dict(crs=grid.attrs["crs"], structure="grid"))
    def context(left, right):
        return AlgorithmContext(tuple(EcoDataBundle(data(v)) for v in (left,right)),name,"continuous",
                                parameters=dict(grid_gap_recovery=bool(gap.any())),
                                model_constraints=dict(unit=unit,nonnegative=nonnegative))

    def apply(graph, left, right, *, frozen=False):
        ds, trace = execute_field_graph(graph, registry, context(left,right),
                                        auto_bridge=not frozen, prebridged=frozen, delivery_unit=unit)
        resolved = trace[-1].get("resolved_graph",graph)
        ancestry = {"source:0":{0}, "source:1":{1}}
        for node in resolved["nodes"]:
            ancestry[node["id"]] = set().union(*(ancestry[p] for p in node["parents"]))
        if ancestry[resolved["output"]] != {0,1}:
            raise ValueError("融合输出必须绑定主源和辅助源")
        out = ds[name]
        source = data(left)[name]
        if (out.dims != a.dims or not all(k in out.coords and out[k].equals(source[k]) for k in source.coords)
                or out.attrs.get("physical_variable") != name or ds.attrs.get("crs") != grid.attrs["crs"]):
            raise ValueError("图输出的网格、物理量或坐标系不匹配")
        check = ResultQualityGate().validate(data(left),ds,variable=name,expected_output_unit=unit)
        if check["status"]=="BLOCK":
            raise ValueError("算法输出未通过平台质量检查")
        _check(out,name)
        if not ref:
            # Preserve observed primary cells. Interpolate only after the donor has acted.
            usable = left.isnull() & right.notnull() & out.notnull()
            out = _nearest(left.where(~usable,out),xy)
        if not np.isfinite(out.values).all():
            raise ValueError("融合结果未覆盖全部模型单元")
        return out, resolved, trace[-1]["connection"]["route"]

    best = None
    seen = set()
    def trial(option, origin="provider"):
        nonlocal best
        graph = option["graph"]
        row = dict(origin=origin,graph=graph)
        task["candidates"].append(row)
        try:
            sig = graph_signature(graph)
            if sig in seen:
                raise ValueError("重复的算法图")
            seen.add(sig)
            field, resolved, route = apply(graph,dev,b)
            metrics = score(field, selection, select)
            row.update(status="PASS", scores=_metrics(metrics), resolved=resolved, route=route)
            if best is None or metrics["objective"] < best[0]["objective"]:
                best = metrics, resolved, origin
            progress(f"{name} 已试跑 " + " → ".join(n["algorithm"] for n in resolved["nodes"]))
            return dict(status="PASS", scores=row["scores"], baseline=task["baseline"],
                        improved=metrics["objective"] < comparator["objective"])
        except ERRORS as exc:
            row.update(status="REJECTED", error=str(exc)[:500])
            return dict(status="REJECTED",error=row["error"])

    if provider:
        # The online evidence object never receives a confirmation label or the reference field.
        exposed = ~(select | final)
        samples = Evidence({"source:0":dev.values[exposed],"source:1":b.values[exposed]},
                           xy[exposed.ravel()], {}, {})
        model = "GWT" if concentration else "GWE" if name=="initial_temperature" else "GWF"
        protocol = dict(model="MODFLOW 6 "+model, field=name, unit=unit, scope=scope,
                        grid="same projected x/y in metres" if centers is None else "matching polygon centroids (metres)",
                        goal="blend two estimates against withheld references" if ref else
                             "fill missing source:0 cells from source:1 while retaining original primary values",
                        frozen_positions_excluded=True, primary="source:0", support="source:1")
        def propose(message):
            progress(f"{name} · 正在请求 DeepSeek 第 {message['turn']} 轮方案")
            return provider(dict(message,modflow6=protocol))
        with TemporaryDirectory() as folder, recommendation_session(propose):
            receipt=run_evidence_agent(registry,context(dev.where(exposed),b.where(exposed)),
                dict(task="spatial",unit=unit),Path(folder),evidence=samples,trial=trial,
                baseline=task["baseline"],components={},resources=(),on_wait=lambda _:None)
        task["agent"] = dict(stop=receipt["stop_reason"],development_samples=receipt["sample_count"],
                             registered=len(registry.specs()),confirmation_sent=False,
                             turns=[{k:r[k] for k in ("turn","action","request_sha256","error") if k in r}
                                    for r in receipt["attempts"]], trials=receipt["development_trials"])
        if receipt["attempts"] and all("error" in r for r in receipt["attempts"]):
            task["provider_error"]="未取得有效的线上推荐。"
    # Registered local comparators remain eligible when offline or after a failed proposal.
    options = [_graph(FILL,primary_index=0)]
    if ref:
        options.extend(_graph(WEIGHT, primary_index=i, primary_share=p)
                       for i in (0,1) for p in (.6,.75,.9))
        if gap.any():
            for share in (.6,.75,.9):
                fill = _graph(FILL,primary_index=0)["nodes"][0]
                blend = dict(id="blend",algorithm=WEIGHT,parents=["combine","source:1"],
                             parameters=dict(primary_index=0,primary_share=share))
                options.append(dict(nodes=[fill, blend],output="blend"))
    for graph in options:
        if graph_signature(graph) not in seen:
            trial(dict(graph=validate(graph,registry,2)), origin="registry")
    if best is None:
        task["review"]=unavailable("无通过实际试跑的双源图")
        return baseline,task
    metrics, frozen, origin = best
    task.update(selected_graph=frozen, selected_origin=origin)
    from . import spatial_group_policy as routing
    from .group_graph_trials import GraphTrials
    graphs = {graph_signature(frozen):frozen}
    incumbent = next(iter(graphs))
    active = False
    def routed(left, right, *, publish=False):
        uniform = apply(frozen,left,right,frozen=True)[0]
        if not active:
            return uniform
        main = _nearest(left,xy)
        values = {incumbent:uniform.values, "primary":main.values}
        if ref:
            values["support"] = _nearest(right,xy).values
        def resolve(key,index):
            if key not in values:
                values[key] = apply(graphs[key],left,right,frozen=True)[0].values
            return values[key].flat[index]
        result, counts = routing.deploy(policy,main.values,right.values,x,y,uniform.values,resolve)
        if not ref:
            result = np.where(np.isfinite(left.values),left.values,result)
        output = uniform.copy(data=result)
        _check(output,name)
        if publish:
            policy["assignment_counts"] = counts
        return output

    # No independent reference means the labels are masked primary values.
    # The features then use a primary-only interpolation, never the held values.
    try:
        fields = {"primary":control.values,incumbent:apply(frozen,dev,b,frozen=True)[0].values}
        if ref:
            fields["support"] = alternate.values
        def trials(index):
            def execute(key, graph):
                out, resolved, route = apply(graph,dev,b)
                graphs[key] = resolved
                return out.values.flat[index],dict(route=route)
            seeds = [r["resolved"] for r in task["candidates"] if r.get("status")=="PASS"]
            submit = provider if getattr(provider,"supports_group_graphs",False) is True else None
            return GraphTrials(name,unit,2,execute,seeds,positive=nonnegative,progress=progress,
                               provider=submit,context=protocol if submit else None)
        policy = routing.fit(control.values,b.values,x,y,truth.values,select,fields,
                             base=comparator_source,incumbent=incumbent,trials=trials)
        task["spatial_policy"] = policy
        if policy["status"]=="FROZEN":
            policy["resolved_graphs"] = graphs
            active = True
            proposed = score(routed(dev,b),selection,select)
            if proposed["objective"] < min(metrics["objective"],comparator["objective"]):
                metrics = proposed
                task.update(selected_origin="spatial_policy",uniform_graph=frozen,
                            selected_policy=dict(tree=policy["tree"],branches=policy["branches"],
                                                 recipes=policy["group_optimization"]["recipes"]))
            else:
                active = False
                policy["status"] = "KEEP_UNIFORM"
    except ERRORS as exc:
        active = False
        task["spatial_policy"] = dict(status="UNAVAILABLE",reason=str(exc)[:300])
    try:
        test = a if ref else a.where(~final)
        candidate = routed(test,b)
        single = _nearest(test if comparator_source=="primary" else b,xy)
        assessed = score(candidate,confirmation,final)
        comparison = score(single,confirmation,final)
        task.update(confirmation=_metrics(assessed), confirmation_baseline=_metrics(comparison))
        accepted = not active or routing.confirm(policy,x,y,truth.values,final,candidate.values,single.values,name,unit)
        gate = review(metrics,comparator,assessed,comparison,quality_pass=accepted)
        task["review"] = {k:gate[k] for k in ("version","recommended","status","decision",
                                             "confirmation_used_for_search","confirmation_retries")}
        if gate["recommended"]:
            if not ref and not gap.any():
                task["review"].update(recommended=False,status="RECOVERY_ONLY",decision="KEEP_BASELINE",
                                      reason="主源完整，遮点试跑仅检验恢复能力，需独立参考才能改写已有值")
                return a,task
            output = routed(a,b,publish=True)
            # Confirm the delivered field actually depends on the donor. Keep the control local.
            mask = np.isfinite(b.values) & (gap if not ref else True)
            if not active and len(frozen["nodes"])==1 and frozen["nodes"][0]["algorithm"]==FILL:
                depends = mask & (output.values == b.values)
            else:
                control_peer = b.where(~mask,baseline)
                without = routed(a,control_peer)
                depends = mask & (output.values != without.values)
            changed = depends & (output.values != baseline.values)
            task["changed_cells"] = int(changed.sum())
            if changed.any():
                task["default"]="fusion"
                return original.copy(data=output.values),task
            task["review"].update(recommended=False,status="NO_EFFECT",decision="KEEP_BASELINE")
    except ERRORS as exc:
        task["review"]=unavailable(str(exc))
    return baseline,task
