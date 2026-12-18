"""Sample aligned native frames for selection, then deploy one audited pointwise graph."""
from pathlib import Path
import json
import shutil

import netCDF4
import numpy as np
import pandas as pd
import psutil
import xarray as xr
from rasterio.windows import Window, transform

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.paired_station_search import infer_nonnegative
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.streaming_deployment import predict_frozen, stream_frozen_graph, _layout
from ecodata.core.schemas import EcoDataBundle
from ecodata.evaluation import blocked_confirmation as confirmation
from ecodata.spatial.regridding import reconstruction_grid_input
from . import recipe_trials
from .scan import local_member
from .windowed_grid_recipe import BLOCK, held_grid


def _graph(index, nonnegative, share=None):
    records = {f's{i}': dict(operation='source', parents=[], parameters=dict(source=f'source{i}'))
               for i in range(2)}
    params = dict(primary_index=index)
    operation = 'fusion.series_missing_fallback'
    if share is not None:
        operation = 'fusion.primary_weighted_mean'
        params.update(primary_share=share)
    records['f'] = dict(operation=operation, parents=['s0', 's1'], parameters=params)
    if nonnegative:
        records['p'] = dict(operation='constraint.series_nonnegative', parents=['f'], parameters={})
    return dict(key='p' if nonnegative else 'f', records=records)


def _partition(task, a, b, window, times):
    shared, held = held_grid(a, b, window, times, allow_topup=task.get('shared_sample_partition', False))
    expected = dict(window=[shared.col_off, shared.row_off, shared.width, shared.height], times=held)
    reserve = task.get('mutation_reservation', {})
    dev = task.get('recipe_review_units', {}).get('times', [])
    sealed = held[len(dev):]
    stamps = lambda pairs: [str(pd.Timestamp(a.times[t])) for t, _ in pairs]
    if (task.get('holdout_lock_error') or task.get('locked_holdout') != expected
            or reserve.get('status') != 'RESERVED' or not reserve.get('frozen_before_recommendation_review')
            or not dev or not sealed or dev != held[:len(dev)]
            or stamps(dev) != reserve.get('recommendation_review_times')
            or stamps(sealed) != reserve.get('confirmation_times')
            or stamps(sealed) != task.get('mutation_confirmation_times')
            or max(stamps(dev)) >= min(stamps(sealed))):
        raise ValueError('无法确认推荐、选优与封存时段隔离，停止分块交付')
    before = [pair for pair in dev if pd.Timestamp(a.times[pair[0]]).date()
              < pd.Timestamp(a.times[sealed[0][0]]).date()]
    if not before:
        raise ValueError("开发和确认必须按独立日期划分")
    return before, sealed


def _summaries(scores, unit):
    blocks = [dict(block=s['unit'], candidate=s['candidate'], baseline=s['baseline']) for s in scores]
    pair = confirmation._trial_summaries(blocks, unit, True)
    support = pair[0]['block_support']
    for row in support['blocks']:
        row['times'] = [row['id'].split('/')[0]]
        row['resampling_unit'] = row['times'][0][:10]
    return pair


def _stream_graph(graph, positive):
    """Compile only already aligned operations that commute with slicing."""
    from ecodata.algorithms.streaming_deployment import TIME_SEPARABLE
    ids = {"source:0":"s0","source:1":"s1"}
    records = {f"s{i}":dict(operation="source",parents=[],parameters=dict(source=f"source{i}")) for i in range(2)}
    for i,node in enumerate(graph["nodes"]):
        op = node["algorithm"]
        if op not in TIME_SEPARABLE or (op=="constraint.series_nonnegative" and not positive):
            raise ValueError("Operation requires unsliced data or a different physical contract")
        name = f"n{i}"
        records[name] = dict(operation=op,parents=[ids[k] for k in node["parents"]],parameters=node["parameters"])
        ids[node["id"]] = name
    return dict(key=ids[graph["output"]],records=records)


def _groups(panels, predictions, task, key, progress, geo=None, *, execute=None,positive=False):
    from ecodata.algorithms.dynamic_regime_selection import build_observable_pair_frame
    from .recommendations import recommend_regime_plan
    days = pd.DatetimeIndex([p[0].split('/')[0] for p in panels]).normalize()
    unique = days.unique().sort_values()
    if len(unique) < 6:
        return dict(verdict='UNAVAILABLE', development_days=len(unique))
    rows, dates, truth, locations = [], [], [], []
    preds = {k: [] for k in predictions}
    for i, (_, inputs, reference) in enumerate(panels):
        valid = np.flatnonzero(np.isfinite(reference))
        pos = valid[np.linspace(0, len(valid)-1, min(64,len(valid)), dtype=int)]
        locations.append(pos)
        rows.append(build_observable_pair_frame(*[x.flat[pos] for x in inputs],
            extra=geo(panels[i][0],reference.shape,pos) if geo else None))
        dates.extend([days[i]] * len(pos))
        truth.extend(reference.flat[pos])
        for name, values in predictions.items():
            preds[name].extend(values[i].flat[pos])
    dates = pd.DatetimeIndex(dates)
    from .group_graph_trials import GraphTrials, grid_family_seeds
    def evaluate(key,graph):
        values = execute(key,_stream_graph(graph,positive))
        return np.concatenate([v.flat[p] for v,p in zip(values,locations,strict=True)]),dict(frames=len(values))
    trials = GraphTrials(task["quantity"],task["unit"],2,evaluate,grid_family_seeds(),positive=positive,
        api_key=key,progress=progress,continuation=task.get("search_after_rejection"),
        context=dict(role="aligned_grids",requires_time_separability=True)) if execute else None
    return recommend_regime_plan(pd.concat(rows, ignore_index=True), {k:np.asarray(v) for k,v in preds.items()},
        truth, dates.astype(str).tolist(), confirmation_mask=dates >= unique[-len(unique)//3],
        fixed_strata=dates.quarter, variable=task['quantity'], baseline_id='primary_grid',
        task_id='windowed_grid_fusion', graph_trials=trials, candidate_descriptions={k:[k] for k in preds},
        task_goal='网格缩尺度重建，以开发日期学习分组，另用封存日期复核', refine_groups=True, api_key=key, progress=progress, review_unit=task['unit'])


def try_stream(stack, scan, task_id, task, folder, progress, a, b, window, times, method, regime_key):
    cells = a.width * a.height
    budget = min(2**30, psutil.virtual_memory().available // 4)
    if (max(cells**2 * 8, cells * len(times) * 16) <= budget or task.get('validation_station_tasks')
            or min(a.width,a.height) < 4 or task.get('action','fusion') != 'fusion'
            or a.temporal != 'instantaneous' or a.support != b.support or a.support not in {'grid_estimate','point'}
            or a.transform != b.transform or a.crs != b.crs or window != a.whole or window != b.whole
            or not np.array_equal(a.times, b.times) or times != [(i,i) for i in range(len(a.times))]):
        return None
    fields = dict(task['fields'])
    rows = [scan['rows'][g.source_index] for g in (a,b)]
    if len(fields) != 2 or len(set(fields.values())) != 1 or any(r['format'] != 'NetCDF' for r in rows):
        return None
    variable = fields[a.source_index]
    paths = [Path(stack.enter_context(local_member(row))) for row in rows]
    datasets = [stack.enter_context(netCDF4.Dataset(str(p))) for p in paths]
    arrays = [ds.variables[variable] for ds in datasets]
    ref = arrays[0]
    for ds, arr in zip(datasets, arrays):
        if (arr.dimensions != ('time','lat','lon') or arr.shape != (len(times),a.height,a.width)
                or arr.dtype.kind != 'f' or arr.dtype != ref.dtype or getattr(arr,'units',None) != task['unit']
                or any(k in arr.ncattrs() for k in ('scale_factor','add_offset','grid_mapping','flag_values','flag_masks'))
                or any(not np.isnan(getattr(arr,k,np.nan)).all() for k in ('_FillValue','missing_value'))
                or any(not getattr(ref,k,None) or getattr(arr,k,None) != getattr(ref,k)
                       for k in ('physical_variable','spatial_semantics','temporal_semantics'))
                or any(not np.array_equal(ds[d][:], datasets[0][d][:]) or hasattr(ds[d],'bounds')
                       for d in arr.dimensions)):
            return None
    dev, sealed = _partition(task, a, b, window, times)
    # Whole-frame operators need their original support. Pointwise DAGs and
    # finite-radius medians can use bounded strips even if one slab is too big.
    frames = max(1,min(4, budget // (cells * 256)))
    rows_per_chunk = budget // (a.width * 256)
    def strip_size(graph):
        full, halo = _layout(graph)
        if full:
            if cells * 512 > budget:
                raise ValueError("Whole spatial frame exceeds the filter memory budget")
            return None
        if rows_per_chunk >= a.height:
            return None
        if rows_per_chunk-2*halo<3:
            raise ValueError("Insufficient memory for the registered spatial halo")
        return rows_per_chunk-2*halo
    folder.mkdir(exist_ok=True, parents=True)
    if rows_per_chunk < 3 or shutil.disk_usage(folder).free < ref.size * ref.dtype.itemsize + 2**26:
        raise ValueError('单帧工作内存或网格输出磁盘空间不足')
    if progress:
        progress('大网格按时空块抽样选优，确认时段保持封存')
    registry = platform_registry()
    positive = infer_nonnegative(ref.physical_variable, unit=ref.units)
    constraints = dict(nonnegative=positive)
    seed = task.get('window_trial_seed') or 0
    rng = np.random.default_rng(seed)
    cols, nrows = [max(1,(size+BLOCK-4)//BLOCK) for size in (a.width,a.height)]
    area = cols*nrows

    def panel(pairs, index):
        frame, tile = divmod(int(index), area)
        y, x = divmod(tile, cols)
        t, u = pairs[frame]
        w = Window(x*BLOCK, y*BLOCK, a.width-x*BLOCK if x==cols-1 else BLOCK,
                   a.height-y*BLOCK if y==nrows-1 else BLOCK)
        left, right = a.read(w,t), b.read(w,u)
        common = np.isfinite(left) & np.isfinite(right)
        inputs = [reconstruction_grid_input(np.where(common,v,np.nan), transform(w,a.transform), a.crs, method)
                  for v in (left,right)]
        truth = np.where(common & np.isfinite(inputs).all(axis=0), left, np.nan)
        return f'{pd.Timestamp(a.times[t])}/{y}/{x}', inputs, truth

    def context(inputs):
        bundles = []
        for i, (arr, v) in enumerate(zip(arrays, inputs)):
            attrs = {k:arr.getncattr(k) for k in arr.ncattrs() if k != '_FillValue'}
            data = xr.Dataset({variable:(arr.dimensions,v.astype(arr.dtype)[None],attrs)},
                coords={d:np.arange(n) for d,n in zip(arr.dimensions,(1,*v.shape))},
                attrs=dict(crs=str(a.crs),source_id=f'source{i}'))
            bundles.append(EcoDataBundle(data))
        return AlgorithmContext(sources=tuple(bundles),variable=variable,
                                semantic_type='continuous',model_constraints=constraints)

    def geo(name,shape,pos):
        from ecodata.algorithms.group_optimization import grid_features
        stamp,y,x = name.split("/")
        window = Window(int(x)*BLOCK,int(y)*BLOCK,shape[1],shape[0])
        return grid_features(pos,shape,stamp,transform(window,a.transform))

    def predict(ctx, graph, name=None):
        extra = None if name is None else lambda pos: geo(name,ctx.sources[0].dataset[variable].shape[1:],pos)
        return np.asarray(predict_frozen(ctx,registry,graph,extra=extra),dtype=ref.dtype)[0]

    def score(values, inputs, truth):
        best = min(inputs,key=lambda v:np.nansum((v-truth)**2))
        return recipe_trials.score(values,best,truth,'reduced_scale_grid_proxy',
                                   retained=np.stack(inputs),request=dict(task.get('scoring_request') or {},
                                       variable=task['quantity'],unit=task['unit']))

    population = len(dev)*area
    edges = np.arange(min(population,recipe_trials.BAYESIAN_CHECKPOINT)+1,dtype=np.int64)
    edges = edges*population//edges[-1]
    panels = [panel(dev,i) for i in rng.integers(edges[:-1],edges[1:])]
    if any(not np.isfinite(p[2]).any() for p in panels):
        raise ValueError('开发块缺少共同参考，无法公平比较方案')
    graphs = dict(primary_grid=_graph(0,positive),secondary_grid=_graph(1,positive))
    from .recommendations import validate_graph_option
    from ecodata.core.exceptions import EcoDataError
    rejected = {}
    for n, proposal in enumerate(task.get('recommended_graphs', [])):
        # Admit any validated chain of time-separable operations, including
        # branches and repeated combinations. Never slice an unverified op.
        key = f"recommendation_{n}"
        try:
            graph = validate_graph_option(dict(graph=proposal["graph"]),
                dict(variable=task["quantity"],unit=task["unit"],source_count=2))["graph"]
            candidate = _stream_graph(graph, positive)
            strip_size(candidate)
            graphs[key] = candidate
        except (KeyError,TypeError,ValueError,RuntimeError,EcoDataError) as exc:
            rejected[key] = str(exc)[:300]
    plugin = registry.get('fusion.primary_weighted_mean')
    for params in plugin.parameter_proposals(context(panels[0][1]),rng):
        i, share = params['primary_index'],params['primary_share']
        graphs[f'weighted_{i}_{share}'] = _graph(i,positive,share)
    scores = {k:[] for k in graphs}
    predictions = {k:[] for k in graphs}
    for name, inputs, truth in panels:
        ctx = context(inputs)
        for key, graph in list(graphs.items()):
            try:
                values = predict(ctx,graph)
                metrics, reason = score(values,inputs,truth)
                if not metrics or (positive and (values<0).any()):
                    raise ValueError(reason or "Negative output")
            except (KeyError,TypeError,ValueError,RuntimeError,EcoDataError) as exc:
                if not key.startswith("recommendation_"):
                    raise
                rejected[key] = str(exc)[:300]
                del graphs[key],scores[key],predictions[key]
                continue
            scores[key].append(dict(unit=name,issue=reason,**metrics))
            predictions[key].append(values)
    uniform = min(scores,key=lambda k:np.mean([s['candidate']['RMSE'] for s in scores[k]]))
    def feedback(key):
        failures = [dict(unit=r["unit"],rule=r["issue"]) for r in scores[key] if r["issue"]]
        return recipe_trials.audit_feedback(dict(failed=len(failures),failures=failures,
            scored=len(panels),status="failed" if failures else "checked"),scores[key])
    action = feedback(uniform)
    # Widespread development failures get one bounded global restart using
    # registry pointwise graphs on the same panels. Never use sealed scores.
    if action["action"]=="global_search":
        if progress:
            progress("开发块不适配分布较广，追加一轮整体权重搜索。")
        for i in range(2):
            for share in (.6,.8,.95):
                graph = _graph(i,positive,share)
                if graph in graphs.values():
                    continue
                key = f"restart_{i}_{share}"
                graphs[key] = graph
                scores[key],predictions[key] = [],[]
                for name,inputs,truth in panels:
                    values = predict(context(inputs),graph)
                    metrics,reason = score(values,inputs,truth)
                    if not metrics:
                        raise ValueError(reason)
                    scores[key].append(dict(unit=name,issue=reason,**metrics))
                    predictions[key].append(values)
    extra_branches = {}
    def evaluate_branch(key,graph):
        strip_size(graph)
        values = [predict(context(inputs),graph) for _,inputs,_ in panels]
        extra_branches[key] = graph
        return values
    try:
        grouping = _groups(panels,predictions,task,regime_key,progress,geo,execute=evaluate_branch,positive=positive)
    except (ValueError,KeyError,TypeError,RuntimeError,OSError,EcoDataError) as exc:
        grouping = dict(verdict="UNAVAILABLE",reason=str(exc))
    grouping["uniform_feedback"] = dict(candidate=uniform,**action)
    if grouping.get("verdict") in {"DYNAMIC_VALIDATED", "GLOBAL_RETRY_VALIDATED"} and grouping.get("batch_review",{}).get("status")=="checked":
        from ecodata.algorithms.streaming_deployment import frozen_branches
        mixes = grouping.get('group_optimization',{}).get('recipes',{})
        branches, mixes = frozen_branches(grouping["frozen_tree"],{**graphs,**extra_branches},mixes)
        graphs['dynamic'] = dict(graphs['primary_grid'],regime=grouping['frozen_tree'],
                                 branches=branches,grid_features=True,mixes=mixes)
        scores['dynamic'] = []
        for name, inputs, truth in panels:
            values = predict(context(inputs),graphs['dynamic'],name)
            metrics, reason = score(values,inputs,truth)
            if not metrics:
                raise ValueError(reason)
            scores['dynamic'].append(dict(unit=name,**metrics))
    # Rank uniform retries on the same development panels as the original
    # candidates. Local trials must remain scoped to their frozen leaves.
    for trial_record in grouping.get("development_feedback", {}).get("graph_trials", []):
        key = trial_record.get("key")
        if (trial_record["status"] != "SCORED" or key not in extra_branches
                or grouping.get("verdict") in {"GROUP_AUDIT_FAILED","GLOBAL_RETRY_FAILED"}):
            continue
        rows = []
        for name, inputs, truth in panels:
            metrics, reason = score(predict(context(inputs), extra_branches[key]), inputs, truth)
            if not metrics:
                trial_record["panel_failure"] = reason
                break
            rows.append(dict(unit=name, issue=reason, **metrics))
        else:
            graphs[key], scores[key] = extra_branches[key], rows
    ranking = {k:float(np.mean([s['candidate']['RMSE'] for s in rows])) for k,rows in scores.items()}
    chosen = min(ranking,key=ranking.get)
    freeze = dict(seed=seed,rejected_graphs=rejected,development_units=[p[0] for p in panels],graphs=graphs,
                  mean_block_rmse=ranking,selected=chosen,group_review=grouping,
                  candidate_origin='local_registered_pointwise_search',reference='reduced_scale_grid_proxy')
    frozen = folder/'selection_freeze.json'
    frozen.write_text(json.dumps(freeze,default=str,ensure_ascii=False),encoding='utf8')
    if progress:
        progress('候选图已冻结，正在独立确认')
    def trial(index):
        name, inputs, truth = panel(sealed,index)
        return name, *score(predict(context(inputs),graphs[chosen],name),inputs,truth)

    audit = recipe_trials.audit(len(sealed)*area,'withheld_time_and_spatial_block',trial,seed=seed)
    checked = audit['sampled_scores']
    if not checked:
        raise ValueError('确认样本无有效参考')
    days = lambda rows: {r['unit'][:10] for r in rows}
    first, last = days(scores[chosen]), days(checked)
    independent_days = not first & last and min(len(first),len(last))>=3
    gate = confirmation.review(*_summaries(scores[chosen],ref.units), *_summaries(checked,ref.units),
        quality_pass=audit['status']=='checked' and independent_days,
        risk_limits=task.get('review_risk_limits'))
    confirmation.apply_recommendation_isolation(gate,task['mutation_reservation'])
    deployed = chosen if gate['recommended'] else 'primary_grid'
    status = 'BASELINE_RETAINED' if deployed == 'primary_grid' else 'PROXY_CONFIRMED'
    output = folder/'grid.nc'
    reverse_axes = tuple(axis for axis,flag in (("lat","native_y_reversed"),("lon","native_x_reversed"))
                         if getattr(a,flag,False))
    receipt = stream_frozen_graph(paths,variable,graphs[deployed],output,block_frames=frames,reverse_axes=reverse_axes,
        model_constraints=constraints,registry=registry,progress=progress,block_rows=strip_size(graphs[deployed]))
    report = dict(task=task_id,status=status,deployed=deployed,selected=chosen,accuracy_established=False,
                  assignment_counts=receipt.get('assignment_counts',{}),
                  confirmation_status=gate['status'],working_budget_bytes=budget,values_read_back=receipt['values_read_back'],
                  block_rows=receipt['block_rows'],halo_rows=receipt['halo_rows'],full_frames=receipt['requires_full_frame'])
    from .group_delivery import pooled_metrics
    from .output_review import collect_steps
    deployed_graph = graphs[deployed]
    steps = []
    if deployed == "dynamic":
        for graph in deployed_graph["branches"].values():
            steps.extend(collect_steps(graph["key"],graph["records"]))
        if deployed_graph["mixes"]:
            steps.append("spatial.blend")
    else:
        steps = collect_steps(deployed_graph["key"],deployed_graph["records"])
    family = "MULTISOURCE" if all(receipt["differs_from_sources"]) else "SINGLE_SOURCE"
    # The best comparison source can change by tile. Never display its score as the primary.
    score = pooled_metrics(checked) if deployed == chosen else {}
    report.update(delivery_status=status,group_delivery=dict(default_file=output.name,
        status=status, steps=list(dict.fromkeys(steps)), family=family, metrics=score,
        basis="reduced_scale_grid_proxy", streamed=True, deployed=deployed))
    details = dict(report=report,gate=gate,accuracy=recipe_trials.require_external_reference(audit),
                   development_days=len(first),confirmation_days=len(last),independent_days=independent_days,
                   sampling_status=audit['status'])
    files = [(p.name,p.read_bytes()) for p in (frozen,output.with_suffix('.receipt.json'))]
    files.append(('confirmation.json',json.dumps(details,default=str,ensure_ascii=False).encode()))
    return dict(files=files,grid_product=output,original_report=[report],target_format='NetCDF',
        source_formats=['NetCDF'],local=dict(artifacts=[dict(name=output.name,
        dimensions=dict(zip(ref.dimensions,ref.shape)),fields=[variable])],
        reason=f'分块交付 {status} · {deployed}，缩尺度重建评估不代表独立实测精度。'))
