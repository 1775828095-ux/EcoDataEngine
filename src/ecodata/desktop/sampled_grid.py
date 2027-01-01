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
from ecodata.algorithms.streaming_deployment import predict_frozen, stream_frozen_graph
from ecodata.core.schemas import EcoDataBundle
from ecodata.evaluation import blocked_confirmation as confirmation
from ecodata.spatial.regridding import reconstruction_grid_input
from . import recipe_trials
from .grid_resume import checkpoint_root
from .scan import local_member
from .windowed_grid_recipe import BLOCK, disabled_group_review, grid_delivery_tree, held_grid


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


def _groups(panels, predictions, task, key, progress, geo=None):
    disabled = disabled_group_review(task, key)
    if disabled:
        return disabled
    from ecodata.algorithms.dynamic_regime_selection import build_observable_pair_frame
    from .recommendations import recommend_regime_plan
    days = pd.DatetimeIndex([p[0].split('/')[0] for p in panels]).normalize()
    unique = days.unique().sort_values()
    if len(unique) < 6:
        return dict(verdict='UNAVAILABLE', development_days=len(unique),
                    uniform_routing=dict(candidate=None, launch_groups=False, reason='insufficient_support'))
    from ecodata.algorithms.environment_features import discovery_frames, panel_positions, grid_signals
    discover = discovery_frames(days, days >= unique[-len(unique)//3])
    rows, dates, truth = [], [], []
    preds = {k: [] for k in predictions}
    for i, (_, inputs, reference) in enumerate(panels):
        valid = np.flatnonzero(np.isfinite(reference))
        pos = valid[np.linspace(0, len(valid)-1, min(64,len(valid)), dtype=int)]
        pos = panel_positions(inputs, reference, pos, discover[i], task["quantity"], task.get("unit"))
        extra = geo(panels[i][0],reference.shape,pos) if geo else {}
        extra.update(grid_signals(*inputs, pos, task["quantity"], task.get("unit")))
        rows.append(build_observable_pair_frame(*[x.flat[pos] for x in inputs], extra=extra))
        dates.extend([days[i]] * len(pos))
        truth.extend(reference.flat[pos])
        for name, values in predictions.items():
            preds[name].extend(values[i].flat[pos])
    dates = pd.DatetimeIndex(dates)
    return recommend_regime_plan(pd.concat(rows, ignore_index=True), {k:np.asarray(v) for k,v in preds.items()},
        truth, dates.astype(str).tolist(), confirmation_mask=dates >= unique[-len(unique)//3],
        fixed_strata=dates.quarter, variable=task['quantity'], baseline_id='primary_grid',
        task_id='windowed_grid_fusion', candidate_descriptions={k:[k] for k in preds},
        task_goal='网格缩尺度重建，以开发日期学习分组，另用封存日期复核', refine_groups=True, api_key=key,
        allow_verified_root=True, review_unit=task.get("unit"), progress=progress)


def _reviewed_graph(grouping, graphs, task):
    """Existing uniform branches are already ranked. Only add a new frozen composite."""
    tree = grid_delivery_tree(grouping)
    if tree is None or (tree.condition is None and tree.candidate_id in graphs):
        return None
    return dict(graphs["primary_grid"], regime=tree.model_dump(), branches=dict(graphs), grid_features=True,
                environment=dict(variable=task["quantity"], unit=task.get("unit")),
                mixes=grouping.get("group_optimization", {}).get("recipes", {}))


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
    frames = min(4, budget // (cells * 256))
    folder.mkdir(exist_ok=True, parents=True)
    if frames < 1 or shutil.disk_usage(folder).free < ref.size * ref.dtype.itemsize + 2**26:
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

    def score(values, inputs, truth, *, sampling=False):
        best = min(inputs,key=lambda v:np.nansum((v-truth)**2))
        request = dict(task.get('scoring_request') or {}, variable=task['quantity'], unit=task['unit'])
        if 'sampling_absolute_tolerance' in task:
            request['sampling_absolute_tolerance'] = task['sampling_absolute_tolerance']
        return recipe_trials.score(values,best,truth,'reduced_scale_grid_proxy',
                                   retained=np.stack(inputs),sampling=sampling,request=request)

    population = len(dev)*area
    edges = np.arange(min(population,recipe_trials.BAYESIAN_CHECKPOINT)+1,dtype=np.int64)
    edges = edges*population//edges[-1]
    panels = [panel(dev,i) for i in rng.integers(edges[:-1],edges[1:])]
    if any(not np.isfinite(p[2]).any() for p in panels):
        raise ValueError('开发块缺少共同参考，无法公平比较方案')
    graphs = dict(primary_grid=_graph(0,positive),secondary_grid=_graph(1,positive))
    for n, proposal in enumerate(task.get('recommended_graphs', [])):
        spec = proposal['graph']
        nodes = spec['nodes']
        if len(nodes) != 1 + int(positive) or spec['output'] != nodes[-1]['id']:
            continue
        op = nodes[0]
        if op['parents'] != ['source:0','source:1'] or (positive and (
                nodes[1]['algorithm'] != 'constraint.series_nonnegative'
                or nodes[1]['parents'] != [op['id']] or nodes[1]['parameters'])):
            continue
        params = op['parameters']
        if params.get('primary_index') not in (0,1):
            continue
        candidate = _graph(params['primary_index'],positive,params.get('primary_share'))
        fusion = candidate['records']['f']
        if op['algorithm'] == fusion['operation'] and params == fusion['parameters']:
            graphs[f'recommendation_{n}'] = candidate
    plugin = registry.get('fusion.primary_weighted_mean')
    for params in plugin.parameter_proposals(context(panels[0][1]),rng):
        i, share = params['primary_index'],params['primary_share']
        graphs[f'weighted_{i}_{share}'] = _graph(i,positive,share)
    scores = {k:[] for k in graphs}
    predictions = {k:[] for k in graphs}
    for name, inputs, truth in panels:
        ctx = context(inputs)
        for key, graph in graphs.items():
            values = predict(ctx,graph)
            metrics, reason = score(values,inputs,truth)
            if not metrics:
                raise ValueError(reason)
            scores[key].append(dict(unit=name,issue=reason,**metrics))
            predictions[key].append(values)
    uniform = min(scores,key=lambda k:np.mean([s['candidate']['RMSE'] for s in scores[k]]))
    def feedback(key):
        failures = [dict(unit=r["unit"],rule=r["issue"]) for r in scores[key] if r["issue"]]
        return recipe_trials.audit_feedback(dict(failed=len(failures),failures=failures,
            scored=len(panels),status="failed" if failures else "checked"),scores[key])
    action = feedback(uniform)
    initial_review = dict(candidate=uniform, **action)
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
        # Screen the actual winning uniform candidate after the bounded restart.
        uniform = min(scores, key=lambda k: np.mean([s['candidate']['RMSE'] for s in scores[k]]))
        action = feedback(uniform)
    try:
        grouping = _groups(panels,predictions,task,regime_key,progress,geo)
        composite = _reviewed_graph(grouping, graphs, task)
    except (ValueError,KeyError,OSError) as exc:
        grouping = dict(verdict="UNAVAILABLE",reason=str(exc))
        composite = None
    grouping["uniform_feedback"] = dict(candidate=uniform,**action)
    if initial_review['action'] == 'global_search':
        grouping['before_uniform_restart'] = initial_review
    route = grouping.get('uniform_routing', {})
    # Use the same ranking and independent outer dates as every graph.
    if composite is not None:
        key = grouping["verdict"].removesuffix("_VALIDATED").lower()
        graphs[key] = composite
        scores[key] = []
        for name, inputs, truth in panels:
            values = predict(context(inputs),graphs[key],name)
            metrics, reason = score(values,inputs,truth)
            if not metrics:
                raise ValueError(reason)
            scores[key].append(dict(unit=name,**metrics))
    ranking = {k:float(np.mean([s['candidate']['RMSE'] for s in rows])) for k,rows in scores.items()}
    chosen = min(ranking,key=ranking.get)
    freeze = dict(seed=seed,development_units=[p[0] for p in panels],graphs=graphs,
                  mean_block_rmse=ranking,selected=chosen,group_review=grouping,
                  candidate_origin='local_registered_pointwise_search',reference='reduced_scale_grid_proxy')
    frozen = folder/'selection_freeze.json'
    frozen.write_text(json.dumps(freeze,default=str,ensure_ascii=False),encoding='utf8')
    if progress:
        progress('候选图已冻结，正在独立确认')
    def trial(index):
        name, inputs, truth = panel(sealed,index)
        return name, *score(predict(context(inputs),graphs[chosen],name),inputs,truth,sampling=True)

    audit = recipe_trials.audit(len(sealed)*area, 'withheld_time_and_spatial_block',
                                trial, seed=seed, paired=True)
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
    cache = checkpoint_root(ref, frames, output)
    receipt = stream_frozen_graph(paths,variable,graphs[deployed],output,block_frames=frames,
        model_constraints=constraints, registry=registry if cache is None else None,
        checkpoint_dir=cache, progress=progress)
    report = dict(task=task_id,status=status,deployed=deployed,selected=chosen,accuracy_established=False,
                  uniform_candidate=uniform, uniform_routing=route, group_verdict=grouping.get('verdict'),
                  assignment_counts=receipt.get('assignment_counts',{}),
                  confirmation_status=gate['status'],working_budget_bytes=budget,values_read_back=receipt['values_read_back'])
    details = dict(report=report,gate=gate,accuracy=recipe_trials.require_external_reference(audit),
                   development_days=len(first),confirmation_days=len(last),independent_days=independent_days,
                   sampling_status=audit['status'])
    files = [(p.name,p.read_bytes()) for p in (frozen,output.with_suffix('.receipt.json'))]
    files.append(('confirmation.json',json.dumps(details,default=str,ensure_ascii=False).encode()))
    return dict(files=files,grid_product=output,original_report=[report],target_format='NetCDF',
        source_formats=['NetCDF'],local=dict(artifacts=[dict(name=output.name,
        dimensions=dict(zip(ref.dimensions,ref.shape)),fields=[variable])],
        reason=f'分块交付 {status} · {deployed}，缩尺度重建评估不代表独立实测精度。'))
