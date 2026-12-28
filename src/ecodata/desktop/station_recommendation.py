"""Local trial and formal screen for DeepSeek's station/grid proposals."""
from contextlib import ExitStack
from dataclasses import dataclass,field

import numpy as np
import pandas as pd

from ecodata.algorithms.paired_station_search import correction_coefficients
from ecodata.core.exceptions import EcoDataError

from . import indexed_table_recipe, recipe_trials, station_grid
from .local_search import model_request
from .sample_values import RECOMMENDATION_SAMPLE_LIMIT, export_sample
from .scan import assert_current

MIN_FORMAL = 6
MIN_TRAIN = 3
MIN_DEVELOPMENT = 3
MAX_DEVELOPMENT_BLOCKS = 3
DEVELOPMENT_TIMESTAMPS = 2 * MAX_DEVELOPMENT_BLOCKS
RATIO = "bias.prior_series_ratio"
UNCALIBRATED = "original_grid"
RETAIN = "retain_grid"
TIME_METHODS = (station_grid.EXACT, station_grid.NEAREST)
CORRECTIONS = {
    UNCALIBRATED: "保留已有实测，缺测处用同一格点的原值补齐",
    station_grid.BIAS: "训练段内逐站计算平均残差，对原网格作加性偏差订正",
    RATIO: "训练段内逐站计算实测总和与原网格总和之比，对原网格作比例订正",
}
READ_ERRORS = (EcoDataError, OSError, RuntimeError, ValueError, KeyError, TypeError, IndexError, ImportError)


def components(execution):
    corrections = dict(CORRECTIONS)
    if execution["unit"].strip().casefold() not in {"k", "kelvin"} and execution["quantity"] not in {
            "precipitation_amount", "precipitation_flux", "precipitation_rate"}:
        corrections.pop(RATIO)
    return dict(time_matching={method: station_grid.NAMES[method] for method in TIME_METHODS},
                correction=corrections,
                fixed_processing="统一单位和数据结构，匹配原生最近格点，保留已有实测，预测值只用于补缺")


def proposal_task(task, execution, methods):
    available = components(execution)
    available["time_matching"] = {method: available["time_matching"][method] for method in methods}
    protocol = task.get("graph_protocol") or dict(
        version="registered_graph_v1", source_count=1, variable=execution["quantity"],
        sources=[dict(id="source:0", role="prepared_station_background")],
        evaluation="Local chronological trial with retained training and independent validation")
    from ecodata.algorithms.recommendation_contract import review_manifest
    identifiers = (set(protocol.get('components') or {}) |
                   set(available['time_matching']) | (set(available['correction']) - {UNCALIBRATED}))
    manifest = review_manifest(identifiers, 'Distinct paired-station adapter, time matching and correction ports. '
                               'Chronological fitting requirements and actual station data still gate trials.')
    return {'first_round_catalogue':manifest, **{key: task[key] for key in ("id", "context", "verified_checks", "engineering_note")},
            "executable_components": available, "graph_protocol": protocol,
            **({"field_workflow_protocol": task["field_workflow_protocol"]} if "field_workflow_protocol" in task else {}),
            "source_sample_counts": task["pretrial_evidence"]["source_sample_counts"]}


def training_evidence(task, execution, trial):
    from copy import deepcopy

    from .sampling_plan import distributed

    task = deepcopy(task)
    from ecodata.algorithms.environment_features import cover_events, levels
    pool = trial.training
    plan = distributed(range(len(pool)), RECOMMENDATION_SAMPLE_LIMIT)
    signals = levels(pool.background.to_numpy(float), execution.get("quantity"), execution.get("unit"))
    training = pool.iloc[cover_events(plan, np.arange(len(pool)), signals)]
    for field in task["context"].get("pair_details", ()):
        fid = field["id"]
        if field.get("recommendation_sample_basis") == "shared_development_partition":
            continue
        source = fid.split(".", 1)[0]
        if source == f"D{execution['grid_index'] + 1}":
            values = training.background
            if execution.get("wind_components"):
                field["sample_quantity"] = "wind_speed"
                field["sample_derivation"] = "CAMx 10 m wind speed from both components"
        elif source == f"D{execution['table_index'] + 1}":
            values = training.observed
            if execution.get("wind_components"):
                field["sample_quantity"] = "wind_speed"
        else:
            continue
        samples = export_sample(values, limit=RECOMMENDATION_SAMPLE_LIMIT)["perturbed_samples"]
        field.update(perturbed_samples=samples, recommendation_sample_basis="station_training_partition",
                     sample_unit=execution["unit"])
        task["source_sample_counts"][fid] = len(samples)
    if task.get("graph_protocol") and not trial.training.empty:
        from ecodata.algorithms.paired_station_search import _monthly_prior_vectors

        groups = trial.training.groupby("station")
        counts = groups.size()
        months_available = 0
        ratio_available = 0
        constant_background = 0
        nonnegative_background = 0
        steps = set()
        for _, group in groups:
            months_available += int(np.isfinite(_monthly_prior_vectors(group)[0]).all())
            ratio_available += int(np.isfinite(correction_coefficients(group)[1]))
            constant_background += int(group.background.nunique() == 1)
            nonnegative_background += int((group.background >= 0).all())
            times = pd.DatetimeIndex(group.grid_time).sort_values()
            steps.update((times[1:] - times[:-1]).total_seconds().unique())
        located = {"latitude", "longitude"} <= set(trial.training)
        task["graph_protocol"] = dict(
            task["graph_protocol"],
            prepared_input=dict(source="source:0", role="paired_station_background",
                                variable=execution["quantity"], unit=execution["unit"],
                                dimensions=["time", "lat", "lon"] if located else ["time"],
                                horizontal_support="one_station_per_run" if located else "unlocated_series",
                                application_observations_available=False,
                                required_output="finite prediction at each scored station/time"),
            training_summary=dict(
                basis="paired_finite_training_points_only",
                station_count=len(counts), matched_points=len(trial.training),
                zero_observation_points=int(trial.training.observed.eq(0).sum()),
                zero_background_points=int(trial.training.background.eq(0).sum()),
                min_station_training_samples=int(counts.min()), max_station_training_samples=int(counts.max()),
                months_covered=sorted(int(m) for m in pd.DatetimeIndex(trial.training.grid_time).month.unique()),
                monthly_ratio_available=months_available == len(counts),
                stations_with_monthly_ratio=months_available, stations_with_mean_ratio=ratio_available,
                stations_with_constant_background=constant_background,
                stations_with_nonnegative_background=nonnegative_background,
                uniform_training_step_seconds=float(next(iter(steps))) if len(steps) == 1 and min(steps) > 0 else None,
            ),
        )
        development = getattr(trial, 'development', None)
        if development is None or development.empty:
            return task
        from ecodata.algorithms.paired_station_search import partition_context
        from ecodata.algorithms.platform_search import platform_registry
        from ecodata.algorithms.registered_graph import discover
        # Reference labels in development/formal partitions never enter discovery.
        station = trial.training.station.iloc[0]
        fit = trial.training[trial.training.station == station].sort_values('grid_time')
        query = development[development.station == station].sort_values('grid_time')
        if not query.empty and fit.grid_time.max() < query.grid_time.min():
            columns = ['station', 'grid_time', 'background'] + [axis for axis in ('latitude', 'longitude', 'lat', 'lon', 'unit', 'interval_start', 'interval_end') if axis in query]
            context, _ = partition_context(fit, query[columns], execution['quantity'], execution['unit'],
                                          nonnegative=task['graph_protocol'].get('nonnegative'),
                                          temporal_semantics=execution.get('temporal_semantics','instantaneous'))
            evidence = discover(platform_registry(), context)
            task['graph_protocol']['input_discovery'] = evidence
            for entry in evidence['algorithms']:
                component = task['graph_protocol'].get('components', {}).get(entry['id'])
                if component is not None:
                    component['root_eligible'] = entry['root_eligible']
                    component['applicability'] = entry['candidate_status']
            task['graph_protocol']['discovery_scope'] = 'One actual retained station; root failures are conditional, not global exclusions; every proposed graph is executed on all frozen development samples'
    return task


def proposals(reply, tasks, *, mock=False,rejections=None):
    """Translate the model's component choices to executable, canonical recipes."""
    choices = reply.get("proposals")
    if not isinstance(choices, list):
        choices = []
    parsed = {task["id"]: [] for task in tasks}
    for task in tasks:
        available = task["executable_components"]
        task_choices = choices
        if mock:
            task_choices = [dict(task=task["id"], time_matching=next(iter(available["time_matching"])),
                                 correction=correction, reason="模拟提议，用于验证本地试跑流程。")
                            for correction in available["correction"]]
        seen = set()
        for choice in task_choices:
            if not isinstance(choice, dict) or choice.get("task") != task["id"]:
                continue
            time, correction = choice.get("time_matching"), choice.get("correction")
            if not isinstance(time,str) or time not in available["time_matching"]:
                continue
            if choice.get("graph") is not None and task.get("graph_protocol"):
                from .recommendations import validate_graph_option,recipe_name
                from ecodata.algorithms.registered_graph import graph_signature
                try:
                    option=validate_graph_option(choice,task["graph_protocol"],for_recommendation=True)
                except (KeyError,ValueError,TypeError) as exc:
                    if rejections is not None:rejections.setdefault(task["id"],[]).append(str(exc))
                    continue
                identity=(time,graph_signature(option["graph"]))
                if identity in seen:continue
                seen.add(identity)
                parsed[task["id"]].append(dict(option,id=f"DS{len(seen)}",time_matching=time,
                    scope=option.get("scope") or dict(variable=task["graph_protocol"].get("variable")),
                    name=recipe_name(option["steps"]) or "保留背景",description="使用指定的父边执行站点时间序列图",
                    correction="generated_graph",proposal_reason=str(choice.get("reason",""))[:600]))
                if len(seen)==4:break
                continue
            if (not isinstance(correction, str) or correction not in available["correction"]
                    or (time, correction) in seen):
                continue
            seen.add((time, correction))
            steps = [station_grid.UNIT_STEP, station_grid.FORMAT_STEP, time, station_grid.MATCH, recipe_trials.FILL]
            if correction != UNCALIBRATED:
                steps.append(correction)
            description = f"{available['time_matching'][time]}，{available['correction'][correction]}"
            parsed[task["id"]].append(dict(id=f"DS{len(seen)}", name=description, steps=steps,
                                          description=description, time_matching=time, correction=correction,
                                          proposal_reason=str(choice.get("reason", ""))[:600]))
            if len(seen) == 4:
                break
    return parsed


@dataclass
class Trial:
    training: pd.DataFrame
    development: pd.DataFrame
    formal: pd.DataFrame
    method_counts: dict
    predictions: dict = field(default_factory=dict,repr=False)
    fitting_history: dict = field(default_factory=dict,repr=False)

    def score(self, option, points, request, *, sampling=False):
        baseline = points.background.to_numpy(float)
        correction = option["correction"]
        candidate = baseline
        if option.get("graph") is not None:
            from ecodata.algorithms.paired_station_search import predict_partition, station_training_minimum
            from ecodata.algorithms.registered_graph import graph_signature
            ids=['station','grid_time']
            selected=pd.MultiIndex.from_frame(points[ids])
            for stage,partition in [('development',self.development),('formal',self.formal)]:
                if len(selected) and selected.isin(pd.MultiIndex.from_frame(partition[ids])).all():
                    break
            else:return None,'station_graph_outside_locked_partition'
            key=(stage,graph_signature(option['graph']),request['variable'],request['unit'],option.get('time_matching'))
            if key not in self.predictions:
                columns=ids+['background']+[axis for axis in ['time','latitude','longitude','lat','lon','unit','interval_start','interval_end','temporal_semantics'] if axis in partition]
                try:
                    contract = dict(request, recommended_graphs=[option])
                    fit = self.training.loc[self.training.station.isin(partition.station.unique())]
                    fit = fit_graph_history(self, fit, contract, option, partition, station_training_minimum)
                    self.predictions[key]=predict_partition(
                        option['graph'],fit,partition[columns],
                        request['variable'],request['unit'],
                        measure_coverage=(stage=='development'),
                        nonnegative=request.get('nonnegative'),
                        temporal_semantics=request.get('temporal_semantics','instantaneous'))
                except READ_ERRORS as exc:
                    from ecodata.algorithms.registered_graph import failure_feedback
                    self.predictions[key] = failure_feedback(exc)
            predicted=self.predictions[key]
            if isinstance(predicted, dict):
                return None, 'station_graph_incompatible: '+predicted['reason']
            candidate=predicted.reindex(selected).to_numpy(float)
        elif correction != UNCALIBRATED:
            coefficients = {station: correction_coefficients(group)
                            for station, group in self.training.groupby("station")}
            if correction == station_grid.BIAS:
                candidate = baseline + points.station.map({k: v[0] for k, v in coefficients.items()}).to_numpy(float)
            else:
                if (self.training[["observed", "background"]].lt(0).any().any() or (baseline < 0).any()
                        or any(not np.isfinite(ratio) for _, ratio in coefficients.values())):
                    return None, "ratio_training_unavailable"
                candidate = baseline * points.station.map({k: v[1] for k, v in coefficients.items()}).to_numpy(float)
        return recipe_trials.score(candidate, baseline, points.observed.to_numpy(float),
                                   "heldout_station_observations",
                                   retained=self.training.background.to_numpy(float), request=request, sampling=sampling)


def sample_development_times(evaluation, times):
    if len(times) <= DEVELOPMENT_TIMESTAMPS:
        return times
    station_sets = {
        time: set(group)
        for time, group in evaluation.loc[evaluation.grid_time.isin(times)].groupby("grid_time").station
    }
    covered = set()
    sampled = []
    blocks = np.array_split(np.arange(len(times)), MAX_DEVELOPMENT_BLOCKS)
    for number, block in enumerate(blocks):
        ordered = times[block]
        # Keep the start and end of the window represented. Within each block,
        # give the other slot to stations not yet sampled, then favour time spread.
        if number == len(blocks) - 1:
            ordered = ordered[::-1]
        anchor = ordered[0]
        covered.update(station_sets[anchor])
        companion = max(reversed(ordered[1:]), key=lambda time: len(station_sets[time] - covered))
        covered.update(station_sets[companion])
        sampled.extend((anchor, companion))
    return sampled


def fit_graph_history(trial, training, contract, option, scoring, minimum):
    """Choose complete, authorized pairs by the candidate graph's fitting contract."""
    graph = option['graph']
    algorithms = {node['algorithm'] for node in graph['nodes']}
    if 'bias.dynamic_regime' in algorithms:
        raise ValueError('bias.dynamic_regime 需要多个真实位置上的背景场变化；逐站试跑每次只提供一个位置。'
                         '增加该站历史时刻可支持时间序列订正，无法代替该节点所需的空间训练支持。')
    monthly = 'bias.prior_series_monthly_ratio' in algorithms
    method = option.get('time_matching')
    methods = [method]
    if method == station_grid.EXACT and contract.get('temporal_semantics', 'instantaneous') == 'instantaneous':
        methods.append(station_grid.NEAREST)
    output = []
    for station, application in scoring.groupby('station', sort=False):
        fitted = training.loc[training.station.eq(station)].copy()
        required = minimum(contract, fitted.grid_time)
        geometry = [c for c in ('latitude', 'longitude', 'native_y', 'native_x') if c in application]
        for pairing in methods:
            pool = trial.fitting_history.get(pairing)
            if pool is None:
                continue
            candidates = pool.loc[pool.station.eq(station)
                                  & ~pool.grid_time.isin(fitted.grid_time)]
            if 'time' in candidates and 'time' in fitted:
                candidates = candidates.loc[~candidates.time.isin(fitted.time)].drop_duplicates('time')
            if geometry:
                candidates = candidates.loc[candidates[geometry].eq(application.iloc[0][geometry]).all(axis=1)]
            candidates = candidates.drop_duplicates('grid_time').sort_values('grid_time')
            if monthly:
                candidates = candidates.loc[candidates.observed.ge(0) & candidates.background.ge(0)]
            selected = []
            if monthly:
                eligible = candidates.loc[candidates.observed.ge(0) & candidates.background.gt(0)]
                known = set(fitted.loc[fitted.observed.ge(0) & fitted.background.gt(0)].grid_time.dt.month)
                missing = eligible.loc[~eligible.grid_time.dt.month.isin(known)]
                selected = missing.groupby(missing.grid_time.dt.month).tail(1).index.tolist()
            needed = max(0, required - len(fitted) - len(selected))
            selected.extend(candidates.loc[~candidates.index.isin(selected)].tail(needed).index)
            if selected:
                fitted = pd.concat([fitted, candidates.loc[selected]], ignore_index=True)
        if monthly:
            from ecodata.algorithms.paired_station_search import _monthly_prior_vectors
            absent = (np.flatnonzero(~np.isfinite(_monthly_prior_vectors(fitted)[0])) + 1).tolist()
            if absent:
                raise ValueError(f'{station} 缺少可计算月比例的历史实测—网格配对，月份 {absent}')
        if len(fitted) < required:
            raise ValueError(f'{station} 拟合期需要 {required} 个有效实测—网格配对时刻，'
                             f'已找到 {len(fitted)} 个，还缺 {required-len(fitted)} 个。')
        output.append(fitted.sort_values('grid_time'))
    return pd.concat(output, ignore_index=True)


def partition(rows, *, training_length=None):
    # Require the exact same station/time labels and original grid on each trial.
    finite = {method: frame.loc[np.isfinite(frame[["observed", "background"]]).all(axis=1)
                                & frame.matched_observations.eq(1)]
              for method, frame in rows.items()}
    counts = {method: len(frame) for method, frame in finite.items()}
    try:
        common, _ = station_grid.common_queue(finite)
    except ValueError as error:
        if str(error) != "No common actual evaluation queue":
            raise
        common = {method: frame.iloc[:0] for method, frame in finite.items()}
    reference = next(iter(common.values()))
    if any(not np.array_equal(method.background.to_numpy(), reference.background.to_numpy())
           for method in common.values()):
        raise ValueError("不同方案在同一站点和时刻匹配到了不同格点原值，无法使用共同基线。")
    frame = reference.sort_values(["grid_time", "station"])
    clocks = pd.DatetimeIndex(frame.grid_time.unique())
    if training_length is None:
        training_length = max(MIN_TRAIN, min(len(clocks) // 3, len(clocks) - MIN_DEVELOPMENT - MIN_FORMAL))
    training = frame[frame.grid_time.isin(clocks[:training_length])]
    if 'preflight_fit_allowed' in training:
        training = training.loc[training.preflight_fit_allowed]
    trained = training.groupby("station").size()
    min_station_req = MIN_TRAIN
    if len(clocks) >= 120 and int((trained >= 40).sum()) >= 10:
        cand_eval = frame.loc[~frame.index.isin(training.index) & frame.station.isin(trained[trained >= 40].index)]
        if len(cand_eval) >= MIN_DEVELOPMENT + MIN_FORMAL:
            min_station_req = 40
            training = training.loc[training.station.isin(trained[trained >= min_station_req].index)]
    evaluation = frame.loc[~frame.grid_time.isin(clocks[:training_length]) & frame.station.isin(trained[trained >= min_station_req].index)]
    # Put whole timestamps on the same side of each boundary.
    counts_by_time = evaluation.groupby("grid_time", sort=True).size().cumsum()
    cuts = counts_by_time[counts_by_time.ge(MIN_DEVELOPMENT) & counts_by_time.le(len(evaluation) - MIN_FORMAL)]
    window_length = max(DEVELOPMENT_TIMESTAMPS, len(counts_by_time) // 3)
    within_window = cuts[cuts.index.isin(counts_by_time.index[:window_length])]
    cut = within_window.index[-1] if len(within_window) else cuts.index[0] if len(cuts) else None
    if cut is None:
        return Trial(training, evaluation.iloc[:0], evaluation, counts)
    # Lock the later suffix first. Sample whole timestamps across the earlier
    # window so every eligible station at a selected time is scored together.
    formal = evaluation.loc[evaluation.grid_time > cut]
    trial_times = counts_by_time.index[counts_by_time.index <= cut]
    development = evaluation.loc[evaluation.grid_time.isin(sample_development_times(evaluation, trial_times))]
    return Trial(training, development, formal, counts)


def matched_rows(scan, execution):
    assert_current(scan)
    definition = execution.get("locked_holdout")
    if definition is None:
        raise ValueError(execution.get("holdout_lock_error") or "无法锁定未外发的实测留出范围。")
    row = scan["rows"][execution["table_index"]]
    field = execution.get("table_field") or next(item for item in row["fields"] if item["name"] == execution["table_name"])
    with ExitStack() as stack:
        source = indexed_table_recipe.table(stack, row, field, execution["obs_unit"])
        if station_grid.station_holdout(scan, execution, source, field) != definition:
            raise ValueError("锁定的站点留出范围与当前外发记录不一致。")
        groups = definition["groups"]
        records = (source.read_groups(groups) if source.read_groups is not None
                   else (record for group in groups for record in source.read(group)))
        table = pd.DataFrame(records, columns=source.header)
    if table.empty:
        frame = pd.DataFrame(columns=["station", "grid_time", "observed", "background", "matched_observations"], dtype=float)
        return dict.fromkeys(TIME_METHODS, frame)
    rows = station_grid.load(scan, execution, table_data=table, minimum_grid_index=definition["minimum_grid_index"],
                             acceptance=True)
    assert_current(scan)
    return rows


def prepare(scan, execution, methods):
    rows = matched_rows(scan, execution)
    return partition({method: rows[method] for method in methods})


def reserve_trial(scan, execution):
    """Freeze a comparable scoring queue before any algorithm is proposed."""
    rows = matched_rows(scan, execution)
    if execution.get('route') == 'station_grid' and execution.get('action') == 'fusion':
        from collections import defaultdict
        from . import station_preflight
        protected = station_preflight.protected_records()
        station_preflight.reserve(execution, rows, protected)
        if collisions := station_preflight.conflicts(protected):
            rows = station_preflight.reconcile(execution, rows, collisions, retry=True)
            protected = station_preflight.protected_records()
            station_preflight.reserve(execution, rows, protected)
            station_preflight.reconcile(execution, rows, station_preflight.conflicts(protected), retry=False)
        rows = station_preflight.screening_rows(rows, execution, protected)
        result = screening_trial(rows, execution)
        records, scored_records = defaultdict(set), defaultdict(set)
        if result[1]:
            station_preflight.record_screen(result[0], execution, records, scored_records)
        station_preflight.attach_screen_records(execution, records, scored_records)
        return result
    return screening_trial(rows, execution)


def screening_trial(rows, execution):
    trial, methods = _screening_trial(rows,execution)
    if methods and not trial.development.empty:
        scoring = pd.concat([trial.development,trial.formal],ignore_index=True)
        cutoff = scoring.grid_time.min()
        clock_cutoff = scoring.get('time',scoring.grid_time).min()
        # The scoring rule stays frozen. An independently approved nearby-time
        # method can contribute only older fit pairs, never scoring labels.
        for method, frame in rows.items():
            if 'preflight_fit_allowed' not in frame:
                continue
            candidate = frame.loc[frame.preflight_fit_allowed & frame.grid_time.lt(cutoff)
                                  & frame.get('time',frame.grid_time).lt(clock_cutoff)]
            trial.fitting_history[method] = candidate
    return trial, methods


def _screening_trial(rows, execution):
    common = partition(rows)
    available = tuple(method for method in TIME_METHODS if method in rows)
    if len(common.formal) >= MIN_FORMAL and not common.development.empty:
        return common, available
    individual = {method: partition({method: rows[method]}) for method in available}
    viable = [method for method, trial in individual.items()
              if len(trial.formal) >= MIN_FORMAL and not trial.development.empty]
    if viable:
        method = max(viable, key=lambda method: len(individual[method].formal))
        trial = individual[method]
        trial.method_counts = common.method_counts
        return trial, (method,)
    if execution.get('shared_sample_partition') or execution.get('station_acceptance_plans'):
        from .sampling_plan import distributed

        # All choices below use station/time support only, before any proposal or score.
        # A file can have many leading timestamps with too few observations per station.
        best = None
        for method in available:
            frame = rows[method]
            n = frame.grid_time.nunique()
            for cut in distributed(range(MIN_TRAIN, n - 1), 12):
                candidate = partition({method: frame}, training_length=cut)
                if len(candidate.formal) >= MIN_FORMAL and not candidate.development.empty:
                    if best is None or len(candidate.formal) > len(best[0].formal):
                        best = candidate, method
        if best is not None:
            trial, method = best
            execution['prospective_resampling'] = dict(method=method, training=len(trial.training),
                development=len(trial.development), formal=len(trial.formal), original_formal=len(individual[method].formal),
                original_development=len(individual[method].development))
            trial.method_counts = common.method_counts
            return trial, (method,)
    best = max(individual.values(), key=lambda trial: len(trial.formal))
    best.method_counts = common.method_counts
    return best, ()


def score_request(task, target):
    from ecodata.algorithms.paired_station_search import infer_nonnegative

    nonneg = infer_nonnegative(task["quantity"], unit=task["unit"], explicit=task.get("nonnegative"))
    return model_request(dict(task="multisource", variable=task["quantity"], unit=task["unit"],
                              sampling_absolute_tolerance=task.get("sampling_absolute_tolerance"),
                              temporal_semantics=task.get('temporal_semantics', 'instantaneous'),
                              semantic_type="continuous", nonnegative=nonneg), target)


def bias_direction(bias):
    if np.isclose(bias, 0., rtol=0, atol=1e-12):
        return "near_zero"
    return "too_high" if bias > 0 else "too_low"


def development_blocks(points):
    times = pd.DatetimeIndex(points.grid_time.unique()).sort_values()
    if times.empty:
        return []
    count = min(len(times), MAX_DEVELOPMENT_BLOCKS, max(2, (len(times) + 1) // 2))
    blocks = []
    first = times[0].to_datetime64()
    hour = np.timedelta64(1, "h")
    for number, block_times in enumerate(np.array_split(times.to_numpy(), count), 1):
        block = points.loc[points.grid_time.isin(block_times)]
        blocks.append((dict(block=f"B{number}", timestamps=len(block_times),
                            start_hour_offset=float((block_times[0] - first) / hour),
                            end_hour_offset=float((block_times[-1] - first) / hour),
                            points=len(block), stations=int(block.station.nunique())), block))
    return blocks


def block_score(trial, option, descriptor, points, request):
    score, issue = trial.score(option, points, request)
    result = dict(descriptor, scored_points=score["count"] if score else 0, failure_reason=issue)
    if score:
        candidate, baseline = score["candidate"], score["baseline"]
        result.update(candidate_bias=candidate["Bias"], baseline_bias=baseline["Bias"],
                      candidate_bias_direction=bias_direction(candidate["Bias"]),
                      baseline_bias_direction=bias_direction(baseline["Bias"]),
                      candidate_rmse=candidate["RMSE"], baseline_rmse=baseline["RMSE"],
                      candidate=candidate, baseline=baseline, **score["paired_error_change"],
                      loss_change=score["candidate_loss"] - score["baseline_loss"],
                      loss_tolerance=score["loss_tolerance"])
    return result


def _repairable_trial(result):
    reason = result.get("failure_reason") or ""
    return reason.startswith("station_graph_incompatible:") or reason == "recipe_output_missing_on_reference"


def _prediction_coverage(points, prediction):
    expected = points.loc[np.isfinite(points.observed)]
    keys = pd.MultiIndex.from_frame(expected[['station', 'grid_time']])
    present = keys.isin(prediction.index)
    valid = np.isfinite(prediction.reindex(keys).to_numpy(float))
    return dict(required=len(keys), finite=int(valid.sum()), missing_keys=int((~present).sum()),
                nonfinite=int((present & ~valid).sum()))


def trial_scores(trial, options, request):
    from ecodata.evaluation.blocked_confirmation import trial_comparison

    summaries = []
    blocks = development_blocks(trial.development)
    for option in options:
        score, issue = trial.score(option, trial.development, request)
        if score:
            metrics = {key: score[key] for key in ("candidate", "baseline", "candidate_loss", "baseline_loss",
                                                    "loss_tolerance", "count")}
        else:
            metrics = {"count": 0}
        time_blocks = [block_score(trial, option, descriptor, points, request) for descriptor, points in blocks]
        paired = [dict(block=block["block"], candidate=block.get("candidate"), baseline=block.get("baseline"))
                  for block in time_blocks]
        assessment = trial_comparison(paired, phase="selection", unit=request.get("unit"),
                                      sufficient=len(blocks) >= 3 and all(d["timestamps"] >= 2 for d, _ in blocks))
        diagnosis = dict(time_matching=option.get('time_matching'),steps=option.get('steps',[]),
                         trial_round=option.get('trial_round','initial'))
        if option.get("graph") is not None:
            from ecodata.algorithms.registered_graph import graph_signature
            key = ("development", graph_signature(option["graph"]), request["variable"], request["unit"], option.get('time_matching'))
            failure = trial.predictions.get(key)
            diagnosis['graph'] = option['graph']
            if issue:
                diagnosis = dict(graph=option["graph"], failure=failure if isinstance(failure, dict) else None)
            if isinstance(failure, pd.Series):
                routes = failure.attrs.get('execution_routes', ())
                if any(route['route'] == 'adapted' for route in routes):
                    diagnosis.update(graph=option['graph'], execution_routes=routes)
            if issue == 'recipe_output_missing_on_reference' and isinstance(failure, pd.Series):
                diagnosis['failure'] = dict(kind='output_coverage', coverage=_prediction_coverage(trial.development, failure),
                                            step_outputs=failure.attrs.get('step_output_coverage', []))
                measured = failure.attrs.get('measured_graph')
                if measured is not None and measured != option['graph']:
                    diagnosis['failure']['measured_equivalent_graph'] = measured
                for entry, (_, points) in zip(time_blocks, blocks):
                    entry['prediction_coverage'] = _prediction_coverage(points, failure)
        summaries.append(dict(recipe=option["id"], status="failed" if issue else "scored",
                              failure_reason=issue, time_blocks=time_blocks, blocked_comparison=assessment,
                              **diagnosis, **metrics))
    return summaries


def _library_challenger_options(task, trial, request, protocol, time_method, start_index):
    """Build compatible library graph candidates not yet tried in development_trials."""
    if not protocol or trial.training.empty:
        return []
    from ecodata.algorithms.paired_station_search import _monthly_prior_vectors
    from ecodata.algorithms.registered_graph import graph_signature
    from .recommendations import recipe_name, validate_graph_option

    seen_sigs = set()
    for item in task.get("allowed_recipes", ()):
        if item.get("graph") is not None:
            seen_sigs.add((item.get("time_matching"), graph_signature(item["graph"])))
        else:
            seen_sigs.add((item.get("time_matching"), tuple(item.get("steps", ()))))

    nonneg = bool(request.get("nonnegative"))
    min_station_train = int(trial.training.groupby("station").size().min())
    all_months_ok = all(
        np.isfinite(_monthly_prior_vectors(grp)[0]).all()
        for _, grp in trial.training.groupby("station")
    )

    specs = []
    if all_months_ok:
        specs.append([("bias.prior_series_monthly_ratio", {})])
    if min_station_train >= 12:
        specs.append([("bias.xsdba_scaling", {"adjustment_kind": "+"})])
        if nonneg and not (trial.training[["observed", "background"]] <= 0).any().any():
            specs.append([("bias.xsdba_scaling", {"adjustment_kind": "*"})])
    if min_station_train >= 20:
        nq = 20 if min_station_train >= 40 else 10
        for alg in ("bias.xsdba_eqm", "bias.xsdba_dqm", "bias.xsdba_qdm"):
            specs.append([(alg, {"adjustment_kind": "+", "nquantiles": nq})])
        specs.append([("quality.robust_spike_mask", {}), ("bias.xsdba_qdm", {"adjustment_kind": "+", "nquantiles": nq})])
    elif min_station_train >= 12:
        specs.append([("quality.robust_spike_mask", {}), ("bias.prior_series_affine", {})])

    options = []
    for chain in specs:
        nodes = []
        parent = "source:0"
        for idx, (alg, params) in enumerate(chain, 1):
            nid = f"n{idx}"
            nodes.append(dict(id=nid, algorithm=alg, parents=[parent], parameters=dict(params)))
            parent = nid
        if nonneg and chain[-1][0] != "constraint.series_nonnegative":
            nid = f"n{len(nodes)+1}"
            nodes.append(dict(id=nid, algorithm="constraint.series_nonnegative", parents=[parent], parameters={}))
            parent = nid
        graph = dict(nodes=nodes, output=parent)
        try:
            option = validate_graph_option(dict(graph=graph), protocol)
        except (KeyError, ValueError, TypeError):
            continue
        sig = (time_method, graph_signature(option["graph"]))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        idx_num = start_index + len(options)
        options.append(dict(
            option,
            id=f"local-fusion-{idx_num}",
            time_matching=time_method,
            scope=option.get("scope") or dict(variable=request.get("variable")),
            name=recipe_name(option["steps"]) or "融合图方案",
            description="基于全库兼容算子自动组合的站点时间序列订正图",
            correction="generated_graph",
        ))
    return options


def local_fusion_challenger(task, trial, request, *, protocol=None):
    """Select a registered correction or compatible library graph using development blocks only."""
    available = task["revision_components"]
    proposals_input = [
        dict(task=task["id"], time_matching=method, correction=correction)
        for method in available["time_matching"]
        for correction in available["correction"] if correction != UNCALIBRATED
    ]
    options = [dict(option, id=f"local-fusion-{index}",
                    scope=dict(variable=request.get("variable")))
               for index, option in enumerate(proposals({"proposals": proposals_input},
                                                       [dict(task, executable_components=available)])[task["id"]], 1)]
    default_time = next(iter(available["time_matching"]))
    options.extend(_library_challenger_options(task, trial, request, protocol, default_time, len(options) + 1))
    scores = trial_scores(trial, options, request)
    eligible = []
    for option, score in zip(options, scores):
        blocks = score["time_blocks"]
        comparison = score["blocked_comparison"].get("comparison", {})
        if (score["status"] != "scored" or len(blocks) < 2 or not comparison.get("aggregate_gain")
                or score["baseline_loss"] - score["candidate_loss"] <= score["loss_tolerance"]
                or any(block["failure_reason"] for block in blocks)
                or sum(block["loss_change"] < -block["loss_tolerance"] for block in blocks) < 2):
            continue
        eligible.append((option, score))
    if not eligible:
        return None, scores
    option, score = min(eligible, key=lambda entry: (
        entry[1]["candidate_loss"] - entry[1]["baseline_loss"], entry[0]["id"]))
    comparison = "、".join(f"{block['block']} {block['loss_change']:+.4g}" for block in score["time_blocks"])
    return dict(option, task=task["id"], reason=f"本地在相同实测点比较已登记的站点订正与全库兼容算子；各块损失变化为 {comparison}。"
                               "正式抽检和变异后复检仍以本地评分为准。"), scores


def revised_option(row, task, *, protocol=None):
    from ecodata.algorithms.registered_graph import graph_signature
    revision = row.get("revision")
    if not isinstance(revision, dict):
        return None
    task_id = task["id"]
    task_spec = {"id": task_id, "executable_components": task["revision_components"]}
    if protocol:
        task_spec["graph_protocol"] = protocol
    rejected = {}
    options = proposals({"proposals": [dict(revision, task=task_id)]}, [task_spec], rejections=rejected)[task_id]
    if not options:
        task['revision_trial_status'] = dict(status='rejected',reason='；'.join(rejected.get(task_id,()))
                                             or '重荐未绑定合法时间配对、算法或资源')
        return None
    option, = options
    def identity(item):
        graph = item.get('graph')
        return (item.get('time_matching'),graph_signature(graph) if graph is not None else tuple(item['steps']))
    if any(identity(item) == identity(option) for item in task["allowed_recipes"]):
        task['revision_trial_status'] = dict(status='duplicate',reason='重荐与已试跑的图及时间配对重复')
        return None
    return dict(option, id="DS-revision",trial_round='selection_revision')


def formal_review(trial, option, request, *, scope=None):
    available = len(trial.formal)
    if available < MIN_FORMAL:
        return dict(status="pending", basis="station_formal_minimum", count=0, checks=[],
                    reason=f"正式初筛需要至少 {MIN_FORMAL} 个可评分的留出实测点，当前只有 {available} 个。")

    def evaluate_point(index):
        score, issue = trial.score(option, trial.formal.iloc[[index]], request, sampling=True)
        return index, score, issue

    report = recipe_trials.audit(len(trial.formal), "withheld_station_times", evaluate_point, scope=scope, paired=True)
    audit = report["acceptance_sampling"]
    report["unit_scores"] = report["sampled_scores"]
    inspected = trial.formal.iloc[audit["inspected_indices"]]
    score, _ = trial.score(option, inspected, request)
    report["sampled_scores"] = [dict(score, unit="formal")] if score else []
    if not inspected.empty:
        from ecodata.evaluation.blocked_confirmation import trial_comparison
        blocks = development_blocks(inspected)
        paired = []
        for descriptor, points in blocks:
            entry = block_score(trial, option, descriptor, points, request)
            paired.append(dict(block=entry["block"], candidate=entry.get("candidate"), baseline=entry.get("baseline")))
        report["blocked_comparison"] = trial_comparison(
            paired, phase="screening", unit=request.get("unit"),
            sufficient=len(blocks) >= 3 and all(d["timestamps"] >= 2 for d, _ in blocks))
    if scope and scope["mode"] == "stratified":
        audit["single_reference_per_unit"] = True
    # An early statistical rejection can be conclusive before six points.
    # The six-point minimum still applies to a proposed *pass*, not a failure.
    if report["status"] != "failed" and audit["scored"] < MIN_FORMAL:
        report.update(status="pending", basis="station_formal_minimum", count=0,
                      reason=f"正式初筛需要至少 {MIN_FORMAL} 个实测点成功评分。")
    elif report["status"] == "failed" and not audit.get("pooled_error_increased") and "risk" not in audit:
        report["reason"] = (f"已评分 {audit['scored']} 个留出实测点，{audit['failed']} 个不适配，"
                            f"整批不适配率低于 5% 的后验概率为 {audit['posterior_probability']:.2%}。")
    return report


def pending(reason, basis, **details):
    return dict(status="pending", basis=basis, count=0, checks=[], reason=reason, **details)


def advisory(task, report):
    return dict(task=task["id"], id=RETAIN, name="站点融合待核验", description=report["reason"], steps=[],
                advisory_only=True, reason=report["reason"], station_two_stage=True, station_report=report)


def incompatible_search_seed(row, task):
    """Do not bind an unexecutable station graph's fit contract to every alternative."""
    report = row.get("station_report") or {}
    failures = report.get("acceptance_sampling", {}).get("failures", ())
    plans = task.get("station_acceptance_plans")
    if not (plans and row.get("allow_grouped_regime_mutation")
            and (row.get("search_admission") or {}).get("status") == "SEARCH_ONLY"
            and report.get("status") == "failed" and not report.get("sampled_scores")
            and failures and all(str(f.get("rule")).startswith("station_graph_incompatible:") for f in failures)):
        return False
    from ecodata.algorithms.paired_station_search import station_training_minimum
    request = dict(recommended_graphs=[row])
    return all(plan.get("times") is not None and plan.get("split", {}).get("train_end") is not None
               and station_training_minimum(request, plan["times"]) > plan["split"]["train_end"]
               for plan in plans.values())


def revise_formal_selection(row, report, trial, request, available, send, progress, *, protocol=None):
    if row["id"] == RETAIN or not recipe_trials.needs_revision(report):
        return row, report, []
    task_id = row["task"]
    options = []
    for time in available["time_matching"]:
        for correction in available["correction"]:
            choice = dict(task=task_id, time_matching=time, correction=correction)
            option, = proposals({"proposals": [choice]}, [{"id": task_id, "executable_components": available}])[task_id]
            options.append(dict(option, id=f"DS-Bayes-{len(options)+1}"))
    from itertools import count

    rounds = count(1)
    row, report, prior, status = recipe_trials.tune_recipe(
        row, report, options, lambda option, scope: formal_review(trial, option, request, scope=scope),
        lambda payload: send(f"bayesian_revision_{next(rounds)}", payload), progress, READ_ERRORS,protocol=protocol)
    row["bayesian_revision_status"] = status
    return row, report, prior


def review_revisions(rows, selection_tasks, trials, requests, target, send, progress, *, protocols=None):
    revised_tasks = []
    for row in rows:
        task_id = row["task"]
        task = selection_tasks[task_id]
        option = revised_option(row, task, protocol=(protocols or {}).get(task_id))
        if option is None:
            continue
        score, = trial_scores(trials[task_id], [option], requests[task_id])
        task['revision_trial_status'] = dict(status=score['status'],recipe=score['recipe'],
                                             reason=score.get('failure_reason'))
        task["allowed_recipes"].append(option)
        task["development_trials"].append(score)
        updated = {key: value for key, value in task.items() if key != "revision_components"}
        updated["previous_recommendation"] = dict(recipe=row["id"], reason=row["reason"])
        revised_tasks.append(updated)
    if not revised_tasks:
        return rows
    if progress:
        progress("已在相同时间块复跑修改方案，DeepSeek 正在比较并确认最终推荐…")
    try:
        reply = send("revision_selection", dict(stage="recommendation", station_trial_selection=True,
                     station_revision_review=True, target_model=target, tasks=revised_tasks))
    except READ_ERRORS:
        if progress:
            progress("修改方案的复评回复未完成，沿用此前已核验的推荐。")
        return rows
    replacements = {row["task"]: row for row in reply["recommendations"]}
    return [replacements.get(row["task"], row) for row in rows]


def grouped_proposals(outbound, tasks, executions, send, scan, plan, rejections):
    """Share the task context while retaining per-group validation and repair."""
    from . import recommendations
    from ecodata.algorithms.registered_graph import graph_signature
    options = {}
    for task in tasks:
        tid = task["id"]
        profiles = task.get("group_profiles") or {"all": {}}
        by_identity = {}
        group_failures = {}
        replies = {}
        if len(profiles) > 1 and outbound.get("stage") == "station_proposal" and task.get("graph_protocol"):
            try:
                batch = send("proposal_groups:"+tid, dict(outbound, tasks=[task], proposal_groups=list(profiles)))
                if isinstance(batch.get("group_replies"), dict):
                    replies = batch["group_replies"]
            except ValueError as exc:
                if "DeepSeek HTTP" in str(exc):
                    raise
                # A capacity error or malformed batch can still be retried per group.
                rejections.setdefault(tid, []).append(str(exc))
        for label, profile in profiles.items():
            local_task = dict(task, group_profiles={label:profile}, requested_group=label)
            query = dict(outbound, tasks=[local_task])
            try:
                reply = replies.get(label)
                if not isinstance(reply, dict) or not (reply.get("proposals") or reply.get("evidence_requests")):
                    reply = send("proposal:"+tid+":"+label, query)
                if reply.get("evidence_requests"):
                    requests = [r for r in reply['evidence_requests'] if isinstance(r, dict) and r.get('task') == tid]
                    evidence = recommendations.requested_evidence(scan, plan, requests)
                    reply = send("group_evidence:"+tid+":"+label,dict(query,
                        can_request_recommendation_evidence=False,recommendation_evidence=evidence))
                local_rejections = {}
                choices = proposals(reply, [local_task], rejections=local_rejections).get(tid, [])
                if not choices:
                    reason = "；".join(local_rejections.get(tid, ())) or "未提供满足契约的候选方案"
                    repair_query = dict(query, repair_feedback=dict(
                        error=reason,
                        instruction="请从完整算法目录重新构图，按 graph_protocol 绑定真实来源或上游产物。",
                    ))
                    retry_reply = send("proposal_repair:"+tid+":"+label, repair_query)
                    local_rejections = {}
                    choices = proposals(retry_reply, [local_task], rejections=local_rejections).get(tid, [])
                    for k, v in local_rejections.items():
                        rejections.setdefault(k, []).extend(v)
                for option in choices:
                    key = (option["time_matching"], graph_signature(option["graph"])
                           if option.get("graph") else option["correction"])
                    if key not in by_identity:
                        by_identity[key] = dict(option, id=f"DS{len(by_identity)+1}", proposed_groups=[])
                    by_identity[key]["proposed_groups"].append(label)
            except (ValueError, KeyError, TypeError, OSError, TimeoutError) as exc:
                group_failures[label] = str(exc)
        if not by_identity and group_failures:
            executions[tid]["group_proposal_failures"] = group_failures
            options[tid] = []
            continue
        options[tid] = list(by_identity.values())
        executions[tid]["regime_candidates"] = options[tid]
        if group_failures:
            executions[tid]["group_proposal_failures"] = group_failures
    return options


def recommend(scan, plan, executions, *, mock, api_key, progress, on_request):
    from . import recommendations, service

    receipts, digests, outcomes, round_catalogues = [], {}, {}, []
    coverage = {}
    review_retry_used = False
    workflow_rows = {}
    workflow_errors = []
    tasks = {task["id"]: task for task in plan["tasks"]}

    def send(phase, summary):
        import json
        if summary.get('stage') in ('station_proposal','recommendation','bayesian_revision'):
            summary = dict(summary)
            if 'shared_algorithm_catalogue' not in summary:
                summary['shared_algorithm_catalogue'] = plan.get('shared_algorithm_catalogue') or recommendations.shared_algorithm_catalogue()
        request = service.preview(summary)
        digests[phase] = request.digest
        actual_payload = json.loads(json.loads(request.body)['messages'][1]['content'])
        round_catalogues.append(dict(phase=phase,request_sha256=request.digest,
                                     **service.recommendation_catalogue_counts(actual_payload)))
        if on_request is not None:
            on_request(request)
        reply = service.send(request, request.digest, mock, api_key=api_key,
                             on_progress=progress, on_receipt=receipts.append)
        if summary.get("proposal_groups"):
            grouped = reply.get("group_replies")
            task = summary["tasks"][0]
            for label in summary["proposal_groups"]:
                answer = grouped.get(label) if isinstance(grouped, dict) else None
                if isinstance(answer, dict):
                    single = dict(summary, tasks=[dict(task, requested_group=label,
                                  group_profiles={label:task["group_profiles"][label]})])
                    single.pop("proposal_groups")
                    record_reply("proposal:"+task["id"]+":"+label, single, answer)
        else:
            record_reply(phase, summary, reply)
        return reply

    def record_reply(phase, summary, reply):
        nonlocal review_retry_used
        if summary.get('stage') == 'station_proposal':
            from ecodata.algorithms.recommendation_contract import review_receipt
            reports = reply.get('task_algorithm_reviews', {}) if isinstance(reply,dict) else {}
            coverage[phase] = {
                t['id']:review_receipt(t['first_round_catalogue'],
                          reports.get(t['id']) if isinstance(reports,dict) else None)
                for t in summary.get('tasks',()) if t.get('first_round_catalogue')}
            if (not mock and api_key and not review_retry_used and isinstance(reply,dict)
                    and reply.get('proposals') and any(row['denominator'] and not row['met'] for row in coverage[phase].values())):
                # At most one supplementary request across all groups, retaining the original proposed recipes.
                review_retry_used = True
                try:
                    send(phase+':catalogue_review', dict(summary, catalogue_review_only=True,
                         review_feedback={k:dict(reviewed=v['declared_reviewed'],minimum=v['minimum'])
                                          for k,v in coverage[phase].items()}))
                except READ_ERRORS as exc:
                    coverage[phase+':catalogue_review_error'] = str(exc)[:400]
        if summary.get("stage") == "station_proposal" and isinstance(reply.get("field_workflows"), list):
            from ecodata.algorithms.registered_graph import graph_signature
            offered = {item["id"]: item for item in summary.get("tasks", ())}
            for entry in reply["field_workflows"][:8]:
                task = offered.get(entry.get("task")) if isinstance(entry, dict) and isinstance(entry.get("task"), str) else None
                if not task or not task.get("field_workflow_protocol"):
                    continue
                try:
                    row = recommendations.field_workflow_option(entry, task)
                except (ValueError, TypeError, KeyError) as exc:
                    workflow_errors.append(dict(task=task["id"], reason=str(exc)))
                    continue
                identity = (task["id"], graph_signature(row["graph"]), row["scope"]["variable"],
                            tuple(sorted(row["resource_bindings"].items())))
                if identity not in workflow_rows:
                    row["recommendation_origin"] = "simulated" if mock else "deepseek"
                    row["id"] = "field_workflow_" + str(len(workflow_rows) + 1)
                    workflow_rows[identity] = row
    proposal_tasks, trials = [], {}
    for task_id, task in tasks.items():
        scan.get("station_workflow_views", {}).pop(task_id, None)
        if progress is not None:
            progress("正在本地匹配站点与网格，准备留出评分样本")
        try:
            if task_id in scan.get('_shared_station_preflight_errors', {}):
                raise ValueError(scan['_shared_station_preflight_errors'][task_id])
            prepared = scan.get('_prepared_shared_trials', {}).get(task_id)
            if prepared:
                assert_current(scan)
            trial, methods = (prepared[1] if prepared and prepared[0] is executions[task_id]
                              else reserve_trial(scan, executions[task_id]))
            plans = executions[task_id].get('station_acceptance_plans', {})
            if progress and plans:
                ready = sum(p['can_confirm'] for p in plans.values())
                progress(f"{task_id} 已在试跑前划分拟合、选型和确认时刻。当前预留范围内 {ready}/{len(plans)} 个站满足时间块要求。")
                for station, p in plans.items():
                    if not p['can_confirm']:
                        progress(f"{station} 在已核验的时间配对范围内仍有缺口。{p['split']['reason']}。")
        except READ_ERRORS as error:
            outcomes[task_id] = pending(str(error), "station_holdout_unavailable")
            continue
        if methods:
            trials[task_id] = trial
            scan.setdefault('_station_evidence_trials', {})[task_id] = (executions[task_id], trial)
            proposal = proposal_task(task, executions[task_id], methods)
            if "field_workflow_protocol" in proposal:
                from .station_workflow_views import training_protocol
                proposal["field_workflow_protocol"] = training_protocol(
                    scan, task_id, proposal["field_workflow_protocol"], executions[task_id], trial)
            proposal_tasks.append(training_evidence(proposal, executions[task_id], trial))
        else:
            reason = (f"共同覆盖内最多有 {max(trial.method_counts.values())} 个可配对实测点。"
                      f"需要分别留出至少 {MIN_TRAIN} 个拟合点、{MIN_DEVELOPMENT} 个小样本试跑点"
                      f"和 {MIN_FORMAL} 个正式初筛点。当前未能划出互不重叠的三批点。")
            ready_for_local = sum(p['can_confirm'] and p.get('confirmation_sealed', False)
                                  for p in executions[task_id].get('station_acceptance_plans', {}).values())
            trial_only = sum(p.get('partial_scores_reserved', False) and len(p['times']) >= 9
                             for p in executions[task_id].get('station_acceptance_plans', {}).values())
            if ready_for_local:
                reason += f"已为 {ready_for_local} 个站留足逐站选型和确认时刻，可直接进入本地候选试跑。"
            if trial_only:
                reason += f"另有 {trial_only} 个站可在已预留的部分时间块上试用。"
            outcomes[task_id] = pending(reason, "station_formal_minimum", matched_counts=trial.method_counts,
                                        training_count=len(trial.training), available_formal_count=len(trial.formal),
                                        stations_with_separate_reserve=ready_for_local, stations_with_partial_reserve=trial_only)
    if not proposal_tasks:
        # This entrance has no retained cohort for a valid station trial.
        return [advisory(tasks[key], value) for key, value in outcomes.items()], dict(
            status="STATION_PENDING", api_receipts=receipts, station_request_sha256=digests,
            station_round_catalogues=round_catalogues, catalogue_reviews=coverage)
    if api_key and not mock:
        for proposal in proposal_tasks:
            tid = proposal["id"]
            training = trials[tid].training
            from .paired_regimes import observable_features

            clock = pd.DatetimeIndex(training.grid_time)
            features = observable_features(training, clock, training.background,
                                           executions[tid]["quantity"], executions[tid]["unit"])
            def request_evidence(requests):
                scoped = [r for r in requests[:4] if isinstance(r, dict) and r.get('task') == tid]
                return recommendations.requested_evidence(scan, plan, scoped)

            def spatial_evidence():
                source = executions[tid]
                index = source['grid_index']
                return recommendations.requested_evidence(scan, plan, [
                    dict(task=tid, kind='numeric_samples', target=f'D{index+1}.F{offset+1}',
                         sample_profile='spatial_variation')
                    for offset, field in enumerate(scan['rows'][index]['fields'])
                    if field['name'] == source['grid_name']
                ], max_samples=6)

            try:
                profile = recommendations.classify_development_sample(
                    features, clock.strftime("%Y-%m-%d"), proposal, send, request_evidence=request_evidence,
                    spatial_evidence=spatial_evidence)
                proposal.update(profile)
                executions[tid]["initial_classification"] = profile["classification"]
            except (ValueError, KeyError, OSError, TypeError) as exc:
                proposal["classification_unavailable"] = str(exc)
    outbound = dict(plan, stage="station_proposal", tasks=proposal_tasks, can_request_recommendation_evidence=True)
    if not outbound.get("shared_algorithm_catalogue"):
        outbound["shared_algorithm_catalogue"] = recommendations.shared_algorithm_catalogue()
    selected = []
    requests, selection_tasks = {}, {}
    try:
        if progress:
            progress("DeepSeek 正在根据资料组合站点与网格的试跑方案…")
        rejections = {}
        if not mock and any(t.get("group_profiles") for t in proposal_tasks):
            options = grouped_proposals(outbound, proposal_tasks, executions, send, scan, plan, rejections)
        else:
            try:
                reply = send("proposals", outbound)
                if isinstance(reply.get("evidence_requests"), list) and reply["evidence_requests"]:
                    evidence = recommendations.requested_evidence(scan, plan, reply["evidence_requests"])
                    outbound.pop("can_request_recommendation_evidence")
                    reply = send("proposal_evidence", dict(outbound, recommendation_evidence=evidence))
                options = proposals(reply, proposal_tasks, mock=mock, rejections=rejections)
            except READ_ERRORS as prop_err:
                for t in proposal_tasks:
                    rejections.setdefault(t["id"], []).append(str(prop_err))
                options = {t["id"]: [] for t in proposal_tasks}
        revision_components = {task["id"]: task["executable_components"] for task in proposal_tasks}
        if progress:
            progress("正在用相同的时间块和可配对站点试跑 DeepSeek 提出的方案…")
        for task_id, trial in trials.items():
            recipes = list(options.get(task_id, ()))
            task_meta = next(t for t in proposal_tasks if t['id'] == task_id)
            available_corr = list(revision_components[task_id]["correction"])
            default_time = next(iter(revision_components[task_id]["time_matching"]))
            seen_steps = {(r.get("time_matching"), tuple(r.get("steps", ()))) for r in recipes}
            if len(recipes) < 2:
                # Auto-supplement missing baseline/fusion options so masked-point evaluation never aborts to STATION_PENDING.
                needed = [c for c in available_corr if c != UNCALIBRATED] + [UNCALIBRATED]
                for corr in needed:
                    tm = recipes[0]["time_matching"] if len(recipes) == 1 else default_time
                    cand_list = proposals(dict(proposals=[dict(task=task_id, time_matching=tm, correction=corr)]), [task_meta])[task_id]
                    if cand_list:
                        cand = cand_list[0]
                        sig = (cand.get("time_matching"), tuple(cand.get("steps", ())))
                        if sig not in seen_steps:
                            seen_steps.add(sig)
                            tag = "single_source_control" if corr == UNCALIBRATED else f"platform_supp_{len(recipes)+1}"
                            recipes.append(dict(cand, id=tag, nomination_origin='platform_comparator'))
                    if len(recipes) >= 2 and any(r.get("correction") != UNCALIBRATED for r in recipes) and any(r.get("correction") == UNCALIBRATED for r in recipes):
                        break
            if len(recipes) < 2:
                reasons='；'.join(rejections.get(task_id,()))
                outcomes[task_id] = pending(reasons or "本轮未收到可与单源基线比较的可执行候选。",
                                            "station_proposals_incomplete")
                continue
            execution = executions[task_id]
            request = score_request(execution, plan["target_model"]["id"])
            scores = trial_scores(trial, recipes, request)
            latest = scores
            duplicate_reply = False
            def improves(items):
                return any(s['status']=='scored' and s['candidate_loss'] < s['baseline_loss'] - s['loss_tolerance']
                           for s in items)
            for revision in range(3):
                if (mock or not task_meta.get("graph_protocol")
                        or not (any(_repairable_trial(s) for s in latest)
                                or (not improves(scores) and len(trial.training) >= 12))):
                    break
                if progress:
                    progress("检测到初筛试跑报错或未选出得分方案，正在将试跑诊断回传 DeepSeek 改图重选…")
                repair_task = dict(task_meta, previous_development_trials=scores)
                repair_outbound = dict(outbound, tasks=[repair_task], can_request_recommendation_evidence=False,
                                       repair_feedback=dict(
                                           development_trials=scores,
                                           previous_reply_only_repeated_trials=duplicate_reply,
                                           instruction="结合 failure_reason、分块误差和实际步骤输出重新选图。若 failure.kind 为 output_coverage，"
                                               "请比较 coverage 中必需、有效、缺键与非有限值数量，检查 step_outputs 中从哪一步开始缺值。"
                                               "如已试方案均未改善，优先提出算法或数据流拓扑不同的方案，不要只改节点名。"
                                               "保留固定评分位置；从已有资源和目录中选择有依据的处理，禁止删除难预测的样本或虚构观测。"
                                               "输入探查的根节点失败仍可核对中间步骤；不得发明物理边界或训练资料。",
                                       ))
                try:
                    suffix = "" if revision == 0 else f":{revision + 1}"
                    repaired_reply = send("proposal_trial_repair:" + task_id + suffix, repair_outbound)
                    if repaired_reply.get("action") == "stop":
                        break
                    repaired_opts = proposals(repaired_reply, [task_meta], rejections=rejections).get(task_id, [])
                    from ecodata.algorithms.registered_graph import graph_signature
                    seen_graph_sigs = {
                        (r.get("time_matching"), graph_signature(r["graph"]))
                        for r in recipes if r.get("graph") is not None
                    }
                    new_opts = []
                    for opt in repaired_opts:
                        if opt.get("graph") is not None:
                            gsig = (opt.get("time_matching"), graph_signature(opt["graph"]))
                            if gsig in seen_graph_sigs:
                                continue
                            seen_graph_sigs.add(gsig)
                        else:
                            ssig = (opt.get("time_matching"), tuple(opt.get("steps", ())))
                            if ssig in seen_steps:
                                continue
                            seen_steps.add(ssig)
                        new_opts.append(dict(opt, id=f"DS_R{len(recipes) + len(new_opts) + 1}",
                                             trial_round=f'proposal_trial_repair:{revision+1}'))
                    if not new_opts:
                        duplicate_reply = bool(repaired_opts)
                        if duplicate_reply:
                            continue
                        break
                    duplicate_reply = False
                    latest = trial_scores(trial, new_opts, request)
                    recipes.extend(new_opts)
                    scores.extend(latest)
                    if improves(latest):
                        break
                except READ_ERRORS as rep_err:
                    rejections.setdefault(task_id, []).append(str(rep_err))
                    break
            requests[task_id] = request
            selection_tasks[task_id] = dict(id=task_id, operation="fusion", context={}, unit=execution["unit"],
                                            allowed_recipes=recipes, development_trials=scores,
                                            revision_components=revision_components[task_id])
            if task_meta.get('graph_protocol'):
                selection_tasks[task_id]['graph_protocol']=task_meta['graph_protocol']
        if selection_tasks:
            if progress:
                progress("正在把各时间块的试跑分数发给 DeepSeek，比较收益、退化与修改方案…")
            selection_payload = dict(stage="recommendation", station_trial_selection=True,
                                     target_model=plan["target_model"], tasks=list(selection_tasks.values()))
            try:
                choice = send("recommendation", selection_payload)
            except (ValueError, KeyError, TypeError) as sel_err:
                scored_summary = {
                    tid: [s["recipe"] for s in t["development_trials"] if s.get("status") == "scored"]
                    for tid, t in selection_tasks.items()
                }
                repair_payload = dict(selection_payload, repair_feedback=dict(
                    error=str(sel_err),
                    scored_recipe_ids=scored_summary,
                    instruction="每项任务必须返回合法的 recipe：仅可填写 development_trials 中 status 为 scored 的方案编号；若 scored_recipe_ids 为空，请填写 retain_grid（平台将自动触发 local_fusion_challenger 与分组/图变异搜索）。",
                ))
                try:
                    choice = send("recommendation_repair", repair_payload)
                except READ_ERRORS:
                    choice = dict(recommendations=[
                        dict(task=tid, id=RETAIN, steps=[],
                             reason="初步全局试跑无直接通过的单一候选，转入平台遮点恢复局部挑战与分组/图变异搜索。")
                        for tid in selection_tasks
                    ])
            final_choices = review_revisions(choice["recommendations"], selection_tasks, trials,
                                             requests, plan["target_model"], send, progress,
                                             protocols={tid: tasks[tid].get("graph_protocol") for tid in selection_tasks})
            # Formal points are scored only after initial selection and any revision are finished.
            assert_current(scan)
            for row in final_choices:
                task_id = row["task"]
                trial = trials[task_id]
                local_scores = []
                if row["id"] == RETAIN or row.get("correction") == UNCALIBRATED:
                    challenger, local_scores = local_fusion_challenger(
                        selection_tasks[task_id], trial, requests[task_id],
                        protocol=tasks[task_id].get("graph_protocol"))
                    if challenger is not None:
                        previous = row
                        row = dict(challenger, previous_recommendation=dict(recipe=previous["id"], reason=previous["reason"]))
                if row["id"] == RETAIN:
                    available = revision_components[task_id]
                    time_matching = next(method for method in TIME_METHODS if method in available["time_matching"])
                    choice = dict(task=task_id, time_matching=time_matching, correction=UNCALIBRATED)
                    baseline, = proposals({"proposals": [choice]},
                                          [{"id": task_id, "executable_components": available}])[task_id]
                    row = {**baseline, **row, "steps": baseline["steps"]}
                report = formal_review(trial, row, requests[task_id])
                row, report, history = revise_formal_selection(row, report, trial, requests[task_id],
                                                               revision_components[task_id], send, progress,
                                                               protocol=tasks[task_id].get("graph_protocol"))
                if (report["status"] == "failed" and not str(row.get("id", "")).startswith("local-fusion-")
                        and tasks[task_id].get("graph_protocol") and len(trial.training) >= 12):
                    alt_challenger, alt_scores = local_fusion_challenger(
                        selection_tasks[task_id], trial, requests[task_id],
                        protocol=tasks[task_id].get("graph_protocol"))
                    if alt_scores:
                        local_scores.extend(alt_scores)
                    if alt_challenger is not None:
                        alt_report = formal_review(trial, alt_challenger, requests[task_id])
                        if alt_report["status"] == "checked":
                            previous = row
                            row = dict(alt_challenger, previous_recommendation=dict(
                                recipe=previous["id"], reason=previous.get("reason", "")))
                            report = alt_report
                if history:
                    row["bayesian_revision_history"] = history
                if local_scores:
                    row["local_fusion_trials"] = local_scores
                    if row["correction"] == UNCALIBRATED:
                        row["reason"] += " 本地也比较了已登记的订正，未找到至少两个时间块改善且试跑总体通过的方案。"
                execution = executions[task_id]
                has_masked_error = (
                    not trial.formal.empty
                    and not np.allclose(
                        trial.formal.observed.to_numpy(float),
                        trial.formal.background.to_numpy(float),
                        equal_nan=True,
                    )
                )
                has_grouped_or_graph = bool(
                    execution.get("initial_classification")
                    or execution.get("regime_candidates")
                    or tasks[task_id].get("graph_protocol")
                )
                if row["correction"] == UNCALIBRATED:
                    if has_masked_error and has_grouped_or_graph:
                        execution["allow_grouped_regime_mutation"] = True
                        row.update(
                            allow_grouped_regime_mutation=True,
                            name="遮点恢复分组与融合构图搜索",
                            description="存在真实遮点恢复误差且具备分组/自主构图能力；进入 paired_regimes 与图变异搜索，禁止直接消极退回全样本单源基线。",
                        )
                        row["reason"] = (
                            str(row.get("reason", ""))
                            + " 已触发分组与变异搜索入口（paired_regimes/mutation），严格按各分组遮点恢复误差决定是否局部或整体启用融合。"
                        ).strip()
                    else:
                        row.update(station_baseline=True, name="保留原网格并补齐站点缺测",
                                   description="基线兜底。保留已有站点实测，缺测处用原网格值；不对原网格做融合订正。")
                        if tasks[task_id].get("engineering_requires_fusion"):
                            row.update(advisory_only=True, baseline_block_reason="工程明确要求完成融合，仍需有通过初筛的融合方案。")
                elif report["status"] == "failed" and has_masked_error and has_grouped_or_graph:
                    execution["allow_grouped_regime_mutation"] = True
                    row.update(
                        allow_grouped_regime_mutation=True,
                        starting_proposal=True,
                        name=row.get("name") or recommendations.recipe_name(row.get("steps", ())) or "遮点恢复分组与融合构图搜索",
                        search_admission=dict(
                            protocol="rejected-recipe-search-v1",
                            route=execution.get("route", "station_grid"),
                            status="SEARCH_ONLY",
                            reason="全局单一公式初筛未全通过，保留本方案为起点进入分组与图变异搜索。",
                        ),
                    )
                if report["status"] == "checked" and not row.get("advisory_only"):
                    execution = executions[task_id]
                    if row.get("graph") is None and row["steps"] not in execution["recipe_steps"]:
                        execution["recipe_steps"] = [*execution["recipe_steps"], row["steps"]]
                row.setdefault("scope", dict(variable=executions[task_id]["quantity"]))
                row.update(station_two_stage=True, station_report=report,
                           rejected_graph_reasons=rejections.get(task_id,[]),
                           revision_trial_status=selection_tasks[task_id].get('revision_trial_status'),
                           explanation=recommendations.explanation(tasks[task_id], row["reason"]),
                           development_trials=[*selection_tasks[task_id]["development_trials"], *local_scores],
                           proposal_options=selection_tasks[task_id]["allowed_recipes"],
                           recommendation_origin="simulated" if mock else
                           "platform_local_trial" if row["id"].startswith("local-fusion-") else "deepseek")
                selected.append(row)
    except READ_ERRORS as error:
        if progress:
            progress("站点融合的 DeepSeek 推荐未完成：" + str(error))
        for task_id in tasks:
            outcomes.setdefault(task_id, pending(f"本轮未完成 DeepSeek 站点融合推荐：{error}", "station_recommendation_incomplete"))

    chosen = {row["task"] for row in selected}
    selected.extend(advisory(tasks[task_id], report) for task_id, report in outcomes.items() if task_id not in chosen)
    selected.extend(workflow_rows.values())
    return selected, dict(field_workflow_rejections=workflow_errors,
                          status="SIMULATED" if mock else "COMPLETED" if chosen else "STATION_PENDING",
                          api_receipts=receipts, station_request_sha256=digests,station_round_catalogues=round_catalogues, catalogue_reviews=coverage)
