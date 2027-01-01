"""Read the full local station cohort and evaluate each station before optional searches."""
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
import sqlite3
import hashlib

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

from .scan import local_member

BATCH_ROWS = 65_536
STATION_COLUMNS = ("station_id", "station", "site_no", "site_id")
CSV_NAME = "station-baseline-scores.csv"


def eligible_station_rows(rows, method, request):
    """Inspect availability of labels and finite values, before computing errors."""
    from .station_grid import NEAREST

    mask = np.isfinite(rows[['observed', 'background']]).all(axis=1)
    if 'qc_flag' in rows:
        mask &= rows.qc_flag.astype('string').str.strip().str.upper().eq('VALID').fillna(False)
    if 'matched_observations' in rows:
        mask &= rows.matched_observations.eq(1)
    semantics = request.get('temporal_semantics', 'instantaneous')
    if semantics not in ('instantaneous', 'accumulation', 'mean'):
        return rows.iloc[:0]
    if semantics != 'instantaneous' and not {'interval_start', 'interval_end'} <= set(rows):
        return rows.iloc[:0]
    if method == NEAREST and semantics != 'instantaneous':
        mask &= rows.time.eq(rows.grid_time)
    return rows.loc[mask]


def station_geometry_digest(frame):
    columns = ['native_t', 'native_y', 'native_x', 'longitude', 'latitude', 'grid_lon', 'grid_lat']
    if not set(columns) <= set(frame):
        return None
    coordinates = frame[columns].to_numpy(dtype='<f8')
    return hashlib.sha256(coordinates.tobytes()).hexdigest()


def station_match_plan(frame, method, split):
    return dict(method=method, split=split, can_confirm=split['ready'],
                geometry_sha256=station_geometry_digest(frame),
                times=[t.isoformat() for t in pd.DatetimeIndex(frame.grid_time)],
                observation_times=[t.isoformat() for t in pd.DatetimeIndex(frame.get('time', frame.grid_time))])


def plan_station_matches(rows, methods, request):
    """Freeze the first authorized pairing with enough temporal support per station."""
    from ecodata.algorithms.paired_station_search import station_partition_plan, station_training_minimum
    from ecodata.algorithms.paired_station_search import _paired_time_support
    from .shared_samples import independent_station_rows
    from .station_grid import EXACT, NEAREST

    plans, ranks = {}, {}
    if not set(methods) <= {EXACT, NEAREST}:
        raise ValueError('Unknown station time matching rule')
    for method in (EXACT, NEAREST):
        if method not in methods:
            continue
        groups = eligible_station_rows(rows[method], method, request).groupby('station', sort=False)
        for key, frame in groups:
            key = str(key)
            if key in plans and plans[key]['can_confirm']:
                continue
            frame = frame.sort_values('grid_time')
            if request.get('temporal_semantics', 'instantaneous') != 'instantaneous' or 'temporal_semantics' in frame:
                try:
                    frame = _paired_time_support(frame, request.get('temporal_semantics', 'instantaneous'))
                except (TypeError, ValueError):
                    continue
            protected = dict(shared_development_keys=request.get('station_preflight_protected_keys'))
            while True:
                minimum_training = station_training_minimum(request, frame.grid_time)
                split = station_partition_plan(frame.grid_time, minimum_training=minimum_training)
                training = frame.iloc[:split['train_end']]
                fit_allowed = independent_station_rows(training, protected)
                if len(fit_allowed) < len(training):
                    # Other tasks' evaluation labels can be scored, never borrowed for fitting.
                    frame = frame.drop(training.index.difference(fit_allowed.index))
                    continue
                evaluated = frame.iloc[split['train_end']:]
                if len(independent_station_rows(evaluated, request)) == len(evaluated):
                    break
                # Previously disclosed labels can stay in a fitting prefix, never move into scoring.
                prefix = frame.iloc[:minimum_training]
                frame = pd.concat([prefix, independent_station_rows(frame.iloc[len(prefix):], request)])
            shortfall = sum(split['selection_shortfalls']) + sum(split['confirmation_shortfalls'])
            rank = (split['ready'], -(shortfall + split['training_shortfall']), len(frame))
            if key in ranks and ranks[key] >= rank:
                continue
            ranks[key] = rank
            plans[key] = station_match_plan(frame, method, split)
    return plans


def plan_before_station_trial(rows, methods, request):
    """Reserve support for late algorithm selection while all paired values are still local."""
    from ecodata.algorithms.station_partition import station_training_minimum
    from .station_grid import NEAREST

    recipes = request.get("recommended_recipes", ())
    plans = plan_station_matches(rows, methods, request)
    if NEAREST not in methods or request.get("temporal_semantics", "instantaneous") != "instantaneous":
        return plans
    # The local station optimizer can try dynamic correction after the first
    # recommendation. Size its fitting prefix using the same runtime contract.
    target = station_training_minimum(dict(request, recommended_recipes=[
        *recipes, {"steps": ["bias.dynamic_regime"]}]))
    candidates = [key for key, plan in plans.items() if plan["split"]["minimum_training"] < target
                  and (not plan["can_confirm"] or plan["split"]["train_end"] < target)]
    if not candidates:
        return plans
    expanded = {method: frame.loc[frame.station.astype(str).isin(candidates)]
                for method, frame in rows.items() if method in methods}
    preferred = plan_station_matches(expanded, methods, dict(request, minimum_training=target))
    for key, plan in preferred.items():
        if plan["can_confirm"]:
            original = plans[key]
            plan["pretrial_sampling"] = dict(original_method=original["method"],
                                            original_pairs=len(original["times"]),
                                            selected_method=plan["method"],
                                            selected_pairs=len(plan["times"]),
                                            fitting_minimum=target)
            plans[key] = plan
    return plans


def frozen_station_rows(frame, plan, task):
    """Reject replacement labels, including a different observation at the same grid time."""
    from .shared_samples import independent_station_rows

    clock = pd.DatetimeIndex([pd.Timestamp(t) for t in plan['times']])
    indexed = frame.set_index('grid_time', drop=False)
    if not indexed.index.is_unique or not clock.is_unique or not clock.isin(indexed.index).all():
        raise ValueError('冻结的站点网格时刻缺失或重复')
    selected = indexed.loc[clock].reset_index(drop=True)
    expected = pd.DatetimeIndex([pd.Timestamp(t) for t in plan['observation_times']])
    if not pd.DatetimeIndex(selected.get('time', selected.grid_time)).as_unit('ns').equals(expected.as_unit('ns')):
        raise ValueError('冻结的观测时刻与当前读到的配对不一致')
    if plan.get('geometry_sha256') and plan['geometry_sha256'] != station_geometry_digest(selected):
        raise ValueError('冻结的站点坐标或原生网格位置发生变化')
    scored = selected.iloc[plan['split']['train_end']:]
    if len(independent_station_rows(scored, task)) != len(scored):
        raise ValueError('冻结的评分时刻与已经披露的开发记录重合')
    return selected


def reserved_station_keys(task, names):
    reserved = {}
    for name in names:
        for side, keys in (task.get(name) or {}).items():
            reserved.setdefault(side, set()).update(map(tuple, keys))
    return reserved


def unused_group_history(full, selected, plan, request, task, nearest=None):
    """Spare fitting pairs stay local. The two frozen score windows never move."""
    from .shared_samples import independent_station_rows
    from .station_shared_scope import outside_other_reviews
    from .station_grid import EXACT, NEAREST

    split = plan["split"]
    if split["selection_end"] >= len(selected) or "time" not in selected:
        return {}
    scoring = selected.iloc[split["train_end"]:]
    reserved = reserved_station_keys(task, ("shared_development_keys", "station_screening_keys",
        "station_preflight_protected_keys", "station_screening_score_keys", "station_other_review_keys"))
    methods = {plan["method"]: full}
    if (plan["method"] == EXACT and request.get("temporal_semantics", "instantaneous") == "instantaneous"
            and nearest is not None):
        methods[NEAREST] = nearest
    out = {}
    for method, source in methods.items():
        spare = source.loc[(source.grid_time < scoring.grid_time.min()) & (source.time < scoring.time.min())
                           & ~source.grid_time.isin(selected.grid_time) & ~source.time.isin(selected.time)]
        if not spare.empty:
            spare = independent_station_rows(outside_other_reviews(spare, task), dict(shared_development_keys=reserved))
            if not spare.empty:
                out[method] = spare
    return out


def supplement_fitting_history(full, selected, plan, request, task, *, nearest=None):
    """An algorithm selected later can need more training. Freeze *both* score windows."""
    from ecodata.algorithms.paired_station_search import station_partition_plan, station_training_minimum
    from ecodata.algorithms.station_partition import missing_monthly_pair_support
    from .shared_samples import independent_station_rows
    from .station_grid import EXACT, NEAREST
    from .station_shared_scope import outside_other_reviews

    old = plan['split']
    has_score_windows = old['train_end'] < old['selection_end'] < len(selected)
    fitted = selected.iloc[:old['train_end']]
    if not has_score_windows or (
            old['train_end'] >= station_training_minimum(request, selected.grid_time)
            and not missing_monthly_pair_support(request, (fitted,))):
        return selected, plan
    start = selected.grid_time.iloc[old['train_end']]
    first_scored_observation = selected.time.iloc[old['train_end']:].min()
    reserved = reserved_station_keys(task, ('shared_development_keys', 'station_screening_keys',
                                           'station_preflight_protected_keys', 'station_screening_score_keys',
                                           'station_other_review_keys'))
    def unused_before_scores(source, existing):
        historical = source.loc[(source.grid_time < start) & (source.time < first_scored_observation)
                                & ~source.grid_time.isin(existing.grid_time) & ~source.time.isin(existing.time)]
        return independent_station_rows(outside_other_reviews(historical, task), dict(shared_development_keys=reserved))
    history = unused_before_scores(full, selected)
    expanded = pd.concat([selected, history], ignore_index=True).sort_values('grid_time')
    added = len(history)
    nearby_count = 0
    if (nearest is not None and plan['method'] == EXACT and request.get('temporal_semantics','instantaneous') == 'instantaneous'
            and (old['train_end'] + added < station_training_minimum(request, expanded.grid_time)
                 or missing_monthly_pair_support(request, (fitted, history)))):
        nearby = unused_before_scores(nearest, expanded)
        if not nearby.empty:
            nearby_count = len(nearby)
            expanded['observation_time_matching'] = EXACT
            expanded = pd.concat([expanded, nearby.assign(observation_time_matching=NEAREST)], ignore_index=True).sort_values('grid_time')
            added += nearby_count
    expanded = expanded.reset_index(drop=True)
    split = station_partition_plan(expanded.grid_time, minimum_training=station_training_minimum(request, expanded.grid_time),
        fixed_cuts=(old['train_end'] + added, old['selection_end'] + added))
    expanded_plan = station_match_plan(expanded, plan['method'], split)
    expanded_plan['fit_nearest_supplement'] = nearby_count
    if plan.get("pretrial_sampling"):
        expanded_plan["pretrial_sampling"] = plan["pretrial_sampling"]
    expanded_plan['confirmation_sealed'] = plan.get('confirmation_sealed', False)
    return expanded, expanded_plan


def run_gap_comparison(scan, task_id, task, folder, progress, methods):
    """Reuse the bounded native collocation reader for a donor-versus-control gap trial."""
    from pathlib import Path
    from netCDF4 import Dataset
    from ecodata.core.temporary import TemporaryDirectory
    from . import station_grid
    from .gap_comparison import combine_series_reports, compare_series, donor_graph, series_result
    from .scan import local_member

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    outputs, evidence = [], []
    rows = [scan["rows"][task[key]] for key in ("grid_index","table_index")]
    selected_method = next((step for recipe in task.get("recipes", ()) for step in recipe if step in methods),
                           station_grid.EXACT if station_grid.EXACT in methods else station_grid.NEAREST)
    if progress:
        progress("按已核对的站点和时间键分块构建双源补缺对照")
    with TemporaryDirectory(dir=folder, prefix="station-gap-cohorts-") as temp:
        with local_member(rows[0]) as path, Dataset(str(path)) as grid:
            for source in source_cohorts(rows[1], task, Path(temp), {"unidentified_rows": 0}):
                try:
                    matched = station_grid.load(scan,task,table_data=source,keep_missing=True,
                                               grid_cache={"dataset":grid},methods=[selected_method],acceptance=True)
                except station_grid.NoStationMatches:
                    continue
                frame = matched[selected_method].rename(columns={"station":"station_id","grid_time":"matched_grid_time"})
                if frame.empty:
                    continue
                # Each observation keeps its original time; nearest-time pairing
                # has already been verified by the native station/grid loader.
                frame = frame.set_index(["station_id","time"])
                output, report = compare_series(frame.observed,frame.background,variable=task["quantity"],
                    unit=task["unit"],graph=donor_graph(task),station=True,
                    regime=task.get("temporal_semantics","instantaneous"))
                for field in ("longitude","latitude","matched_grid_time","qc_flag"):
                    if field in frame:
                        output[field] = frame[field].reindex(output.index)
                outputs.append(output)
                evidence.append(report)
    if not outputs:
        raise ValueError("站点双源补缺没有可核验的站点—网格配对")
    report = combine_series_reports(evidence,outputs)
    report["alignment"] = selected_method
    return series_result(outputs,report,task_id=task_id,variable=task["quantity"],unit=task["unit"],
                         formats=[row["format"] for row in rows])


def additional_station_matches(matched, methods, request, task, ids):
    """Replay sealed plans, or preflight new raw observations before scoring."""
    frozen = task.get('station_acceptance_plans', {})
    # An undersupported sample never sealed its score labels. Recompute its
    # usable cohort after screening even when this *increases* the shortfall.
    plans = {key: frozen[key] for key in ids if key in frozen and frozen[key]['can_confirm']}
    open_ids = [key for key in ids if key not in plans]
    if not open_ids:
        return plans
    reserved = reserved_station_keys(task, ('shared_development_keys', 'station_screening_keys'))
    remaining = {method: frame.loc[frame.station.isin(open_ids)] for method, frame in matched.items()}
    if task.get('station_other_review_scopes'):
        from .station_shared_scope import outside_other_reviews
        remaining = {method: outside_other_reviews(frame, task) for method, frame in remaining.items()}
    if task.get('station_other_review_keys'):
        from .shared_samples import independent_station_rows
        other_reviews = dict(shared_development_keys=task['station_other_review_keys'])
        remaining = {method: independent_station_rows(frame, other_reviews) for method, frame in remaining.items()}
    protected = reserved_station_keys(task, ('station_preflight_protected_keys', 'station_screening_score_keys'))
    additions = plan_before_station_trial(remaining, methods, dict(request, shared_development_keys=reserved,
        station_preflight_protected_keys=protected))
    plans.update(additions)
    def shortfall(split):
        return split['training_shortfall'] + sum(split['selection_shortfalls'] + split['confirmation_shortfalls'])
    for key in open_ids:
        old = frozen.get(key)
        new = additions.get(key)
        if not old or not new or new['can_confirm']:
            continue
        if old.get('partial_scores_reserved') and shortfall(old['split']) <= shortfall(new['split']):
            frame = remaining[old['method']]
            try:
                frozen_station_rows(frame.loc[frame.station == key], old, dict(shared_development_keys=reserved))
            except ValueError:
                continue
            plans[key] = old
        elif (not task.get('shared_sample_partition') and task.get('station_screening_keys')
                and (task.get('mutation_reservation') or {}).get('station_preflight') == 'native_record_reservation_v1'
                and len(new['times']) < 9 <= len(old['times']) and old['split']['train_end'] < old['split']['selection_end']):
            plans[key] = dict(old, development_only=True, independent_split=new['split'], confirmation_sealed=False)
    return plans


def column_name(names, aliases):
    available = {str(name).casefold(): name for name in names}
    return next((available[name] for name in aliases if name in available), None)


def station_keys(frame):
    station = column_name(frame.columns, STATION_COLUMNS)
    if station is None:
        raise ValueError("站点表缺少可核验的站点标识")
    return frame[station].astype("string").str.strip().replace("", pd.NA)


def station_columns(names, task):
    from ecodata.io.noaa_global_hourly import COMPONENTS, SIGNATURE
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("站点表列名重复，无法安全配对")
    columns = []
    clock = task.get("station_clock")
    axes = ((("station",), (clock["time_column"],), ("lon",), ("lat",)) if clock else
            (STATION_COLUMNS, ("time_utc", "date", "time", "timestamp", "datetime"),
             ("longitude", "lon"), ("latitude", "lat")))
    for aliases in axes:
        name = column_name(names, aliases)
        if name is None:
            raise ValueError("站点表缺少配对字段：" + "/".join(aliases))
        columns.append(name)
    observed = task["table_name"]
    var = observed if observed in names else task.get("table_header")
    if var not in names and observed in COMPONENTS:
        var = COMPONENTS[observed][0]
    if var not in names:
        raise ValueError("站点表缺少观测字段：" + str(var))
    columns.append(var)
    if observed in COMPONENTS and observed not in names:
        columns.extend(name for name in names if name in SIGNATURE)
    columns.extend(name for name in names if name.casefold() in
                   {'qc_flag','interval_start','interval_end','interval_start_utc','interval_end_utc'})
    columns.extend(name for name in task.get("observation_metadata_columns", ()) if name in names)
    return list(dict.fromkeys(columns))


def parquet_cohorts(parquet, task, temp, audit):
    """Spill compressed columnar batches. All records of a station remain in one cohort."""
    columns = station_columns(parquet.schema_arrow.names, task)
    sid = columns[0]
    if parquet.metadata.num_rows <= BATCH_ROWS:
        frame = parquet.read(columns=columns).to_pandas()
        audit["unidentified_rows"] = int(station_keys(frame).isna().sum())
        yield frame
        return
    counts = Counter()
    for batch in parquet.iter_batches(columns=[sid], batch_size=BATCH_ROWS * 4):
        keys = pc.utf8_trim_whitespace(pc.cast(batch[sid], pa.string()))
        tally = pc.value_counts(keys)
        for key, count in zip(tally.field("values").to_pylist(), tally.field("counts").to_pylist()):
            if key:
                counts[key] += count
            else:
                audit["unidentified_rows"] += count
    if not counts:
        return
    bucket = {}
    group, size = 0, 0
    for key, count in sorted(counts.items()):
        if size and size + count > BATCH_ROWS:
            group += 1
            size = 0
        bucket[key] = group
        size += count
    keys_by_station = pa.array(list(bucket))
    offsets = pa.array(list(bucket.values()), type=pa.int32())
    with closing(sqlite3.connect(temp / "station-batches.sqlite")) as db:
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute("CREATE TABLE batches (bucket INTEGER, seq INTEGER, data BLOB, PRIMARY KEY(bucket, seq)) WITHOUT ROWID")
        opts = ipc.IpcWriteOptions(compression="zstd")
        for seq, batch in enumerate(parquet.iter_batches(columns=columns, batch_size=BATCH_ROWS * 4)):
            keys = pc.utf8_trim_whitespace(pc.cast(batch[sid], pa.string()))
            bins = pc.take(offsets, pc.index_in(keys, value_set=keys_by_station)).fill_null(-1).to_numpy()
            order = np.argsort(bins, kind="stable")
            ordered = bins[order]
            for part in np.split(order, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1):
                if not len(part) or bins[part[0]] < 0:
                    continue
                data = batch.take(pa.array(part))
                sink = pa.BufferOutputStream()
                with ipc.new_stream(sink, data.schema, options=opts) as writer:
                    writer.write_batch(data)
                db.execute("INSERT INTO batches VALUES (?, ?, ?)", (int(bins[part[0]]), seq, memoryview(sink.getvalue())))
        db.commit()
        for group_id in range(group + 1):
            fragments = [ipc.open_stream(raw).read_all() for (raw,) in
                         db.execute("SELECT data FROM batches WHERE bucket=? ORDER BY seq", (group_id,))]
            yield pa.concat_tables(fragments).to_pandas()


def _plain_csv(source):
    with source.open("rb") as stream:
        header = stream.read(2000)
    special_daymet = header.lstrip(bytes.fromhex("efbbbf")).startswith(b"Latitude:") and b"Daymet" in header
    return not special_daymet and b"LEGEND FOR FIELD NAMES" not in header[:200]


def source_cohorts(row, task, temp, audit):
    from ecodata.io.structures import read_structure, table_frame
    with local_member(row) as source:
        if row["format"] == "Parquet":
            with pq.ParquetFile(source) as parquet:
                yield from parquet_cohorts(parquet, task, temp, audit)
        elif Path(row["name"]).suffix.lower() in {".csv", ".tsv"} and _plain_csv(source):
            sep = "\t" if Path(row["name"]).suffix.lower() == ".tsv" else ","
            options = dict(sep=sep, dtype=str, keep_default_na=False)
            names = pd.read_csv(source, nrows=0, **options).columns
            columns = station_columns(names, task)
            parsed = temp / "source.parquet"
            with pq.ParquetWriter(parsed, pa.schema([(name, pa.string()) for name in columns])) as writer:
                for frame in pd.read_csv(source, usecols=columns, chunksize=BATCH_ROWS, **options):
                    writer.write_table(pa.Table.from_pandas(frame[columns], schema=writer.schema, preserve_index=False))
            with pq.ParquetFile(parsed) as parquet:
                yield from parquet_cohorts(parquet, task, temp, audit)
        else:
            with read_structure(row["name"], source.read_bytes(), record_read_source=False) as table:
                frame = table_frame(table)
            audit["unidentified_rows"] = int(station_keys(frame).isna().sum())
            yield frame


def candidate_scores(station):
    best = station.get("best") or {}
    metrics = best.get("metrics") or {}
    delivered = (station.get("group_delivery") or {}).get("metrics", {})
    return dict(delivered_group_RMSE=delivered.get("RMSE"), delivered_group_MAE=delivered.get("MAE"),
                delivered_group_count=delivered.get("count"),
                candidate_key=best.get("key"), candidate_status=best.get("status"),
                candidate_RMSE=metrics.get("RMSE"), candidate_MAE=metrics.get("MAE"),
                candidate_denominator=metrics.get("denominator", metrics.get("count")),
                candidate_objective=metrics.get("objective"), candidate_objective_basis=metrics.get("objective_basis"),
                candidate_review=(station.get("recommendation_review") or {}).get("status"))


def score_row(station):
    baseline = station.get("baseline_selection") or {}
    return dict(station=str(station["station"]), paired_records=station.get("paired_records"), baseline_score_status=station.get("baseline_score_status", "UNSCORABLE"),
                baseline_score_reason=station.get("baseline_score_reason", ""),
                RMSE=baseline.get("RMSE"), MAE=baseline.get("MAE"), Bias=baseline.get("Bias"),
                denominator=baseline.get("denominator"), baseline_basis=baseline.get("basis") or (
                    "pooled_fixed_chronological_selection" if baseline.get("RMSE") is not None else None),
                **candidate_scores(station), search_status=station.get("status", ""),
                search_reason=station.get("error", ""), delivery_status=station.get("delivery_status", ""),
                product=bool(station.get("product")),
                time_matching=station.get('time_matching'), acceptance_status=station.get('acceptance_status'),
                fit_nearest_supplement=station.get('fit_nearest_supplement'),
                pretrial_original_pairs=station.get('pretrial_original_pairs'),
                pretrial_selected_pairs=station.get('pretrial_selected_pairs'),
                training_count=station.get('training_count'), selection_count=station.get('selection_count'),
                confirmation_count=station.get('confirmation_count'), acceptance_reason=station.get('acceptance_reason'),
                training_shortfall=station.get('training_shortfall'), selection_shortfalls=station.get('selection_shortfalls'),
                confirmation_shortfalls=station.get('confirmation_shortfalls'))


def coverage(scores, unidentified_rows=0):
    output = pd.DataFrame(scores, columns=list(score_row({"station": ""})))
    output = output.sort_values("station")
    scored = int(output.baseline_score_status.eq("SCORED").sum())
    return dict(total=len(output), scored=scored, unscored=len(output)-scored,
                products=int(output["product"].sum()), score_file=CSV_NAME,
                ready=int(output.acceptance_status.eq('READY').sum()),
                trial_only=int(output.acceptance_status.eq('TRIAL_ONLY').sum()),
                unavailable=int(output.acceptance_status.eq('UNAVAILABLE').sum()),
                development_only=int(output.baseline_basis.eq('development_only_background_diagnostic').sum()),
                unidentified_rows=unidentified_rows), (CSV_NAME, output.to_csv(index=False).encode("utf-8-sig"))


def save_scores(folder, score_file):
    name, raw = score_file
    with NamedTemporaryFile(dir=folder, prefix=".station-score-", delete=False) as temp:
        path = Path(temp.name)
        temp.write(raw)
    try:
        path.replace(folder / name)
    finally:
        path.unlink(missing_ok=True)


def accumulate_fixed_reports(reports, batch_reports):
    # Station cohorts are disjoint. Combine only extensive quantities, never
    # average scores or claim that a partial batch describes the entire input.
    if not reports:
        from copy import deepcopy
        reports.extend(deepcopy(item) for item in batch_reports)
        return
    if len(reports) != len(batch_reports):
        raise ValueError("分块间的已选方案数量发生变化")
    for report, item in zip(reports, batch_reports):
        if report["methods"] != item["methods"]:
            raise ValueError("分块间的已选方案顺序发生变化")
        for column in ("matched_records", "stations", "gap_filled", "unresolved"):
            report[column] += item[column]
        audit, update = report["queue_audit"], item["queue_audit"]
        for column in ("raw_matched_records", "common_records"):
            audit[column] += update[column]
        audit["common_fraction"] = audit["common_records"] / audit["raw_matched_records"]
        for column, value in update["matching"].items():
            if type(value) is int:
                audit["matching"][column] += value


def run(scan, task_id, task, folder, model_id, progress, methods, request, *, fixed=False, regime_key=None):
    from ecodata.algorithms.paired_budget import paired_search_budget, station_search_slots
    from ecodata.algorithms.paired_station_search import station_baseline
    from ecodata.core.exceptions import EcoDataError
    from netCDF4 import Dataset
    from . import station_grid
    from .local_search import run_paired
    from .recipe_trials import FILL

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    indices = (task["grid_index"], task["table_index"])
    records, matched_count, audit = {}, 0, {"unidentified_rows": 0}
    batch_location, queues = {}, {}
    station_splits, sealed_stations = {}, set()
    group_pools = {}
    if task.get("enable_dynamic_regime") is False:
        regime_key = False
    prospective = not fixed and request.get('evaluation_protocol') != 'legacy_single_v1'
    zero_counts = {}
    if prospective and request.get('temporal_semantics','instantaneous') == 'instantaneous':
        from ecodata.algorithms.paired_station_search import station_partition_plan, station_training_minimum
        missing = station_partition_plan([], minimum_training=station_training_minimum(request))
        zero_counts = dict(training_count=0, selection_count=0, confirmation_count=0,
            training_shortfall=missing['training_shortfall'], selection_shortfalls=missing['selection_shortfalls'],
            confirmation_shortfalls=missing['confirmation_shortfalls'])
    files, artifacts, native, reports = [], [], [], []
    fixed_files = []
    limits = task.get("mutation_budget") or {}
    search_enabled = not fixed and all(limits.get(k, 1) > 0 for k in ("wall_seconds", "objective_limit", "total_call_limit")) and limits.get("proposal_limit", 4) >= 4
    search_statuses = []
    digest_cache = {}
    keep_missing = fixed and any(FILL in recipe for recipe in task["recipes"])

    def collect(result, prefix):
        from .gap_comparison import prefix_delivery_files

        staged = [item for item in result["files"] if item[0] != CSV_NAME]
        files.extend(prefix_delivery_files(staged, prefix))
        artifacts.extend(dict(item, name=prefix+item["name"]) for item in result["local"]["artifacts"])
        native.extend(result.get("native_updates", ()))

    with TemporaryDirectory(dir=folder, prefix="station-pairing-") as staging:
        temp = Path(staging)
        with local_member(scan["rows"][indices[0]]) as path, Dataset(str(path)) as grid:
            cache = {"dataset": grid}
            if progress:
                progress("正在分块读取全部站点观测，核对站点和网格的时空位置")
            for batch, source in enumerate(source_cohorts(scan["rows"][indices[1]], task, temp, audit)):
                ids = station_keys(source).dropna().unique()
                drops = {}
                try:
                    matched = station_grid.load(scan, task, table_data=source, keep_missing=keep_missing,
                                                grid_cache=cache, station_drops=drops, methods=methods, acceptance=prospective)
                    if not prospective:
                        matched, queue = station_grid.common_queue({method: matched[method] for method in methods})
                    else:
                        queue = {m:dict(raw_matched_records=len(f), matching=f.attrs.get('matching_audit', {}))
                                 for m, f in matched.items()}
                except station_grid.NoStationMatches as error:
                    matched, queue = {}, {}
                    fallback = str(error)
                else:
                    fallback = "缺少所选时间匹配规则共同覆盖且具有有效网格背景的记录"
                    semantics = request.get('temporal_semantics', 'instantaneous')
                    if prospective and semantics != 'instantaneous':
                        fallback = ('站点和网格的时间统计定义冲突或不明确' if semantics not in ('mean', 'accumulation')
                                    else '区间统计必须核对观测和网格的相同起止时刻，不能移用邻近时刻的值')
                for key in ids:
                    records[key] = score_row(dict(station=key, paired_records=0, status="BLOCKED",
                                                  baseline_score_reason=drops.get(key, fallback)))
                    if prospective:
                        records[key].update(acceptance_status='UNAVAILABLE', acceptance_reason=drops.get(key, fallback), **zero_counts)
                if not matched:
                    continue
                batch_plans = {}
                if prospective:
                    grouped = {method: eligible_station_rows(frame, method, request).groupby('station', sort=False)
                               for method, frame in matched.items()}
                    batch_plans = additional_station_matches(matched, methods, request, task, ids)
                    parts = []
                    for key, plan in batch_plans.items():
                        group = grouped.get(plan['method'])
                        reason = '本次数据中没有冻结的站点配对记录'
                        if group is not None and key in group.indices:
                            try:
                                full = group.get_group(key)
                                selected_frame = frozen_station_rows(full, plan, task)
                                nearest = grouped.get(station_grid.NEAREST)
                                alternative = (nearest.get_group(key) if plan['method'] == station_grid.EXACT
                                               and nearest is not None and key in nearest.indices else None)
                                selected_frame, plan = supplement_fitting_history(full, selected_frame, plan, request, task,
                                                                                  nearest=alternative)
                                if search_enabled and regime_key is not False:
                                    pools = unused_group_history(full, selected_frame, plan, request, task, alternative)
                                    if pools:
                                        stored = {}
                                        for method, spare in pools.items():
                                            path = temp / f"group-{batch}-{len(group_pools)}-{len(stored)}.parquet"
                                            spare.to_parquet(path, index=False)
                                            stored[method] = path
                                        group_pools[key] = stored
                                batch_plans[key] = plan
                                parts.append(selected_frame)
                                if (plan.get('confirmation_sealed') and plan['can_confirm']
                                        and (task.get('mutation_reservation') or {}).get('station_preflight') == 'native_record_reservation_v1'):
                                    from .shared_samples import independent_station_rows
                                    confirmation = selected_frame.iloc[plan['split']['selection_end']:]
                                    screened = dict(shared_development_keys=task.get('station_screening_keys'))
                                    if len(independent_station_rows(confirmation, screened)) == len(confirmation):
                                        sealed_stations.add(key)
                                continue
                            except ValueError as error:
                                reason = str(error)
                        records[key].update(baseline_score_reason=reason, search_reason=reason,
                            acceptance_status='UNAVAILABLE', acceptance_reason=reason, training_count=None,
                            selection_count=None, confirmation_count=None, training_shortfall=None,
                            selection_shortfalls=None, confirmation_shortfalls=None)
                    if not parts:
                        continue
                    frame = pd.concat(parts, ignore_index=True).assign(unit=task['unit'])
                else:
                    from .shared_samples import independent_station_rows
                    frame = matched[sorted(matched)[0]].assign(unit=task["unit"])
                    frame = independent_station_rows(frame, task, keep_training=not fixed)
                matched_count += len(frame)
                for key, part in frame.groupby("station", sort=False):
                    measured = part.loc[np.isfinite(part.observed)] if keep_missing else part
                    scoped_request = request
                    support = {}
                    if key in batch_plans:
                        plan = batch_plans[key]
                        split = plan['split']
                        station_splits[key] = split
                        scoped_request = dict(request, station_partitions={key:split})
                        split = plan.get('independent_split', split)
                        sampled = plan.get("pretrial_sampling", {})
                        support = dict(time_matching=plan['method'], acceptance_status='READY' if split['ready'] else 'TRIAL_ONLY',
                                       fit_nearest_supplement=plan.get('fit_nearest_supplement', 0),
                                       pretrial_original_pairs=sampled.get('original_pairs'),
                                       pretrial_selected_pairs=sampled.get('selected_pairs'),
                                       training_count=split['train_end'], selection_count=sum(split['selection_counts']),
                                       confirmation_count=sum(split['confirmation_counts']), acceptance_reason=split['reason'],
                                       training_shortfall=split['training_shortfall'], selection_shortfalls=split['selection_shortfalls'],
                                       confirmation_shortfalls=split['confirmation_shortfalls'])
                        if plan.get('development_only'):
                            support['acceptance_reason'] = '仅进行开发样本诊断、交付原始背景。独立验收：' + split['reason']
                    base = station_baseline(measured, scoped_request)
                    if support.get('acceptance_status') == 'READY' and base.get('baseline_score_status') == 'UNSCORABLE':
                        support.update(acceptance_status='UNAVAILABLE', acceptance_reason=base['baseline_score_reason'])
                    score = score_row(dict(station=key, paired_records=len(measured), **base, **support))
                    if batch_plans.get(key, {}).get('development_only'):
                        score['baseline_basis'] = 'development_only_background_diagnostic'
                    records[key] = score
                    if fixed:
                        score.update(search_status="FIXED_RECIPE", product=True, delivery_status="BASELINE_RETAINED")
                    elif score["baseline_score_status"] == "SCORED":
                        score.update(search_status="BUDGET_STOP", search_reason="未分配可选变异搜索预算")
                        if search_enabled:
                            batch_location[key] = batch
                    else:
                        score.update(search_status="BLOCKED", search_reason=score["baseline_score_reason"])
                if fixed:
                    result = station_grid.run_fixed(scan, task_id, task, folder, model_id, progress,
                                                    prepared=(matched, queue))
                    prefix = "" if batch == 0 else f"batch-{batch+1}-"
                    for name, raw in result["files"]:
                        staged = temp / (prefix + name)
                        staged.write_bytes(raw)
                        fixed_files.append(staged)
                    artifacts.extend(dict(item, name=prefix+item["name"]) for item in result["local"]["artifacts"])
                    native.extend(result.get("native_updates", ()))
                    accumulate_fixed_reports(reports, result["original_report"])
                elif any(key in batch_location for key in ids):
                    frame.to_parquet(temp / f"paired-{batch}.parquet", index=False)
                    queues[batch] = queue
                if progress and (batch+1) % 25 == 0:
                    progress(f"已核对 {len(records)} 个站点、{matched_count} 条配对记录")
        summary, score_file = coverage(records.values(), audit["unidentified_rows"])
        save_scores(folder, score_file)
        budget = paired_search_budget(len(records), matched_count, task.get("mutation_budget"))
        eligible = sorted(batch_location)
        selected = [eligible[i] for i in station_search_slots(len(eligible), budget)] if not fixed else []
        if progress:
            progress(f"已核对 {len(records)} 个站点；完成背景评分 {sum(r['baseline_score_status']=='SCORED' for r in records.values())} 个；已分配 {len(selected)} 个变异试跑名额")
            trial_only = [row for row in records.values() if row.get('acceptance_status') == 'TRIAL_ONLY']
            if trial_only:
                examples = '；'.join(f"{row['station']}：{row['acceptance_reason']}" for row in trial_only[:3])
                progress(f"有 {len(trial_only)} 个站点仅可试用。{examples}。全部站点的逐块缺口见 {CSV_NAME}")
        start = perf_counter()
        for i, key in enumerate(selected):
            left = budget["wall_seconds"] - (perf_counter() - start)
            if left <= 0:
                for waiting in selected[i:]:
                    records[waiting]["search_reason"] = "变异搜索时间预算已耗尽"
                break
            batch = batch_location[key]
            part = pd.read_parquet(temp / f"paired-{batch}.parquet", filters=[("station", "=", key)])
            share = {k: (v//len(selected) + int(i < v % len(selected))) for k, v in budget.items() if k != "wall_seconds"}
            share["wall_seconds"] = left / (len(selected)-i)
            station_task = dict(task, mutation_budget=share, seed=task.get("seed", 11)+i)
            station_request = request
            station_queue = queues[batch]
            developmental = records[key]['baseline_basis'] == 'development_only_background_diagnostic'
            if key in station_splits:
                method = records[key]['time_matching']
                station_request = dict(request, station_partitions={key:station_splits[key]}, time_matching=method)
                if key in sealed_stations:
                    station_request['recommendation_isolation'] = dict(status='RESERVED', station=str(key),
                        station_preflight='native_record_reservation_v1', reason='本次确认队列在推荐试跑前已按原生记录封存')
                elif ('station_acceptance_plans' in task or 'station_screening_keys' in task
                      or task.get('station_two_stage') or task.get('search_after_rejection')):
                    station_request['recommendation_isolation'] = dict(status='INSUFFICIENT', station=str(key),
                        reason='本站确认队列未证明在先前推荐与试跑期间保持独立')
                if developmental:
                    station_request['reference_basis'] = 'DEVELOPMENT_ONLY'
                def paired_steps(steps):
                    return [method if step in {station_grid.EXACT, station_grid.NEAREST} else step for step in steps]
                station_task['recipes'] = [paired_steps(steps) for steps in task['recipes']]
                station_request['recommended_recipes'] = [
                    dict(option, steps=paired_steps(option['steps'])) for option in request.get('recommended_recipes', ())]
                if 'regime_candidates' in request:
                    station_request['regime_candidates'] = [candidate for candidate in request['regime_candidates']
                                                             if candidate['time_matching'] == method]
                station_queue = {method:dict(queues[batch][method], station=str(key), selected_records=len(part),
                    fit_nearest_supplement=records[key].get('fit_nearest_supplement') or 0)}
            sub = folder if len(selected) == 1 else folder / f"search-{i+1}"
            try:
                result = run_paired(scan, task_id, station_task, part, station_request, sub, progress, station_queue,
                                    source_indices=indices, regime_key=False if developmental else regime_key,
                                    include_native=bool(model_id and model_id != "data_only"), digest_cache=digest_cache,
                                    persist_scores=False,
                                    **({"group_history": {m: pd.read_parquet(p) for m,p in group_pools[key].items()}}
                                       if key in group_pools and not developmental else {}))
            except (EcoDataError, ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
                records[key].update(search_status="SEARCH_ERROR", search_reason=f"{type(error).__name__}: {error}")
                search_statuses.append("SEARCH_ERROR")
                continue
            detail = next(r for r in result["original_report"] if "mutation_search" in r)
            entry = detail["mutation_search"]
            if developmental:
                if entry.get('product') and entry.get('delivery_status') != 'BASELINE_RETAINED':
                    records[key].update(search_status='BLOCKED', search_reason='开发诊断不得交付未独立确认的增强产物')
                    search_statuses.append('BLOCKED')
                    continue
                detail['reference_basis'] = 'DEVELOPMENT_ONLY'
                result['files'] = [(name, raw) for name, raw in result['files'] if not name.endswith('-exploratory-candidate.nc')]
            prefix = "" if i == 0 else f"search-{i+1}-"
            if prefix:
                from .gap_comparison import rename_station_artifacts
                detail["mutation_search"] = rename_station_artifacts(entry, lambda name: prefix + name)
            collect(result, prefix)
            search_statuses.append(result["mutation_status"])
            records[key].update(**candidate_scores(entry), search_status=entry.get("status"), search_reason=entry.get("error", ""),
                                delivery_status=entry.get("delivery_status", ""), product=bool(entry.get("product")))
            if entry.get('search_coverage', {}).get('budget_exhausted'):
                records[key]['search_status'] = 'SEARCH_INCOMPLETE'
                records[key]['search_reason'] = '候选搜索达到预算，实跑结果和待试候选已保存'
            if len(records) <= 64:
                reports.append(detail)

        if selected:
            summary, score_file = coverage(records.values(), audit["unidentified_rows"])
            save_scores(folder, score_file)
        # The existing delivery API requires byte payloads. Materialize those only
        # after the complete station ledger has been committed independently.
        files.extend((staged.name, staged.read_bytes()) for staged in fixed_files)
    summary.update(paired_records=matched_count, mutation_budget=budget, search_slots=len(selected))
    mutation_status = next(iter(set(search_statuses))) if len(set(search_statuses)) == 1 else (
        "PARTIAL" if search_statuses else "NOT_RUN")
    files.append(score_file)
    if fixed and reports:
        reports[0]["station_score_coverage"] = summary
    else:
        reports.append(dict(station_score_coverage=summary))
    return dict(files=files, source_formats=[scan["rows"][i]["format"] for i in indices],
                target_format=("Parquet" if fixed else "NetCDF") if artifacts else "CSV", original_report=reports, score_only=not artifacts,
                local=dict(artifacts=artifacts, native_ready=False,
                           reason=f"站点评分已核对 {summary['total']} 个站点，其中 {summary['scored']} 个具有背景评分，{summary['products']} 个有交付产物。"),
                mutation_status=mutation_status, station_score_coverage=summary, native_updates=native)
