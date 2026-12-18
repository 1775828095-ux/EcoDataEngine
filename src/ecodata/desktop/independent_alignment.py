"""Independent precipitation conversion and grid alignment."""
import hashlib
import io

from .scan import assert_current, local_member, read_selected


def check_cf_headers(scan, fields):
    import numpy as np
    import xarray as xr
    from .grid_preparation import daily_contract, grid_candidates

    periods, grids = [], []
    for index, field in fields:
        with local_member(scan["rows"][index]) as path, xr.open_dataset(path, cache=False) as dataset:
            data, bounds, _ = daily_contract(dataset, field)
            if data.sizes["time"] < 2 or bounds.shape != (data.sizes["time"], 2):
                raise ValueError("需要足够的降水时间区间")
            ends = bounds.isel(time=[0, -1]).values
            if not np.issubdtype(ends.dtype, np.datetime64) or np.isnat(ends).any():
                raise ValueError("降水时间边界没有有效日期")
            periods.append((ends[0, 0], ends[-1, 1]))
            grids.append(xr.Dataset(coords={axis: data[axis].load() for axis in ("lat", "lon")}))
    if max(begin for begin, _ in periods) >= min(end for _, end in periods):
        raise ValueError("两份降水资料没有共同 UTC 日期范围")
    grid_candidates(grids, "conservative")


def prepare(scan, task_id, task, folder):
    import numpy as np
    import pandas as pd
    from ecodata.models.engineering.precipitation_adaptation import adapt_products
    from ecodata.models.engineering.precipitation_products import inspect_product
    from ecodata.recognition import recognise_file
    from .grid_preparation import daily_precipitation
    from .fallback_evidence import digest_file
    import xarray as xr

    sources, audits, adapted, conversion = [], [], [], []
    hashes, reserved_from = set(), []
    for index, field in task["fields"]:
        row = scan["rows"][index]
        if task.get("cf_daily"):
            with local_member(row) as path, xr.open_dataset(path, cache=False) as ds:
                source_times = ds.time.values
                reserved_from.append(pd.Timestamp(source_times[-max(1, len(source_times) // 5)]).ceil("D").to_datetime64())
                adapted.append(dict(product=f"source-{len(adapted) + 1}", dataset=daily_precipitation(ds, field)))
                digest = digest_file(path)
            if digest in hashes:
                raise ValueError(f"{task_id}：同一来源副本不能用于双源补缺或融合")
            hashes.add(digest)
            conversion.append(dict(source=row["name"], field=field, source_sha256=digest,
                                   operation="UTC_interval_daily_aggregation"))
            continue
        raw = read_selected(row, limit=32*1024**2)
        ds, _ = recognise_file(row["name"], raw, record_read_source=False)
        digest = hashlib.sha256(raw).hexdigest()
        if digest in hashes:
            raise ValueError(f"{task_id}：同一来源副本不能用于双源补缺或融合")
        hashes.add(digest)
        if "time" not in ds.coords or not ds.sizes["time"]:
            raise ValueError(f"{task_id}：没有原始时间坐标")
        source_times = ds.time.values
        if len(source_times) > 1:
            reserved_from.append(pd.Timestamp(source_times[-max(1, len(source_times) // 5)]).ceil("D").to_datetime64())
        product = inspect_product(ds)
        if not product or not any(f["field"]==field for f in product["fields"]):
            raise ValueError(f"{task_id}：未能核验降水产品")
        # Use only the time basis established by the prior hash-bound local audit.
        product_field = next(f for f in product["fields"] if f["field"]==field)
        from .discovery import audit_precipitation
        verified = audit_precipitation(scan,row,{"name":field},raw,ds)
        if not verified or verified["time_basis"]!="UTC" or verified["blockers"]:
            raise ValueError(f"{task_id}：日降水区间尚未核验")
        product_field.update(time_basis="UTC",blockers=[])
        sources.append(dict(resource=row["name"],field=field,quantity="precipitation",dataset=ds,
                            source_id=product["source_id"],sha256=digest,product=product["product"]))
        audits.append(dict(resource=row["name"],**product))
    if not task.get("cf_daily"):
        adapted, conversion = adapt_products(sources, audits, folder, [])
    if len(adapted) != 2 or (not task.get("cf_daily") and not all(entry.get("product") for entry in conversion)):
        raise ValueError(f"{task_id}：原版日累计转换未生成两份产品")
    grids = [entry["dataset"] for entry in adapted]
    from pyproj import CRS
    from .grid_preparation import choose_grid, grid_candidates, remap

    start = max(ds.time.values[0] for ds in grids)
    end = min(ds.time.values[-1] for ds in grids)
    if start > end:
        raise ValueError(f"{task_id}：没有共同 UTC 日期范围")
    day = np.timedelta64(1, "D")
    common = np.arange(start.astype("datetime64[D]"), end.astype("datetime64[D]") + day, day)
    reserved = common[common >= max(reserved_from)] if len(reserved_from) == len(grids) else common[:0]
    split = len(reserved) // 2
    locked = [scan["rows"][index].get("precipitation_holdout_days") for index, _ in task["fields"]]
    planned = task.get("locked_holdout")
    if planned is not None or (locked[0] and locked[0] == locked[1]):
        held = np.array(planned["days"] if planned is not None else locked[0], dtype="datetime64[D]")
        original_overlap = np.intersect1d(*(ds.time.values.astype("datetime64[D]") for ds in grids))
        if not np.isin(held, original_overlap).all():
            raise ValueError("预留日期与实际双源日期不一致，请重新扫描")
        reserved = held
        split = 0
        comparison_times = original_overlap[original_overlap < held[0]] if len(held) else held
    else:
        comparison_times = reserved[:split]
    for ds in grids:
        times = ds.time.values
        if not np.array_equal(times, times.astype("datetime64[D]")) or not np.array_equal(
                ds.time_bounds.values, np.column_stack((times, times + day))):
            raise ValueError(f"{task_id}：源时间标签与 UTC 完整日区间不一致")
        if not ds.attrs.get("crs"):
            ds.attrs.update(crs="EPSG:4326", crs_status="WORKING_ASSUMPTION",
                            crs_evidence="Inspected product geographic axes; datum not independently established")
        if CRS.from_user_input(ds.attrs["crs"]) != CRS.from_epsg(4326):
            raise ValueError(f"{task_id}：此处的保守对齐需要一致的 EPSG:4326 网格")
        for axis in ("lat", "lon"):
            steps = np.diff(ds[axis].values)
            if not len(steps) or not np.all(steps > 0) or not np.allclose(steps, steps[0]):
                raise ValueError(f"{task_id}：需要规则经纬网格")
    grids = [ds.reindex(time=common).assign(time_bounds=(("time", "nv"), np.column_stack((common, common + day))))
             for ds in grids]
    primary = max(range(2), key=lambda i: float(np.diff(grids[i].lat)[0] * np.diff(grids[i].lon)[0]))
    target_spec = task.get("target_grid")
    if target_spec:
        from ecodata.spatial.regridding import resolve_target_grid
        target = resolve_target_grid(grids, target_spec)
        alignment = dict(selection_basis="DECLARED_TARGET_GRID", target_grid=target_spec)
    elif reviewed := task.get("verified_recipe_alignment"):
        candidates = dict(grid_candidates(grids, "conservative"))
        target = candidates.get(reviewed["selected_source_grid"] - 1)
        if target is None:
            raise ValueError("已验收的对齐网格无法在原始数据重现")
        alignment = reviewed
    else:
        _, target, alignment = choose_grid(grids, primary, "precipitation", "conservative",
                                          comparison_times=comparison_times)
    aligned = [remap(ds, target, "precipitation", "conservative") for ds in grids]
    return adapted, conversion, grids, aligned, target, alignment, primary, common, reserved[split:]


def indexed_holdout(scan, task, stack, *, independent=False):
    """Establish dates from coordinates and open only selected observation slices."""
    import numpy as np
    import pandas as pd
    import xarray as xr
    from ecodata.spatial.regridding import normalize_grid_axes, resolve_target_grid
    from .grid_preparation import choose_grid, daily_precipitation, remap
    sources = []
    for index, field in task["fields"]:
        path = stack.enter_context(local_member(scan["rows"][index]))
        ds = stack.enter_context(xr.open_dataset(path, cache=False))
        ds, _ = normalize_grid_axes(ds)
        if any(ds.sizes[axis] < 2 for axis in ("lat", "lon")):
            raise ValueError("保守对齐需要至少两个网格坐标")
        time = ds.time.values
        bounds = ds[ds.time.attrs.get("bounds", "time_bounds")].transpose("time", ...).values
        if (len(time) < 2 or bounds.shape != (len(time), 2)
                or not np.issubdtype(bounds.dtype, np.datetime64) or not np.issubdtype(time.dtype, np.datetime64)
                or np.isnat(bounds).any() or np.isnat(time).any()
                or (np.diff(time) <= np.timedelta64(0, "s")).any()
                or (time < bounds[:, 0]).any() or (time > bounds[:, 1]).any()
                or (bounds[:, 1] <= bounds[:, 0]).any() or (bounds[1:, 0] < bounds[:-1, 1]).any()):
            raise ValueError("回检需要两份有序、无重叠的日期区间")
        dates = bounds[:, 0].astype("datetime64[D]")
        first_reserved = (dates[0] if independent else
                          pd.Timestamp(time[-max(1, len(time) // 5)]).ceil("D").to_datetime64())
        sources.append((ds, field, dates, first_reserved))
    day = np.timedelta64(1, "D")
    start = max(source[3] for source in sources).astype("datetime64[D]")
    end = min(source[2][-1] for source in sources)
    reserved = np.arange(start, end + day, day)
    split = 0 if task.get("target_grid") else len(reserved) // 2
    planned = task.get("locked_holdout") if not independent else None
    if planned is not None:
        reserved = np.asarray(planned["days"], dtype="datetime64[D]")
        common_days = np.intersect1d(*(source[2] for source in sources))
        calibration_days = common_days[common_days < reserved[0]] if len(reserved) else reserved
        split = 0
    else:
        calibration_days = reserved[:split]
    inputs = [ds for ds, _, _, _ in sources]
    primary = max(range(2), key=lambda i: float(np.diff(inputs[i].lat)[0] * np.diff(inputs[i].lon)[0]))

    def read_day(date):
        daily = []
        for ds, field, dates, _ in sources:
            low, high = np.searchsorted(dates, [date, date + day])
            if low < high:
                converted = daily_precipitation(ds.isel(time=slice(low, high)), field)
            else:
                shape = (1, ds.sizes["lat"], ds.sizes["lon"])
                field_attrs = dict(units="mm", physical_variable="precipitation", data_kind="continuous",
                                   temporal_semantics="accumulation", spatial_semantics="cell_mean")
                converted = xr.Dataset(
                    {"precipitation": (("time", "lat", "lon"), np.full(shape, np.nan), field_attrs)},
                    coords=dict(time=[date], lat=ds.lat, lon=ds.lon), attrs=dict(crs=ds.attrs["crs"]))
            daily.append(converted)
        return daily

    fixed = task.get("target_grid")
    if fixed:
        target = resolve_target_grid(inputs, fixed)
        alignment = dict(selection_basis="DECLARED_TARGET_GRID", target_grid=fixed)
    else:
        n = len(calibration_days)
        comparison = calibration_days[np.linspace(0, n - 1, min(4, n), dtype=int)] if n else []
        calibration = [xr.concat(datasets, dim="time") for datasets in zip(*(read_day(date) for date in comparison))]
        _, target, alignment = choose_grid(calibration or inputs, primary, "precipitation", "conservative",
                                          comparison_times=comparison)

    def read_aligned(date):
        return [remap(ds, target, "precipitation", "conservative") for ds in read_day(date)]

    return reserved[split:], primary, alignment, read_aligned, read_day


def freeze_holdout(scan, task):
    import numpy as np
    import xarray as xr
    from .holdout_plan import exposures, time_boundary
    from .sampling_plan import time_dimension

    groups, cutoffs = [], []
    explicit = []
    for index, name in task["fields"]:
        row = scan["rows"][index]
        field = next(item for item in row["fields"] if item["name"] == name)
        explicit.append(row.get("precipitation_holdout_days", ()))
        with local_member(row) as path, xr.open_dataset(path, cache=False) as dataset:
            axis = time_dimension(dataset[name], dataset)
            dates = dataset[axis].values.astype("datetime64[ns]")
            boundary = time_boundary(exposures(scan, index, field), axis)
            if boundary >= len(dates):
                return {"days": []}
            lower = dates[boundary].astype("datetime64[D]")
            if dates[boundary] != lower:
                lower += np.timedelta64(1, "D")
            groups.append(dates.astype("datetime64[D]"))
            cutoffs.append(lower)
    shared = np.intersect1d(*groups)
    shared = shared[shared >= max(cutoffs)]
    if explicit[0] and explicit[0] == explicit[1]:
        shared = np.intersect1d(shared, np.asarray(explicit[0], dtype="datetime64[D]"))
    return {"days": [str(date) for date in shared]}


def review(scan, task_id, task, steps=(), *, independent=False):
    import numpy as np
    from contextlib import ExitStack
    from pathlib import Path
    from ecodata.core.temporary import TemporaryDirectory
    with ExitStack() as stack:
        coverage = {}
        if not independent and (plan := task.get("locked_holdout")) is not None:
            if freeze_holdout(scan, task) != plan:
                raise ValueError("锁定的 UTC 日回检范围与当前外发记录不一致")
        if task.get("cf_daily"):
            reserved, primary, alignment, read_aligned, read_native = indexed_holdout(scan, task, stack, independent=independent)
        else:
            folder = stack.enter_context(TemporaryDirectory())
            adapted, _, grids, aligned, _, alignment, primary, common, reserved = prepare(
                scan, task_id, task, Path(folder) / "adapted")
            coverage = dict(common_range_days=len(common), source_day_counts=[
                item["dataset"].sizes["time"] for item in adapted])

            def read_aligned(date):
                return [ds.sel(time=[date]) for ds in aligned]
            def read_native(date):
                return [ds.sel(time=[date]) for ds in grids]
        if not independent and task.get('recipe_review_units',{}).get('days'):
            reserved=reserved[np.isin(reserved.astype('datetime64[D]'),np.asarray(task['recipe_review_units']['days'],dtype='datetime64[D]'))]
        if not len(reserved):
            return dict(status="pending", basis="no_shared_holdout_days", count=0, checks=[],
                        population=0, unit="withheld_utc_day", date_coverage=coverage)
        return review_recipe(reserved, read_aligned, primary, alignment, steps,
                             scoring_request=task.get("scoring_request"), read_native=read_native,
                             scope=task.get("bayesian_review_scope"),graph=task.get("trial_graph"),
                             mask_phase=None if independent else task.get("bayesian_mask_phase"))


def review_recipe(reserved, read_aligned, primary, alignment, steps, *, scoring_request=None, read_native=None,
                  excluded=(), scope=None, mask_phase=None,graph=None):
    import numpy as np
    from .grid_preparation import trial_recipe
    from .recipe_trials import sample_acceptance, score_cohort

    count = filled = unresolved = 0
    scores = []
    unavailable_protocols = []
    phase = scope["mask_phase"] if scope else mask_phase
    def check_day(index):
        nonlocal count, filled, unresolved
        date = reserved[index]
        output, evidence, metrics, failure = trial_recipe(read_aligned(date), primary, steps,
            scoring_request=scoring_request, native=read_native(date) if read_native else None,
            mask_phase=phase, mask_seed=index,graph=graph)
        count += int(np.isfinite(output.precipitation).sum())
        filled += evidence["filled"]
        unresolved += evidence["unresolved"]
        if metrics:
            scores.append(dict(day=str(date), **score_cohort(scope, index), **metrics,
                               **({'graph_trace':evidence['graph_trace']} if graph is not None else {})))
        elif evidence.get("evaluation_protocol"):
            unavailable_protocols.append(dict(day=str(date), **evidence["evaluation_protocol"]))
        if failure:
            return dict(unit=str(date), rule=failure, unscored=failure == "insufficient_score_support")
        return None

    report = sample_acceptance(len(reserved), "withheld_utc_day", check_day, excluded=excluded, scope=scope)
    failures = {row["rule"] for row in report["failures"]}
    if report["status"] == "checked" and "spatial.blend" in steps and not scores:
        basis = "recipe_coverage_budget_insufficient"
    elif report["status"] == "checked":
        basis = "joint_recipe_acceptance_passed"
    elif report["status"] == "pending":
        basis = "recipe_scoring_reference_insufficient" if report["unscored"] else "recipe_coverage_budget_insufficient"
    elif failures and failures <= {"recipe_score_below_single_source", "both_sources_missing_on_holdout"}:
        basis = "recipe_numeric_rejected"
    else:
        basis = "joint_recipe_acceptance_rejected"
    return dict(status="pending" if basis == "recipe_coverage_budget_insufficient" else report["status"],
                basis=basis, checks=["fixed_alignment_gap_fusion_trial"], count=sum(item["count"] for item in scores),
                output_valid_count=count, unavailable_evaluation_protocols=unavailable_protocols,
                sampled_days=report["inspected"], graph_execution=graph is not None and bool(scores),
                gap_filling=dict(filled=filled, unresolved=unresolved),
                acceptance_sampling=report, sampled_scores=scores, fusion_score_groups=len(scores), alignment=alignment,
                reason=("部分留出 UTC 日缺少可比较的双源网格或评分参考。"
                        if basis == "recipe_scoring_reference_insufficient" else
                        "两类可同量抽取的回检组不足，全部通过也无法达到后验放行阈值。"
                        if scope and not report["development_only"] and report["status"] == "pending" else ""))


def reserve_swat_confirmation(task, available, *, minimum_days=3):
    """Top up with unexposed complete days before any candidate scores are seen."""
    import pandas as pd

    reserve = task['mutation_reservation']
    earlier = pd.DatetimeIndex(reserve.get('recommendation_review_times', ())).normalize()
    available = pd.DatetimeIndex(available).normalize().unique().sort_values()
    allowed = available.intersection(pd.DatetimeIndex(task['locked_holdout']['days']).normalize())
    if len(earlier):
        allowed = allowed[allowed > earlier.max()]
    # Keep enough earlier complete days for development before protecting more dates.
    possible = allowed[allowed > available[minimum_days-1]] if len(available) >= minimum_days else allowed[:0]
    fixed = possible.intersection(pd.DatetimeIndex(task.get('mutation_confirmation_times', ())).normalize())
    if len(fixed) < minimum_days:
        fixed = fixed.union(possible.difference(fixed)[-(minimum_days-len(fixed)):])
    if len(fixed):
        # All later eligible days belong to the held suffix, keeping selection strictly earlier.
        fixed = available[available >= fixed.min()].intersection(allowed)
        # A later day outside the declared reserve cannot enter selection or confirmation here.
        if not available[available >= fixed.min()].isin(fixed).all():
            fixed = fixed[:0]
    added = fixed.difference(pd.DatetimeIndex(task.get('mutation_confirmation_times', ())).normalize())
    metadata = dict(reserve, status='RESERVED' if len(fixed) >= minimum_days and len(earlier) else 'INSUFFICIENT',
                    confirmation_times=[t.isoformat() for t in fixed],
                    confirmation_days_added=len(added), confirmation_days_shortfall=max(0, minimum_days-len(fixed)),
                    frozen_before_candidate_scoring=True)
    return metadata


def grouped_daily(inputs, request, task, progress=None, key=None):
    """Evaluate a frozen, day-isolated policy on two already aligned daily fields."""
    import numpy as np
    from affine import Affine
    from . import windowed_grid_recipe as windows
    from .grid_preparation import daily_contract
    reserve = request.get("recommendation_isolation", {})
    dates = request.get("confirmation_times")
    if reserve.get("status") != "RESERVED" or not dates:
        return dict(verdict="UNAVAILABLE", reason="缺少与开发样本隔离的日降水确认期"), None
    fields = []
    for _, ds in inputs:
        data, bounds, mode = daily_contract(ds,"precipitation")
        if mode != "amount" or data.attrs.get("units") != "mm":
            raise ValueError("分组日降水需要统一为 mm 累计量")
        t = data.time.values
        span = bounds.values
        if (span.shape != (len(t),2) or not np.issubdtype(span.dtype,np.datetime64)
                or not np.array_equal(t,span[:,0]) or not np.array_equal(t,t.astype("datetime64[D]"))
                or not np.all(span[:,1]-t == np.timedelta64(1,"D"))
                or not np.all(t[1:]>t[:-1])):
            raise ValueError("需要按 UTC 日起点标记且不重复的完整日降水区间")
        fields.append(data)
    left,right = fields
    if not all(np.array_equal(left[k],right[k]) for k in ("time","lat","lon")):
        raise ValueError("日降水分组前需要完成双源时空对齐")
    def step(axis):
        delta = np.diff(axis.values)
        if len(delta)<2 or not np.isfinite(delta).all() or not delta[0] or not np.allclose(delta,delta[0]):
            raise ValueError("日降水分组要求规则的目标网格")
        return delta[0]
    dx,dy = step(left.lon),step(left.lat)
    affine = Affine(dx,0,float(left.lon[0])-dx/2,0,dy,float(left.lat[0])-dy/2)
    nt,ny,nx = left.shape
    grid = windows.Grid(windows.CRS.from_epsg(4326),affine,nx,ny,None,None,times=t,
        support="cell_mean",temporal="accumulation",interval=span,
        physical_definition="UTC daily accumulated precipitation on common grid")
    template = left.astype("float64").to_dataset(name="precipitation")
    template.attrs.update(crs="EPSG:4326",time_basis="UTC")
    template["time_bounds"] = (("time","bounds"),span)
    template.time.attrs["bounds"] = "time_bounds"
    template.time.encoding["units"] = template.time_bounds.encoding["units"] = "seconds since 1970-01-01"
    config = dict(task,quantity="precipitation",unit="mm",nonnegative=True,
                  mutation_reservation=reserve,mutation_confirmation_times=dates)
    graphs = [] if task.get("search_after_rejection") else task.get("recommended_graphs") or []
    pairs = list(zip(left.values,right.values,strict=True))
    report, product = windows.grouped_window_product(config,graphs,grid,grid,affine,
        [(i,i) for i in range(nt)],pairs,template,"conservative",api_key=key,progress=progress)
    report["accuracy_confirmed"] = False
    if (product is None or report.get("batch_review",{}).get("status")!="checked"
            or not report.get("delivery_review",{}).get("recommended")):
        return report,None
    if not np.isfinite(product.precipitation).all() or (product.precipitation < 0).any():
        raise ValueError("日降水分组候选未通过完整性或物理检查")
    product.attrs["product"] = "grouped_reconstruction_candidate"
    return report,product


def run(scan, tasks, folder, progress=None, *, model_id=None, regime_key=None):
    import numpy as np
    import xarray as xr
    from ecodata.core.exceptions import EcoDataError
    from .grid_preparation import fill
    from .service import bundle
    from .result_summary import ranked_candidates, seed_usage

    assert_current(scan)
    folder.mkdir(parents=True, exist_ok=True)
    files, artifacts, reports = [], [], []
    searches={}
    from . import group_delivery
    for number, (task_id, task) in enumerate(tasks, 1):
        delivery = None
        if progress:
            progress(f"正在处理 {number}/{len(tasks)} · {task_id}")
        adapted, conversion, grids, aligned, target, alignment, primary, common, _ = prepare(
            scan, task_id, task, folder / f"pair-{number}")
        target_spec = task.get("target_grid")
        has_gaps = any(not np.isfinite(ds.precipitation).all() for ds in aligned)
        fusion_requested = task.get("route") == "independent_grid_search"
        graphs = task.get("recommended_graphs") or []
        from .gap_comparison import MODEL_IDS
        if model_id in MODEL_IDS and fusion_requested and task.get("dual_source_gap_recovery"):
            from .wrf_grid_gaps import run as compare_grid_gaps

            frequency = task.get("target_frequency") or task.get("target_time_frequency")
            if frequency:
                from ecodata.temporal.semantic import normalize_frequency

                if normalize_frequency(frequency) != "1D":
                    raise ValueError("降水双源补缺需要同一 UTC 日累计区间；请先完成声明支持的时间尺度转换")
            prepared = [aligned[i].assign(precipitation=aligned[i].precipitation.assign_attrs(
                physical_variable="precipitation", physical_definition="UTC daily accumulated precipitation on common grid",
                data_kind="continuous")) for i in (primary,1-primary)]
            gap_task = dict(task,quantity="precipitation",unit="mm",nonnegative=True)
            if group_delivery.supported(model_id) and task.get("mutation_reservation") and "days" in task.get("locked_holdout", {}):
                complete = np.isfinite(prepared[0].precipitation).all(("lat", "lon"))
                complete &= np.isfinite(prepared[1].precipitation).all(("lat", "lon"))
                from ecodata.evaluation.blocked_confirmation import POLICY

                reserve = reserve_swat_confirmation(task, prepared[0].time.values[complete.values],
                    minimum_days=POLICY["blocks"] * POLICY["min_times_per_block"])
                gap_task["gap_confirmation_times"] = reserve["confirmation_times"]
                gap_task["gap_confirmation_reservation"] = reserve
            comparison = compare_grid_gaps(scan,task_id,gap_task,prepared,folder/f"gap-{number}",progress,
                                           model_id=model_id,prepared_alignment=alignment)
            files.extend((f"pair-{number}-{name}", content) for name,content in comparison["files"])
            artifacts.extend(dict(item,name=f"pair-{number}-{item['name']}") for item in comparison["local"]["artifacts"])
            for report in comparison["original_report"]:
                gap_trial = report.get("dual_source_gap_trial") or report.get("wrf_gap_trial")
                gap_trial["default_file"] = f"pair-{number}-{gap_trial['default_file']}"
                reports.append(dict(report, conversion=conversion, alignment=alignment, gap_filling=gap_trial))
            continue
        if not fusion_requested and graphs:
            from ecodata.algorithms.contracts import AlgorithmContext
            from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
            from ecodata.algorithms.platform_search import platform_registry
            from ecodata.core.schemas import EcoDataBundle

            pipeline = UnifiedAlgorithmPipeline(platform_registry())
            delivery_inputs = grids if target_spec else aligned
            bundles = tuple(EcoDataBundle(ds) for ds in delivery_inputs)
            tlat = tuple(float(v) for v in target.lat.values)
            tlon = tuple(float(v) for v in target.lon.values)
            ctx = AlgorithmContext(bundles, "precipitation", "continuous", target_lat=tlat, target_lon=tlon,
                                   model_constraints=dict(unit="mm", nonnegative=True))
            executed_outputs = []
            graph_reports = []
            for g_idx, g_item in enumerate(graphs, 1):
                res = pipeline.run_graph(ctx, g_item["graph"], auto_bridge=True)
                ds = res.data.dataset.copy()
                ds.attrs = {k: int(v) if isinstance(v, (bool, np.bool_)) else v for k, v in ds.attrs.items()}
                for var in ds.data_vars:
                    ds[var].attrs = {k: int(v) if isinstance(v, (bool, np.bool_)) else v for k, v in ds[var].attrs.items()}
                executed_outputs.append((f"graph-{g_idx}", ds))
                graph_reports.append(res.report.get("graph"))
            outputs = tuple(executed_outputs)
            gap_report = dict(graph_execution=True, executed_graphs=graph_reports)
            can_search = False
            search = None
        else:
            gap_report = None
            fallback_only = (not task.get("search_after_rejection")
                             and not task.get("autonomous_recommendation")
                             and not graphs
                             and not any("spatial.blend" in recipe for recipe in task.get("recipes", ())))
            if fusion_requested and (has_gaps or fallback_only):
                output, gap_report = fill(aligned, primary, "precipitation")
                outputs = (("filled-primary", output),)
            else:
                delivery_inputs = grids if target_spec and fusion_requested else aligned
                outputs = tuple((adapted[i]["product"], delivery_inputs[i]) for i in (1 - primary, primary))
            if progress:
                progress("已完成保守重网格对齐；" + ("已保留原值并用备用源填补可用缺测" if gap_report else "已核对各源有效覆盖"))
            paired = aligned[0].time.where(
                np.isfinite(aligned[0].precipitation).all(("lat", "lon"))
                & np.isfinite(aligned[1].precipitation).all(("lat", "lon")), drop=True)
            can_search = fusion_requested and not fallback_only and (not has_gaps or len(paired) >= 3)
            search = None
            if fusion_requested and not fallback_only and not can_search:
                gap_report["fusion_status"] = "没有足够的双源完整日，保留补位结果"
            if task.get("search_after_rejection") and not can_search:
                raise ValueError("合法候选搜索缺少足够双源支持；未执行被拒推荐")
        if can_search:
            from ecodata.algorithms.platform_search import SearchInput
            from .local_search import pareto_comparison, submit
            from .service import fusion_evidence
            inputs=[]
            search_inputs = (tuple((adapted[i]["product"], aligned[i].sel(time=paired))
                                   for i in (primary, 1 - primary)) if has_gaps else tuple(reversed(outputs)))
            for i,(label,ds) in enumerate(search_inputs):
                field=ds[["precipitation","time_bounds"]].copy(deep=True)
                field["precipitation"]=ds.precipitation.transpose("time","lat","lon")
                field=field.rename({field.time_bounds.dims[1]:"bounds"}) if field.time_bounds.dims[1]!="bounds" else field
                field.attrs.update(source_id=label)
                field.precipitation.attrs.update(physical_variable="precipitation",
                    physical_definition="UTC daily accumulated precipitation on common grid")
                field.time.encoding["units"]="seconds since 1970-01-01"
                field.time_bounds.encoding["units"]="seconds since 1970-01-01"
                inputs.append(SearchInput(f"source-{i}.nc","primary" if i==0 else "background",bytes(field.to_netcdf(engine="scipy"))))
            request=dict(task="multisource",variable="precipitation",unit="mm",
                physical_variable="precipitation",semantic_type="continuous",temporal_semantics="accumulation",
                nonnegative=True,processing_goal="spatial_fusion",initial_algorithms=[] if task.get("search_after_rejection") else task["seeds"])
            from ecodata.algorithms.platform_search import with_recommendations
            request=with_recommendations(request,[dict(id=str(i),task=task_id,
                steps=[op for op in recipe if op != "fusion.series_missing_fallback"],
                scope=dict(variable='precipitation'))
                for i,recipe in enumerate(task['recipes'])
                if "spatial.blend" in recipe and not task.get("search_after_rejection")])
            if task.get('recommended_graphs'):
                from ecodata.algorithms.platform_search import with_frozen_graphs
                request=with_frozen_graphs(request,task['recommended_graphs'])
            if task.get('mutation_reservation'):
                if group_delivery.supported(model_id) and 'days' in task.get('locked_holdout', {}):
                    available = paired.values if has_gaps else outputs[0][1].time.values
                    reserve = reserve_swat_confirmation(task, available)
                    request['recommendation_isolation'] = reserve
                    request['confirmation_times'] = reserve['confirmation_times']
                    if progress:
                        progress(f"独立确认补充 {reserve['confirmation_days_added']} 天；"
                                 f"时间覆盖还缺 {reserve['confirmation_days_shortfall']} 天")
                else:
                    request['recommendation_isolation']=task['mutation_reservation']
                    request['confirmation_times']=task.get('mutation_confirmation_times',[])
            request['completed_preparation']=[] if target_spec and not has_gaps else [
                dict(operation='spatial.regrid.conservative', status='PASS', record=alignment)]
            if target_spec and not has_gaps:request['target_grid']=target_spec
            if task.get('review_risk_limits'):
                request['review_risk_limits']=task['review_risk_limits']
            search_folder=folder/f"search-{number}"
            group_review = None
            grouped_bytes = None
            if task.get("enable_dynamic_regime",True) and not has_gaps and group_delivery.supported(model_id):
                try:
                    paired_inputs = tuple((adapted[i]["product"], aligned[i]) for i in (primary, 1-primary))
                    group_review, candidate = grouped_daily(paired_inputs,request,task,progress,regime_key)
                    if candidate is not None:
                        raw = bytes(candidate.to_netcdf(engine="scipy"))
                        with xr.open_dataset(io.BytesIO(raw),engine="scipy") as reopened:
                            xr.testing.assert_allclose(candidate.precipitation,reopened.precipitation)
                        grouped_bytes = raw
                except (ValueError, TypeError, AssertionError, KeyError, RuntimeError, OSError, EcoDataError) as exc:
                    group_review = dict(verdict="UNAVAILABLE",reason=str(exc)[:300])
            try:
                search=submit(inputs,request,search_folder,model_id=model_id,daily_amount=True,progress=progress)
                if not search.get("product"):
                    raise ValueError("融合寻优未生成通过评分的产物")
                with xr.open_dataset(search["product"]) as ds:
                    selected = ds.load()
                if gap_report is not None:
                    if not all(np.array_equal(output[axis], selected[axis]) for axis in ("lat", "lon")):
                        raise ValueError("融合结果与已选工作网格不一致")
                    evaluated_days = selected.precipitation.sel(time=paired.values)
                    if not np.isfinite(evaluated_days).all():
                        raise ValueError("融合结果在双源完整日仍存在缺测")
            except (EcoDataError, OSError, ValueError, RuntimeError, KeyError) as error:
                if gap_report is None or task.get("search_after_rejection"):
                    raise
                gap_report["fusion_status"] = str(error)
                search = None
            if search:
                if gap_report is not None:
                    output.precipitation.loc[dict(time=paired.values)] = evaluated_days
                    output["spatial_search_applied"] = ("time", np.isin(common, paired.values).astype("int8"))
                    gap_report["paired_days_evaluated"] = len(paired)
                else:
                    outputs=(("selected",selected),)
        if search:
            if search.get('recommendation_review',{}).get('candidate_trial_available') and search.get('candidate_product'):
                from pathlib import Path
                files.append((f'pair-{number}-trial-candidate.nc',Path(search['candidate_product']).read_bytes()))
            rankings=ranked_candidates(search_folder,search)
            import json
            if grouped_bytes is not None and group_delivery.can_deliver(
                    dict(task, mutation_reservation=request.get("recommendation_isolation")),
                    group_review, search, model_id):
                control = selected.precipitation
                if all(np.array_equal(control[axis],candidate[axis]) for axis in ("time","lat","lon")):
                    outputs = (("selected",candidate),)
                    grouped_bytes = None
                    group_review["default_selected"] = True
            if grouped_bytes is not None:
                group_review["candidate_product"] = f"pair-{number}-grouped-candidate.nc"
                files.append((group_review["candidate_product"],grouped_bytes))
            evidence=dict(group_review=group_review,evaluation_protocol=search.get('evaluation_protocol'),
                selection_comparison=search.get('selection_comparison'),post_selection_assessment=search.get('post_selection_assessment'),
                evaluation_cost=search.get('evaluation_cost'),total_cost=search.get('total_cost'))
            files.append((f'pair-{number}-fusion-evaluation.json',json.dumps(evidence,ensure_ascii=False,default=str).encode('utf8')))
            for predictions in sorted(search_folder.glob('*-evaluation.npz')):
                files.append((f'pair-{number}-evaluation-{predictions.name}',predictions.read_bytes()))
            searches[task_id]=dict(evidence=fusion_evidence(search),best=search.get("delivered_best") or search["best"],
                delivery_status=search.get("delivery_status"),
                **({"group_review":group_review} if group_review else {}),
                search_folder=str(search_folder),
                recommendation_validation=search.get('recommendation_validation',[]),
                seed_usage=seed_usage(search_folder,search),
                confirmed_initial=search["confirmed_initial"],selected_graph=search.get("delivered_graph") or search["selected_graph"],
                rankings=rankings,pareto_comparison=pareto_comparison(rankings),
                portrait_strategy=search.get("portrait_strategy"),soft_guidance=search["soft_guidance"])
            if group_review and group_review.get("default_selected"):
                delivery = group_delivery.accept(searches[task_id],group_review,f"pair-{number}-selected.nc")
        req_freq = task.get("target_frequency") or task.get("target_time_frequency")
        for label,ds in outputs:
            export=ds.copy(deep=True)
            if "time_bounds" not in export:
                export["time_bounds"] = grids[primary].time_bounds
            from ecodata.spatial.regridding import require_target_grid
            if target_spec:require_target_grid(export,target,"precipitation")
            export["precipitation"]=export.precipitation.transpose("time","lat","lon")
            export["precipitation"].attrs.setdefault("temporal_semantics", "accumulation")
            export["precipitation"].attrs.setdefault("data_kind", "continuous")
            if req_freq:
                from ecodata.core.schemas import EcoDataBundle
                from ecodata.temporal.semantic import SemanticTimeConfig, SemanticTimeResampler, normalize_frequency
                norm_freq = normalize_frequency(req_freq)
                if norm_freq != "1D":
                    export = SemanticTimeResampler(SemanticTimeConfig(norm_freq, "precipitation")).apply(EcoDataBundle(export)).data.dataset
                    export["precipitation"] = export.precipitation.transpose("time", "lat", "lon")
            export.attrs.update(product=label,time_basis="UTC")
            export.time.attrs["bounds"] = "time_bounds"
            export.time.encoding["units"] = export.time_bounds.encoding["units"] = "seconds since 1970-01-01"
            name=f"pair-{number}-{label}.nc"
            raw=bytes(export.to_netcdf(engine="scipy"))
            with xr.open_dataset(io.BytesIO(raw),engine="scipy") as reopened:
                xr.testing.assert_allclose(export.precipitation,reopened.precipitation)
                if "source_availability" in export:
                    xr.testing.assert_equal(export.source_availability, reopened.source_availability)
            files.append((name,raw))
            if delivery:
                product = folder / name
                product.write_bytes(raw)
                searches[task_id]["default_product"] = str(product)
            artifacts.append(dict(name=name,dimensions=dict(export.sizes),fields=list(export.data_vars),units={"precipitation":"mm"}))
        delivered_family = ((search.get("delivered_best") or search.get("best") or {}).get("source_family")
                            if search else None)
        if delivery:
            delivered_family = delivery["family"]
        reports.append(dict(task=task_id, conversion=conversion, alignment=alignment,
                            **(dict(group_delivery=delivery,group_review=group_review,
                                    delivery_status=delivery["status"]) if delivery else {}),
                            gap_filling=gap_report, fusion_search_executed=task_id in searches,
                            delivered_source_family=delivered_family,
                            fusion_executed=(delivered_family == "MULTISOURCE" if delivered_family else
                                             None if search else False), utc_dates=len(common)))
    assert_current(scan)
    result=dict(mode="independent_grid_search" if searches else "independent_alignment",source_formats=["NetCDF"],target_format="NetCDF",
                files=files,search=None,original_report=reports,grid_searches=searches,
                local=dict(artifacts=artifacts,native_ready=False,
                           reason=("按核验的 UTC 日界对齐。缺测时保留主源有效值并用备用源补位；两源都缺的位置保持缺失。"
                                   if any(report["gap_filling"] for report in reports) else
                                   "按核验的 UTC 日界和目标网格对齐；网格选择和融合评分的参考依据见处理记录。")))
    bundle(result)
    return result

