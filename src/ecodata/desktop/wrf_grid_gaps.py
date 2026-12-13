"""Raster gap trial shared by the desktop model routes."""
from copy import deepcopy

import numpy as np
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.raster_gap_prediction import GridGapRecovery
from ecodata.algorithms.registered_graph import apply_prepared_recommendation, execute_field_graph
from ecodata.core.exceptions import EcoDataError
from ecodata.core.schemas import EcoDataBundle
from ecodata.spatial.regridding import GridRegridder, RegridConfig, normalize_grid_axes, resolve_target_grid

ALIGN = {"raster_task.spatial.nearest": "nearest", "raster_task.spatial.bilinear": "bilinear",
         "spatial.regrid.nearest": "nearest", "spatial.regrid.bilinear": "bilinear",
         "spatial.regrid.conservative": "conservative"}
FALLBACK = "fusion.series_missing_fallback"


def _missing(dataset, variable):
    return dataset.assign({variable: dataset[variable].where(np.isfinite(dataset[variable]))})


def align(dataset, target, variable, method):
    from pyproj import CRS
    from ecodata.fusion.alignment import reproject_fields

    if all(dataset[a].equals(target[a]) for a in ("lat", "lon")) and CRS(dataset.attrs["crs"]).equals(CRS(target.attrs["crs"])):
        return dataset
    if not method:
        raise ValueError("The WRF sources need a proposed resolution/CRS alignment method")
    if CRS(dataset.attrs["crs"]).equals(CRS(target.attrs["crs"])):
        config = RegridConfig(method, tuple(target.lat.values), tuple(target.lon.values), variable)
        output = GridRegridder(config).apply(EcoDataBundle(dataset)).data.dataset
    else:
        if method == "conservative":
            raise ValueError("Conservative WRF gap alignment across different CRS requires a checked conservative bridge")
        output, _ = reproject_fields(dataset, target, (variable,), method)
    if not all(output[a].equals(target[a]) for a in ("lat", "lon")):
        raise ValueError("Alignment output does not match the WRF target axes")
    return output


def alignment_nodes(proposal):
    graph = deepcopy(proposal)
    aliases, methods, nodes = {}, {}, []
    interpolation = "nearest"
    for node in graph["nodes"]:
        node["parents"] = [aliases.get(p, p) for p in node["parents"]]
        algorithm = node["algorithm"]
        if algorithm in ALIGN:
            if len(node["parents"]) != 1 or node["parents"][0] not in {"source:0", "source:1"}:
                raise ValueError("Align raw source grids before recovering gaps")
            parent = node["parents"][0]
            if parent in methods:
                raise ValueError("Declare one target-grid alignment per source")
            methods[parent] = ALIGN[algorithm]
            aliases[node["id"]] = parent
        elif algorithm.startswith("reconstruction.grid_gap_"):
            if node["id"] != graph["output"] or len(node["parents"]) != 1:
                raise ValueError("Apply single-source gap interpolation only after the donor step")
            interpolation = algorithm.removeprefix("reconstruction.grid_gap_")
            graph["output"] = node["parents"][0]
        else:
            nodes.append(node)
    graph["output"] = aliases.get(graph["output"], graph["output"])
    graph["nodes"] = nodes
    known = {}
    for node in nodes:
        known[node["id"]] = set().union(*(known.get(parent, {parent}) for parent in node["parents"]))
    if known.get(graph["output"], set()) != {"source:0", "source:1"}:
        raise ValueError("The WRF two-source gap graph must connect both input fields to its output")
    return graph, methods, interpolation


def static_references(scan, task, primary, variable):
    """Find explicitly registered measured references without sharing them with the recommender."""
    from pyproj import CRS
    from ecodata.algorithms.platform_search import BlockedReference, BlockedSearchValidation, _original_observations
    from .scan import local_member

    owner = primary.attrs.get("source_id")
    if not owner:
        return {}
    inputs = {i for i, _ in task["fields"]}
    found = {}
    roles = {"search_validation": ("static_selection_reference", BlockedSearchValidation),
             "independent_validation": ("static_independent_reference", BlockedReference)}
    for i, row in enumerate(scan["rows"]):
        if i in inputs or row.get("format") not in {"NetCDF", "HDF5-NetCDF"} or not row.get("ref"):
            continue
        state = row.get("metadata", {})
        if state.get("ecodata_resource_for") not in (None, owner):
            continue
        if not any(f["name"] == variable for f in row.get("fields", ())):
            continue
        with local_member(row) as path, xr.open_dataset(path, cache=False) as dataset:
            attrs = dataset.attrs
            if (attrs.get("ecodata_resource_for") != owner or attrs.get("ecodata_resource_variable") != variable
                    or attrs.get("ecodata_resource_provenance") != "measured"
                    or attrs.get("ecodata_resource_role") not in roles):
                continue
            name, constructor = roles[attrs["ecodata_resource_role"]]
            if name in task:
                continue
            if name in found:
                raise ValueError(f"Multiple declared WRF static references for {attrs['ecodata_resource_role']}")
            if attrs.get("source_id") in (None, "", owner):
                raise ValueError("WRF reference needs its own measured source identity")
            if not attrs.get("crs") or not primary.attrs.get("crs") or not CRS(attrs["crs"]).equals(CRS(primary.attrs["crs"])):
                raise ValueError("WRF reference requires the declared application CRS")
            reference, _ = _original_observations(dataset, variable)
            split = "search_validation" if name == "static_selection_reference" else "independent_validation"
            stated = {s for s in (attrs.get("split"), reference.attrs.get("split")) if s is not None}
            if stated != {split} or set(reference.dims) != {"lat", "lon"}:
                raise ValueError(f"WRF reference must declare {split} and contain a static latitude/longitude field")
            if any(reference.attrs.get(k) != primary[variable].attrs.get(k) for k in
                   ("units", "physical_variable")):
                raise ValueError("WRF reference variable or physical unit differs from the selected source")
            found[name] = constructor(reference.load().assign_attrs(split=split), variable, axes=["space"])
    return found


def _static_holdout(scan, task, base, target, variable, prepared):
    """Reserve spatial labels before proposing or comparing gap-recovery graphs."""
    from hashlib import sha256

    if "time" in base.dims or task.get("static_independent_reference") is not None:
        return None, None
    def unavailable(reason):
        return None, dict(status="INSUFFICIENT", reason=reason, axis="space")
    if (base.attrs["crs"] != target.attrs["crs"]
            or any(not base[a].equals(target[a]) for a in ("lat", "lon"))):
        return unavailable("主源需换网格，无法证明原始遮点与目标格点一一对应")
    if task.get("static_selection_reference") is not None:
        return unavailable("已有指定选型参考，缺少与之独立的确认参考")
    field = base[variable]
    row, col = np.ogrid[:field.shape[0], :field.shape[1]]
    cells = np.isfinite(field.values) & ((row + 2 * col) % 7 == 3)
    # Exclude values already disclosed for this exact source, even in another task.
    index, name = task["fields"][0]
    if isinstance(name, dict):
        name = name.get("name")
    if not name and scan.get("numeric_exposure"):
        return unavailable("无法定位之前已用的字段")
    events = [event for key, phases in scan.get("numeric_exposure", {}).items()
              if key[:2] == (index, name) for event in phases.values()]
    # Window reader uses north-to-south rows and west-to-east columns.
    # normalize_grid_axes reverses those rows when passing into this routine.
    if prepared is not None:
        if (events or task.get("locked_holdout")) and not all(
                key in prepared for key in ("window_origin", "native_reversed", "source_shape")):
            return unavailable("无法核实对齐前已经使用的网格位置")
        dx, dy = prepared.get("window_origin", (0, 0))
    for event in events:
        windows = event.get("windows")
        if not windows:
            return unavailable("已用样本缺少可定位的空间窗口")
        for window in windows:
            ranges = window.get("index_ranges", {})
            y = ranges.get("lat") or ranges.get("latitude")
            x = ranges.get("lon") or ranges.get("longitude")
            if not y or not x or len(y) != 2 or len(x) != 2:
                return unavailable("无法核对采样窗口的原始经纬度索引")
            if prepared is None:
                for view in (cells, cells[::-1], cells[:, ::-1], cells[::-1, ::-1]):
                    view[slice(*y), slice(*x)] = False
            else:
                ny, nx = prepared["source_shape"]
                ry, rx = prepared["native_reversed"]
                if ry:
                    y = (ny-y[1], ny-y[0])
                if rx:
                    x = (nx-x[1], nx-x[0])
                cells[::-1][max(0, y[0]-dy):max(0, y[1]-dy), max(0, x[0]-dx):max(0, x[1]-dx)] = False
    locked = task.get("locked_holdout") or {}
    if locked:
        if "window" not in locked or prepared is None:
            return unavailable("无法核对前期试跑窗口与本轮空间位置")
        x, y, width, height = map(int, locked["window"])
        cells[::-1][max(0, y-dy):max(0, y+height-dy), max(0, x-dx):max(0, x+width-dx)] = False
    if not cells.any() or np.isfinite(field.values[~cells]).sum() < 5:
        return unavailable("未使用的有效主源格点不足以分别用于插值和复检")
    return xr.DataArray(cells, coords=field.coords, dims=field.dims), dict(
        status="RESERVED", axis="space", confirmation_cells=int(cells.sum()),
        rule="(row+2*column) mod 7: development=0, confirmation=3, excluding previous exposures",
        mask_sha256=sha256(np.packbits(cells).tobytes()).hexdigest())


def _review_static(left, right, variable, fixed, held, recover, task):
    """One test of the frozen winner. No re-selection using these errors."""
    from ecodata.algorithms.platform_search import BlockedReference, BlockedSearchValidation
    from ecodata.evaluation.blocked_confirmation import review, unavailable
    from .gap_comparison import paired_scores

    basis = "HELD_SPATIAL_PRIMARY_RECOVERY"
    try:
        if bool((fixed & held).any()):
            raise ValueError("选型与确认遮点重叠")
        truth = left[variable]
        a, b, _, _ = recover(left.assign({variable: truth.where(~(fixed | held))}), right)
        c, d, used, interpolated = recover(left.assign({variable: truth.where(~held)}), right)
        scores = paired_scores(truth.values, c[variable].values, d[variable].values,
                               held.values, used.values, interpolated.values)
        select = BlockedSearchValidation(truth.where(fixed).assign_attrs(split="search_validation"),
                                         variable, axes=["space"])
        final = BlockedReference(truth.where(held).assign_attrs(split="independent_validation"),
                                 variable, axes=["space"])
        gate = review(select(b), select(a), final(d), final(c), quality_pass=True,
                      risk_limits=task.get("review_risk_limits"))
        if (not scores["donor_scored_cells"] or scores["dual_coverage"] < scores["single_coverage"]
                or not scores["common_cells"] or scores["dual_rmse"] >= scores["single_rmse"]):
            gate.update(recommended=False, decision="KEEP_BASELINE", status="CONFIRMATION_FAILED")
        return dict(gate, reference_basis=basis, confirmation_scores=scores,
                    accuracy_claim=False, overlap_cells=0)
    except (ValueError, EcoDataError, KeyError, TypeError, RuntimeError) as exc:
        return unavailable(str(exc), basis=basis, axes=["space"])


def run(scan, task_id, task, datasets, folder, progress=None, *, model_id="wrf", prepared_alignment=None):
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.evaluation.quality_gates import ResultQualityGate
    from .gap_comparison import paired_scores
    from .pair_processing import artifact, spatial_methods

    variable = task["quantity"]
    base, support = (normalize_grid_axes(_missing(ds, variable))[0] for ds in datasets)
    if not all(ds.attrs.get("crs") and ds[variable].dims in {("lat", "lon"), ("time", "lat", "lon")}
               for ds in (base, support)):
        raise ValueError("WRF gap recovery requires declared rectilinear source grids")
    if base[variable].dims != support[variable].dims:
        raise ValueError("WRF gap recovery requires matching time and spatial dimensions")
    if "time" in base.dims:
        for ds in (base, support):
            index = ds.indexes["time"]
            if not index.is_unique or not index.is_monotonic_increasing:
                raise ValueError("WRF source clocks must be unique and increasing")
        frequency = task.get("target_time_frequency") if task.get("time_frequency_origin") == "user_specified" else None
        if frequency:
            import pandas as pd
            from ecodata.temporal.semantic import normalize_frequency

            clock = base.indexes["time"]
            expected = pd.date_range(clock[0], periods=len(clock), freq=normalize_frequency(frequency))
            if not clock.equals(expected):
                raise ValueError("双源补缺须先完成已指定的时间尺度转换，再保留目标时刻的缺测位置。")
        common = base.indexes["time"].intersection(support.indexes["time"])
        if "time_bounds" in base or "time_bounds" in support:
            if ("time_bounds" not in base or "time_bounds" not in support or not
                    np.array_equal(base.time_bounds.sel(time=common), support.time_bounds.sel(time=common))):
                raise ValueError("WRF source time intervals must match before gap recovery")
        support = support.reindex(time=base.time)
    final_dates = np.asarray(task.get("gap_confirmation_times", ()), dtype="datetime64[ns]")
    reserve = task.get("gap_confirmation_reservation")
    if len(final_dates) and ("time" not in base.dims or not np.isin(final_dates, base.time.values).all()):
        raise ValueError("Independent gap confirmation dates do not match the verified source clock")
    development_dates = base.time.values[base.time.values < final_dates.min()] if len(final_dates) else None
    target = (resolve_target_grid([base, support], task["target_grid"])
              if task.get("target_grid") and prepared_alignment is None else base)
    target.attrs.setdefault("crs", base.attrs["crs"])
    original = np.isfinite(base[variable])
    registry = platform_registry()
    def context(*sources):
        return AlgorithmContext(tuple(EcoDataBundle(ds) for ds in sources), variable, "continuous",
                                parameters={"grid_gap_recovery": True},
                                model_constraints={"unit": task["unit"], "nonnegative": bool(task.get("nonnegative"))})
    ran, attempts = [], []
    fixed_held = None
    static_final, spatial_reserve = _static_holdout(scan, task, base, target, variable, prepared_alignment)
    if spatial_reserve:
        reserve = spatial_reserve

    def scoring_mask(field):
        pattern = np.ogrid[tuple(slice(0, size) for size in field.shape)]
        return np.isfinite(field) & ((sum(pattern) + pattern[-1]) % 7 == 0)

    def evaluate(option):
        nonlocal fixed_held
        graph, methods, interpolation = alignment_nodes(option["graph"])
        approved = None
        for ds, key in ((base, "source:0"), (support, "source:1")):
            if not all(ds[a].equals(target[a]) for a in ("lat", "lon")) or ds.attrs["crs"] != target.attrs["crs"]:
                if approved is None:
                    approved = {ALIGN[name] for name in spatial_methods([base, support], variable, target_grid=task.get("target_grid"))
                                if name in ALIGN}
                if methods.get(key) not in approved:
                    raise ValueError(f"Missing or scientifically incompatible WRF alignment for {key}: {sorted(approved)}")
        left = align(base, target, variable, methods.get("source:0"))
        right = align(support, target, variable, methods.get("source:1"))
        mask = base.assign({variable: original.astype(float).assign_attrs(base[variable].attrs)})
        visible = align(mask, target, variable, methods.get("source:0"))[variable] >= 1 - 1e-8
        left = left.assign({variable: left[variable].where(visible)})
        score_left, score_right = left, right
        if development_dates is not None:
            score_left, score_right = (source.sel(time=development_dates) for source in (left, right))
        if static_final is not None:
            score_left = score_left.assign({variable: score_left[variable].where(~static_final)})
        reference = score_left[variable]
        if fixed_held is None:
            held = scoring_mask(reference)
        else:
            held = fixed_held
            if not bool(np.isfinite(reference.where(held)).sum() == held.sum()):
                raise ValueError("Alignment lost points on the already frozen WRF evaluation mask")
        if not bool(held.any()):
            raise ValueError("No genuinely measured primary cells available for common masked scoring")

        def recover(primary, donor):
            interpolation_plugin = GridGapRecovery(interpolation)
            def interpolate(fields):
                data = fields[variable]
                if "time" not in data.dims:
                    return interpolation_plugin.run(context(fields)).data.dataset if int(np.isfinite(data).sum()) >= 4 else fields
                valid = np.isfinite(data).sum(("lat", "lon")) >= 4
                if not bool(valid.any()):
                    return fields
                if bool(valid.all()):
                    return interpolation_plugin.run(context(fields)).data.dataset
                fitted = interpolation_plugin.run(context(fields.sel(time=fields.time[valid]))).data.dataset
                result = fields.copy()
                result[variable].loc[dict(time=fitted.time)] = fitted[variable]
                return result
            baseline = interpolate(primary)
            gap = ~np.isfinite(primary[variable])
            donor_gap = gap & np.isfinite(donor[variable])
            if not bool(donor_gap.any()):
                return baseline, baseline, donor_gap, gap & np.isfinite(baseline[variable])
            # An admitted graph may compute, correct or combine donor values. Its
            # output changes only original gaps with demonstrably available donor input.
            staged, _ = execute_field_graph(graph, registry, context(primary, donor), auto_bridge=False)
            staged_field, _ = xr.align(staged[variable], primary[variable], join="exact")
            contribution = donor_gap & np.isfinite(staged_field)
            if not (len(graph["nodes"]) == 1 and graph["nodes"][0]["algorithm"] == FALLBACK
                    and graph["nodes"][0]["parents"][graph["nodes"][0]["parameters"]["primary_index"]] == "source:0"):
                blank = donor.assign({variable: donor[variable].where(~donor_gap)})
                control, _ = execute_field_graph(graph, registry, context(primary, blank), auto_bridge=False)
                alternative, _ = xr.align(control[variable], primary[variable], join="exact")
                contribution &= ~np.isfinite(alternative) | (staged_field != alternative)
            combined = primary.assign({variable: xr.where(contribution, staged_field, primary[variable]).assign_attrs(
                primary[variable].attrs)})
            filled = interpolate(combined)
            return baseline, filled, contribution, gap & ~contribution & np.isfinite(filled[variable])

        development = score_left.assign({variable: reference.where(~held)})
        one, two, used, interpolated = recover(development, score_right)
        score = paired_scores(reference.values, one[variable].values, two[variable].values, held.values,
                              used.values, interpolated.values)
        fixed_held = held
        ran.append((option, methods, interpolation, left, right, recover, score))
        return dict(status="PASS", scores=score)

    for option in task.get("recommended_graphs", ()):
        try:
            attempts.append(evaluate(option))
        except (EcoDataError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            attempts.append(dict(status="REJECTED", reason=str(exc)))
    if not ran:
        protocol = dict(goal="dual-source grid gap recovery", target_model=model_id, primary="source:0",
                        donor="source:1", target_grid=task.get("target_grid") or
                        {"crs":target.attrs["crs"],
                         "resolution":[float(np.median(np.diff(target[a]))) for a in ("lat","lon")],
                         "lat_cells":target.sizes["lat"], "lon_cells":target.sizes["lon"]},
                        original_primary_missing=int((~original).sum()),
                        source_grids=[dict(crs=ds.attrs["crs"], resolution=[float(np.median(np.diff(ds[a]))) for a in ("lat","lon")],
                                           cells=[ds.sizes[a] for a in ("lat","lon")]) for ds in (base,support)],
                        instruction="Recommend any valid registered donor graph. Use explicit alignment nodes for differing grids. "
                                    "Put any remaining-gap interpolation last; compare against identical primary-only interpolation.")
        profiles = (base, support)
        if static_final is not None:
            hidden = static_final | scoring_mask(base[variable])
            profiles = (base.assign({variable: base[variable].where(~hidden)}), support)
        if development_dates is not None:
            profiles = tuple(source.sel(time=development_dates) for source in profiles)
            protocol["original_primary_missing"] = int((~original.sel(time=development_dates)).sum())
        apply_prepared_recommendation(registry, context(*profiles), dict(task="spatial", wrf_gap_protocol=protocol),
                                      folder/"wrf-gap-recommendation", trial=evaluate)
    if not ran:
        # Exact-grid fallback only; mismatched grids require an explicit justified alignment.
        fallback = dict(graph=dict(nodes=[dict(id="donor", algorithm=FALLBACK, parents=["source:0","source:1"],
                                               parameters={"primary_index":0})], output="donor"))
        attempts.append(dict(evaluate(fallback), origin="registered_exact_grid_fallback"))
    option, methods, interpolation, left, right, recover, score = min(ran, key=lambda row: (
        -row[-1]["dual_coverage"], row[-1]["dual_rmse"] if row[-1]["dual_rmse"] is not None else np.inf))
    baseline, candidate, used, interpolated = recover(left, right)
    improvement = (score["common_cells"] > 0 and score["dual_rmse"] < score["single_rmse"]
                   and score["dual_coverage"] >= score["single_coverage"])
    for data in (baseline, candidate):
        result = ResultQualityGate().validate(left, data, variable=variable, semantic_type="continuous",
                                              nonnegative=bool(task.get("nonnegative")),
                                              expected_output_unit=task["unit"])
        if result["status"] == "BLOCK":
            raise ValueError("WRF gap output failed physical or structural checks")
    gate = None
    recovery_confirmation = None
    if reserve and len(final_dates):
        from ecodata.algorithms.platform_search import BlockedReference, BlockedSearchValidation
        from ecodata.evaluation.blocked_confirmation import apply_recommendation_isolation, review, unavailable

        development, final = (left.sel(time=dates) for dates in (development_dates, final_dates))
        final_held = scoring_mask(final[variable])
        basis = "INDEPENDENT_DAYS_MASKED_PRIMARY_RECOVERY"
        try:
            select_ref = BlockedSearchValidation(development[variable].where(fixed_held).assign_attrs(
                split="search_validation"), variable)
            final_ref = BlockedReference(final[variable].where(final_held).assign_attrs(
                split="independent_validation"), variable)
            single_select, dual_select, _, _ = recover(
                development.assign({variable: development[variable].where(~fixed_held)}),
                right.sel(time=development_dates))
            single_final, dual_final, _, _ = recover(
                final.assign({variable: final[variable].where(~final_held)}), right.sel(time=final_dates))
            recovery_confirmation = review(select_ref(dual_select), select_ref(single_select),
                final_ref(dual_final), final_ref(single_final), quality_pass=True,
                risk_limits=task.get("review_risk_limits"))
            recovery_confirmation["reference_basis"] = basis
            apply_recommendation_isolation(recovery_confirmation, reserve)
        except (ValueError, EcoDataError, KeyError, TypeError, RuntimeError) as exc:
            recovery_confirmation = unavailable(str(exc), basis=basis, axes=["time"])
    evaluation = task.get("static_independent_reference")
    if evaluation is not None and bool(used.any()) and "time" not in left[variable].dims:
        from ecodata.algorithms.platform_search import BlockedReference, BlockedSearchValidation
        from ecodata.evaluation.blocked_confirmation import review, unavailable

        if not isinstance(evaluation, BlockedReference):
            raise ValueError("WRF static gap confirmation requires an explicitly independent blocked reference")
        development_reference = BlockedSearchValidation(left[variable].where(fixed_held).assign_attrs(
            split="search_validation"), variable, axes=["space"])
        try:
            masked = left.assign({variable: left[variable].where(~fixed_held)})
            control, fused, _, _ = recover(masked, right)
            gate = review(development_reference(fused), development_reference(control), evaluation(candidate),
                          evaluation(baseline), quality_pass=True, risk_limits=task.get("review_risk_limits"))
        except ValueError as exc:
            gate = unavailable(str(exc), basis="WRF_STATIC_EXPLICIT_REFERENCE", axes=["space"])
    if static_final is not None and bool(used.any()):
        recovery_confirmation = _review_static(left, right, variable, fixed_held, static_final, recover, task)
        if not improvement or not score["donor_scored_cells"]:
            recovery_confirmation.update(recommended=False, decision="KEEP_BASELINE",
                                         status="NO_STABLE_SELECTION_GAIN")
    accuracy_confirmed = bool(gate and gate["recommended"])
    recovery_confirmed = bool(recovery_confirmation and recovery_confirmation["recommended"])
    confirmed = bool(used.any() and (accuracy_confirmed or recovery_confirmed))
    if accuracy_confirmed:
        reason = "融合结果通过独立实测参考复检"
    elif recovery_confirmed and static_final is not None:
        reason = "融合通过另留空间遮点的恢复复检，独立实测精度待确认"
    elif recovery_confirmed:
        reason = "融合通过预留日期的恢复复检，独立实测精度待确认"
    elif not bool(used.any()):
        reason = "第二源未对原始缺口产生贡献，默认交付主源插值"
    elif gate or recovery_confirmation:
        reason = "融合未通过复检，默认交付主源插值（" + str((gate or recovery_confirmation)["status"]) + "）"
    else:
        reason = (reserve or {}).get("reason") or "复检证据不足，默认交付主源插值"
    evidence = dict(
        delivery_reason=reason, **score, donor_cells=int(used.sum()), interpolated_cells=int(interpolated.sum()),
        original_missing_cells=int((~np.isfinite(left[variable])).sum()), alignment=methods,
        prepared_alignment=prepared_alignment,
        interpolation=interpolation, executed_donor_graph=alignment_nodes(option["graph"])[0],
        donor_status="CONTRIBUTED" if bool(used.any()) else "NO_DONOR_CONTRIBUTION",
        development_improved=improvement, independent_accuracy_confirmed=accuracy_confirmed,
        independent_recovery_confirmed=recovery_confirmed, fused_default=confirmed,
        attempts=attempts, review=gate, recovery_review=recovery_confirmation,
        confirmation_reservation=reserve, default_file="product.nc")
    report = dict(task=task_id, operation="fusion")
    report["wrf_gap_trial" if model_id in {"wrf", "wrf_chem"} else "dual_source_gap_trial"] = evidence
    if progress:
        progress(f"双源补缺对照：第二源实际贡献 {int(used.sum())} 点；已完成同一批遮点试跑。")
    candidate = candidate.assign(ecodata_gap_donor=used.astype("int8"), ecodata_gap_interpolated=interpolated.astype("int8"))
    prefix = "wrf-" if model_id in {"wrf", "wrf_chem"} else ""
    files, artifacts = zip(*(artifact(data, name, variable) for name, data in (
        ("product.nc", candidate if confirmed else baseline),
        (prefix+"single-source-baseline.nc", baseline) if confirmed else (prefix+"two-source-candidate.nc", candidate))))
    return dict(files=list(files), local=dict(artifacts=list(artifacts), native_ready=False,
                reason=reason),
                original_report=[report], search=None, target_format="NetCDF",
                source_formats=[scan["rows"][i]["format"] for i,_ in task["fields"]])
