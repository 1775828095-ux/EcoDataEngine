"""Common masked comparison of a primary-only fill and a dual-source fill."""
import numpy as np
import pandas as pd

MODEL_IDS = {"swat_plus", "wrf", "wrf_chem", "cmaq", "camx", "calpuff"}
FALLBACK = "fusion.series_missing_fallback"


def paired_scores(reference, single, dual, held, contribution, interpolation):
    truth, a, b = (np.asarray(field)[held] for field in (reference, single, dual))
    n = len(truth)
    common = np.isfinite(a) & np.isfinite(b) & np.isfinite(truth)
    count = int(common.sum())
    def rmse(values):
        return float(np.sqrt(np.mean((values[common] - truth[common]) ** 2))) if count else None
    single_rmse, dual_rmse = rmse(a), rmse(b)
    return dict(held_cells=n, common_cells=count,
                single_coverage=float(np.isfinite(a).sum()/n) if n else None,
                dual_coverage=float(np.isfinite(b).sum()/n) if n else None,
                single_rmse=single_rmse, dual_rmse=dual_rmse,
                common_rmse_change=dual_rmse-single_rmse if count else None,
                donor_scored_cells=int((held & contribution).sum()),
                interpolated_scored_cells=int((held & interpolation).sum()))


def donor_graph(task):
    for item in task.get("recommended_graphs", ()):
        graph = item.get("graph")
        if graph is None:
            continue
        if any(node["algorithm"] == FALLBACK for node in graph["nodes"]):
            return graph
        # Other recommendations may supply a trained or transformed donor;
        # downstream execution still validates the actual input ports.
        return graph
    return None


def compare_series(primary, donor, *, variable, unit, graph=None, station=False, regime="instantaneous",
                   scored_index=None):
    """Align exact declared series keys; establish one mask before either route runs."""
    import xarray as xr

    from ecodata.algorithms.contracts import AlgorithmContext
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.algorithms.registered_graph import execute_field_graph
    from ecodata.core.schemas import EcoDataBundle

    if primary.index.has_duplicates or donor.index.has_duplicates:
        raise ValueError("Dual-source gap comparison requires unique station/time keys")
    rows = pd.concat([primary.rename("primary"), donor.reindex(primary.index).rename("donor")], axis=1).sort_index()
    if rows.index.has_duplicates:
        raise ValueError("Dual-source gap comparison requires unique station/time keys")
    rows = rows.where(np.isfinite(rows))
    output, reports, rejections = [], [], []
    for key, group in rows.groupby(level=0, sort=False):
        a, b = group.primary, group.donor
        clock = pd.DatetimeIndex(a.index.get_level_values(1))
        if clock.has_duplicates or clock.hasnans:
            raise ValueError("Gap filling requires unique verified dates per entity")
        permitted = np.ones(len(a), dtype=bool) if scored_index is None else a.index.isin(scored_index)
        observed = np.flatnonzero(a.notna() & permitted)
        start = len(observed)//2 if station and graph is not None else 0
        held = np.zeros(len(a), bool)
        held[observed[start+1::4]] = True
        attrs = dict(units=unit, physical_variable=variable, data_kind="continuous",
                     temporal_semantics=regime, spatial_semantics="point")

        def interpolate(values):
            return pd.Series(values, index=clock).interpolate(method="time", limit_area="inside").to_numpy()

        def fill(values):
            gap = ~np.isfinite(values)
            donor_values = b.to_numpy()
            possible = gap & np.isfinite(donor_values)
            baseline = interpolate(values)
            prediction = donor_values
            if graph is not None and possible.any():
                def process(auxiliary):
                    refs = {parent for node in graph["nodes"] for parent in node["parents"] if parent.startswith("source:")}
                    if station and refs == {"source:0"}:
                        from ecodata.algorithms.paired_station_search import predict_partition

                        positions = np.flatnonzero(possible)
                        first = positions[0]
                        pairs = pd.DataFrame(dict(station=str(key), grid_time=clock[:first],
                                                  background=auxiliary[:first], observed=values[:first])).dropna()
                        from ecodata.algorithms.station_partition import station_training_minimum

                        if len(pairs) < station_training_minimum(dict(recommended_graphs=[dict(graph=graph)]),
                                                                pairs.grid_time):
                            raise ValueError("Not enough preceding paired station records to fit the recommended donor graph")
                        query = pd.DataFrame(dict(station=str(key),grid_time=clock[positions],
                                                  background=auxiliary[positions])).dropna()
                        if query.empty:
                            return np.full(len(clock), np.nan)
                        estimates = predict_partition(graph,pairs,query,variable,unit,temporal_semantics=regime)
                        return estimates.droplevel("station").reindex(clock).to_numpy()
                    def field(data):
                        return EcoDataBundle(xr.Dataset({variable: ("time", data, attrs)}, coords=dict(time=clock)))
                    ctx = AlgorithmContext((field(values), field(auxiliary)), variable, "continuous",
                                            model_constraints=dict(unit=unit))
                    result,_ = execute_field_graph(graph, platform_registry(), ctx, auto_bridge=False)
                    return result[variable].sel(time=clock).values
                prediction = process(donor_values)
                direct = (len(graph["nodes"]) == 1 and graph["nodes"][0]["algorithm"] == FALLBACK
                          and graph["nodes"][0]["parents"][graph["nodes"][0]["parameters"]["primary_index"]] == "source:0")
                if not direct:
                    without = process(np.where(possible,np.nan,donor_values))
                    possible &= ~np.isfinite(without) | (prediction != without)
            used = possible & np.isfinite(prediction)
            mixed = interpolate(np.where(used, prediction, values))
            later = gap & ~used & np.isfinite(mixed)
            return baseline, mixed, used, later

        probe = a.to_numpy(copy=True)
        probe[held] = np.nan
        try:
            trial = fill(probe)
            one, two, used, later = fill(a.to_numpy())
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            if graph is None:
                raise
            rejections.append(dict(station=str(key), reason=str(exc)))
            # Deliver only the comparable single-source control for this rejected graph.
            base = interpolate(probe)
            trial = (base, base, np.zeros(len(a), bool), ~np.isfinite(probe) & np.isfinite(base))
            one = two = interpolate(a.to_numpy())
            used, later = np.zeros(len(a), bool), a.isna().to_numpy() & np.isfinite(one)
        reports.append(paired_scores(a.values, *trial[:2], held, *trial[2:]))
        output.append(pd.DataFrame(dict(baseline=one, candidate=two, donor=used, interpolated=later),
                                   index=group.index))
    if not output:
        raise ValueError("No verified station/time pairs available for a dual-source gap trial")
    evidence = summarize(reports, output)
    evidence["rejected_graphs"] = rejections
    return pd.concat(output), evidence


def summarize(reports, outputs):
    held = sum(r["held_cells"] for r in reports)
    common = sum(r["common_cells"] for r in reports)
    def fraction(key):
        return sum(r[key]*r["held_cells"] for r in reports if r["held_cells"]) / held if held else None
    def error(key):
        return float(np.sqrt(sum(r[key]**2*r["common_cells"] for r in reports if r["common_cells"])/common)) if common else None
    one, two = error("single_rmse"), error("dual_rmse")
    donor = int(sum(frame.donor.sum() for frame in outputs))
    return dict(held_cells=held,common_cells=common,single_coverage=fraction("single_coverage"),
                dual_coverage=fraction("dual_coverage"),single_rmse=one,dual_rmse=two,
                common_rmse_change=two-one if common else None,donor_cells=donor,
                interpolated_cells=int(sum(frame.interpolated.sum() for frame in outputs)),
                donor_status="CONTRIBUTED" if donor else "NO_DONOR_CONTRIBUTION",
                independent_accuracy_confirmed=False,default_file="product.parquet")


def combine_series_reports(reports, outputs):
    evidence = summarize(reports, outputs)
    evidence["rejected_graphs"] = [item for report in reports for item in report["rejected_graphs"]][:64]
    return evidence


def rename_station_artifacts(station, rename):
    """Update archive references only, preserving the original execution paths."""
    if not isinstance(station, dict):
        return station
    updated = {}
    delivery = station.get("group_delivery")
    if isinstance(delivery, dict) and isinstance(delivery.get("default_file"), str) and delivery["default_file"]:
        updated["group_delivery"] = dict(delivery, default_file=rename(delivery["default_file"]))
    trial = station.get("group_trial_artifact")
    if isinstance(trial, str) and trial:
        updated["group_trial_artifact"] = rename(trial)
    return dict(station, **updated) if updated else station


def prefix_delivery_files(files, prefix):
    """Keep station summaries in sync with the delivered names, including converted products."""
    import json
    import re

    if not prefix:
        yield from files
        return
    if not isinstance(files, (list, tuple)):
        files = list(files)
    # All paired station outputs start as NetCDF. Resolve them against
    # actual filenames so skipped conversions still reference the .nc.
    names = {name.rsplit(".", 1)[0] + ".nc": prefix + name for name, _ in files
             if re.fullmatch(r"(?:search-\d+-)?station-\d+-(?:product|group-trial)\.[^.]+", name)}

    def rename(name):
        return names.get(name, name)

    for name, raw in files:
        # Only these two generated summaries carry archive references.
        # Frozen evidence, graph definitions and signed receipts stay byte-identical.
        if names and re.fullmatch(r"(?:search-\d+-)?paired-mutation-summary\.json", name):
            if b'"group_delivery"' in raw or b'"group_trial_artifact"' in raw:
                record = json.loads(raw)
                record["stations"] = [rename_station_artifacts(s, rename) for s in record["stations"]]
                raw = json.dumps(record, ensure_ascii=False, indent=2).encode()
        elif names and re.fullmatch(r"(?:search-\d+-)?station-\d+-group-review\.json", name):
            if b'"trial_artifact"' in raw:
                record = json.loads(raw)
                trial = record.get("trial_artifact")
                if trial in names:
                    record["trial_artifact"] = rename(trial)
                    raw = json.dumps(record, ensure_ascii=False).encode()
        yield prefix + name, raw


def rename_default_file(reports, rename):
    updated = []
    for report in reports:
        if isinstance(report, dict):
            if "mutation_search" in report:
                report = dict(report, mutation_search=rename_station_artifacts(report["mutation_search"], rename))
            # Grid comparisons and default outputs follow the same format
            # conversion and per-task filename prefixes as gap products.
            names = {key: rename(report[key]) for key in ("default_product", "group_product")
                     if isinstance(report.get(key), str) and report[key]}
            if names:
                report = dict(report, **names)
            for key in ("dual_source_gap_trial", "wrf_gap_trial"):
                if key in report:
                    evidence = report[key]
                    report = dict(report, **{key: dict(evidence, default_file=rename(evidence["default_file"]))})
        updated.append(report)
    return updated


def series_result(files_by_group, report, *, task_id, variable, unit, formats):
    from ecodata.io.structures import export_structure, table_dataset

    artifacts, files = [], []
    frame = pd.concat(files_by_group).sort_index()
    if frame.index.has_duplicates:
        raise ValueError("Repeated native station/time keys across dual-source gap batches")
    for column, name in (("baseline", "product.parquet"), ("candidate", "two-source-candidate.parquet")):
        extra = [name for name in ("longitude","latitude","matched_grid_time","qc_flag")
                 if name in frame.columns]
        data = frame[[column, "donor", "interpolated", *extra]].rename(columns={column:variable}).reset_index()
        if column == "baseline":
            data = data.drop(columns=["donor","interpolated"])
        ds = table_dataset(data)
        ds[variable].attrs["units"] = unit
        raw, _, _ = export_structure(ds, "Parquet")
        files.append((name,raw))
        artifacts.append(dict(name=name,dimensions=dict(ds.sizes),fields=list(ds.data_vars)))
    return dict(files=files,source_formats=formats,target_format="Parquet",search=None,
                original_report=[dict(task=task_id,operation="fusion",dual_source_gap_trial=report)],
                local=dict(artifacts=artifacts,native_ready=False,
                           reason="双源补缺候选完成同批遮点试跑，独立精度待确认"))
