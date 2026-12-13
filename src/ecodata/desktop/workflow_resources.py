"""Resolve scientific resource ports for a task-scoped registered field graph."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms.resource_preparation import _clock, _entity, _prior_series
from ecodata.algorithms.task_resources import required_resources
from ecodata.algorithms.uploaded_resources import configured_directories, directory_resources

# Explicit ports map distinct physical roles onto the existing terrain adapters.
_TERRAIN_PORTS = {
    "source_elevation": ("surface_altitude", "m", "elevation_reference"),
    "target_elevation": ("surface_altitude", "m", "elevation"),
    "reference_air_temperature": ("air_temperature", "K", "temperature_reference"),
    "target_air_temperature": ("air_temperature", "K", "temperature"),
}
WORKFLOW_RESOURCE_ROLES = ("target_grid", "raster_idw_target_grid", "raster_bilinear_target_grid", "raster_nearest_target_grid", "cubic_target_grid", "raster_cubic_target_grid", "centre_intermediate_target_grid", "target_time", "sample_points", "observations", "auxiliary", "coarse_reference",
                           "training_reference", "historical_simulation", "historical_secondary_station_simulation", "primary_weighted_eqm_earlier_other_model", "historical_station_observations", "fallback_donor_history",
                           "ordinary_independent_background_observations",
                           "ordinary_residual_target_grid", "station_area_calibration_model", "station_area_calibration_reference", "fitted_state", "modeled_fallback_primary", "native_affine_fallback_donor",
                           "output_uncertainty", "station_series_target", "calibration_observations", "gp_independent_station_observations",
                           "edk_independent_station_observations", "rf_background_independent_station_observations", *_TERRAIN_PORTS)
_PROTECTED = {"test", "final_test", "holdout", "heldout", "formal", "validation", "independent_validation"}
_PRIOR = {"training_reference", "historical_simulation", "fitted_state"}
_MEASURED = {"measured", "observation", "observations", "station_observations"}
_CATALOGUE_KEYS = ("resource_catalog_directory", "historical_resource_directory", "previous_product_directory")


def protected_metadata(attrs):
    return (str(attrs.get("split", "")).casefold() in _PROTECTED
            or any(str(attrs.get(key, "")).casefold() in _PROTECTED | {"reference", "truth", "validation_reference"}
                   for key in ("role", "source_role"))
            or str(attrs.get("protected", "")).casefold() in {"true", "1"})


def reject_protected(dataset):
    if any(protected_metadata(attrs) for attrs in (dataset.attrs, *(field.attrs for field in dataset.data_vars.values()))):
        raise ValueError("Resource is reserved for independent evaluation")


def retained_rows(labels):
    # Use a positive list whenever the source declares a per-record partition.
    labels = np.asarray(labels).astype(str)
    return np.isin(np.char.lower(np.char.strip(labels)), ["train", "training", "development", "application"])


def terrain_ports(spec):
    slots = set(getattr(spec, "auxiliary_inputs", ()))
    if {"source.elevation_coarse", "target_grid.elevation"} <= slots:
        return {"source_elevation", "target_elevation"}
    if {port[2] for port in _TERRAIN_PORTS.values()} <= slots:
        return set(_TERRAIN_PORTS)
    return set()


def _terrain_field(role, dataset, receipt, primary, *, target_dem, full):
    """Select exact source coordinates, or keep the target DEM's own checked grid."""
    from pyproj import CRS

    name = receipt["variable_name"]
    data = dataset[name]
    physical, unit, _ = _TERRAIN_PORTS[role]
    declared = data.attrs.get("workflow_resource_role") or dataset.attrs.get("ecodata_resource_role")
    if declared and declared != role:
        raise ValueError(f"{role} conflicts with declared resource role {declared}")
    if data.attrs.get("standard_name", data.attrs.get("physical_variable")) != physical or data.attrs.get("units") != unit:
        raise ValueError(f"{role} requires a confirmed {physical} field in {unit}")
    crs = dataset.attrs.get("crs")
    if not crs or not primary.attrs.get("crs") or not CRS.from_user_input(crs).is_geographic or (
            CRS.from_user_input(crs) != CRS.from_user_input(primary.attrs["crs"])):
        raise ValueError(f"{role} requires the same declared geographic CRS as the source")
    expected = {"lat", "lon"} if physical == "surface_altitude" else set(primary.dims)
    if set(data.dims) != expected or not {"lat", "lon"} <= expected or not expected <= {"lat", "lon", "time"}:
        raise ValueError(f"{role} requires dimensions {sorted(expected)}; got {data.dims}")
    for dim in data.dims:
        if dim not in data.indexes or not data.indexes[dim].is_unique or data[dim].dims != (dim,):
            raise ValueError(f"{role} requires unique, explicit {dim} coordinates")
    if target_dem:
        for dim in ("lat", "lon"):
            if not (data.indexes[dim].is_monotonic_increasing or data.indexes[dim].is_monotonic_decreasing):
                raise ValueError(f"{role} requires a monotonic {dim} grid")
            if not full:
                coord = data[dim]
                data = data.isel({dim: np.flatnonzero((coord >= primary[dim].min()) & (coord <= primary[dim].max()))})
            if data.sizes[dim] < 2 or data[dim].min() < primary[dim].min() or data[dim].max() > primary[dim].max():
                raise ValueError(f"Target elevation lies outside source {dim} coverage or has too few coordinates")
    else:
        for dim in data.dims:
            if dim not in primary.indexes or not primary.indexes[dim].isin(data.indexes[dim]).all():
                raise ValueError(f"{role} does not cover exact source coordinates on {dim}")
        data = data.sel({dim: primary[dim] for dim in data.dims})
    if not full and data.size > 2_000_000:
        raise ValueError(f"{role} exceeds the bounded trial footprint")
    if data.dtype.kind not in "fiu" or not np.isfinite(data.values).all() or (unit == "K" and (data <= 0).any()):
        raise ValueError(f"{role} contains invalid {physical} values")
    return data.transpose(*[d for d in ("time", "lat", "lon") if d in data.dims])


def _attach_terrain(context, resources, graph, registry, *, full):
    if not resources:
        return context
    required = needed_resources(graph, registry) & _TERRAIN_PORTS.keys()
    if set(resources) != required:
        raise ValueError(f"Terrain resources missing {sorted(required - resources.keys())}; unexpected {sorted(resources.keys() - required)}")
    applications = [bundle for bundle in context.sources if context.variable in bundle.dataset]
    if len(applications) != 1:
        raise ValueError("Terrain resources require an unambiguous application field")
    bundle, = applications
    primary = bundle.dataset[context.variable]
    # Compare file-level CRS as well as exact field coordinates.
    primary = primary.assign_attrs(crs=bundle.dataset.attrs.get("crs"))
    pressure = "reference_air_temperature" in required
    fields, receipts = {}, dict(context.parameters.get("resource_preparation", {}))
    ids = [receipt["field_id"] for _, receipt in resources.values()]
    if len(set(ids)) != len(ids):
        raise ValueError("Reference and target terrain fields require distinct checked field IDs")
    for role, (ds, receipt) in resources.items():
        reject_protected(ds)
        if (ds.attrs.get("ecodata_resource_for") not in (None, bundle.dataset.attrs.get("source_id"))
                or ds.attrs.get("ecodata_resource_variable") not in (None, context.variable)):
            raise ValueError(f"{role} belongs to a different application source or variable")
        if role.endswith("air_temperature") and ds.attrs.get("time_basis") and bundle.dataset.attrs.get("time_basis"):
            if ds.attrs["time_basis"] != bundle.dataset.attrs["time_basis"]:
                raise ValueError(f"{role} declares a different time basis from surface pressure")
        field = _terrain_field(role, ds, receipt, primary, target_dem=not pressure and role == "target_elevation", full=full)
        fields[role] = field
        receipts[role] = dict(receipt, dimensions=dict(field.sizes), units=field.attrs["units"],
                              source=field.attrs.get("source") or ds.attrs.get("source"), checked_geometry=True)
    datums = {str(field.attrs["vertical_datum"]).strip().casefold() for role, field in fields.items()
              if role.endswith("_elevation") and field.attrs.get("vertical_datum")}
    if len(datums) > 1:
        raise ValueError("Reference and target elevations declare different vertical datums")
    for role in ("source_elevation", "target_elevation"):
        receipts[role]["vertical_datum"] = fields[role].attrs.get("vertical_datum") or "undeclared"
    params = dict(context.parameters, resource_preparation=receipts)
    if pressure:
        aux = xr.Dataset({_TERRAIN_PORTS[role][2]: field for role, field in fields.items()}, attrs={"crs": primary.attrs["crs"]})
        return replace(context, parameters=params, auxiliaries=(aux, *context.auxiliaries))
    target = fields["target_elevation"].to_dataset(name="elevation").assign_attrs(crs=primary.attrs["crs"])
    if "target_grid" in params:
        for dim in ("lat", "lon"):
            prior = params["target_grid"]
            if dim not in prior.indexes or not target.indexes[dim].equals(prior.indexes[dim]):
                raise ValueError("Explicit target grid conflicts with the bound target elevation")
    params["target_grid"] = target
    source = bundle.dataset.assign(elevation_coarse=fields["source_elevation"])
    bundles = tuple(replace(item, dataset=source) if item is bundle else item for item in context.sources)
    return replace(context, sources=bundles, parameters=params, target_lat=tuple(target.lat.values),
                   target_lon=tuple(target.lon.values), auxiliaries=(*context.auxiliaries, source[["elevation_coarse"]]))


def needed_resources(graph, registry):
    wanted = set()
    if registry is None:
        return wanted
    for node in graph["nodes"]:
        spec = registry.get(node["algorithm"]).spec
        required = required_resources(spec)
        if spec.requires_observations or "observations" in required:
            wanted.add("observations")
        if slots := terrain_ports(spec):
            wanted.update(slots)
        elif spec.requires_auxiliary or "auxiliaries" in required:
            wanted.add("auxiliary")
        if required & {"degradation_operator", "coarse_reference"}:
            wanted.add("coarse_reference")
        if spec.input_contract.get("training_resource_profile") == "prior_labeled_grid_cells":
            wanted.add("training_reference")
        if required & {"fitted_state", "entity_history"} or spec.requires_training and not spec.requires_observations:
            from ecodata.algorithms.prior_graph_replay import BIAS_ALGORITHMS, OPT_IN

            from ecodata.algorithms.spike_ratio_replay import public_prefix as native_spike_ratio_prefix

            if ((node["algorithm"] in BIAS_ALGORITHMS and node.get("parameters", {}).get(OPT_IN) is True)
                    or native_spike_ratio_prefix(graph,node)):
                wanted.update({"training_reference", "historical_simulation"})
            else:
                wanted.update(_PRIOR)
    return wanted


def _catalogue(scan, primary, variable, missing, stack, *, grid_history=None):
    found = {}
    source_id = primary.attrs.get("source_id")
    if not missing or not source_id:
        return found
    directories = {key: scan[key] for key in _CATALOGUE_KEYS if scan.get(key)}
    for folder, method in configured_directories(directories):
        grouped = {}
        for candidate in directory_resources(folder, source_id, variable):
            role = "fitted_state" if candidate.role == "state" else candidate.role
            if role not in missing or role in found:
                continue
            if method == "previous_product_catalogue" and role in {"observations", "training_reference", "coarse_reference"}:
                continue
            grouped.setdefault(role, []).append(candidate)
        for role, matches in grouped.items():
            if role == "training_reference" and grid_history is not None:
                grid_history.extend((match.upload.path, dict(match.receipt, method=method, status="BOUND"))
                                    for match in matches)
                continue
            if len(matches) != 1:
                raise ValueError(f"Multiple {role} resources match {source_id}/{variable}; bind a task field explicitly")
            match, = matches
            ds = stack.enter_context(xr.open_dataset(match.upload.path))
            found[role] = (ds, dict(match.receipt, method=method, status="BOUND"))
    return found


def _observations(ds, source, variable, *, single_epoch):
    from ecodata.io.structures import table_dataset, table_frame
    from ecodata.algorithms.platform_search import _observation_dataset

    table = table_frame(_observation_dataset(ds, "value"))
    if "split" not in table or not {"value", "unit", "variable"} <= set(table):
        raise ValueError("Observations require value, variable, unit and explicit split=train rows")
    table = table.loc[table.split.eq("train")].copy()
    if table.empty:
        raise ValueError("No retained training observation")
    if "source_role" in table and not table.source_role.str.casefold().isin(_MEASURED).all():
        raise ValueError("Observation rows include a source with non-measured provenance")
    physical = source[variable].attrs.get("physical_variable")
    if not table.variable.isin({physical, variable} - {None}).all():
        raise ValueError("Observation variable conflicts with application field")
    if "time" in table:
        clock = pd.to_datetime(table.time, errors="raise", utc=True)
        if "time" in source.coords:
            current = pd.to_datetime(np.atleast_1d(source.time.values), utc=True)
            table = table.loc[clock.isin(current)].copy()
            if table.empty:
                raise ValueError("Observation times do not overlap the actual source")
            if single_epoch and table.time.nunique() > 1:
                raise ValueError("Geometry-only station interpolation requires one matched time slice per call")
        elif clock.nunique() > 1:
            raise ValueError("Multiple observation times require a dated application field")
    if not np.isfinite(pd.to_numeric(table.value, errors="raise")).any():
        raise ValueError("No finite measured observation on the retained support")
    crs = ds.attrs.get("crs")
    if not crs and "crs" in table and table.crs.nunique(dropna=False) == 1:
        crs = table.crs.iloc[0]
    if {"latitude", "longitude"} <= set(table) and not crs:
        raise ValueError("Observation coordinates require a declared CRS")
    result = table_dataset(table, crs=crs or "")
    for key in ("time_basis", "timezone", "temporal_semantics", "source_role", "ecodata_resource_provenance",
                "vertical_unit", "vertical_datum"):
        candidates = {str(attrs[key]) for attrs in (ds.attrs, ds["time"].attrs if "time" in ds else {})
                      if attrs.get(key)}
        if len(candidates) == 1:
            result.attrs[key] = candidates.pop()
    if "z" in ds and "z" in result:
        result.z.attrs.update({key: ds.z.attrs[key] for key in ("units", "vertical_datum") if key in ds.z.attrs})
    return result


def _check_prior(role, ds, primary, variable, cutoff):
    if cutoff is None:
        raise ValueError("Cannot establish the start of the original application period")
    if role == "fitted_state":
        if (not primary.attrs.get("source_id") or ds.attrs.get("calibration_source_id") != primary.attrs["source_id"]
                or not _entity(primary) or str(_entity(primary)) != str(ds.attrs.get("retained_entity_id") or _entity(ds))
                or not ds.attrs.get("unit") or ds.attrs["unit"] != primary[variable].attrs.get("units")):
            raise ValueError("Fitted state needs a matching calibration source, entity and unit")
        end = pd.to_datetime(ds.attrs.get("training_end"), errors="coerce")
        if ds.attrs.get("split") != "train" or pd.isna(end) or end >= cutoff:
            raise ValueError("Fitted state requires a declared earlier training period and split=train")
        return
    clock = _clock(ds[variable])
    if clock[-1] >= cutoff or ("time_bounds" in ds and pd.Timestamp(ds.time_bounds.max().item()) > cutoff):
        raise ValueError("Retained history overlaps the original application period")
    if ds.attrs.get("training_end") is not None and not clock[-1] <= pd.Timestamp(ds.attrs["training_end"]) < cutoff:
        raise ValueError("Declared training end conflicts with the actual application or history")
    _prior_series(ds, primary, variable, simulation=role == "historical_simulation")


def assemble_grid_training(primary, variable, history, covariates, cutoff):
    """Assemble exact cell/time pairs from explicitly retained grid targets and covariates."""
    from pyproj import CRS
    from pyproj.exceptions import CRSError

    if cutoff is None:
        raise ValueError("Cannot establish the original application start for grid training")
    if "training_target" in covariates:
        raise ValueError("Conflicting bundled and separate grid training targets")
    target = history[variable]
    source = primary[variable]
    labels = {value for value in (history.attrs.get("split"), target.attrs.get("split")) if value is not None}
    if labels != {"train"}:
        raise ValueError("Grid training targets must explicitly declare split=train")
    origin = history.attrs.get("ecodata_resource_provenance") or history.attrs.get("source_role")
    if str(origin).casefold() not in _MEASURED:
        raise ValueError("Grid training targets require measured provenance")
    dims = ("time", "lat", "lon")
    if target.dims != dims or source.dims != dims or not all(d in covariates.coords for d in dims):
        raise ValueError("Grid training targets, covariates and application require time/lat/lon axes")
    for key in ("units", "physical_variable", "temporal_semantics", "spatial_semantics"):
        if not source.attrs.get(key) or target.attrs.get(key) != source.attrs[key]:
            raise ValueError(f"Grid training target/application {key} differs or is unknown")
    for key in ("physical_definition", "time_basis"):
        declared = (target.attrs.get(key, history.attrs.get(key)), source.attrs.get(key, primary.attrs.get(key)))
        if any(value is not None for value in declared) and declared[0] != declared[1]:
            raise ValueError(f"Grid training target/application {key} differs")
    try:
        grids = [CRS.from_user_input(ds.attrs.get("crs", "")) for ds in (primary, history, covariates)]
    except CRSError as exc:
        raise ValueError("Grid training inputs require declared valid CRS") from exc
    if any(not grid.equals(grids[0]) for grid in grids[1:]) or any(
            not target[axis].equals(source[axis]) or not covariates[axis].equals(source[axis])
            for axis in ("lat", "lon")):
        raise ValueError("Grid training inputs have different grid coordinates or CRS")
    prior = _clock(target)
    active = _clock(source)
    covariate_times = _clock(covariates.time)
    if prior[-1] >= cutoff:
        raise ValueError("Grid training targets overlap the original application period")
    end = pd.to_datetime(history.attrs.get("training_end", prior[-1]), errors="coerce")
    if pd.isna(end) or not prior[-1] <= end < cutoff:
        raise ValueError("Grid training end conflicts with the retained target dates")
    if not active.isin(covariate_times).all():
        raise ValueError("Covariates do not cover every application timestamp")
    common = prior.intersection(covariate_times)
    if common.empty:
        raise ValueError("No exact historical timestamps pair grid training targets and covariates")
    # For interval-valued data, a matching timestamp alone is insufficient.
    # Compare declared bounds wherever the history and feature file provide them.
    history_bounds = history.time.attrs.get("bounds") or ("time_bounds" if "time_bounds" in history else None)
    auxiliary_bounds = covariates.time.attrs.get("bounds") or ("time_bounds" if "time_bounds" in covariates else None)
    if history_bounds or auxiliary_bounds:
        if (history_bounds not in history or auxiliary_bounds not in covariates
                or not np.array_equal(history[history_bounds].sel(time=common).values,
                                      covariates[auxiliary_bounds].sel(time=common).values)
                or np.any(history[history_bounds].sel(time=common).values > cutoff.to_datetime64())):
            raise ValueError("Grid training covariate and target interval bounds differ, exceed the cutoff or are missing")
    merged = covariates.assign(training_target=target.sel(time=common).reindex(time=covariates.time))
    merged.training_target.attrs = dict(target.attrs, split="train")
    merged = merged.assign_attrs(training_end=end.isoformat())
    return merged, dict(status="ASSEMBLED", method="exact_grid_time_training_pairs",
                        matched_historical_times=len(common), unmatched_historical_times=len(prior) - len(common),
                        application_times=len(active), training_end=end.isoformat())


def supplement_grid_training(primary, variable, histories, auxiliary, cutoff, features, *, full):
    """Use additional declared prior files only while the graph lacks usable fitting rows."""
    from ecodata.algorithms.raster_gap_prediction import MIN_PRIOR_GRID_CELLS, prior_grid_training_rows
    from xarray import MergeError

    combined = None
    receipts, excluded = [], []
    suitable = 0
    historical_times = set()
    latest = None
    total_size = sum(field.size for field in auxiliary.data_vars.values())
    for history, receipt in histories:
        total_size += sum(field.size for field in history.data_vars.values())
        if not full and total_size > 2_000_000:
            excluded.append(dict(file=receipt.get("file"), reason="grid_training_trial_sample_limit"))
            break
        try:
            reject_protected(history)
            if (history.attrs.get("ecodata_resource_role") not in (None, "training_reference")
                    or history.attrs.get("ecodata_resource_for") not in (None, primary.attrs.get("source_id"))
                    or history.attrs.get("ecodata_resource_variable") not in (None, variable)):
                raise ValueError("Grid training history is declared for a different source, role or variable")
            assembled, evidence = assemble_grid_training(primary, variable, history, auxiliary, cutoff)
        except (ValueError, KeyError, TypeError) as exc:
            if receipt.get("method") in {"task_field", "declared_task_field"}:
                raise
            excluded.append(dict(file=receipt.get("file"), reason=str(exc)))
            continue
        part = assembled[["training_target"]]
        try:
            combined = part if combined is None else xr.merge([combined, part], compat="no_conflicts", join="exact")
        except MergeError as exc:
            raise ValueError("Conflicting historical grid labels for the same cell and timestamp") from exc
        historical_times.update(_clock(history[variable]).intersection(_clock(auxiliary.time)))
        end = pd.Timestamp(evidence["training_end"])
        latest = end if latest is None else max(latest, end)
        receipts.append(receipt)
        merged = auxiliary.assign(training_target=combined.training_target).assign_attrs(training_end=latest.isoformat())
        reports = [prior_grid_training_rows(merged, names, latest)[2] for names in features]
        suitable = min(int(valid.sum()) for valid in reports)
        if suitable >= MIN_PRIOR_GRID_CELLS:
            break
    if suitable < MIN_PRIOR_GRID_CELLS:
        reasons = "; ".join(item["reason"] for item in excluded[:4])
        raise ValueError(f"At least twenty prior labelled grid cells required; found {suitable} usable pairs "
                         f"after checking the declared history{': ' + reasons if reasons else ''}")
    return merged, dict(status="ASSEMBLED", method="exact_grid_time_training_pairs",
                        matched_historical_times=len(historical_times), application_times=primary.sizes["time"],
                        training_end=latest.isoformat(), usable_pairs=suitable,
                        history_files=receipts, excluded_history=excluded)



def _is_direct_daily_ratio_reconstruction(graph):
    """Only the reviewed direct station ratio -> linear gap recovery workflow."""
    nodes = {node["id"]: node for node in graph["nodes"]}
    last = nodes.get(graph.get("output"), {})
    parents = last.get("parents", ())
    if len(nodes) != 2 or last.get("algorithm") != "reconstruction.daily_linear" or len(parents) != 1:
        return False
    first = nodes.get(parents[0], {})
    return first.get("algorithm") == "bias.prior_series_ratio" and first.get("parents") == ["source:0"]


def _direct_hourly_ratio_method(graph):
    """Exact reviewed station combinations; never infer from file name."""
    nodes = {node["id"]: node for node in graph["nodes"]}
    last = nodes.get(graph.get("output"), {})
    parents = last.get("parents", ())
    if len(parents) != 1:
        return None
    first = nodes.get(parents[0], {})
    if len(nodes) == 3 and last.get("algorithm") == "baseline.temporal_calendar_knn":
        # The trial can insert this exact verified station view; accept its
        # frozen shape too rather than discarding the same earlier ratio.
        bridge_parents = first.get("parents", ())
        if (first.get("algorithm") != "bridge.station_series"
                or first.get("parameters") != {"series_kind": "hourly"}
                or len(bridge_parents) != 1):
            return None
        first = nodes.get(bridge_parents[0], {})
        if first.get("algorithm") != "bias.prior_series_ratio":
            return None
    elif len(nodes) != 2:
        return None
    if first.get("parents") != ["source:0"]:
        return None
    algorithm = first.get("algorithm")
    downstream = last.get("algorithm")
    if algorithm == "bias.prior_series_ratio" and downstream in {
            "baseline.temporal_nearest", "baseline.temporal_linear", "baseline.temporal_ffill",
            "baseline.temporal_calendar_knn"}:
        return "ratio"
    if algorithm == "bias.prior_series_monthly_ratio" and downstream == "baseline.temporal_nearest":
        return "monthly_ratio"
    return None


def _fit_direct_daily_ratio(primary, history, reference, variable, cutoff):
    """Fit one untransformed ratio from independent earlier real station days."""
    return _fit_direct_station_ratio(primary, history, reference, variable, cutoff)


def _fit_direct_station_ratio(primary, history, reference, variable, cutoff, *, hourly_method=None):
    """Check raw same-cadence station support, then fit only the requested prior."""
    from ecodata.algorithms.prior_graph_replay import _same_support, validate_replay_binding
    from ecodata.algorithms.station_series import _intervals, _regular_times, _same_station, _station_location
    from ecodata.core.exceptions import SchemaError

    hourly = hourly_method is not None
    cadence = "hourly" if hourly else "daily"
    width = np.timedelta64(1, "h" if hourly else "D")
    unit = "mm" if hourly else "mm/day"
    try:
        validate_replay_binding("historical_simulation", history, primary, variable, cutoff)
        validate_replay_binding("training_reference", reference, primary, variable, cutoff)
        _same_support(history, reference, variable)
        actual_station = _station_location(primary, variable)
        _same_station(_station_location(history, variable), actual_station)
        _same_station(_station_location(reference, variable, measured=True), actual_station)
        modeled = {"model_estimate", "forecast", "simulation"}
        for ds in (primary, history):
            roles = {str(attrs[key]).strip().casefold() for attrs in (ds.attrs, ds[variable].attrs)
                     for key in ("source_role", "ecodata_resource_provenance") if attrs.get(key)}
            if "source_role" in ds.variables:
                roles.update(str(role).strip().casefold() for role in np.unique(ds.source_role.values))
            if not roles or not roles <= modeled:
                raise ValueError(f"Raw {cadence} ratio needs a model and its earlier simulation, not gauge inputs")
        if any(primary.attrs.get(key) for key in ("calibration_signature", "bias_adjustment_applied", "fusion_method")):
            raise ValueError(f"Raw {cadence} ratio cannot refit an already calibrated application")
        fields = [ds[variable] for ds in (primary, history, reference)]
        labels, bounds = [], []
        for ds, field in zip((primary, history, reference), fields):
            dims_ok = (field.dims == ("time",) if hourly else
                       field.dims == ("time", "lat", "lon") and field.shape[1:] == (1, 1))
            if (not dims_ok or any(field.attrs.get(key) != value for key, value in {
                        "units": unit, "physical_variable": "precipitation_amount",
                        "temporal_semantics": "accumulation", "spatial_semantics": "point",
                    }.items())):
                raise ValueError(f"Raw {cadence} ratio requires named point precipitation totals in {unit}")
            times = _regular_times(ds, field, width)
            _, interval, position = _intervals(ds, times, width, required=True)
            if position != 0 or not np.array_equal(times, times.astype("datetime64[h]" if hourly else "datetime64[D]")):
                if hourly:
                    raise ValueError("Raw hourly ratio needs exact UTC hour starts for real one-hour intervals")
                raise ValueError("Raw daily ratio needs UTC midnight labels for complete start-labeled days")
            labels.append(times)
            bounds.append(interval.values)
        if not np.array_equal(labels[1], labels[2]) or not np.array_equal(bounds[1], bounds[2]):
            raise ValueError(f"Raw {cadence} ratio needs exactly paired earlier station dates and bounds")
        if bounds[1][-1, 1] > bounds[0][0, 0]:
            raise ValueError(f"Raw {cadence} ratio fitting must end before the application intervals")
        mask = fields[2].attrs.get("recovery_mask")
        if mask and mask not in reference:
            raise ValueError(f"Raw {cadence} ratio measurement recovery provenance is missing")
        x, y = (field.values.ravel() for field in fields[1:])
        if not all(np.isfinite(v).all() and not np.any(v < 0) for v in (x, y)):
            raise ValueError(f"Raw {cadence} ratio needs complete, finite, nonnegative earlier pairs")
        if hourly:
            active = fields[0].values
            if len(x) < 24 or np.isinf(active).any() or np.any(active[np.isfinite(active)] < 0):
                raise ValueError("Raw hourly ratio needs at least 24 earlier pairs and nonnegative finite visible modeled rain")
            for ds, field in ((primary, fields[0]), (history, fields[1])):
                markers = {field.attrs.get("recovery_mask"), variable + "__recovered"} - {None, ""}
                if (field.attrs.get("recovery_mask") not in (None, "") and field.attrs["recovery_mask"] not in ds
                        or any(name in ds and bool(ds[name].any()) for name in markers)):
                    raise ValueError("Raw hourly ratio cannot derive coefficients from filled model inputs")
        totals = np.asarray([y.sum(), x.sum()])
        if not np.isfinite(totals).all() or (totals <= 0).any():
            raise ValueError(f"Raw {cadence} ratio needs positive earlier measured and simulated rainfall sums")
        ratio = float(totals[0] / totals[1])
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError(f"Raw {cadence} ratio coefficient is not positive and finite")
        coefficient = ratio
        coefficient_name = "mean_ratio"
        output = xr.DataArray(ratio)
        if hourly_method == "monthly_ratio":
            monthly = []
            months = pd.DatetimeIndex(labels[1]).month
            for month in range(1, 13):
                ix = months == month
                amount = np.asarray([y[ix].sum(), x[ix].sum()])
                if ix.sum() < 24 or not np.isfinite(amount).all() or np.any(amount <= 0):
                    raise ValueError("Hourly monthly ratio needs at least 24 earlier matched hours and positive measured/model amounts in each UTC month")
                monthly.append(float(amount[0] / amount[1]))
            if not np.isfinite(monthly).all() or min(monthly) <= 0:
                raise ValueError("All 12 independently fitted hourly monthly ratios must be positive and finite")
            output = xr.DataArray(monthly, dims="month", coords={"month": np.arange(1, 13)})
            coefficient_name, coefficient = "monthly_ratio", monthly
    except SchemaError as exc:
        raise ValueError(str(exc)) from exc
    state = xr.Dataset({coefficient_name: output}, attrs=dict(
        calibration_source_id=primary.attrs["source_id"], unit=unit, split="train",
        retained_entity_id=actual_station["entity_id"], retained_latitude=actual_station["lat"],
        retained_longitude=actual_station["lon"], training_end=str(pd.Timestamp(labels[1][-1])),
        training_count=len(x),
    ))
    receipt = dict(status="DERIVED", method=f"independent earlier UTC {cadence} station ratio",
        records=len(x), fields=[coefficient_name], source_id=reference.attrs["source_id"], coefficient=coefficient,
        training_start=str(pd.Timestamp(labels[1][0])), training_end=state.attrs["training_end"],
        used_application_values_for_fitting=False)
    return state, receipt


def attach_resources(context, declared, scan, graph, registry, primary_row, stack, *,
                     full, sample_window=None, sample_phase=None, use_catalogue=True, uploaded_grid_history=None):
    from ecodata.algorithms.platform_search import make_context
    from ecodata.algorithms.prior_graph_replay import bounded_nearest_eqm_graph, enabled_graph, validate_replay_binding

    variable = context.variable
    matching = [bundle.dataset for bundle in context.sources if variable in bundle.dataset]
    if not matching:
        raise ValueError("Requested resource target variable is not present")
    primary = matching[0]
    wanted = needed_resources(graph, registry)
    if context.parameters.get("_daily_fixed_ratio_only") is True:
        wanted -= {"training_reference", "historical_simulation"}
    settings = {key: scan[key] for key in _CATALOGUE_KEYS if scan.get(key)}
    missing = wanted - declared.keys()
    if wanted & _TERRAIN_PORTS.keys() and not (declared.keys() & _TERRAIN_PORTS.keys()):
        # Previously integrated catalogue files may already contain an entire auxiliary dataset.
        missing.add("auxiliary")
    grid_nodes = [node for node in graph["nodes"] if registry is not None and
                  registry.get(node["algorithm"]).spec.input_contract.get("training_resource_profile") ==
                  "prior_labeled_grid_cells"]
    grid_history = [] if grid_nodes else None
    if grid_nodes:
        missing.add("training_reference")
    found = (_catalogue(scan, primary, variable, missing, stack, grid_history=grid_history)
             if use_catalogue else {})
    found.update(declared)
    nodes = {node["id"]: node for node in graph["nodes"]}
    idw_affine = any(node["algorithm"] == "bias.station_affine" and len(node["parents"]) == 1
                     and nodes.get(node["parents"][0], {}).get("algorithm") == "fusion.idw"
                     for node in nodes.values())
    from ecodata.algorithms import station_snapshot_fallback

    snapshot_path=station_snapshot_fallback.public_roots(graph)
    idw_snapshot=bool(snapshot_path and snapshot_path[0] in ({station_snapshot_fallback.IDW}|station_snapshot_fallback.METPY)
                      and len(context.sources)==2 and any(s.dataset.attrs.get("ecodata_resource_role")==station_snapshot_fallback.ROLE
                                                           for s in context.sources))
    idw_measured_source = None
    terrain = {role: found.pop(role) for role in tuple(found) if role in _TERRAIN_PORTS}
    has_grid_history = bool(grid_history) or uploaded_grid_history is not None
    if not found and not has_grid_history:
        return _attach_terrain(context, terrain, graph, registry, full=full)
    # A simple resource binding refers to one application. Explicit node-level
    # assignment is required when separate application identities share a graph.
    if len(matching) > 1 and (has_grid_history or any(role in _PRIOR for role in found)):
        raise ValueError("Prior resources require an unambiguous application source")
    replay = enabled_graph(graph)
    from ecodata.algorithms.station_series import (
        DAILY_RECOVERY, HOURLY_BASELINES, select_daily_eqm_trial_support, station_target_from_dataset,
        validate_daily_eqm_binding, validate_station_history_binding,
    )

    operations = {node["algorithm"] for node in graph["nodes"]}
    hourly_needed = bool(operations & HOURLY_BASELINES)
    hourly_station = context.parameters.get("verified_station_target") if hourly_needed else None
    if hourly_needed and not hourly_station and "training_reference" in found:
        history = found["training_reference"][0]
        # A unique authoritative history explicitly tied to this input can
        # supply the station location too, without a second hand-bound file.
        if (primary.attrs.get("source_id") and history.attrs.get("ecodata_resource_for") == primary.attrs["source_id"]
                and history.attrs.get("ecodata_resource_variable") == variable):
            hourly_station = station_target_from_dataset(history, variable)
    daily_eqm = bool(operations & DAILY_RECOVERY and "bias.xsdba_eqm" in operations
                     and set(primary[variable].dims) == {"time", "lat", "lon"}
                     and primary.sizes["lat"] > 1 and primary.sizes["lon"] > 1)
    if daily_eqm and (not {"training_reference", "historical_simulation"} <= set(found) or "fitted_state" in found):
        raise ValueError("Daily grid EQM requires matched earlier simulation and independent training grid")
    original_eqm_grid = None
    if daily_eqm and not full and primary_row.get("format") in {"NetCDF", "HDF5-NetCDF", "HDF5"}:
        from .scan import local_member

        original_eqm_grid = stack.enter_context(xr.open_dataset(stack.enter_context(local_member(primary_row)), cache=False))
    if replay and (not {"training_reference", "historical_simulation"} <= set(found) or "fitted_state" in found):
        raise ValueError("Historical replay needs separate earlier simulation and independent training observations, not a fitted state")
    from ecodata.algorithms.prior_graph_replay import OPT_IN, STATION_SERIES_BRIDGE, station_series_grid_replay_steps

    nodes = {node["id"]:node for node in graph["nodes"]}
    station_replay_target = None
    for node in nodes.values():
        parent = nodes.get(node["parents"][0], {}) if len(node["parents"]) == 1 else {}
        upstream_refs = parent.get("parents", ())
        upstream = nodes.get(upstream_refs[0], {}) if len(upstream_refs) == 1 else {}
        if (node.get("parameters", {}).get(OPT_IN) is True
                and parent.get("algorithm") == STATION_SERIES_BRIDGE
                and upstream.get("algorithm") in station_series_grid_replay_steps(node["algorithm"])):
            history = found["training_reference"][0]
            if (history.attrs.get("ecodata_resource_for") != primary.attrs.get("source_id")
                    or history.attrs.get("ecodata_resource_variable") != variable):
                raise ValueError("Station replay gauge requires an explicit matching raw source and variable binding")
            station_replay_target = (context.parameters.get("verified_station_target")
                                     or station_target_from_dataset(history, variable))
    cutoff = None
    if has_grid_history or set(found) & _PRIOR:
        extent = primary_row.get("time_coverage")
        if extent and extent[3] in {"gregorian", "proleptic_gregorian", "standard"}:
            cutoff = pd.Timestamp(extent[0], unit="s")
        elif full and "time" in primary[variable].dims:
            cutoff = _clock(primary[variable])[0]
    raw_fixed_daily = (not replay and _is_direct_daily_ratio_reconstruction(graph)
                       and {"training_reference", "historical_simulation"} <= set(found)
                       and "fitted_state" not in found and context.parameters.get("fitted_state") is None)
    hourly_ratio = (_direct_hourly_ratio_method(graph) if not replay
                    and {"training_reference", "historical_simulation"} <= set(found)
                    and "fitted_state" not in found and context.parameters.get("fitted_state") is None else None)
    parsed = [("primary", primary)]
    receipts = {}
    if grid_nodes and (has_grid_history or "training_reference" in found):
        if "auxiliary" not in found:
            raise ValueError("Grid training needs aligned prior and application covariates")
        auxiliary, auxiliary_receipt = found["auxiliary"]
        explicit = found.pop("training_reference", None)
        if "training_target" not in auxiliary or explicit is not None:
            reject_protected(auxiliary)
            features = [node["parameters"].get("grid_predictor_features", []) for node in grid_nodes]
            available = {name for name, field in auxiliary.data_vars.items()
                         if field.attrs.get("feature_role") == "covariate" and field.attrs.get("units")
                         and field.dims == ("time", "lat", "lon")}
            if any(not names or not set(names) <= available for names in features):
                raise ValueError("Grid training requires the named typed covariates in the selected auxiliary resource")

            def histories():
                if explicit is not None:
                    yield explicit
                if uploaded_grid_history is not None:
                    yield from uploaded_grid_history
                for path, receipt in grid_history:
                    yield stack.enter_context(xr.open_dataset(path)), receipt

            assembled, evidence = supplement_grid_training(
                primary, variable, histories(), auxiliary, cutoff, features, full=full)
            found["auxiliary"] = (assembled, auxiliary_receipt)
            receipts["training_reference"] = dict(evidence["history_files"][0], files=evidence["history_files"])
            receipts["grid_training_pairs"] = evidence
    deferred_coarse = None
    projection_on_upstream = any(node["algorithm"] == "raster_task.coarse_consistency" for node in graph["nodes"])
    from ecodata.algorithms.native_grid_station_prior import public as c12_station_grid_public
    from ecodata.algorithms.station_grid_native_cubic import reject_protected_clock as c12_reject_protected_clock

    for role, (ds, receipt) in found.items():
        if (c12_station_grid_public(graph) or bounded_nearest_eqm_graph(graph)) and role in {"training_reference","historical_simulation"}:
            c12_reject_protected_clock(ds,method="Grid station prior")
        reject_protected(ds)
        if (sample_window is not None and role not in _PRIOR
                and not (role == "auxiliary" and "grid_training_pairs" in receipts)):
            if sample_phase == "acceptance" and (role in {"observations", "coarse_reference"}):
                raise ValueError("验证窗口不能作为观测拟合资源；请绑定独立的历史训练资源")
            if "time" in ds.coords:
                if ds.time.dtype.kind != "M" or ds.time.ndim != 1:
                    raise ValueError(f"{role} requires a verifiable calendar in a frozen workflow")
                dimension, = ds.time.dims
                ds = ds.isel({dimension: sample_window.indices(ds.time.values)})
                if not ds.sizes[dimension]:
                    raise ValueError(f"{role} lacks data inside the selected partition")
            elif role == "auxiliary" and any(dim.casefold() in {"time", "date", "datetime"} for dim in ds.dims):
                raise ValueError("Cannot prove auxiliary time partition")
        # A trial must never materialize an unbounded catalogue input.
        if not full and sum(field.size for field in ds.data_vars.values()) > 2_000_000:
            raise ValueError(f"{role} exceeds the bounded trial window; provide a scoped resource")
        declared_role = ds.attrs.get("ecodata_resource_role")
        canonical = "state" if role == "fitted_state" else role
        if declared_role and declared_role != canonical:
            raise ValueError(f"Resource declared as {declared_role} cannot be used as {role}")
        if ds.attrs.get("ecodata_resource_for") not in (None, primary.attrs.get("source_id")) or (
                ds.attrs.get("ecodata_resource_variable") not in (None, variable)):
            raise ValueError(f"{role} belongs to a different source or variable")
        if role in {"observations", "training_reference", "coarse_reference"}:
            origin = ds.attrs.get("ecodata_resource_provenance") or ds.attrs.get("source_role")
            if str(origin).casefold() not in _MEASURED:
                raise ValueError(f"{role} requires measured provenance")
        if replay and role in {"training_reference", "historical_simulation"}:
            validate_replay_binding(role, ds, primary, variable, cutoff)
        elif daily_eqm and role in {"training_reference", "historical_simulation"}:
            if original_eqm_grid is not None:
                ds = select_daily_eqm_trial_support(ds, primary, original_eqm_grid, variable)
            validate_daily_eqm_binding(role, ds, primary, variable, cutoff=cutoff)
            ds = ds.copy(deep=False)
            ds[variable].attrs = dict(ds[variable].attrs, split="train")
        elif role == "training_reference" and hourly_station:
            validate_station_history_binding(ds, primary, variable, hourly_station, cutoff=cutoff)
        elif role in _PRIOR and not (raw_fixed_daily and role in {"training_reference", "historical_simulation"}):
            _check_prior(role, ds, primary, variable, cutoff)
        if role in {"training_reference", "coarse_reference"}:
            from ecodata.algorithms.platform_search import _observation_dataset
            ds = _observation_dataset(ds, variable)
        if role == "observations":
            single_epoch = registry is not None and any(
                registry.get(node["algorithm"]).spec.input_contract.get("source_roles") == ["target_geometry"]
                for node in graph["nodes"])
            # The generic normalized table deliberately does not copy file attrs.
            # This live scoped route needs the real original measured-file identity.
            if idw_affine or idw_snapshot:
                idw_measured_source = ds.attrs.get("source_id")
                if not isinstance(idw_measured_source, str) or not idw_measured_source.strip():
                    raise ValueError("Scoped IDW requires identified original interpolation measurements")
                if idw_snapshot and any(idw_measured_source.strip().casefold()==str(b.dataset.attrs.get("source_id","")).strip().casefold()
                                        for b in context.sources):
                    raise ValueError("IDW observations cannot reuse the original modeled source or geometry identities")
            ds = _observations(ds, primary, variable, single_epoch=single_epoch)
        if role == "coarse_reference" and projection_on_upstream:
            deferred_coarse = ds
            receipts[role] = dict(receipt, geometry_check="at_actual_projection_input")
        else:
            parsed.append((canonical, ds))
            receipts[role] = receipt
    spatial = "coarse_reference" in found and deferred_coarse is None
    request = dict(task="spatial" if spatial else "temporal", variable=variable,
                   unit=primary[variable].attrs.get("units"), semantic_type=context.semantic_type,
                   target_lat=context.target_lat, target_lon=context.target_lon,
                   allow_training=not (replay or raw_fixed_daily or hourly_ratio) and bool(set(found) & _PRIOR or "observations" in found
                                         or "grid_training_pairs" in receipts),
                   parameters=({"target_grid":context.parameters["target_grid"]}
                               if "target_grid" in context.parameters else {}),
                   requirements={"require_coarse_consistency": spatial}, **settings)
    prepared, _, _ = make_context(parsed, request)
    if idw_measured_source and prepared.observations is not None:
        prepared.observations.attrs["source_id"] = idw_measured_source
        if idw_snapshot and snapshot_path[0] in station_snapshot_fallback.METPY:
            from pyproj import CRS

            crs=prepared.observations.attrs.get("crs")
            if not crs or not CRS.from_user_input(crs).equals(CRS.from_epsg(4326),ignore_axis_order=True):
                raise ValueError("MetPy donor observations need actual WGS84 station geometry")
            prepared.observations.attrs["crs"]="EPSG:4326"  # Same verified CRS, not a coordinate rewrite.

    prepared_receipts = dict(prepared.parameters.get("resource_preparation", {}))
    for role, evidence in receipts.items():
        prepared_receipts[role] = {**evidence, **prepared_receipts.get(role, {})}
    params = {**context.parameters, **prepared.parameters, "resource_preparation": prepared_receipts}
    if raw_fixed_daily:
        state, evidence = _fit_direct_daily_ratio(primary, found["historical_simulation"][0],
            found["training_reference"][0], variable, cutoff)
        params["fitted_state"] = state
        prepared_receipts["fitted_state"] = evidence
    if hourly_ratio:
        state, evidence = _fit_direct_station_ratio(primary, found["historical_simulation"][0],
            found["training_reference"][0], variable, cutoff, hourly_method=hourly_ratio)
        params["fitted_state"] = state
        # Calendar KNN may now fit measured strictly earlier hours. The eager
        # generic fitter above never sees or replaces the verified ratio.
        params["allow_training"] = True
        prepared_receipts["fitted_state"] = evidence
    if deferred_coarse is not None:
        params["coarse_reference"] = deferred_coarse
    if station_replay_target is not None:
        params["verified_station_target"] = station_replay_target
    if hourly_station and cutoff is not None:
        params.update(verified_station_target=hourly_station, station_history_application_start=str(cutoff))
    if replay:
        # The historical and reference numerical arrays are not usable until
        # B's actual resolved application prefix is known. Never keep an eager fit.
        for name in ("training_reference", "historical_simulation", "fitted_state", "entity_history", "calibration_source_id"):
            params.pop(name, None)
            prepared_receipts.pop(name, None)
        params["prior_replay_application_start"] = str(cutoff)
    context = replace(context, parameters=params, auxiliaries=prepared.auxiliaries, observations=prepared.observations)
    return _attach_terrain(context, terrain, graph, registry, full=full)
