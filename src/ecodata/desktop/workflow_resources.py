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
WORKFLOW_RESOURCE_ROLES = ("target_grid", "target_time", "sample_points", "observations", "auxiliary", "coarse_reference",
                           "training_reference", "historical_simulation", "fitted_state", *_TERRAIN_PORTS)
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
        elif required & {"fitted_state", "entity_history"} or spec.requires_training and not spec.requires_observations:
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
    return table_dataset(table, crs=crs or "")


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


def attach_resources(context, declared, scan, graph, registry, primary_row, stack, *, full,
                     uploaded_grid_history=None):
    from ecodata.algorithms.platform_search import make_context

    variable = context.variable
    matching = [bundle.dataset for bundle in context.sources if variable in bundle.dataset]
    if not matching:
        raise ValueError("Requested resource target variable is not present")
    primary = matching[0]
    wanted = needed_resources(graph, registry)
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
    found = _catalogue(scan, primary, variable, missing, stack, grid_history=grid_history)
    found.update(declared)
    terrain = {role: found.pop(role) for role in tuple(found) if role in _TERRAIN_PORTS}
    has_grid_history = bool(grid_history) or uploaded_grid_history is not None
    if not found and not has_grid_history:
        return _attach_terrain(context, terrain, graph, registry, full=full)
    # A simple resource binding refers to one application. Explicit node-level
    # assignment is required when separate application identities share a graph.
    if len(matching) > 1 and (has_grid_history or any(role in _PRIOR for role in found)):
        raise ValueError("Prior resources require an unambiguous application source")
    cutoff = None
    if has_grid_history or set(found) & _PRIOR:
        extent = primary_row.get("time_coverage")
        if extent and extent[3] in {"gregorian", "proleptic_gregorian", "standard"}:
            cutoff = pd.Timestamp(extent[0], unit="s")
        elif full and "time" in primary[variable].dims:
            cutoff = _clock(primary[variable])[0]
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
    for role, (ds, receipt) in found.items():
        reject_protected(ds)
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
        if role in _PRIOR:
            _check_prior(role, ds, primary, variable, cutoff)
        if role in {"training_reference", "coarse_reference"}:
            from ecodata.algorithms.platform_search import _observation_dataset
            ds = _observation_dataset(ds, variable)
        if role == "observations":
            single_epoch = registry is not None and any(
                registry.get(node["algorithm"]).spec.input_contract.get("source_roles") == ["target_geometry"]
                for node in graph["nodes"])
            ds = _observations(ds, primary, variable, single_epoch=single_epoch)
        parsed.append((canonical, ds))
        receipts[role] = receipt
    spatial = "coarse_reference" in found
    request = dict(task="spatial" if spatial else "temporal", variable=variable,
                   unit=primary[variable].attrs.get("units"), semantic_type=context.semantic_type,
                   target_lat=context.target_lat, target_lon=context.target_lon,
                   allow_training=bool(set(found) & _PRIOR or "observations" in found
                                       or "grid_training_pairs" in receipts),
                   requirements={"require_coarse_consistency": spatial}, **settings)
    prepared, _, _ = make_context(parsed, request)
    prepared_receipts = dict(prepared.parameters.get("resource_preparation", {}))
    for role, evidence in receipts.items():
        prepared_receipts[role] = {**evidence, **prepared_receipts.get(role, {})}
    params = {**context.parameters, **prepared.parameters, "resource_preparation": prepared_receipts}
    context = replace(context, parameters=params, auxiliaries=prepared.auxiliaries, observations=prepared.observations)
    return _attach_terrain(context, terrain, graph, registry, full=full)
