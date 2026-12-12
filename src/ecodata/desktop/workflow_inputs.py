"""Bind task-scoped catalogue IDs to actual scientific fields for Registry execution."""
from contextlib import ExitStack
import re

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from . import sampling_plan
from .scan import local_member, read_selected


def _field(scan, binding):
    match = re.fullmatch(r"D([1-9]\d*)\.F([1-9]\d*)", binding["field_id"])
    if not match:
        raise ValueError(f"Unknown field ID {binding['field_id']}")
    try:
        row = scan["rows"][int(match[1]) - 1]
        field = row["fields"][int(match[2]) - 1]
    except IndexError as exc:
        raise ValueError(f"Field disappeared: {binding['field_id']}") from exc
    if binding.get("member_token"):
        from .scan import member_identity
        revisions = {path: stamp for path, *stamp in scan.get("signature", ())}
        if member_identity(row, revisions) != binding["member_token"]:
            raise ValueError(f"Source member changed for {binding['field_id']}; scan inputs again")
    if binding["variable"] != field["name"]:
        raise ValueError(f"Field name changed for {binding['field_id']}; scan inputs again")
    from .holdout_plan import field_key
    from .workflow_resources import protected_metadata
    if (field_key(int(match[1]) - 1, field) in scan.get("station_reserved_fields", ())
            or any(protected_metadata(attrs) for attrs in (field, row, row.get("metadata", {})))):
        raise ValueError(f"{binding['field_id']} is reserved for independent evaluation")
    if field.get("axis"):
        raise ValueError(f"Coordinate field {binding['field_id']} requires a data variable")
    return row, field


def _subset(dataset, field, tile):
    name = field["name"]
    data = dataset[name]
    related = set()
    for attrs in (data.attrs, *(dataset.coords[d].attrs for d in data.dims if d in dataset.coords)):
        for tag in ("bounds", "grid_mapping", "coordinates", "ancillary_variables"):
            related.update(str(attrs.get(tag, "")).split())
    related |= {"uncertainty", "qc_flag", "time_bounds", name + "__recovered"}
    if data.attrs.get("recovery_mask"):
        related.add(data.attrs["recovery_mask"])
    names = [name, *(v for v in sorted(related) if v in dataset.data_vars and v != name)]
    piece = dataset[names].isel(tile)
    if "split" in dataset and "split" != name:
        from .workflow_resources import retained_rows
        split = dataset["split"]
        if split.ndim == 0:
            if not retained_rows(split.values):
                raise ValueError("Selected data is reserved for independent evaluation")
        elif split.ndim == 1 and split.dims[0] in data.dims:
            dim, = split.dims
            if dim in tile:
                split = split.isel({dim: tile[dim]})
            keep = np.flatnonzero(retained_rows(split.values))
            if not len(keep):
                raise ValueError("No retained records in the selected field window")
            piece = piece.isel({dim: keep})
        elif set(split.dims) & set(data.dims):
            raise ValueError("Cannot isolate the held records of a multidimensional split")
    return piece


def _tabular(row, field):
    captured = []
    columns = []
    def capture(header, record, col):
        if len(captured) < sampling_plan.VALUE_LIMIT and len(header) == len(record):
            columns[:] = header
            captured.append(record)
    evidence = sampling_plan.table(row, field, False, capture=capture)
    if not captured:
        raise ValueError(f"No eligible development records: {evidence['basis']}")
    return pd.DataFrame(captured, columns=columns)


def _table_field(frame, field, metadata=None):
    from ecodata.io.structures import table_dataset
    from .workflow_resources import retained_rows
    if "split" in frame:
        frame = frame.loc[retained_rows(frame.split)].reset_index(drop=True)
        if frame.empty:
            raise ValueError("No retained records in the selected table")
    column = field.get("source_column") or field.get("original_header") or field["name"]
    if column not in frame or not frame.columns.is_unique:
        raise ValueError(f"Table field cannot be uniquely bound: {column}")
    data = pd.to_numeric(frame[column].replace("", np.nan), errors="raise").to_numpy(dtype=float)
    # Promote a clock only when it uniquely identifies records. Retain site IDs
    # and coordinates as labels; repeated timestamps at different sites are legal.
    ds = table_dataset(frame)
    metadata = metadata or {}
    row_dim = ds.attrs["row_dimension"]
    ds[column] = (row_dim, data)
    coords = [key for key in frame if key != column and sampling_plan.normalized(key) in
              sampling_plan.TIME | sampling_plan.IDENTIFIERS | {"latitude", "longitude", "lat", "lon", "x", "y"}]
    ds = ds.set_coords(coords)
    for key, attrs in metadata.items():
        if key in ds:
            ds[key].attrs.update(attrs)
    clocks = [key for key in coords if sampling_plan.normalized(key) in sampling_plan.TIME]
    basis = str(ds[clocks[0]].attrs.get("time_basis", "")).lower() if len(clocks) == 1 else ""
    # Calendar reporting dates do not identify the instant an observation occurred.
    if len(clocks) == 1 and not any(term in basis for term in ("calendar date", "reported_daily_date", "not utc")):
        clock = clocks[0]
        # Numeric offsets need a declared origin and calendar.
        if not pd.api.types.is_numeric_dtype(frame[clock]) and not frame[clock].astype(str).str.fullmatch(r"[+-]?\d+(\.\d+)?").all():
            dates = pd.to_datetime(frame[clock], errors="raise", utc=True).dt.tz_localize(None)
            if dates.notna().all() and dates.is_unique and dates.is_monotonic_increasing:
                if clock != "time" and "time" in ds:
                    raise ValueError("Ambiguous table clock")
                ds = ds.assign_coords(time=(row_dim, dates.to_numpy())).swap_dims({row_dim: "time"})
    if column != field["name"]:
        ds = ds.rename({column: field["name"]})
    return ds[[field["name"]]]


def _dataset(row, field, stack, full, *, spatial_trial=False, patch_multiple=None):
    name = field["name"]
    if row["format"] in {"NetCDF", "HDF5", "HDF5-NetCDF"}:
        if full:
            ds = stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row))))
            return _subset(ds, field, {})
        if (row["ref"][1] or row.get("containers")) and not sampling_plan.member_available(row):
            raise ValueError("Archive member needs a seekable local dataset for a bounded grid trial")
        if spatial_trial:
            # Keep a contiguous footprint large enough for a spatial kernel, with
            # the final fifth of each nontrivial axis reserved for evaluation.
            ds = stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row))))
            data = ds[name]
            if data.ndim in (2, 3):
                tile = {dim: slice(0, min(128, size - max(1, size // 5) if size > 1 else 1))
                        for dim, size in data.sizes.items()}
                time = sampling_plan.time_dimension(data, ds)
                if time:
                    tile[time] = slice(0, 1)
                    if row.get("recommendation_cutoff") and pd.Timestamp(ds[time].values[0]) >= pd.Timestamp(row["recommendation_cutoff"]):
                        raise ValueError("No development time before the reserved window")
                if patch_multiple is not None:
                    dims = next((axes for axes in (("lat","lon"), ("y","x")) if set(axes) <= set(data.dims)), None)
                    if dims is not None:
                        size = min(tile[d].stop for d in dims)
                        width = size - size % patch_multiple
                        if width < patch_multiple:
                            raise ValueError("Development window has too few cells for the requested patch size")
                        tile.update({d: slice(0, width) for d in dims})
                return _subset(ds, field, tile).load()
        windows = []
        def capture(ds, field, tile):
            piece = xr.decode_cf(_subset(ds, field, tile)).load()
            windows.append(piece)
        sampling_plan.netcdf(row, field, False, capture=capture)
        if not windows:
            raise ValueError(f"No development window for {name}")
        return max(windows, key=lambda ds: np.isfinite(ds[name]).sum().item())
    if row["format"] == "Parquet":
        import pyarrow.parquet as pq
        if (row["ref"][1] or row.get("containers")) and not sampling_plan.member_available(row):
            raise ValueError("Parquet trial needs a seekable file for row-group access")
        with local_member(row) as path, pq.ParquetFile(path) as table:
            columns = [col for col in table.schema_arrow.names if col in {name, "split"} or sampling_plan.normalized(col) in
                       sampling_plan.TIME | sampling_plan.IDENTIFIERS | {"longitude", "latitude", "lon", "lat"}]
            if name not in columns:
                raise ValueError(f"Parquet field disappeared: {name}")
            keys = {"time_basis", "units", "standard_name", "physical_variable", "temporal_semantics"}
            metadata = {col: {key.decode(): value.decode() for key, value in
                               (table.schema_arrow.field(col).metadata or {}).items() if key.decode() in keys}
                        for col in columns}
            if full:
                from ecodata.io.structures import MAX_CELLS
                if table.metadata.num_rows * len(columns) > MAX_CELLS:
                    raise ValueError("Parquet 字段图超出当前内存执行器的完整记录预算；请选定站点或时间范围后执行")
                return _table_field(table.read(columns=columns).to_pandas(), field, metadata)
            if not table.num_row_groups:
                raise ValueError("Empty Parquet dataset")
            # Probe independent positions without materializing whole row groups.
            group_ids = np.linspace(0, table.num_row_groups - 1, min(8, table.num_row_groups), dtype=int)
            for group in group_ids:
                batch = next(table.iter_batches(batch_size=512, columns=columns, row_groups=[int(group)]), None)
                if batch is None:
                    continue
                frame = batch.to_pandas()
                station = next((col for col in columns if sampling_plan.normalized(col) in sampling_plan.IDENTIFIERS), None)
                if station:
                    frame = frame[~frame[station].astype(str).map(sampling_plan.station_reserved)]
                clock = next((col for col in columns if sampling_plan.normalized(col) in sampling_plan.TIME), None)
                if clock and row.get("recommendation_cutoff"):
                    frame = frame[pd.to_datetime(frame[clock], utc=True) < pd.to_datetime(row["recommendation_cutoff"], utc=True)]
                for start in range(0, len(frame), sampling_plan.VALUE_LIMIT):
                    window = frame.iloc[start:start + sampling_plan.VALUE_LIMIT]
                    if window[name].notna().any():
                        return _table_field(window, field, metadata)
        raise ValueError("No eligible development records in the sampled Parquet row groups")
    if row["format"] in {"CSV", "TSV", "Excel"} and not full:
        return _table_field(_tabular(row, field), field)
    if row["format"] == "GeoTIFF" and not full:
        import rasterio
        from rasterio.windows import Window
        evidence = sampling_plan.raster(row, field, False)
        if not evidence.get("windows"):
            raise ValueError("No development raster window")
        with rasterio.open(stack.enter_context(local_member(row))) as raster:
            window = Window(**{k: evidence["windows"][0][v] for k,v in (
                ("col_off","column"),("row_off","row"),("width","width"),("height","height"))})
            transform = raster.window_transform(window)
            if raster.crs is None or transform.b or transform.d:
                raise ValueError("Raster trial needs a declared rectilinear grid and CRS")
            values = raster.read(field["band"], window=window, masked=True).astype(float).filled(np.nan)
            return xr.Dataset({name:(("y","x"), values)}, coords={
                "x":transform.c + (np.arange(values.shape[1]) + .5) * transform.a,
                "y":transform.f + (np.arange(values.shape[0]) + .5) * transform.e},
                attrs={"crs":raster.crs.to_string()})
    if not full:
        raise ValueError(f"No partition-aware trial reader for {row['format']} field {name}")
    from ecodata.io.structures import read_structure, table_frame
    ds = stack.enter_context(read_structure(row["name"], read_selected(row), record_read_source=False,
                                            excel_sheet=field.get("sheet")))
    if ds.attrs.get("row_dimension"):
        return _table_field(table_frame(ds), field)
    return _subset(ds, field, {})


def _resource_field(scan, binding, role, stack, full, bindings):
    from ecodata.io.structures import read_structure, table_dataset, table_frame

    row, field = _field(scan, binding)
    name = field["name"]
    if (not full and (row["ref"][1] or row.get("containers")) and not sampling_plan.member_available(row)):
        raise ValueError("Resource trial needs a locally seekable input for bounded access")
    if role == "observations":
        allowed = {"value", "variable", "unit", "split", "station_id", "latitude", "longitude", "time",
                   "interval_start", "interval_end", "crs", "qc_flag", "temporal_semantics", "source_role"}
        # The selected identifier names the measured column. A pre-existing
        # conventional value column takes precedence over ambiguous alternatives.
        allowed.add(name)
        if row["format"] in {"NetCDF", "HDF5", "HDF5-NetCDF"}:
            raw = stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row))))
            if name not in raw or name != "value" and "value" in raw:
                raise ValueError("Selected field conflicts with the declared observation value column")
            if not full and raw[name].size > 2_000_000:
                raise ValueError("Observation resource exceeds the bounded trial; provide a selected window")
            from ecodata.algorithms.platform_search import _observation_dataset
            raw = _observation_dataset(raw, name)
            ds = raw[[key for key in raw.data_vars if key in allowed]]
            return ds if name == "value" else ds.rename({name: "value"})
        if row["format"] not in {"CSV", "TSV", "Excel"}:
            raise ValueError("Observation resource requires a checked table")
        if full:
            raw = stack.enter_context(read_structure(row["name"], read_selected(row), record_read_source=False,
                                                     excel_sheet=field.get("sheet")))
            frame = table_frame(raw)
        else:
            frame = _tabular(row, field)
        column = field.get("source_column") or field.get("original_header") or name
        if column not in frame or column != "value" and "value" in frame:
            raise ValueError("Selected field conflicts with the declared observation value column")
        frame = frame.rename(columns={column: "value"})
        table = table_dataset(frame[[key for key in frame if key in allowed]])
        table.attrs.update(row.get("metadata", {}))
        return table
    if row["format"] in {"NetCDF", "HDF5", "HDF5-NetCDF"}:
        raw = stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row))))
        if role == "fitted_state" and raw.attrs.get("ecodata_resource_role") == "state":
            unit_id = binding["field_id"].split(".")[0]
            names = [item["variable"] for item in bindings if item["field_id"].split(".")[0] == unit_id
                     and not item.get("protected") and item["variable"] in raw.data_vars]
            return raw[names]
        ds = _subset(raw, field, {})
        if role == "auxiliary":
            return ds[[name]]
        return ds
    return _dataset(row, field, stack, full)


def _find_task_resources(scan, bindings, wanted, primary, variable, full, *, grid_history=None):
    """Use only declared resource files attached to the same application, with task-scoped field IDs."""
    if not wanted:
        return {}
    from ecodata.algorithms.uploaded_resources import _HEADER_OPTIONS
    from .workflow_resources import _TERRAIN_PORTS, protected_metadata

    terrain = set(wanted) & _TERRAIN_PORTS.keys()
    source_id = primary.attrs.get("source_id")
    if not terrain and not source_id:
        return {}
    by_row = {}
    for binding in bindings:
        if not binding.get("protected"):
            unit_id = binding["field_id"].split(".")[0]
            by_row.setdefault(unit_id, []).append(binding)
    matches = {}
    for unit_id, candidates in by_row.items():
        row = scan["rows"][int(unit_id[1:]) - 1]
        if row["format"] not in {"NetCDF", "HDF5-NetCDF", "HDF5"}:
            continue
        if not full and (row["ref"][1] or row.get("containers")) and not sampling_plan.member_available(row):
            continue
        if terrain:
            # Only inspect metadata of task-approved variables; physical names alone
            # cannot distinguish the reference temperature or elevation from the target.
            with local_member(row) as path, xr.open_dataset(path, **_HEADER_OPTIONS) as header:
                attrs = dict(header.attrs)
                if (protected_metadata(attrs) or attrs.get("ecodata_resource_for") not in (None, source_id)
                        or attrs.get("ecodata_resource_variable") not in (None, variable)):
                    continue
                for item in candidates:
                    field = header.get(item["variable"])
                    if field is None or protected_metadata(field.attrs):
                        continue
                    role = field.attrs.get("workflow_resource_role")
                    if role not in terrain:
                        continue
                    if role in matches:
                        raise ValueError(f"Multiple approved task fields declare {role}; bind the specific field ID")
                    matches[role] = item["field_id"]
        elif row.get("resource_metadata_scanned"):
            attrs = row.get("metadata", {})
        else:
            with local_member(row) as path, xr.open_dataset(path, **_HEADER_OPTIONS) as header:
                attrs = dict(header.attrs)
        role = attrs.get("ecodata_resource_role")
        role = "fitted_state" if role == "state" else role
        if role in terrain and any(item["field_id"] == matches.get(role) for item in candidates):
            continue
        if (role not in wanted or not source_id or attrs.get("ecodata_resource_for") != source_id
                or attrs.get("ecodata_resource_variable") != variable):
            continue
        name = ("value" if role == "observations" else variable
                if role in {"training_reference", "historical_simulation", "coarse_reference"} else None)
        possible = [item for item in candidates if name is None or item["variable"] == name]
        if role == "training_reference" and grid_history is not None:
            if len(possible) > 1:
                raise ValueError("A grid training file has multiple possible targets; bind its specific field ID")
            grid_history.extend(possible)
            continue
        if len(possible) > 1 and role != "fitted_state" or possible and role in matches:
            raise ValueError(f"Multiple approved task fields declare {role}; bind the specific field ID")
        if possible:
            matches[role] = possible[0]["field_id"]
    return matches


def bind_workflow_inputs(scan, bindings, graph, stack: ExitStack, *, full=False, resources=None, variable=None, registry=None, task_parameters=None, task_id=None):
    """Compact unused inputs locally, keeping the reversible public source mapping."""
    from copy import deepcopy
    from .workflow_resources import WORKFLOW_RESOURCE_ROLES, attach_resources, needed_resources, reject_protected, terrain_ports

    resources = resources or {}
    supplied = {binding["id"]: binding for binding in bindings}
    if len(supplied) != len(bindings):
        raise ValueError("Duplicate field binding")
    queue = [ref for node in graph["nodes"] for ref in node["parents"]] + [graph["output"]]
    used = list(dict.fromkeys(ref for ref in queue if ref.startswith("source:")))
    if not used:
        raise ValueError("Graph requires an explicit source binding")
    missing = set(used) - supplied.keys()
    if missing:
        raise ValueError(f"Unknown input sources: {sorted(missing)}")
    spatial_trial = registry is not None and any(
        set(spec.input_kinds) & {"curvilinear_grid", "emission_grid"} or terrain_ports(spec)
        for spec in (registry.get(node["algorithm"]).spec for node in graph["nodes"]))
    from math import lcm
    patch_multiple = None
    if registry is not None:
        for node in graph["nodes"]:
            contract = registry.get(node["algorithm"]).spec.input_contract
            key = contract.get("square_patch_parameter")
            if key:
                size = node["parameters"].get(key, contract["parameter_domains"][key]["default"])
                if type(size) is not int or size < 1:
                    raise ValueError("A positive integer spatial patch size is required")
                patch_multiple = lcm(patch_multiple or 1, size)
    referenced = [supplied[ref] for ref in used] + [b for b in bindings if b["field_id"] in resources.values()]
    scoped = any(b.get("training_view") for b in referenced)
    if scoped and full:
        raise ValueError("站点训练窗口只用于试跑；完整执行仍需独立绑定应用期输入")
    if scoped and (not all(b.get("training_view") for b in referenced) or task_parameters):
        raise ValueError("Frozen station trials require all inputs to share the checked training partition")
    from .station_workflow_views import read_training_view
    mapped, bundles, receipts, datasets, rows_by_id = {}, [], [], {}, {}
    primary_name = None
    for i, identifier in enumerate(used):
        binding = supplied[identifier]
        if scoped:
            row, field, ds = read_training_view(scan, task_id, binding, stack)
        elif binding.get("protected"):
            raise ValueError(f"{binding['field_id']} is reserved for independent evaluation")
        else:
            row, field = _field(scan, binding)
            ds = _dataset(row, field, stack, full, spatial_trial=spatial_trial or patch_multiple is not None,
                          patch_multiple=patch_multiple)
        rows_by_id[binding["id"]] = row
        reject_protected(ds)
        if binding.get("member_token"):
            ds = ds.assign_attrs(workflow_member_token=binding["member_token"], workflow_field_name=binding["variable"])
        name = field["name"]
        if field.get("unit") and not ds[name].attrs.get("units"):
            ds[name].attrs["units"] = field["unit"]
        for key in ("physical_variable", "standard_name", "temporal_semantics", "spatial_semantics"):
            if field.get(key):
                ds[name].attrs.setdefault(key,field[key])
        primary_name = primary_name or name
        datasets[binding["field_id"]] = ds
        mapped[identifier] = f"source:{i}"
        receipts.append(dict(public_source=identifier, execution_source=mapped[identifier],
                             field_id=binding["field_id"], variable=name, dimensions=dict(ds[name].sizes),
                             unit=ds[name].attrs.get("units"),
                             scope="frozen_station_training" if scoped else "full" if full else "development_window"))
        bundles.append(EcoDataBundle(ds))
    executable = deepcopy(graph)
    for node in executable["nodes"]:
        node["parents"] = [mapped.get(p, p) for p in node["parents"]]
    executable["output"] = mapped.get(graph["output"], graph["output"])
    source_name = primary_name
    primary_name = variable or source_name
    primary_ds = next((b.dataset for b in bundles if primary_name in b.dataset), None)
    if primary_ds is None:
        from ecodata.algorithms.registered_graph import named_products
        if registry is None or primary_name not in named_products(executable, registry).values():
            raise ValueError("The requested output variable is absent from the bound sources")
        primary_ds = bundles[0].dataset
    else:
        source_name = primary_name
    primary = primary_ds[source_name]
    required_roles = needed_resources(executable, registry)
    missing_roles = required_roles - resources.keys()
    grid_history = [] if not scoped and registry is not None and any(
        registry.get(node["algorithm"]).spec.input_contract.get("training_resource_profile") == "prior_labeled_grid_cells"
        for node in executable["nodes"]) else None
    if grid_history is not None:
        missing_roles.add("training_reference")
    discovered = {} if scoped else _find_task_resources(
        scan, bindings, missing_roles, primary_ds, primary_name, full, grid_history=grid_history)
    parameters = dict(task_parameters or {})
    target_lat = target_lon = target_clock = None
    declared = {}
    for role, fid in {**discovered, **resources}.items():
        binding = next((item for item in bindings if item["field_id"] == fid), None)
        if binding is None:
            raise ValueError(f"Resource {role} references an undeclared field ID")
        if scoped:
            if role not in {"target_grid", "target_time", "sample_points"}:
                raise ValueError(f"Cannot certify {role} on this frozen station training partition")
            row, field, ds = read_training_view(scan, task_id, binding, stack)
        elif binding.get("protected"):
            raise ValueError(f"{fid} is reserved for independent evaluation")
        if role not in WORKFLOW_RESOURCE_ROLES:
            raise ValueError(f"Unsupported field workflow resource role: {role}")
        if role not in {"target_grid", "target_time", "sample_points"}:
            ds = _resource_field(scan, binding, role, stack, full, bindings)
            declared[role] = (ds, dict(status="BOUND", method="declared_task_field" if role in discovered else "task_field", field_id=fid,
                                      variable_name=binding["variable"]))
            continue
        if not scoped:
            row, field = _field(scan, binding)
            ds = datasets.get(fid)
        if not scoped and role in {"target_grid", "target_time"} and row["format"] in {"NetCDF", "HDF5", "HDF5-NetCDF"}:
            if not full and (row["ref"][1] or row.get("containers")) and not sampling_plan.member_available(row):
                raise ValueError("A seekable dataset is required to bind a target axis")
            raw = stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row))))
            reject_protected(raw[[field["name"]]])
            ds = raw[field["name"]].coords.to_dataset().assign_attrs(raw.attrs)
        elif ds is None:
            ds = _dataset(row,field,stack,full)
        reject_protected(ds)
        if role == "target_grid":
            axes = next((pair for pair in (("lat","lon"),("y","x"))
                         if all(axis in ds.coords and ds[axis].dims == (axis,) for axis in pair)), None)
            if not axes:
                raise ValueError(f"Target field {fid} has no rectilinear grid")
            grid = ds[list(axes)]
            if not full and spatial_trial:
                for axis in axes:
                    if axis not in primary_ds.coords:
                        continue
                    coord = primary_ds[axis]
                    low, high = float(coord.min()), float(coord.max())
                    if "source_elevation" not in required_roles and coord.dims == (axis,) and coord.size > 1:
                        half = abs(float(coord[1] - coord[0])) / 2
                        low, high = low - half, high + half
                    valid = (grid[axis] >= low) & (grid[axis] <= high)
                    grid = grid.isel({axis: np.flatnonzero(valid)})
            if any(grid.sizes[axis] < 1 or not np.isfinite(grid[axis]).all() for axis in axes):
                raise ValueError("No usable target grid overlaps the bound source footprint")
            parameters["target_grid"] = grid
            if axes == ("lat", "lon"):
                target_lat, target_lon = tuple(grid.lat.values), tuple(grid.lon.values)
        elif role == "target_time":
            if "time" not in ds.coords or ds.time.dims != ("time",) or ds.time.dtype.kind != "M":
                raise ValueError("Target time requires a decoded, one-dimensional calendar axis")
            clock = ds[["time"]]
            if parameters.get("daily_total_date"):
                start = pd.Timestamp(parameters["daily_total_date"])
                clock = clock.sel(time=slice(start, start + pd.Timedelta(hours=23)))
            if not clock.sizes["time"] or not clock.time.to_index().is_unique or not clock.time.to_index().is_monotonic_increasing:
                raise ValueError("Target time axis must be nonempty, unique and increasing")
            target_clock = clock
        elif role == "sample_points":
            axes = [next((ds.coords[name] for name in names if name in ds.coords),None)
                    for names in (("lat","latitude"),("lon","longitude"))]
            if any(axis is None or axis.ndim != 1 for axis in axes):
                raise ValueError("sample_points needs identified one-dimensional latitude/longitude coordinates")
            if axes[0].dims == axes[1].dims:
                lat, lon = (axis.values for axis in axes)
            else:
                # Explicit grid resource: sample at its real centres, never label these as observations.
                lat, lon = np.meshgrid(axes[0].values, axes[1].values, indexing="ij")
            parameters.update(points_lat=lat.ravel().tolist(), points_lon=lon.ravel().tolist())
            if ds.attrs.get("crs"):
                parameters["observation_crs"] = ds.attrs["crs"]
        else:
            raise ValueError(f"Missing compatible {role} geometry on {fid}")
    if target_clock is not None:
        if "target_grid" in parameters:
            grid = parameters["target_grid"]
            if target_clock.attrs.get("crs") and grid.attrs.get("crs") != target_clock.attrs["crs"]:
                raise ValueError("Target time and grid resources declare conflicting CRS")
            parameters["target_grid"] = grid.assign_coords(time=target_clock.time)
        else:
            parameters["target_grid"] = target_clock
    kind = primary.attrs.get("data_kind") or "continuous"
    if primary.attrs.get("spatial_semantics") == "cell_total" and kind in {"continuous", "cell_total"}:
        kind = "cell_total"
    context = AlgorithmContext(tuple(bundles), primary_name, kind,
                               parameters=parameters, target_lat=target_lat, target_lon=target_lon)
    if scoped:
        from .station_workflow_views import bind_observation_port
        context = bind_observation_port(context, executable, registry)
        if context.observations is not None:
            for receipt, source in zip(receipts, context.sources):
                receipt["bound_dimensions"] = dict(source.dataset.sizes)
                receipt["observation_epoch_utc"] = pd.Timestamp(context.observations.time.iloc[0]).isoformat()
                receipt["observation_rows_used"] = len(context.observations)
    if primary_name in primary_ds or declared or missing_roles:
        primary_source = next(supplied[ref] for ref in used if supplied[ref]["variable"] == source_name)
        primary_row = rows_by_id[primary_source["id"]]
        if not scoped:
            def uploaded_grid_history():
                for binding in grid_history or ():
                    if binding["field_id"] == resources.get("training_reference"):
                        continue
                    dataset = _resource_field(scan, binding, "training_reference", stack, full, bindings)
                    yield dataset, dict(file=_field(scan, binding)[0]["name"],
                                        field_id=binding["field_id"], method="uploaded_task_field", status="BOUND")

            context = attach_resources(context, declared, scan, executable, registry, primary_row, stack, full=full,
                                       uploaded_grid_history=uploaded_grid_history() if grid_history else None)
    return context, executable, receipts
