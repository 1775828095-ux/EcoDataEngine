"""Bind task-scoped catalogue IDs to actual scientific fields for Registry execution."""
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
import re

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.exceptions import EcoDataError
from ecodata.core.schemas import EcoDataBundle
from . import sampling_plan
from .scan import local_member, read_selected


def _field(scan, binding, *, allow_protected=False):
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
    if (not allow_protected and (field_key(int(match[1]) - 1, field) in scan.get("station_reserved_fields", ())
            or any(protected_metadata(attrs) for attrs in (field, row, row.get("metadata", {}))))):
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
    from .scan import check_station_table_labels

    check_station_table_labels(frame, field)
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


def _dataset(row, field, stack, full, *, spatial_trial=False, patch_multiple=None, native_cubic_snapshot=False):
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
            if native_cubic_snapshot:
                if (data.dims not in (("lat", "lon"), ("time", "lat", "lon"))
                        or "time" not in ds.coords or ds.time.size != 1
                        or ds.time.dtype.kind != "M" or np.isnat(ds.time.values).any()):
                    raise ValueError("Fallback-to-cubic development needs one actual labelled raster snapshot")
                from ecodata.algorithms.raster_reconstruction_task import _utc_declared

                if not _utc_declared(ds, data):
                    raise ValueError("Fallback-to-cubic development needs a verified UTC snapshot")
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
                   "interval_start", "interval_end", "crs", "qc_flag", "temporal_semantics", "source_role",
                   "z", "elevation_unit", "vertical_datum"}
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
        if role in {"training_reference", "historical_simulation", "historical_secondary_station_simulation"} and "split" in raw:
            labels = raw["split"]
            if labels.ndim > 1 or labels.size > 1_000_000 or not np.all(np.isin(
                    np.char.lower(np.char.strip(np.asarray(labels.values).astype(str))),
                    ["train", "training", "development"])):
                raise ValueError("先期资料必须单独保留训练记录，不能从混有验收标签的文件自动拟合")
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


def residual_observation_sources(graph):
    """Typed edges only: residual B's second parent must be a raw measured field."""
    residual = [node for node in graph["nodes"] if node["algorithm"] == "fusion.residual"]
    sources = set()
    for node in residual:
        parents = node["parents"]
        if len(parents) != 2 or not re.fullmatch(r"source:[0-9]+", parents[1]):
            raise ValueError("Residual fusion requires [actual background, checked raw measured station source]")
        sources.add(parents[1])
    for node in graph["nodes"]:
        parents = node["parents"][:1] if node in residual else node["parents"]
        if sources.intersection(parents):
            raise ValueError("The measured station source cannot be reused as a generic numerical or background input")
    return sources


def _workflow_measured_parent(scan, binding, stack, *, full, sample_window, sample_phase, strict_train=False,
                              exact_measured_role=None, required_physical_definition=None):
    from ecodata.algorithms.platform_search import _observation_dataset
    from ecodata.algorithms.workflow_station_ports import MEASURED, checked_observation_parent, retain_station_training_rows
    from ecodata.io.structures import read_structure
    from .workflow_resources import reject_protected

    if binding.get("protected") or sample_phase == "acceptance":
        raise ValueError("Measured training station inputs cannot be read from an independent acceptance partition")
    row, field = _field(scan, binding)
    role = str(binding.get("role") or "").strip().casefold()
    if binding.get("resource_role") != "observations" and role not in MEASURED:
        raise ValueError("Residual B's station field must have a checked observations role")
    name = field["name"]
    if row["format"] in {"NetCDF", "HDF5", "HDF5-NetCDF"}:
        if not full and (row["ref"][1] or row.get("containers")) and not sampling_plan.member_available(row):
            raise ValueError("The measured station table is not seekable for a bounded trial")
        raw = stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row)), cache=False))
    elif row["format"] in {"CSV", "TSV", "Excel"}:
        limit = 64 * 1024 ** 2 if full else 8 * 1024 ** 2
        filename = row.get("name") or str(row["ref"][0])
        raw = stack.enter_context(read_structure(filename, read_selected(row, limit=limit),
                                                   record_read_source=False, excel_sheet=field.get("sheet")))
        name = field.get("source_column") or field.get("original_header") or name
    else:
        raise ValueError("Measured station ports require a checked NetCDF, CSV, TSV or Excel table")
    reject_protected(raw)
    if name not in raw or (name != "value" and "value" in raw):
        raise ValueError("The selected observation field conflicts with the station value column")
    if not full and raw[name].size > 100_000:
        raise ValueError("The station observation source exceeds the bounded 100,000-row trial size")
    if exact_measured_role is not None:
        if (raw.attrs.get("ecodata_resource_role")!=exact_measured_role
                or raw.attrs.get("ecodata_resource_for")!=binding.get("ecodata_resource_for")
                or raw.attrs.get("ecodata_resource_variable")!=binding.get("ecodata_resource_variable")
                or raw.attrs.get("temporal_semantics")!="instantaneous"
                or raw.attrs.get("source_role") not in MEASURED
                or raw.attrs.get("ecodata_resource_provenance") not in MEASURED):
            raise ValueError("RF→EDK 两套实测需为已声明匹配原网格的独立原始瞬时站点资料")
        exact_rows=raw[name].size
    if strict_train:
        from ecodata.algorithms.native_nearest_edk import _protected, _PROTECTED, _ROLE_LABELS
        if (not 3 <= raw[name].size <= 250 or "split" not in raw
                or not np.all(raw.split.values.astype(str)=="train")
                or _protected(raw[name].attrs) or any(raw[k].dims not in ((),raw[name].dims)
                    or np.isin(np.char.lower(np.char.strip(raw[k].values.astype(str))),list(_PROTECTED)).any()
                    for k in _ROLE_LABELS if k in raw)
                or {"z","pressure","height","pressure_unit","elevation_unit"}&set(raw.variables)):
            raise ValueError("GP 独立站测文件必须只含明确的原始开发实测，不能含保护行或其他高度/压强")
    raw = retain_station_training_rows(raw, name)
    if sample_window is not None:
        if "time" not in raw or raw.time.ndim != 1:
            raise ValueError("A locked workflow needs a dated station observation row axis")
        axis, = raw.time.dims
        times = pd.to_datetime(np.asarray(raw.time.values), utc=True, errors="raise").tz_localize(None)
        raw = raw.isel({axis: sample_window.indices(times.values)})
    original = _observation_dataset(raw, name)
    if name != "value":
        original = original.rename({name: "value"})
    metadata = dict(row.get("metadata", {}))
    # Scanner catalogue previews cap NetCDF attribute strings at 300 characters.
    # The exact preview of the original WKT is not another CRS declaration.
    raw_crs, preview_crs = original.attrs.get("crs"), metadata.get("crs")
    if isinstance(raw_crs, str) and isinstance(preview_crs, str) and len(raw_crs) > 300 and preview_crs == raw_crs[:300]:
        metadata.pop("crs")
    normalized = checked_observation_parent(original, field_metadata=metadata)
    if exact_measured_role is not None and normalized["value"].size!=exact_rows:
        raise ValueError("RF→EDK 自动站测资料不能静默过滤原始 QC 或时间记录")
    attr_conflict = (metadata.get("ecodata_resource_for") and original.attrs.get("ecodata_resource_for")
                     and metadata["ecodata_resource_for"] != original.attrs["ecodata_resource_for"])
    if attr_conflict:
        raise ValueError("Station/background identity in metadata conflicts with the selected file")
    if metadata.get("ecodata_resource_for"):
        normalized.attrs["ecodata_resource_for"] = metadata["ecodata_resource_for"]
    if required_physical_definition is not None:
        definitions={attrs["physical_definition"] for attrs in (original.attrs,original["value"].attrs)
                     if attrs.get("physical_definition")}
        if (definitions!={required_physical_definition}
                or not original.attrs.get("ecodata_resource_variable")
                or original.attrs["ecodata_resource_variable"]!=binding.get("ecodata_resource_variable")):
            raise ValueError("Fallback affine needs matching explicit original station height and physical definition, not guessed metadata")
        normalized.attrs.update(physical_definition=required_physical_definition,
                                ecodata_resource_variable=original.attrs["ecodata_resource_variable"])
    return row, field, normalized


def _small_residual_snapshot(row, field, stack, *, projected_calibration=False, point_calibration=False,
                             max_cells=2_000_000):
    """Retain an authorized small scalar-time grid instead of an unusable strided preview."""
    if row["format"] not in {"NetCDF", "HDF5", "HDF5-NetCDF"}:
        return None
    if (row["ref"][1] or row.get("containers")) and not sampling_plan.member_available(row):
        raise ValueError("Station background snapshot needs a locally seekable field")
    ds = stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row)), cache=False))
    name = field["name"]
    spatial_axes = ({"lat","lon"}, {"y","x"}) if projected_calibration else ({"lat","lon"},)
    if point_calibration and ds[name].dims == ("point",) and "time" in ds[name].coords and not ds.time.ndim:
        from ecodata.algorithms.raster_reconstruction_task import _utc_declared

        if (not 3 <= ds[name].size <= 40_000 or ds.time.dtype.kind!="M" or np.isnat(ds.time.values)
                or not _utc_declared(ds,ds[name]) or ds[name].attrs.get("temporal_semantics")!="instantaneous"
                or ds.attrs.get("source_role") not in {"model","simulation","forecast","model_estimate"}
                or ds.attrs.get("crs")!="EPSG:4326" or any(k not in ds[name].coords or ds[k].dims!=("point",)
                   or ds[k].dtype.kind not in "fiu" or not np.isfinite(ds[k]).all() for k in ("lat","lon"))):
            raise ValueError("Point-to-grid affine must retain a bounded original modeled point set at one actual UTC instant")
        return _subset(ds, field, {}).load()
    if set(ds[name].dims) not in spatial_axes or "time" not in ds.coords or ds.time.ndim:
        return None
    if ds[name].size > max_cells:
        raise ValueError(f"Station grid exceeds the bounded {max_cells:,}-cell snapshot trial; select a smaller explicit region")
    return _subset(ds, field, {}).load()


def _native_exact_spatial_snapshot(row, field, stack, *, keep_explicit_epoch=False):
    """Read a bounded original scalar-time model, never a formal scoring cohort."""
    from ecodata.algorithms.native_nearest_edk import _protected
    from ecodata.algorithms.projected_native_spatial import compatible_model_origin
    from ecodata.algorithms.raster_reconstruction_task import _utc_declared

    if (row["format"] not in {"NetCDF", "HDF5", "HDF5-NetCDF"}
            or row["ref"][1] or row.get("containers")):
        raise ValueError("This staged native grid needs an original seekable modeled NetCDF snapshot")
    ds = stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row)), cache=False))
    grid = ds[field["name"]]
    time = grid.coords.get("time")
    if (grid.dims != (("time","lat","lon") if keep_explicit_epoch else ("lat","lon"))
            or grid.size > 40_000 or time is None or time.size!=1
            or time.dtype.kind!="M" or np.isnat(time.values).any()
            or not _utc_declared(ds,grid) or not ds.attrs.get("source_id")
            or ds.attrs.get("crs")!="EPSG:4326" or _protected(ds.attrs,grid.attrs,time.attrs)
            or not compatible_model_origin(ds,grid)
            or (row.get("recommendation_cutoff") and
                pd.Timestamp(np.asarray(time.values).reshape(-1)[0])>=pd.Timestamp(row["recommendation_cutoff"]))):
        raise ValueError("This staged native trial needs an unprotected bounded WGS84 model at one declared UTC")
    if "split" in ds and ds["split"].ndim:
        raise ValueError("A staged scalar-time modeled snapshot cannot contain protected spatial partitions")
    from ecodata.algorithms.projected_timed_area_mean import _check_model_time_roles
    from .workflow_resources import reject_protected

    _check_model_time_roles(ds, grid)
    part=_subset(ds,field,{})
    reject_protected(part)
    if sum(value.size for value in part.variables.values()) > 250_000:
        raise ValueError("A staged native grid exceeds the bounded variable and ancillary data budget")
    return part.load()


def _native_hourly_centre_trial(row,field,stack):
    from ecodata.algorithms.station_series import _regular_times
    from ecodata.algorithms.projected_timed_area_mean import _check_model_time_roles

    if row["format"] not in {"NetCDF","HDF5","HDF5-NetCDF"} or row["ref"][1] or row.get("containers"):
        raise ValueError("Native hourly station trials require original seekable NetCDF input")
    ds=stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row)),cache=False))
    f=ds[field["name"]]
    if (f.dims!=("time","lat","lon") or not 3<=f.time.size<=168 or f.size>65_536
            or ds.attrs.get("crs")!="EPSG:4326" or f.attrs.get("temporal_semantics")!="instantaneous"
            or "time_bounds" in ds or f.time.attrs.get("bounds") or f.time.encoding.get("bounds")):
        raise ValueError("Native hourly station verification needs a bounded complete UTC clock, not a new acceptance cohort")
    _regular_times(ds,f,np.timedelta64(1,"h"))
    _check_model_time_roles(ds, f)
    part=_subset(ds,field,{})
    if sum(v.size for v in part.variables.values())>250_000:
        raise ValueError("Native hourly station trial exceeds the bounded field/ancillary budget")
    return part.load()


def _native_cubic_interval_trial(row,field,stack):
    if row["format"] not in {"NetCDF","HDF5","HDF5-NetCDF"} or row["ref"][1] or row.get("containers"):
        raise ValueError("Native bounded cubic intervals require original seekable NetCDF")
    ds=stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row)),cache=False))
    f=ds[field["name"]]
    name=f.time.attrs.get("bounds") or f.time.encoding.get("bounds") if "time" in f.coords else None
    if (f.dims!=("time","lat","lon") or not 4<=f.sizes["time"]<=168 or f.size>131_072
            or ds.attrs.get("crs")!="EPSG:4326" or f.attrs.get("temporal_semantics")!="interval_mean"
            or not name or name not in ds or ds[name].shape!=(f.time.size,2)):
        raise ValueError("Native bounded cubic trial needs complete actual UTC intervals, not inferred timestamps")
    from .workflow_resources import reject_protected
    reject_protected(ds[[field["name"],name]])
    return ds[[field["name"],name]].load()


def _workflow_product_uncertainty(scan, binding, stack, sample_window):
    """Open only the selected standard-deviation variable and metadata of a sidecar."""
    from math import prod
    from .workflow_resources import reject_protected

    row, field = _field(scan, binding)
    if row["format"] not in {"NetCDF", "HDF5", "HDF5-NetCDF"}:
        raise ValueError("输出不确定度需要已核验的 NetCDF 字段")
    if (row["ref"][1] or row.get("containers")) and not sampling_plan.member_available(row):
        raise ValueError("不能在受限试跑窗口中读取对应的不确定度")
    ds = stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row)), cache=False))
    if ds.attrs.get("ecodata_resource_role") != "output_uncertainty":
        raise ValueError("输出不确定度文件未声明其实际角色")
    named = ds.attrs.get("uncertainty_variable") or "uncertainty"
    if field["name"] != named or named not in ds.data_vars:
        raise ValueError("输出不确定度必须绑定已核验的标准差字段")
    reject_protected(ds[[named]])
    if "split" in ds:
        labels = ds["split"]
        if labels.ndim > 1 or labels.size > 1_000_000:
            raise ValueError("无法在试跑预算内证明不确定度的样本分区")
        if not np.all(np.isin(np.char.lower(np.char.strip(np.asarray(labels.values).astype(str))),
                               ["train", "training", "development", "application"])):
            raise ValueError("不确定度资料含有不可用于处理的留出记录")
    window = {}
    if sample_window is not None and "time" in ds[named].dims:
        if "time" not in ds.coords or ds.time.dtype.kind != "M" or ds.time.dims != ("time",):
            raise ValueError("输出不确定度时间轴无法与试跑窗口对齐")
        indices = sample_window.indices(ds.time.values)
        if not len(indices):
            return None
        window["time"] = indices
    if prod(len(window[d]) if d in window else n for d,n in ds[named].sizes.items()) > 2_000_000:
        raise ValueError("输出不确定度试跑范围过大；仅可读取有界且匹配的字段")
    part = _subset(ds, field, window).load()
    if named != "uncertainty":
        part = part.rename({named:"uncertainty"}).assign_attrs(uncertainty_variable="uncertainty")
    return part


def _selected_affine_measured_backup(graph):
    from ecodata.algorithms.station_affine_measured_fallback import public_pair

    if (pair:=public_pair(graph)) and all(re.fullmatch(r"source:[0-9]+",k) for k in pair[1:]):
        return int(pair[1][7:]),int(pair[2][7:])
    return None


def _selected_two_model_affine(graph):
    from ecodata.algorithms.two_original_station_affine import public_pair

    if (pair:=public_pair(graph)) and all(re.fullmatch(r"source:[0-9]+",k) for k in pair[1:]):
        return pair[0],int(pair[1][7:]),int(pair[2][7:])
    return None


def _monthly_fallback_roots(graph):
    """Only admit a fixed state for the sole directly bound A in this exact chain."""
    if len(graph["nodes"]) != 2:
        return None
    monthly = next((n for n in graph["nodes"] if n["algorithm"] in {"bias.prior_series_monthly_ratio", "bias.prior_series_ratio"}), None)
    fallback = next((n for n in graph["nodes"] if n["algorithm"] == "fusion.series_missing_fallback"), None)
    if (monthly is None or fallback is None or graph["output"] != fallback["id"]
            or monthly["parameters"].get("replay_training_prefix") is True
            or len(monthly["parents"]) != 1 or len(fallback["parents"]) != 2
            or fallback["parameters"].get("primary_index") != 0 or fallback["parents"][0] != monthly["id"]):
        return None
    roots = [monthly["parents"][0], fallback["parents"][1]]
    if len(set(roots)) != 2 or not all(re.fullmatch(r"source:[0-9]+", x) for x in roots):
        return None
    return monthly["id"], *(int(x.split(":")[1]) for x in roots), monthly["algorithm"]


def _checked_monthly_fallback_state(context, declared, roots):
    from ecodata.algorithms.resource_preparation import _entity
    from ecodata.algorithms.station_grid_fusion import check_daily_station_parent
    from ecodata.algorithms.station_series import _same_station, _station_location, station_target_from_dataset

    node, model_index, peer_index, algorithm = roots
    label = "monthly" if algorithm == "bias.prior_series_monthly_ratio" else "ratio"
    variable = context.variable
    state, receipt = declared["fitted_state"]
    model, peer = (context.sources[idx].dataset for idx in (model_index, peer_index))
    origin = state.attrs.get("calibration_source_id")
    entity, unit = state.attrs.get("retained_entity_id"), state.attrs.get("unit")
    if (not origin or not entity or not unit
            or state.attrs.get("ecodata_resource_for") != origin
            or state.attrs.get("ecodata_resource_variable") != variable):
        raise ValueError(f"Fixed {label} state needs an explicit source, station, variable and unit")
    matching = [i for i, bundle in enumerate(context.sources) if variable in bundle.dataset
                and bundle.dataset.attrs.get("source_id") == origin
                and str(_entity(bundle.dataset) or "") == str(entity)
                and bundle.dataset[variable].attrs.get("units") == unit]
    if matching != [model_index]:
        raise ValueError(f"Fixed {label} state must uniquely bind the actual {label} node's original source, station and unit")
    if (not peer.attrs.get("source_id") or peer.attrs["source_id"].strip().casefold() == origin.strip().casefold()
            or (model.attrs.get("workflow_member_token") and
                model.attrs.get("workflow_member_token") == peer.attrs.get("workflow_member_token"))):
        raise ValueError("Missing fallback needs an independent original backup field, not the state-bound source")
    measured = station_target_from_dataset(check_daily_station_parent(peer, variable), variable)
    _same_station(_station_location(model, variable), measured)
    return measured, {"fitted_state": (state, dict(receipt, assigned_to_node=node, source_index=model_index))}


def _verified_native_rain_projection(context, graph, registry):
    """Only the scanned raw rain/verified-site workflow can declare this bound."""
    if registry is None or len(context.sources) != 1 or context.sources[0].history:
        return context
    stages = {node["id"]: node for node in graph["nodes"]}
    terminal = stages.get(graph["output"])
    if (len(stages) not in {2, 3} or not terminal or terminal["algorithm"] != "reconstruction.daily_linear"
            or len(terminal["parents"]) != 1):
        return context
    parent = stages.get(terminal["parents"][0])
    if len(stages) == 3:
        if (not parent or parent["algorithm"] != "bridge.station_series"
                or parent["parameters"] != {"series_kind": "daily_precipitation"}
                or len(parent["parents"]) != 1):
            return context
        parent = stages.get(parent["parents"][0])
    if (not parent or parent["algorithm"] != "raster_task.nonnegative"
            or parent["parents"] != ["source:0"] or parent["parameters"]):
        return context
    from ecodata.algorithms.raster_reconstruction_task import NonnegativeRaster

    projector = registry.get("raster_task.nonnegative")
    if not isinstance(projector, NonnegativeRaster):
        return context
    candidate = replace(context, model_constraints=dict(context.model_constraints, nonnegative=True))
    # Revalidate the actual sliced source and separate surveyed identity,
    # not an assertion from a recommendation, file role or a caller flag.
    if projector._daily_model_context(candidate) is None:
        return context
    return candidate


def bind_workflow_inputs(scan, bindings, graph, stack: ExitStack, *, full=False, resources=None, variable=None, registry=None, task_parameters=None, task_id=None, sample_window=None, sample_phase=None):
    """Compact unused inputs locally, keeping the reversible public source mapping."""
    from copy import deepcopy
    from .workflow_resources import WORKFLOW_RESOURCE_ROLES, attach_resources, needed_resources, reject_protected, terrain_ports

    resources = dict(resources or {})
    uncertainty_field = resources.pop("output_uncertainty", None)
    station_target_field = resources.pop("station_series_target", None)
    calibration_field = resources.pop("calibration_observations", None)
    operations = tuple(node["algorithm"] for node in graph["nodes"])
    from .workflow_gp_station_roles import (
        EDK_RESOURCE, RF_AFFINE_RESOURCE, auto_bind as verify_distinct_station_roles,
        scoped_route, checked_bindings as bind_distinct_stations,
    )
    distinct_route=scoped_route(graph)
    station_fit_resources={}
    station_fit_snapshot=None
    bounded_rf_fit=False
    terrain_affine=False
    if distinct_route is not None:
        up, _, wanted=distinct_route
        station_fit_snapshot=up["parents"][0]
        terrain_affine=up["algorithm"]=="station.pykrige_regression" and RF_AFFINE_RESOURCE in wanted
        bounded_rf_fit=EDK_RESOURCE in wanted or (RF_AFFINE_RESOURCE in wanted and not terrain_affine)
        if RF_AFFINE_RESOURCE in wanted and calibration_field is not None:
            resources[RF_AFFINE_RESOURCE]=calibration_field
            calibration_field=None
        if not set(wanted)<=resources.keys():
            raise ValueError("独立拟合需分别核验两个原始站点资料的用途；未自动猜测")
        verify_distinct_station_roles(graph,bindings,dict(resources))
        station_fit_resources={role:resources.pop(role) for role in wanted}
        if set(resources)-(set() if bounded_rf_fit else {"target_grid"}):
            raise ValueError("独立拟合路径不能附带未使用的其他资源")
    elif EDK_RESOURCE in resources:
        raise ValueError("独立 EDK 实测不允许用于未核验的算法图")
    from ecodata.algorithms.station_series import (SAMPLED_HOURLY_BASELINES,scoped_hourly_station_grid_edge,
                                                    public_horizontal_hourly_median)

    c13_horizontal=public_horizontal_hourly_median(graph) if "training_reference" in resources else None
    if c13_horizontal and (sample_window is not None or sample_phase=="acceptance"):
        raise ValueError("Actual bounded horizontal hourly history verifies native execution, never opens an already locked scoring period")

    one_optional_series = len(operations) in {2, 3} and operations[1:-1] in ((), ("bridge.station_series",))
    sampled_hourly_workflow = (one_optional_series and operations[0] == "bridge.grid_to_points"
                               and operations[-1] in SAMPLED_HOURLY_BASELINES)
    scoped_grid_hourly_workflow = (one_optional_series
                                   and scoped_hourly_station_grid_edge(operations[0], operations[-1]))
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
    # A default field preview may contain only one or two coordinates.
    # For the reviewed unit -> raster pair, sample one contiguous development
    # footprint and crop the separately supplied target geometry to that
    # exact footprint; keep the reserved outer cells untouched.
    pair = graph["nodes"]
    from ecodata.algorithms.live_raster_measured_coarse import B as MEASURED_COARSE, PRODUCERS as RASTER_COARSE_PRIORS
    from .workflow_measured_coarse_priors import read_development_snapshot as read_area_snapshot

    area_snapshot=bool(len(pair)==2 and pair[0]["algorithm"] in RASTER_COARSE_PRIORS
                       and pair[1]["algorithm"]==MEASURED_COARSE and len(pair[0]["parents"])==1
                       and pair[0]["parents"][0] in supplied and pair[1]["parents"]==[pair[0]["id"]]
                       and {"target_grid","coarse_reference"}<=set(resources))
    if area_snapshot and (sample_phase=="acceptance" or sample_window is not None):
        raise ValueError("Original measured anchors need a complete development footprint, never a locked evaluation window")

    from ecodata.algorithms import pressure_median, pressure_nonnegative, live_temporal_geometry
    from .workflow_pressure_minimum import root_for, read_pressure_trial

    pressure_median_root=root_for(graph,pressure_median.A,pressure_median.B) or root_for(graph,pressure_nonnegative.A,pressure_nonnegative.B)
    native_point_geometry=root_for(graph,live_temporal_geometry.PAIRS[live_temporal_geometry.POINTS],live_temporal_geometry.POINTS)
    from .workflow_raster_idw_targets import CUBIC_GEOMETRIES, SECONDARY_GEOMETRIES, scoped_geometry_role

    from .workflow_station_centre_targets import (INTERMEDIATE as ordinary_intermediate_role,
                                                  ordinary_route, NATURAL as measured_centre_stage, modeled_measured_residual,
                                                  bind_targets as bind_ordinary_targets)

    scoped_ordinary_centres=ordinary_intermediate_role in resources
    natural_centre_fit=scoped_ordinary_centres and pair[0]["algorithm"]==measured_centre_stage
    independent_centre_residual=scoped_ordinary_centres and len(pair)==2 and modeled_measured_residual(*pair)
    measured_centres=natural_centre_fit or independent_centre_residual
    centre_station_rows=None
    if scoped_ordinary_centres:
        centre_roles={ordinary_intermediate_role,"target_grid"} | ({"observations"} if measured_centres else set())
        if (not ordinary_route(graph) or set(resources)!=centre_roles
                or resources[ordinary_intermediate_role]==resources["target_grid"]
                or sample_phase=="acceptance" or sample_window is not None):
            raise ValueError("Scoped Ordinary centre binding needs two approved geometries and cannot read protected evaluation")
        bind_ordinary_targets(graph,bindings,dict(resources))
        spatial_trial=True

    from .workflow_metpy_daily import (pair as metpy_daily_pair, station_network as native_station_network,
                                       eqm_ordinary as eqm_ordinary_pair)
    from ecodata.algorithms.metpy_measured_residual import ORDINARY_RESOURCE as EQM_ORDINARY_OBS, ORDINARY_TARGET as EQM_ORDINARY_TARGET
    from ecodata.algorithms.native_metpy_daily import (EARLIER as NATIVE_STATION_EARLIER,
                         RASTER as METPY_RASTER_CLIP, DYNAMIC as BARNES_DYNAMIC)

    native_metpy=metpy_daily_pair(graph)
    from .workflow_train013 import shape as c13_fit_shape, roles as c13_fit_roles
    c13_fit=c13_fit_shape(graph)
    c13_fit_mode=(c13_fit[2] if c13_fit and set(c13_fit_roles(c13_fit[2]))<=set(resources) else None)
    if c13_fit_mode and (sample_window is not None or sample_phase=="acceptance"):
        raise ValueError("C13 same-time observation residual cannot replace an existing acceptance partition")
    c13_obs_field=resources.pop("observations") if c13_fit_mode else None
    from .workflow_train010 import hourly_shape, fallback_shape,scoped_kriging_hourly

    from ecodata.algorithms import native_cubic_intervals,selected_semantic_idw,native_monthly_minimum,native_clip_cressman
    cubic_interval_native=((native_cubic_intervals.public(graph) or selected_semantic_idw.public(graph)) and "target_grid" in resources)
    if cubic_interval_native and (sample_window is not None or sample_phase=="acceptance"):
        raise ValueError("Native bounded cubic interval smoke test is not a formal acceptance cohort")
    from ecodata.algorithms.native_cressman_calendar import PCHIP as HOURLY_PCHIP
    hourly_scope=hourly_shape(graph)
    hourly_native=(hourly_scope and ({"training_reference","target_grid"} if hourly_scope[0]["algorithm"]==HOURLY_PCHIP
                   else {"observations","target_grid"})<=set(resources))
    c13_kriging=bool(hourly_native and scoped_kriging_hourly(graph))
    if c13_kriging or c13_horizontal:
        from ecodata.algorithms.projected_timed_area_mean import _check_model_time_roles
    c13_network_field=resources.pop("observations") if c13_kriging else None
    clip_hour_scope=(native_clip_cressman.public(graph) and {"observations","target_grid"}<=set(resources))
    if clip_hour_scope and (sample_window is not None or sample_phase=="acceptance"):
        raise ValueError("The clipped modeled Cressman residual smoke test cannot read formal acceptance labels")
    clip_station_field=resources.pop("observations") if clip_hour_scope else None
    if hourly_native and (sample_window is not None or sample_phase=="acceptance"):
        raise ValueError("The reviewed bounded native UTC station tile is not a formal acceptance cohort")
    eqm_station_native=(eqm_ordinary_pair(graph) and
                        {EQM_ORDINARY_OBS,EQM_ORDINARY_TARGET,"historical_simulation","training_reference"}<=set(resources))
    eqm_station_field=resources.pop(EQM_ORDINARY_OBS) if eqm_station_native else None
    if eqm_station_native and (sample_window is not None or sample_phase=="acceptance"):
        raise ValueError("A one-epoch native EQM residual is a real prediction, not a fabricated acceptance cohort")
    native_station_fields={}
    if native_metpy is not None:
        native_station_fields={r:resources.pop(r) for r in ("observations",NATIVE_STATION_EARLIER) if r in resources}
    elif NATIVE_STATION_EARLIER in resources:
        raise ValueError("Earlier original station data are admitted only on the exact native Linear/QDM route")
    terminal_geometry = scoped_geometry_role(graph)
    staged_geometries = set(resources) & SECONDARY_GEOMETRIES
    if staged_geometries:
        if (staged_geometries != {terminal_geometry} or not resources.get("target_grid")
                or resources[terminal_geometry] == resources["target_grid"] or sample_phase == "acceptance"
                or sample_window is not None):
            raise ValueError("Scoped staged resampling needs separate approved geometry on the modeled trial, not locked acceptance")
        spatial_trial = True
    from ecodata.algorithms.projected_native_spatial import AREA, RASTER, public_pair as native_projection_pair

    native_exact_spatial = (
        (staged_geometries == {"cubic_target_grid"} and operations==("spatial.xarray_median","spatial.xarray_cubic"))
        or ("target_grid" in resources and operations==(RASTER,AREA) and native_projection_pair(graph))
    )
    if native_exact_spatial and (sample_phase=="acceptance" or sample_window is not None):
        raise ValueError("A native scalar-time modeled snapshot is never a formal acceptance split")
    from ecodata.algorithms import station_snapshot_fallback as exact_fallback

    snapshot_fallback=exact_fallback.public_roots(graph)
    if snapshot_fallback is not None:
        spec,geom_ref,primary_ref=snapshot_fallback
        if (any(ref not in supplied for ref in (geom_ref,primary_ref))
                or supplied[primary_ref].get("resource_role")!=exact_fallback.ROLE):
            snapshot_fallback=None  # Leave unrelated legacy explicitly paired graphs unchanged.
        elif (sample_phase=="acceptance" or sample_window is not None
              or any(supplied[ref].get("training_view") for ref in (geom_ref,primary_ref))):
            raise ValueError("Verified snapshot fallback must stay on one original instant, not a formal evaluation window")
    from ecodata.algorithms import fallback_snapshot_affine as modeled_affine

    modeled_affine_pair=modeled_affine.public_pair(graph)
    if modeled_affine_pair is not None and supplied[modeled_affine_pair[1]].get("resource_role")==modeled_affine.DONOR:
        members=[supplied[ref].get("member_token") for ref in modeled_affine_pair[:2]]
        if not all(members) or len(set(members))!=2 or sample_window is not None or sample_phase=="acceptance":
            raise ValueError("Native fallback affine needs separate original files at one actual UTC, not a locked training population")
    affine_snapshot_source = None
    affine_snapshot_extra = ()
    native_point_affine = False
    affine_snapshot_projected = False
    sampled_affine_snapshot = (len(pair) == 3
        and [node["algorithm"] for node in pair] == [
            "bridge.grid_to_points", "bridge.points_to_grid", "bias.station_affine"]
        and len(pair[0]["parents"]) == 1 and pair[0]["parents"][0].startswith("source:")
        and pair[0]["parameters"].get("method", "linear") == "linear"
        and pair[1]["parents"] == [pair[0]["id"]] and pair[1]["parameters"].get("method") == "linear"
        and pair[2]["parents"] == [pair[1]["id"]]
        and all(role in resources for role in ("sample_points", "target_grid"))
        and resources["sample_points"] != resources["target_grid"])
    if sampled_affine_snapshot:
        affine_snapshot_source = pair[0]["parents"][0]
    if (len(pair) == 2 and pair[0]["algorithm"] in {
            "bridge.reproject_crs", "station.metpy_barnes", "station.pykrige_universal", "fusion.idw",
            "units.harmonize", "raster_task.station.metpy_linear", "raster_task.pchip", "spatial.xarray_median",
            "raster_task.spatial.nearest", "raster_task.nonnegative", "raster_task.fusion.idw", "spatial.xarray_mean",
            "constraint.declared_range_projection", "spatial.regrid.nearest", "bridge.points_to_grid",
            "quality.robust_spike_mask", "raster_task.station.pykrige_ordinary", "spatial.median_filter",
            "spatial.regrid.bilinear", "spatial.nearest"}
            and pair[1]["algorithm"] == "bias.station_affine"
            and len(pair[0]["parents"]) == 1 and pair[0]["parents"][0].startswith("source:")
            and pair[1]["parents"] == [pair[0]["id"]]):
        affine_snapshot_source = pair[0]["parents"][0]
        affine_snapshot_projected = pair[0]["algorithm"] == "bridge.reproject_crs"
        native_point_affine = pair[0]["algorithm"] == "bridge.points_to_grid"
    if (len(pair)==2 and pair[0]["algorithm"] in {"fusion.primary_weighted_mean","fusion.series_missing_fallback"}
            and pair[1]["algorithm"]=="bias.station_affine" and pair[1]["parents"]==[pair[0]["id"]]
            and len(pair[0]["parents"])==2 and len(set(pair[0]["parents"]))==2
            and all(parent.startswith("source:") for parent in pair[0]["parents"])
            and (pair[0]["algorithm"]=="fusion.primary_weighted_mean" or any(
                supplied[parent].get("resource_role")=="native_affine_fallback_donor" for parent in pair[0]["parents"]))):
        affine_snapshot_extra = tuple(pair[0]["parents"])
    if (len(pair) == 2 and pair[0]["algorithm"] == "units.harmonize"
            and pair[1]["algorithm"] in {"raster_task.spatial.nearest",
                "raster_task.spatial.xarray_cubic", "raster_task.nonnegative"}
            and len(pair[0]["parents"]) == 1 and pair[0]["parents"][0].startswith("source:")
            and pair[1]["parents"] == [pair[0]["id"]]):
        spatial_trial = True
    # These two raw sources need the same contiguous cubic development
    # footprint; sparse recommendation preview cells are not an input tile.
    native_fallback_cubic = (len(pair) == 2
                             and operations == ("fusion.series_missing_fallback", "raster_task.spatial.xarray_cubic")
                             and len(set(pair[0]["parents"])) == 2
                             and all(ref.startswith("source:") for ref in pair[0]["parents"])
                             and pair[1]["parents"] == [pair[0]["id"]]
                             and bool(resources.get("target_grid")))
    native_cubic_sources = set(pair[0]["parents"]) if native_fallback_cubic else set()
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
    if scoped and c13_fit_mode:
        raise ValueError("C13 residual only admits distinct original physical files before the sample trial")
    if scoped and full:
        raise ValueError("站点训练窗口只用于试跑；完整执行仍需独立绑定应用期输入")
    if scoped and (not all(b.get("training_view") for b in referenced) or task_parameters):
        raise ValueError("Frozen station trials require all inputs to share the checked training partition")
    from .station_workflow_views import read_training_view
    from .workflow_station_grid import (prepare_station_grid_workflow, read_station_grid_trial,
                                        station_grid_observation_sources, station_grid_sources)
    from ecodata.algorithms.station_grid_fusion import STATION_GRID_ALGORITHMS, check_daily_station_parent

    observation_sources = set() if scoped else residual_observation_sources(graph)
    from ecodata.algorithms.semantic_interval_residual import public_native as native_residual_inputs

    native_interval_pair=native_residual_inputs(graph)
    if native_interval_pair:
        profile=supplied[native_interval_pair[0]].get("field_profile") or {}
        if (profile.get("temporal_semantics")!="interval_mean" or profile.get("physical_variable")!="air_temperature"):
            native_interval_pair=None
    if native_interval_pair:
        checks=[supplied[ref] for ref in native_interval_pair]
        members=[q.get("member_token") for q in checks]
        if (scoped or sample_window is not None or sample_phase=="acceptance" or not all(members)
                or len(set(members))!=2 or any(q.get("protected") or q.get("training_view") for q in checks)):
            raise ValueError("Original residual windows need distinct, approved original application files, not held or derived data")

    daily_sources = set() if scoped else station_grid_sources(graph)
    from ecodata.algorithms import station_grid_areal_quantile as areal_quantile

    from ecodata.algorithms import primary_area_eqm_prior as native_weighted_eqm

    weighted_area_roots=native_weighted_eqm.public(graph) if not scoped else None
    if weighted_area_roots and any(_field(scan,supplied[ref])[1].get("spatial_semantics")!="cell_mean"
                                   for ref in weighted_area_roots):
        weighted_area_roots=None
    area_trial_roots=areal_quantile.public(graph) if not scoped else None
    daily_gauges = set() if scoped else station_grid_observation_sources(graph)
    observation_fields = {supplied[ref]["field_id"] for ref in observation_sources}
    if observation_fields.intersection(resources.values()):
        raise ValueError("Measured parents cannot also be bound as a shared or training resource")
    if observation_sources:
        def source_member(ref):
            row, _ = _field(scan, supplied[ref])
            archive, *internal = row["ref"]
            return (Path(archive).resolve(), *internal), tuple(tuple(part) for part in row.get("containers", ()))
        observations = {source_member(ref) for ref in observation_sources}
        if observations.intersection(source_member(ref) for ref in used if ref not in observation_sources):
            raise ValueError("Background and measured station inputs must be independent raw source members")
    mapped, bundles, receipts, datasets, rows_by_id = {}, [], [], {}, {}
    primary_name = None
    for i, identifier in enumerate(used):
        binding = supplied[identifier]
        if scoped:
            row, field, ds = read_training_view(scan, task_id, binding, stack)
        elif binding.get("protected"):
            raise ValueError(f"{binding['field_id']} is reserved for independent evaluation")
        elif identifier in observation_sources:
            if native_interval_pair and identifier==native_interval_pair[1]:
                from pyproj import CRS
                from .workflow_resources import reject_protected

                row,field=_field(scan,binding)
                if (row["format"] not in {"NetCDF","HDF5","HDF5-NetCDF"} or row["ref"][1] or row.get("containers")
                        or field["name"]!="value" or binding.get("resource_role")!="observations"):
                    raise ValueError("Native residual intervals require one approved original seekable measured station table")
                raw=stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row)),cache=False))
                reject_protected(raw)
                if (raw.value.size>16384 or raw.attrs.get("ecodata_resource_role")!="observations"
                        or not raw.attrs.get("crs")
                        or not CRS.from_user_input(raw.attrs["crs"]).equals(CRS.from_epsg(4326),ignore_axis_order=True)
                        or not {"interval_start","interval_end","split","qc_flag"}<=set(raw)
                        or not (raw.split=="train").all() or not (raw.qc_flag=="VALID").all()):
                    raise ValueError("Native residual needs complete independently measured WGS84 intervals with unchanged valid train-only rows")
                ds=raw.assign_attrs(crs="EPSG:4326").load()
            else:
                row, field, ds = _workflow_measured_parent(scan, binding, stack, full=full,
                                                           sample_window=sample_window, sample_phase=sample_phase)
        else:
            row, field = _field(scan, binding)
            if native_interval_pair and identifier==native_interval_pair[0]:
                from ecodata.algorithms.semantic_interval_residual import bounds as native_interval_bounds

                if row["format"] not in {"NetCDF","HDF5","HDF5-NetCDF"} or row["ref"][1] or row.get("containers"):
                    raise ValueError("Original residual interval model needs seekable bounded NetCDF")
                data=stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row)),cache=False))
                native_interval_bounds(data,data[field["name"]])
                ds=_subset(data,field,{}).load()
            elif snapshot_fallback is not None and identifier in snapshot_fallback[1:]:
                ds=_dataset(row,field,stack,True)
            elif area_snapshot:
                ds=read_area_snapshot(row,field,stack,limit=65536)
            elif sample_window is not None:
                from .workflow_sampling import read_window
                ds = read_window(row, field, stack, sample_window)
            else:

                if cubic_interval_native and not full:
                    ds=_native_cubic_interval_trial(row,field,stack)
                elif c13_horizontal and identifier==c13_horizontal[0] and not full:
                    from ecodata.algorithms.raster_reconstruction_task import _utc_declared

                    if row["format"] not in {"NetCDF","HDF5","HDF5-NetCDF"} or row["ref"][1] or row.get("containers"):
                        raise ValueError("Bounded horizontal hourly model needs its actual original NetCDF clock and geometry")
                    raw=stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row)),cache=False))
                    f=raw[field["name"]]
                    expected=("time","point") if c13_horizontal[1]=="bridge.points_to_grid" else ("time","y","x")
                    if (f.dims!=expected or not 4<=f.sizes["time"]<=168 or f.size>131072
                            or f.attrs.get("temporal_semantics")!="instantaneous" or not _utc_declared(raw,f)):
                        raise ValueError("Bounded horizontal history needs actual finite-size original UTC geometry; snapshots or unlabeled times are not allowed")
                    _check_model_time_roles(raw, f)
                    ds=_subset(raw,field,{}).load()
                elif (hourly_native or clip_hour_scope) and not full:
                    ds=_native_hourly_centre_trial(row,field,stack)
                elif c13_fit_mode=="monthly" and not full:
                    ds=_native_cubic_interval_trial(row,field,stack)
                elif c13_fit_mode=="calibrated" and not full:
                    ds=_native_exact_spatial_snapshot(row,field,stack,keep_explicit_epoch=True)
                elif eqm_station_native and not full:
                    ds=_native_exact_spatial_snapshot(row,field,stack,keep_explicit_epoch=True)
                elif (native_exact_spatial or (native_metpy and native_metpy[1]["algorithm"]==METPY_RASTER_CLIP
                        and "observations" in native_station_fields and "target_grid" in resources)) and not full:
                    ds = _native_exact_spatial_snapshot(row,field,stack)
                elif (identifier in daily_sources or (weighted_area_roots and identifier in weighted_area_roots)) and not full:
                    ds = read_station_grid_trial(row, field, stack,
                            area_quantile=bool((area_trial_roots and identifier in area_trial_roots) or
                                               (weighted_area_roots and identifier in weighted_area_roots)))
                else:
                    affine_snapshot = identifier == affine_snapshot_source or identifier in affine_snapshot_extra
                    ds = (_small_residual_snapshot(row, field, stack, projected_calibration=affine_snapshot and affine_snapshot_projected,
                                                   point_calibration=affine_snapshot and native_point_affine,
                                                   max_cells=4096 if bounded_rf_fit and identifier==station_fit_snapshot else 2_000_000)
                          if not full and (observation_sources or affine_snapshot or identifier==station_fit_snapshot) else None)
                if sampled_affine_snapshot and identifier == affine_snapshot_source and ds is not None:
                    from ecodata.algorithms.workflow_station_ports import _INSTANTANEOUS, _utc_basis

                    field_data = ds[field["name"]]
                    role = str(ds.attrs.get("source_role", "")).strip().casefold()
                    if (role not in {"simulation", "model", "forecast", "model_estimate", "background"}
                            or str(field_data.attrs.get("temporal_semantics", "")).strip().casefold() not in _INSTANTANEOUS
                            or "time_bounds" in ds or ds.time.attrs.get("bounds")
                            or not _utc_basis(ds.attrs, field_data.attrs, ds.time.attrs)):
                        raise ValueError("Point-sampled station affine preview needs a documented modeled instantaneous UTC background")
                if ds is None and not full and identifier==pressure_median_root:
                    ds=read_pressure_trial(row,field,stack,_subset)
                if ds is None:
                    cubic_snapshot = identifier in native_cubic_sources
                    ds = _dataset(row, field, stack, full,
                                  spatial_trial=spatial_trial or patch_multiple is not None or cubic_snapshot,
                                  patch_multiple=patch_multiple, native_cubic_snapshot=cubic_snapshot)
            if identifier in daily_gauges:
                if sample_phase == "acceptance":
                    raise ValueError("正式验收的留出站点记录不能作为补缺输入")
                ds = check_daily_station_parent(ds, field["name"])
        rows_by_id[binding["id"]] = row
        reject_protected(ds)
        if binding.get("member_token"):
            ds = ds.assign_attrs(workflow_member_token=binding["member_token"], workflow_field_name=binding["variable"])
        name = field["name"]
        if identifier in observation_sources:
            mapped[identifier] = f"source:{i}"
            receipts.append(dict(public_source=identifier, execution_source=mapped[identifier],
                                 field_id=binding["field_id"], variable=name, dimensions=dict(ds.sizes),
                                 scope="independent_measured_train_parent", observation_rows=ds["value"].size))
            bundles.append(EcoDataBundle(ds))
            continue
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
                             scope="frozen_station_training" if scoped else sample_phase or ("full" if full else "development_window")))
        bundles.append(EcoDataBundle(ds))
    executable = deepcopy(graph)
    for node in executable["nodes"]:
        node["parents"] = [mapped.get(p, p) for p in node["parents"]]
    executable["output"] = mapped.get(graph["output"], graph["output"])
    source_name = primary_name
    primary_name = variable or source_name
    primary_ds = next((b.dataset for ref,b in zip(used,bundles)
                       if ref not in daily_gauges and primary_name in b.dataset), None)
    if primary_ds is None:
        from ecodata.algorithms.registered_graph import named_products
        if registry is None or primary_name not in named_products(executable, registry).values():
            raise ValueError("The requested output variable is absent from the bound sources")
        primary_ds = bundles[0].dataset
    else:
        source_name = primary_name
    primary = primary_ds[source_name]
    managed_ids = ({"fusion.residual"} if observation_sources else set()) | (STATION_GRID_ALGORITHMS if daily_sources else set())
    resource_graph = {**executable, "nodes":[node for node in executable["nodes"]
                                              if node["algorithm"] not in managed_ids]}
    distinct_area_point = (areal_quantile.public(executable) if daily_sources and not scoped
                           and primary.attrs.get("spatial_semantics")=="cell_mean" else None)
    if distinct_area_point:
        # Managed station preparation owns all four role-specific histories;
        # generic bias resource matching cannot interchange the two old fits.
        resource_graph={**resource_graph,"nodes":[]}
    generic_resources = dict(resources)
    if weighted_area_roots:
        if set(generic_resources)-{"historical_simulation","training_reference",native_weighted_eqm.SECOND}:
            raise ValueError("Weighted area EQM only takes the two separate original prior models and the independent area reference")
        resource_graph={**resource_graph,"nodes":[]}
        generic_resources={}
    if distinct_area_point and set(generic_resources)-{"training_reference","historical_simulation"}:
        raise ValueError("Area-to-point replay uses only its uniquely matched oldest area and separate station resources")
    if daily_sources and not any(registry.get(node["algorithm"]).spec.requires_training
                                 for node in resource_graph["nodes"] if registry is not None):
        for role in ("training_reference", "historical_simulation", "fitted_state"):
            generic_resources.pop(role, None)
    required_roles = needed_resources(resource_graph, registry)
    required_roles -= station_fit_resources.keys() | native_station_fields.keys()
    if eqm_station_native or clip_hour_scope or c13_kriging or c13_fit_mode:
        required_roles.discard("observations")
    training_nodes = [node for node in resource_graph["nodes"]
                      if registry is not None and registry.get(node["algorithm"]).spec.requires_training]
    from ecodata.algorithms.station_grid_area_affine import A as AREA_AFFINE, CONSUMERS as AREA_CONSUMERS

    fixed_area_affine = bool(len(training_nodes)==1 and len(executable["nodes"])==2
                             and training_nodes[0]["algorithm"]==AREA_AFFINE
                             and any(node["algorithm"] in AREA_CONSUMERS
                                     and len(node["parents"])==2 and node["parents"][0]==training_nodes[0]["id"]
                                     for node in executable["nodes"]))
    fixed_ratio_stage = bool(daily_sources and len(used) - len(daily_gauges) == 1
                             and "fitted_state" in generic_resources and len(training_nodes) == 1
                             and (training_nodes[0]["algorithm"] in {
                                 "bias.prior_series_ratio", "bias.prior_series_monthly_ratio"} or fixed_area_affine)
                             and len(training_nodes[0]["parents"]) == 1
                             and training_nodes[0]["parents"][0].startswith("source:"))
    from ecodata.algorithms import prior_affine_weighted as weighted_affine

    fixed_weighted_affine = (weighted_affine.index_roots(executable) if registry is not None and not scoped
                and not daily_sources and len(bundles)==2 and set(generic_resources)=={"fitted_state"} else None)
    fixed_fallback_roots = (_monthly_fallback_roots(executable) if registry is not None and not scoped
                            and not daily_sources and len(bundles) == 2
                            and set(generic_resources) <= {"fitted_state"} else None)
    from ecodata.algorithms.calendar_site_fallback import public_donor_index

    calendar_donor = (public_donor_index(executable) if registry is not None and not scoped
                      and not daily_sources and len(bundles) == 2 else None)
    from ecodata.algorithms import hourly_pair_to_calendar

    hour_pair=hourly_pair_to_calendar.public(graph)
    if hour_pair is not None:
        hmain,hpeer=(used.index(k) for k in hour_pair)
        if (bundles[hmain].dataset[primary_name].dims!=("time",)
                or bundles[hmain].dataset[primary_name].attrs.get("physical_variable")!="air_temperature"):
            hour_pair=None
        elif set(generic_resources)!={"training_reference"}:
            raise ValueError("Actual paired hourly calendar recovery needs one explicit independent earlier station resource")
        else:
            required_roles={"training_reference"}
    if calendar_donor is not None:
        if set(generic_resources) - {"training_reference"}:
            raise ValueError("Calendar fallback automatically fits only the independent earlier measured reference")
        required_roles = {"training_reference"}
    if fixed_ratio_stage:
        required_roles -= {"training_reference", "historical_simulation"}
        generic_resources = {role: fid for role,fid in generic_resources.items()
                             if role not in {"training_reference", "historical_simulation"}}
    if fixed_fallback_roots or fixed_weighted_affine:
        required_roles -= {"training_reference", "historical_simulation"}
    from ecodata.algorithms import legacy_daily_conservative_station as exact_native_area

    native_area_path = bool(daily_sources and not scoped and exact_native_area.public_route(executable))
    from ecodata.algorithms.station_grid_workflow import native_geometry_path

    native_station_geometry = native_geometry_path(executable) if daily_sources and not scoped else None
    from ecodata.algorithms import monthly_area_conservative as monthly_native_area

    native_monthly_area = bool(not scoped and len(bundles)==1 and monthly_native_area.route(executable) and
                               primary.attrs.get("spatial_semantics")=="cell_mean")
    if native_monthly_area:
        if set(generic_resources)-{"fitted_state","target_grid"}:
            raise ValueError("Native monthly-area route requires its retained earlier state and geometry, never live or scoring inputs")
        required_roles = {"fitted_state","target_grid"}
    from ecodata.algorithms import native_grid_station_prior as c12_station_prior

    if not scoped and c12_station_prior.public(executable):
        required_roles.add("target_grid")
    if native_area_path or native_station_geometry:
        required_roles.add("target_grid")
    missing_roles = required_roles - generic_resources.keys()
    if observation_sources and "observations" not in required_roles and "observations" in resources:
        raise ValueError("Use residual B's explicit station parent, not an unrelated observations resource")
    resource_index = calendar_donor if calendar_donor is not None else (fixed_fallback_roots[1] if fixed_fallback_roots else None)
    resource_primary = bundles[resource_index].dataset if resource_index is not None else primary_ds
    grid_history = [] if not scoped and registry is not None and any(
        registry.get(node["algorithm"]).spec.input_contract.get("training_resource_profile") == "prior_labeled_grid_cells"
        for node in executable["nodes"]) else None
    if grid_history is not None:
        missing_roles.add("training_reference")
    discovered = {} if scoped else _find_task_resources(scan, [b for b in bindings if b["field_id"] not in observation_fields],
                                                         missing_roles, resource_primary, primary_name, full, grid_history=grid_history)
    parameters = dict(task_parameters or {})
    if sample_window is not None:
        # The bridge sees only the validated phase assignment, not a list of
        # successfully loaded labels that could hide missing in-window data.
        parameters["_workflow_calendar_window"] = (sample_window.start, sample_window.stop, sample_window.members)
        from ecodata.algorithms import hourly_min_nearest
        if sample_phase=="acceptance" and root_for(graph,hourly_min_nearest.A,hourly_min_nearest.B):
            parameters[hourly_min_nearest.LOCKED_WINDOW]=sample_window
        from ecodata.algorithms.prior_graph_replay import CALENDAR_REPLAY_ALGORITHMS, OPT_IN, selected_station_affine_graph
        if (any(node["algorithm"] == "bridge.select_time" for node in executable["nodes"])
                and (selected_station_affine_graph(executable)
                     or any(node["algorithm"] in CALENDAR_REPLAY_ALGORITHMS
                            and node["parameters"].get(OPT_IN) is True for node in executable["nodes"]))):
            from .workflow_sampling import _clock
            if len(used) != 1:
                raise ValueError("Calendar replay requires one verified original application source")
            binding = supplied[used[0]]
            clock = _clock(*_field(scan, binding), binding["field_id"])
            if clock is None or len(clock["labels"]) not in (365, 366):
                raise ValueError("Calendar replay requires a complete checked year of application labels")
            # Read coordinate / split metadata only; numerical input remains limited to the current window.
            parameters["_workflow_prior_calendar_labels"] = tuple(str(value) for value in clock["labels"])
    if any(node["algorithm"] == "fusion.uncertainty_weighted" for node in graph["nodes"]):
        candidates = [b for b in bindings if not b.get("protected")
                      and b.get("resource_role") == "output_uncertainty"
                      and (uncertainty_field is None or b["field_id"] == uncertainty_field)]
        if uncertainty_field is not None and not candidates:
            raise ValueError("输出不确定度没有对应到可用的已核验字段")
        if len(candidates) > 16:
            raise ValueError("输出不确定度匹配候选过多；未自动选择")
        distinct = set()
        loaded = []
        size = 0
        for binding in candidates:
            fid = binding["field_id"]
            if fid in distinct:
                continue
            distinct.add(fid)
            if binding["id"] in used:
                raise ValueError("输出不确定度是独立附属资源，不能作为数值算法父节点")
            dataset = _workflow_product_uncertainty(scan, binding, stack, sample_window)
            if dataset is None:
                continue
            size += dataset.uncertainty.size
            if size > 4_000_000:
                raise ValueError("匹配的不确定度数据超过试跑预算；未自动截短物理时空支持")
            loaded.append(dataset)
        if loaded:
            parameters["workflow_uncertainty_candidates"] = tuple(loaded)
            starts = [time[0] for row in rows_by_id.values() if (time := row.get("time_coverage"))
                      and len(time) >= 4 and time[3] in {"gregorian", "standard", "proleptic_gregorian"}]
            if starts:
                parameters["workflow_application_start"] = pd.Timestamp(min(starts), unit="s").isoformat()
    elif uncertainty_field:
        raise ValueError("输出不确定度只能匹配本图中实际需要它的加权融合步骤")
    series_ids = {"bridge.station_series", "reconstruction.daily_linear", "reconstruction.daily_nearest",
                  "reconstruction.daily_ffill", "baseline.temporal_hour_median", "baseline.temporal_calendar_knn"}
    nodes_by_id = {node["id"]: node for node in graph["nodes"]}
    calendar_recovery = any(
        node["algorithm"] in {"temporal.semantic", "temporal.semantic_resample", "temporal.xclim_statistics",
                             "temporal.raster_nearest", "constraint.series_nonnegative",
                             "fusion.series_missing_fallback"}
        and any(nodes_by_id.get(parent, {}).get("algorithm") == "reconstruction.daily_month_mean"
                for parent in node["parents"])
        for node in graph["nodes"])
    if (sampled_hourly_workflow or scoped_grid_hourly_workflow or calendar_recovery
            or any(node["algorithm"] in series_ids for node in graph["nodes"])):
        from .workflow_auto_ports import is_measured_station_parent
        from ecodata.algorithms.station_series import station_target_from_dataset

        targets = []
        for item in bindings:
            if (item.get("protected") or item.get("training_view")
                    or station_target_field and item["field_id"] != station_target_field):
                continue
            if not (item.get("resource_role") == "station_series_target" or is_measured_station_parent(item)):
                continue
            record, field = _field(scan, item)
            if (record["format"] not in {"NetCDF", "HDF5", "HDF5-NetCDF"}
                    or not sampling_plan.member_available(record)):
                continue
            raw = stack.enter_context(xr.open_dataset(stack.enter_context(local_member(record)), cache=False))
            reject_protected(raw[[field["name"]]])
            try:
                target = station_target_from_dataset(raw, field["name"])
            except (EcoDataError, ValueError, KeyError):
                if station_target_field:
                    raise
                continue
            if target not in targets:
                targets.append(target)
        if len(targets) == 1:
            parameters["verified_station_target"] = targets[0]
        elif station_target_field or len(targets) > 1:
            raise ValueError("单站转换需要可核验且唯一的站点位置、坐标参考与身份，未自动选用")
    elif station_target_field:
        raise ValueError("此算法图没有需要单站时序的步骤")
    if any(node["algorithm"] == "bias.station_affine" for node in graph["nodes"]):
        if calibration_field and sample_phase == "acceptance":
            raise ValueError("正式验收不得用此校准观测端口拟合；需要另外绑定独立应用条件")
        if sample_phase != "acceptance":
            candidates = [item for item in bindings if not item.get("protected")
                          and item.get("resource_role") == "calibration_observations"
                          and (calibration_field is None or item["field_id"] == calibration_field)]
            main_id = primary_ds.attrs.get("source_id")
            candidates = [item for item in candidates if item.get("ecodata_resource_for") == main_id
                          and item.get("ecodata_resource_variable") == primary_name and main_id]
            if len(candidates) > 1 or calibration_field and not candidates:
                raise ValueError("未找到唯一且绑定当前 A 来源的独立校准观测")
            if candidates:
                candidate, = candidates
                if candidate["id"] in used or candidate["field_id"] in resources.values():
                    raise ValueError("独立校准观测不能同时送入上游格网或与上游训练观测复用")
                # The measured reader checks original file metadata, split, time,
                # quantity, station IDs, coordinate reference and QC.
                checked_fallback=(modeled_affine_pair is not None and
                           supplied[modeled_affine_pair[1]].get("resource_role")==modeled_affine.DONOR)
                definition=primary_ds[primary_name].attrs.get("physical_definition") if checked_fallback else None
                if checked_fallback and not definition:
                    raise ValueError("Fallback affine needs the stated physical surface quantity of the original model")
                _, _, measured = _workflow_measured_parent(scan, {**candidate,"resource_role":"observations"},
                    stack, full=full, sample_window=sample_window, sample_phase=sample_phase,
                    strict_train=checked_fallback,exact_measured_role="calibration_observations" if checked_fallback else None,
                    required_physical_definition=definition)
                parameters["calibration_observations"] = measured
    elif calibration_field:
        raise ValueError("独立站点校准观测只用于相应的站点线性订正节点")
    target_lat = target_lon = target_clock = None
    declared = {}
    for role, fid in {**discovered, **generic_resources}.items():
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
        if measured_centres and role=="observations":
            from pyproj import CRS
            from ecodata.io.structures import table_frame

            _,_,cohort=_workflow_measured_parent(scan,binding,stack,full=full,sample_window=sample_window,
                sample_phase=sample_phase,strict_train=True,exact_measured_role="observations")
            if not CRS.from_user_input(cohort.attrs["crs"]).equals(CRS.from_epsg(4326),ignore_axis_order=True):
                raise ValueError("Station centre workflow needs original measured WGS84 stations")
            centre_station_rows=table_frame(cohort)
            centre_station_rows.attrs.update(cohort.attrs,crs="EPSG:4326")
            parameters["observation_crs"]="EPSG:4326"
            continue
        if scoped_ordinary_centres and role in {ordinary_intermediate_role,"target_grid"}:
            row,field=_field(scan,binding)
            if (scoped or binding.get("resource_role")!=role
                    or binding.get("ecodata_resource_provenance")!="geometry"
                    or binding.get("ecodata_resource_for")!=primary_ds.attrs.get("source_id")
                    or binding.get("ecodata_resource_variable")!=primary_name
                    or row["format"] not in {"NetCDF","HDF5","HDF5-NetCDF"} or row["ref"][1] or row.get("containers")):
                raise ValueError("Ordinary centres need checked independent original NetCDF geometry-only fields")
            raw=stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row))))
            reject_protected(raw[[field["name"]]])
            if (raw.attrs.get("ecodata_resource_role")!=role
                    or raw.attrs.get("ecodata_resource_provenance")!="geometry"
                    or raw.attrs.get("ecodata_resource_for")!=primary_ds.attrs.get("source_id")
                    or raw.attrs.get("ecodata_resource_variable")!=primary_name):
                raise ValueError("Ordinary centre source file does not match its approved geometry role")
            from ecodata.algorithms.metpy_centre_handoff import AREA,_geometry, _axes

            real_area=(graph["nodes"][0]["algorithm"] in AREA and role==ordinary_intermediate_role)
            ds=raw[field["name"]].coords.to_dataset().assign_attrs(raw.attrs)
            if real_area:
                for axis in ("lat","lon"):
                    c=ds.coords.get(axis)
                    name=(c.attrs.get("bounds") or c.encoding.get("bounds")) if c is not None else None
                    if (not name or name not in raw or raw[name].ndim!=2 or raw[name].size>512
                            or raw[name].dims[0]!=axis):
                        raise ValueError("Conservative centre geometry needs explicit approved native footprints")
                    reject_protected(raw[[name]])
                    ds[name]=raw[name]
            ds=_geometry(ds,"Declared raster target",allow_area_bounds=real_area)
            y,x=_axes(ds)
            parameters[role]=ds
            if role=="target_grid":target_lat,target_lon=tuple(y),tuple(x)
            continue
        if (role=="target_grid" and native_metpy is not None
                and native_metpy[0]["algorithm"]=="station.metpy_cressman"
                and native_metpy[1]["algorithm"]=="temporal.xclim_statistics"
                and native_metpy[1]["parameters"].get("target_frequency")=="MS"):
            from ecodata.algorithms.native_metpy_daily import _axes

            row,field=_field(scan,binding)
            if (binding.get("resource_role")!="target_grid" or binding.get("ecodata_resource_provenance")!="geometry"
                    or row["format"] not in {"NetCDF","HDF5","HDF5-NetCDF"} or row["ref"][1] or row.get("containers")):
                raise ValueError("Calendar Cressman needs an explicitly linked original bounded geometry file")
            raw=stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row)),cache=False))
            reject_protected(raw[[field["name"]]])
            if (raw.attrs.get("ecodata_resource_role")!="target_grid"
                    or raw.attrs.get("ecodata_resource_provenance")!="geometry"
                    or raw.attrs.get("ecodata_resource_for")!=primary_ds.attrs.get("source_id")
                    or raw.attrs.get("ecodata_resource_variable")!=primary_name):
                raise ValueError("Calendar Cressman target does not belong to the actual model/field")
            grid=_axes(raw[field["name"]].coords.to_dataset().assign_attrs(raw.attrs))
            parameters["target_grid"]=grid
            target_lat,target_lon=tuple(grid.lat.values),tuple(grid.lon.values)
            continue
        if role==EQM_ORDINARY_TARGET and eqm_station_native:
            row,field=_field(scan,binding)
            if row["format"] not in {"NetCDF","HDF5","HDF5-NetCDF"} or row["ref"][1] or row.get("containers"):
                raise ValueError("EQM Ordinary residual requires independent original NetCDF geometry")
            target=stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row)),cache=False))
            if (binding.get("resource_role")!=role or target.attrs.get("ecodata_resource_role")!=role
                    or target.attrs.get("ecodata_resource_provenance")!="geometry"
                    or target.attrs.get("ecodata_resource_for")!=primary_ds.attrs.get("source_id")
                    or target.attrs.get("ecodata_resource_variable")!=primary_name):
                raise ValueError("EQM Ordinary residual target identity or required role differs")
            reject_protected(target[[field["name"]]])
            par=target[field["name"]].coords.to_dataset().assign_attrs(target.attrs)
            if set(par.coords)!={"lat","lon"} or not 4<=par.sizes["lat"]*par.sizes["lon"]<=40000:
                raise ValueError("EQM Ordinary requires bounded independently declared target centres")
            parameters[role]=par
            target_lat,target_lon=tuple(par.lat.values),tuple(par.lon.values)
            continue
        if role in SECONDARY_GEOMETRIES:
            row, field = _field(scan, binding)
            if (role != terminal_geometry or scoped or binding.get("resource_role") != role
                    or binding.get("ecodata_resource_provenance") != "geometry"
                    or binding.get("ecodata_resource_for") != primary_ds.attrs.get("source_id")
                    or binding.get("ecodata_resource_variable") != primary_name
                    or row["format"] not in {"NetCDF", "HDF5", "HDF5-NetCDF"} or row["ref"][1] or row.get("containers")):
                raise ValueError("Scoped raster target needs a checked independent geometry-only NetCDF field")
            raw = stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row))))
            reject_protected(raw[[field["name"]]])
            declared_coords = raw[field["name"]].coords.to_dataset()
            if (set(declared_coords.coords) not in ({"lat", "lon"}, {"lat", "lon", "time"})
                    or not (0 < declared_coords.sizes.get("lat",0) * declared_coords.sizes.get("lon",0) <= 40_000)):
                raise ValueError("Scoped geometry needs a bounded native lat/lon grid, optionally at one UTC instant")
            metadata = dict(raw.attrs)
            if role in CUBIC_GEOMETRIES:
                metadata.pop("workflow_staged_cubic_target_utc",None)
                metadata["workflow_staged_cubic_target_checked"]=True
                if "time" in declared_coords.coords:
                    from ecodata.algorithms.raster_reconstruction_task import _utc_declared

                    axis = declared_coords.time
                    if (axis.ndim or axis.dtype.kind != "M" or np.isnat(axis.values)
                            or not _utc_declared(raw,axis)):
                        raise ValueError("Scoped cubic target clock must be one documented UTC instant")
                    metadata["workflow_staged_cubic_target_utc"]=str(axis.values.astype("datetime64[ns]"))
                    declared_coords=declared_coords.drop_vars("time")
            parameters[role] = declared_coords.assign_attrs(metadata)
            continue
        if role=="sample_points" and native_point_geometry is not None:
            row,field=_field(scan,binding)
            if (scoped or binding.get("resource_role")!=role or binding.get("ecodata_resource_provenance")!="geometry"
                    or binding.get("ecodata_resource_for")!=primary_ds.attrs.get("source_id")
                    or binding.get("ecodata_resource_variable")!=primary_name
                    or row["format"] not in {"NetCDF","HDF5","HDF5-NetCDF"} or row["ref"][1] or row.get("containers")):
                raise ValueError("Hourly point sampling needs a checked linked independent geometry-only NetCDF field")
            raw=stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row)),cache=False))
            reject_protected(raw[[field["name"]]])
            point_geometry=raw[field["name"]].coords.to_dataset().assign_attrs(raw.attrs)
            parameters[live_temporal_geometry.SURVEY]=point_geometry
            continue
        if role not in {"target_grid", "target_time", "sample_points"}:
            if area_snapshot and role=="coarse_reference":
                row,field=_field(scan,binding)
                ds=read_area_snapshot(row,field,stack,limit=4096)
            else:
                ds = _resource_field(scan,binding,"historical_simulation" if role=="fallback_donor_history" else role,
                                      stack,full,bindings)
            if role=="training_reference" and (c13_fit_mode=="calibrated" or native_monthly_minimum.public(graph) or (native_metpy and native_metpy[1]["algorithm"]==BARNES_DYNAMIC)):
                # Physical sensor IDs exist in the original earlier measured
                # centre lattice; _subset's generic value preview omits them.
                row,_=_field(scan,binding)
                if row["format"] not in {"NetCDF","HDF5","HDF5-NetCDF"} or row["ref"][1] or row.get("containers"):
                    raise ValueError("Scoped native fit needs actual earlier surveyed NetCDF sensors")
                raw_prior=stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row)),cache=False))
                for metadata in ("station_id","qc_flag"):
                    if metadata in raw_prior:
                        x=raw_prior[metadata]
                        if (not set(x.dims)<={"time","lat","lon"} or x.size>262144
                                or any(a not in ds.dims or not np.array_equal(ds[a],x[a]) for a in x.dims)):
                            raise ValueError("Earlier surveyed sensor metadata do not match their actual physical support")
                        reject_protected(raw_prior[[metadata]])
                        ds[metadata]=x
            declared[role] = (ds, dict(status="BOUND", method="declared_task_field" if role in discovered else "task_field", field_id=fid,
                                      variable_name=binding["variable"]))
            continue
        if not scoped:
            row, field = _field(scan, binding)
            ds = datasets.get(fid)
        hourly_point_scope = role == "sample_points" and sampled_hourly_workflow
        sampled_affine_geometry = role == "sample_points" and sampled_affine_snapshot
        if (not scoped and (role in {"target_grid", "target_time"} or hourly_point_scope or sampled_affine_geometry)
                and row["format"] in {"NetCDF", "HDF5", "HDF5-NetCDF"}):
            if not full and (row["ref"][1] or row.get("containers")) and not sampling_plan.member_available(row):
                raise ValueError("A seekable dataset is required to bind a target axis")
            raw = stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row))))
            reject_protected(raw[[field["name"]]])
            if role=="target_time" and c13_kriging:
                from ecodata.algorithms.native_nearest_edk import _identity

                x=raw[field["name"]]
                if (x.dims!=("time",) or set(x.coords)!={"time"} or {"time_bounds","time_bnds"}&set(raw)
                        or not _identity(raw) or _identity(raw)==_identity(primary_ds)
                        or raw.attrs.get("ecodata_resource_role")!="target_time"
                        or raw.attrs.get("ecodata_resource_provenance")!="geometry"
                        or raw.attrs.get("ecodata_resource_for")!=primary_ds.attrs.get("source_id")
                        or raw.attrs.get("ecodata_resource_variable")!=primary_name):
                    raise ValueError("Kriging target UTC must be an independent original time-only resource with matching declared role")
                _check_model_time_roles(raw, x)
            ds = raw[field["name"]].coords.to_dataset().assign_attrs(raw.attrs)
            if hourly_point_scope:
                axes = (ds.coords.get("lat"), ds.coords.get("lon"))
                if (not ds.attrs.get("crs") or any(axis is None or axis.ndim != 1 or axis.size != 1 for axis in axes)
                        or axes[0].dims != axes[1].dims):
                    raise ValueError("Hourly sampled station requires one checked latitude/longitude geometry and CRS")
            if sampled_affine_geometry:
                from math import prod

                axes = (ds.coords.get("lat"), ds.coords.get("lon"))
                if (not ds.attrs.get("crs")
                        or any(axis is None or axis.ndim != 1 or axis.dtype.kind not in "iuf" for axis in axes)
                        or (axes[0].size if axes[0].dims == axes[1].dims else prod(axis.size for axis in axes)) > 40_000
                        or any(not np.isfinite(axis).all() for axis in axes)):
                    raise ValueError("Point-sampled station affine requires bounded finite sampled coordinates and a checked CRS")
            if role == "target_grid":
                if sampled_affine_snapshot:
                    target_axes = (ds.coords.get("lat"), ds.coords.get("lon"))
                    if (not ds.attrs.get("crs")
                            or any(axis is None or axis.ndim != 1 or axis.size < 2 for axis in target_axes)
                            or target_axes[0].size * target_axes[1].size > 40_000):
                        raise ValueError("Point-sampled station affine requires a bounded target grid with a checked CRS")
                for axis in ("lat", "lon", "x", "y"):
                    if axis not in ds.coords:
                        continue
                    bounds = ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")
                    if bounds and bounds in raw:
                        if raw[bounds].size > 2_000_000:
                            raise ValueError("目标网格边界超出可核验的试跑预算")
                        ds[bounds] = raw[bounds]
        elif ds is None:
            ds = _dataset(row,field,stack,full)
        reject_protected(ds)
        if role == "target_grid":
            axes = next((pair for pair in (("lat","lon"),("y","x"))
                         if all(axis in ds.coords and ds[axis].dims == (axis,) for axis in pair)), None)
            if not axes:
                raise ValueError(f"Target field {fid} has no rectilinear grid")
            bounds = tuple(name for axis in axes
                           if (name := ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")) and name in ds)
            grid = ds[[*axes, *dict.fromkeys(bounds)]]
            if staged_geometries and "time" in grid.coords:
                # The upstream resource supplies spatial coordinates only.
                # Verify its optional clock without giving the spatial kernel
                # a scalar time coordinate that it might try to index.
                from ecodata.algorithms.raster_reconstruction_task import _utc_declared

                given, actual = grid.time, primary_ds[source_name].coords.get("time")
                if (actual is None or given.ndim or given.dtype.kind != "M" or actual.dtype.kind != "M"
                        or actual.size != 1 or np.isnat(given.values) or np.isnat(actual.values).any()
                        or not _utc_declared(grid,given) or not _utc_declared(primary_ds,primary_ds[source_name])
                        or given.values != np.asarray(actual.values).reshape(-1)[0]):
                    raise ValueError("Scoped resampling upstream geometry UTC differs from the native model")
                grid = grid.drop_vars("time")
            if not full and (spatial_trial or native_fallback_cubic):
                for axis in axes:
                    if axis not in primary_ds.coords:
                        continue
                    coord = primary_ds[axis]
                    low, high = float(coord.min()), float(coord.max())
                    if (not native_fallback_cubic and "source_elevation" not in required_roles
                            and coord.dims == (axis,) and coord.size > 1):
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
            if sample_window is not None:
                clock = clock.isel(time=sample_window.indices(clock.time.values))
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
    if (target_lat is None and target_lon is None and "calibration_observations" in parameters
            and any(node["algorithm"] == "station.pykrige_ordinary" for node in graph["nodes"])
            and all(axis in primary_ds.coords and primary_ds[axis].dims == (axis,)
                    and primary_ds.sizes[axis] >= 2 for axis in ("lat", "lon"))
            and primary_ds.attrs.get("crs")):
        target_lat, target_lon = tuple(primary_ds.lat.values), tuple(primary_ds.lon.values)
        parameters["calibration_target_is_native_grid"] = True
    if target_clock is not None and c13_kriging:
        from ecodata.algorithms.raster_linear_baseline_successor import TARGETS
        from ecodata.algorithms.raster_reconstruction_task import _utc_declared

        labels=target_clock.time
        if (scoped_kriging_hourly(graph)[1]["parameters"].get(TARGETS)
                or not _utc_declared(target_clock,labels)
                or labels.dims!=("time",) or labels.dtype.kind!="M" or np.isnat(labels.values).any()
                or labels.attrs.get("bounds") or labels.encoding.get("bounds")
                or target_clock.attrs.get("temporal_semantics")!="instantaneous"):
            raise ValueError("Hourly kriging query requires only original identified instantaneous UTC target labels, not another spatial geometry or interval clock")
        parameters[TARGETS]=[str(pd.Timestamp(value)) for value in labels.values]
        target_clock=None
    if target_clock is not None:
        raster_time_algorithms = {"temporal.raster_linear", "temporal.raster_nearest", "fusion.visible_anchor_residual"}
        if any(node["algorithm"] in raster_time_algorithms for node in graph["nodes"]):
            parameters["raster_target_times"] = [str(pd.Timestamp(value)) for value in target_clock.time.values]
        if "target_grid" in parameters:
            grid = parameters["target_grid"]
            if target_clock.attrs.get("crs") and grid.attrs.get("crs") != target_clock.attrs["crs"]:
                raise ValueError("Target time and grid resources declare conflicting CRS")
            parameters["target_grid"] = grid.assign_coords(time=target_clock.time)
        else:
            parameters["target_grid"] = target_clock
    if snapshot_fallback is not None:
        method,geom_ref,primary_ref=snapshot_fallback
        if target_lat is not None or target_lon is not None or {"target_grid","target_z","vertical_unit"}&parameters.keys():
            raise ValueError("Scoped fallback uses only the verified actual native primary geometry, never a secondary target override")
        src=bundles[used.index(geom_ref)].dataset
        dst=bundles[used.index(primary_ref)].dataset
        target_lat,target_lon,model_geometry=exact_fallback.target_parameters(method,src,dst,primary_name)
        parameters.update(model_geometry)
    kind = primary.attrs.get("data_kind") or "continuous"
    if primary.attrs.get("spatial_semantics") == "cell_total" and kind in {"continuous", "cell_total"}:
        kind = "cell_total"
    if independent_centre_residual:
        from ecodata.algorithms.metpy_measured_residual import RESOURCE,RESULT_TARGET

        mid=parameters.pop(ordinary_intermediate_role)
        final=parameters["target_grid"]
        if "time" in mid.coords:
            from ecodata.algorithms.metpy_centre_handoff import _checked_clock
            from ecodata.algorithms.raster_reconstruction_task import _utc_declared

            active=primary_ds[primary_name]
            if ("time" not in active.coords or active.time.ndim or active.time.dtype.kind!="M"
                    or not _utc_declared(primary_ds,active) or active.attrs.get("temporal_semantics")!="instantaneous"
                    or any(t.attrs.get("bounds") or t.encoding.get("bounds") for t in (active.time,mid.time))):
                raise ValueError("Intermediate spatial centre geometry requires the already verified model UTC, not a second clock")
            _checked_clock(mid,active)
            if graph["nodes"][0]["algorithm"] in {"spatial.xarray_cubic","raster_task.spatial.xarray_cubic","spatial.xarray_mean"}:
                # The horizontal numeric kernel receives only centre axes, never a new clock.
                mid=mid.drop_vars("time")
        if centre_station_rows is None or final.attrs.get("source_role")!="target_geometry":
            raise ValueError("Scoped measured station residual needs its separate original measured table and approved target-geometry role")
        parameters.update({RESOURCE:centre_station_rows,RESULT_TARGET:final,"target_grid":mid})
        target_lat,target_lon=tuple(mid.lat.values),tuple(mid.lon.values)
        centre_station_rows=None
    context = AlgorithmContext(tuple(bundles), primary_name, kind,observations=centre_station_rows,
                               parameters=parameters, target_lat=target_lat, target_lon=target_lon)
    from ecodata.algorithms.projected_native_spatial import projection_authority

    context=projection_authority(context,executable)
    if weighted_area_roots:
        from .workflow_primary_area_eqm import bind as bind_weighted_area_eqm

        context=bind_weighted_area_eqm(context,[mapped[k] for k in weighted_area_roots],scan,
                            bindings,[rows_by_id[k] for k in weighted_area_roots],stack,full=full)

    if (root_for(executable,pressure_nonnegative.A,pressure_nonnegative.B)
            or root_for(executable,"constraint.series_nonnegative","vertical.metpy")
            or root_for(executable,"raster_task.nonnegative","baseline.temporal_nearest")
            or root_for(executable,"raster_task.nonnegative","vertical.metpy")
            or root_for(executable,"constraint.series_nonnegative","raster_task.spatial.nearest")
            or root_for(executable,"baseline.temporal_nearest","raster_task.nonnegative")):
        context=pressure_nonnegative.documented_model_floor(context)
    if (len(pair)==2 and pair[0]["algorithm"]=="raster_task.nonnegative"
            and pair[1]["algorithm"]=="bias.station_affine" and pair[1]["parents"]==[pair[0]["id"]]
            and pair[0]["parents"]==[affine_snapshot_source] and len(context.sources)==1
            and parameters.get("calibration_observations") is not None):
        from ecodata.algorithms.raster_reconstruction_task import _utc_declared
        from ecodata.engines.units import UnitEngine

        # Only this finite original modeled PM2.5 snapshot has a verified
        # physical zero floor. Do not infer permission from a display name.
        ds=context.sources[0].dataset
        f=ds[primary_name]
        if (f.dims==("lat","lon") and f.attrs.get("physical_variable")=="mass_concentration_of_pm2p5_ambient_aerosol_in_air"
                and UnitEngine().equivalent(f.attrs.get("units"),"ug m-3")
                and f.attrs.get("temporal_semantics")=="instantaneous" and ds.attrs.get("crs")=="EPSG:4326"
                and ds.attrs.get("source_role") in {"model","simulation","forecast","model_estimate"}
                and "time" in f.coords and not f.time.ndim and f.time.dtype.kind=="M" and not np.isnat(f.time.values)
                and _utc_declared(ds,f) and not f.time.attrs.get("bounds") and "time_bounds" not in ds
                and np.isfinite(f).all()):
            context=replace(context,model_constraints={**context.model_constraints,"nonnegative":True})
    from ecodata.algorithms.hourly_raster_station_successors import NONNEG, FFILL, KNN, PARTICULATE
    f=primary_ds.get(primary_name)
    if (not scoped and one_optional_series and operations[0]==NONNEG and operations[-1] in {FFILL,KNN}
            and f is not None and f.dims==("time","lat","lon") and f.attrs.get("physical_variable")==PARTICULATE
            and primary_ds.attrs.get("source_role") in {"forecast","simulation","model"}):
        from ecodata.engines.units import UnitEngine

        if UnitEngine().equivalent(f.attrs.get("units"),"ug m-3"):
            context=replace(context,model_constraints={**context.model_constraints,"nonnegative":True,"unit":f.attrs["units"]})
    if scoped:
        from .station_workflow_views import bind_observation_port
        context = bind_observation_port(context, executable, registry)
        if context.observations is not None:
            for receipt, source in zip(receipts, context.sources):
                receipt["bound_dimensions"] = dict(source.dataset.sizes)
                receipt["observation_epoch_utc"] = pd.Timestamp(context.observations.time.iloc[0]).isoformat()
                receipt["observation_rows_used"] = len(context.observations)
    if primary_name in primary_ds or declared or missing_roles:
        primary_source = next(supplied[ref] for ref in used
                              if ref not in daily_gauges and supplied[ref]["variable"] == source_name)
        primary_row = rows_by_id[primary_source["id"]]
        if not scoped and not station_fit_resources:
            def uploaded_grid_history():
                for binding in grid_history or ():
                    if binding["field_id"] == resources.get("training_reference"):
                        continue
                    dataset = _resource_field(scan, binding, "training_reference", stack, full, bindings)
                    yield dataset, dict(file=_field(scan, binding)[0]["name"],
                                        field_id=binding["field_id"], method="uploaded_task_field", status="BOUND")

            if (fallback_route:=fallback_shape(executable)) is not None and "fallback_donor_history" in declared:
                from .workflow_train010 import earlier_fallback

                start,_,primary_index=fallback_route
                indices=tuple(int(k[7:]) for k in start["parents"])
                resources_only=[next(item.get("member_token") for item in bindings if item["field_id"]==fid)
                                for k,fid in generic_resources.items() if k in
                                {"fallback_donor_history","training_reference","historical_simulation"}]
                original_members=[supplied[used[i]].get("member_token") for i in indices]
                if not all((*resources_only,*original_members)) or len(set((*resources_only,*original_members)))!=5:
                    raise ValueError("Fallback DQM requires physically distinct original members in all five roles")
                context=earlier_fallback(context,declared,indices,primary_index,[rows_by_id[used[i]] for i in indices])
            elif c13_fit_mode=="calibrated":
                from .workflow_train013 import retain_calibration_history

                context=retain_calibration_history(context,declared)
            elif eqm_station_native:
                from .workflow_metpy_daily import earlier_eqm_grid

                context=earlier_eqm_grid(context,declared)
            elif hour_pair is not None:
                if set(declared)!={"training_reference"}:
                    raise ValueError("Actual paired hourly model fallback requires one earlier thermometer")
                earlier=next(x for x in bindings if x["field_id"]==generic_resources["training_reference"])
                members=[x.get("member_token") for x in (*[supplied[k] for k in hour_pair],earlier)]
                if not all(members) or len(set(members))!=3:
                    raise ValueError("Both actual forecast files and their independent earlier thermometer must be distinct")
                ready=attach_resources(replace(context,sources=(bundles[hmain],)),declared,scan,resource_graph,registry,
                       rows_by_id[used[hmain]],stack,full=full,sample_window=sample_window,sample_phase=sample_phase,use_catalogue=False)
                context=replace(ready,sources=tuple(ready.sources[0] if j==hmain else q for j,q in enumerate(bundles)))
            elif calendar_donor is not None:
                if set(declared) != {"training_reference"}:
                    raise ValueError("Calendar fallback requires the uniquely bound earlier measured reference for its actual donor input")
                ref, _ = declared["training_reference"]
                donor, peer = bundles[calendar_donor].dataset,bundles[1-calendar_donor].dataset
                donor_id, peer_id = donor.attrs.get("source_id"),peer.attrs.get("source_id")
                if (not donor_id or not peer_id or donor_id == peer_id
                        or ref.attrs.get("ecodata_resource_for") != donor_id
                        or ref.attrs.get("ecodata_resource_variable") != primary_name):
                    raise ValueError("Calendar fallback prior must explicitly identify the actual donor source and variable, not the modeled primary")
                ready = attach_resources(replace(context,sources=(bundles[calendar_donor],)),declared,scan,
                         resource_graph,registry,rows_by_id[used[calendar_donor]],stack,full=full,
                         sample_window=sample_window,sample_phase=sample_phase,use_catalogue=False)
                context = replace(ready,sources=tuple(ready.sources[0] if i==calendar_donor else bundle
                                                     for i,bundle in enumerate(bundles)))
            elif (measured_backup := _selected_affine_measured_backup(executable)) is not None:
                mi,bi=measured_backup
                expected={"historical_simulation","training_reference"}
                if set(declared)!=expected:
                    raise ValueError("Station affine fallback needs both original earlier model and independent measured histories")
                originals=[supplied[used[i]] for i in (mi,bi)]
                earlier=[next(x for x in bindings if x["field_id"]==generic_resources[k]) for k in sorted(expected)]
                members=[x.get("member_token") for x in (*originals,*earlier)]
                if not all(members) or len(set(members))!=len(members):
                    raise ValueError("Station affine fallback model and measured roles cannot reuse original source members")
                ready=attach_resources(replace(context,sources=(bundles[mi],)),declared,scan,resource_graph,registry,
                     rows_by_id[used[mi]],stack,full=full,sample_window=sample_window,sample_phase=sample_phase,
                     use_catalogue=False)
                context=replace(ready,sources=tuple(ready.sources[0] if i==mi else b for i,b in enumerate(bundles)))
            elif (dual := _selected_two_model_affine(executable)) is not None:
                vscope,mi,pi=dual
                from ecodata.algorithms.two_original_station_affine import PEER
                from ecodata.algorithms.prior_graph_replay import _training_only,_window
                from ecodata.algorithms.resource_preparation import _clock

                expected={"historical_simulation","training_reference",PEER}
                if set(declared)!=expected:
                    raise ValueError("Two-model station calibration needs both earlier original simulations and independent measured history")
                raw=[bundles[i].dataset for i in (mi,pi)]
                controls=[next(x for x in bindings if x["field_id"]==generic_resources[k]) for k in sorted(expected)]
                originals=[supplied[used[i]] for i in (mi,pi)]
                members=[x.get("member_token") for x in (*controls,*originals)]
                if not all(members) or len(set(members))!=5:
                    raise ValueError("Two-model station calibration needs distinct original file members for both live inputs and all three training inputs")
                secondary,receipt=declared[PEER]
                _training_only(secondary,primary_name,PEER)
                if (secondary.attrs.get("source_id")!=raw[1].attrs.get("source_id")
                        or secondary.attrs.get("ecodata_resource_for")!=raw[1].attrs.get("source_id")
                        or secondary.attrs.get("ecodata_resource_variable")!=primary_name):
                    raise ValueError("The secondary earlier source belongs to a different original station model")
                ends=[]
                for i,d in zip((mi,pi),raw):
                    f=rows_by_id[used[i]]
                    starts=f.get("time_coverage")
                    ends.append(pd.Timestamp(starts[0],unit="s") if starts else _clock(d[primary_name])[0])
                _window(secondary,primary_name,min(ends))
                ready=attach_resources(replace(context,sources=(bundles[mi],)),
                     {k:v for k,v in declared.items() if k!=PEER},scan,resource_graph,registry,
                     rows_by_id[used[mi]],stack,full=full,sample_window=sample_window,sample_phase=sample_phase,
                     use_catalogue=False)
                prep=ready.parameters.get("resource_preparation",{})
                context=replace(ready,sources=tuple(ready.sources[0] if i==mi else b for i,b in enumerate(bundles)),
                    parameters={**ready.parameters,"prior_resources":{**ready.parameters["prior_resources"],PEER:secondary},
                                "resource_preparation":{**prep,PEER:receipt}})
            elif native_monthly_area:
                if set(declared)!={"fitted_state"}:
                    raise ValueError("Native monthly-area route has no unique approved earlier area fitted state")
                context=attach_resources(replace(context,parameters={**context.parameters,"_daily_fixed_ratio_only":True}),
                        declared,scan,resource_graph,registry,primary_row,stack,full=full,
                        sample_window=sample_window,sample_phase=sample_phase,use_catalogue=False)
                context=monthly_native_area.prepare(context)
            elif fixed_weighted_affine and set(declared)=={"fitted_state"}:
                _,mi,pi=fixed_weighted_affine
                model_file,peer_file=(rows_by_id[used[k]] for k in (mi,pi))
                clocks=[]
                for image in (model_file,peer_file):
                    if image["format"] not in {"NetCDF","HDF5","HDF5-NetCDF"}:
                        raise ValueError("Weighted earlier affine needs both original approved NetCDF application footprints")
                    original=stack.enter_context(xr.open_dataset(stack.enter_context(local_member(image)),cache=False))
                    clocks.append(weighted_affine.original_clock(original))
                if any(not np.array_equal(x,y) for x,y in zip(*clocks)):
                    raise ValueError("Weighted earlier affine requires identical actual application UTC intervals for both original inputs")
                state,receipt=declared["fitted_state"]
                proof=weighted_affine.verify(context,state,fixed_weighted_affine,clocks[0][1][0,0])
                source_context=replace(context,sources=(bundles[mi],),
                    parameters=dict(context.parameters,_daily_fixed_ratio_only=True))
                ready=attach_resources(source_context,{"fitted_state":(state,{**receipt,**proof})},scan,
                    resource_graph,registry,model_file,stack,full=full,
                    sample_window=sample_window,sample_phase=sample_phase,use_catalogue=False)
                context=replace(ready,sources=tuple(ready.sources[0] if i==mi else bundle
                                                    for i,bundle in enumerate(bundles)))
            elif fixed_fallback_roots and set(declared) == {"fitted_state"}:
                _, model_index, _, _ = fixed_fallback_roots
                target, bound_state = _checked_monthly_fallback_state(context, declared, fixed_fallback_roots)
                ready_context = replace(context, sources=(bundles[model_index],),
                                        parameters=dict(context.parameters, _daily_fixed_ratio_only=True))
                ready_context = attach_resources(ready_context, bound_state, scan, resource_graph, registry,
                                                 rows_by_id[used[model_index]], stack, full=full,
                                                 sample_window=sample_window, sample_phase=sample_phase)
                restored = tuple(ready_context.sources[0] if i == model_index else bundle
                                 for i, bundle in enumerate(bundles))
                context = replace(ready_context, sources=restored,
                                  parameters=dict(ready_context.parameters, verified_station_target=target))
            elif fixed_ratio_stage:
                primary_bundle = next(b for ref,b in zip(used,bundles) if ref not in daily_gauges)
                ready_context = replace(context, sources=(primary_bundle,),
                                        parameters=dict(context.parameters, _daily_fixed_ratio_only=True))
                ready_context = attach_resources(ready_context, declared, scan, resource_graph, registry, primary_row,
                                                 stack, full=full, sample_window=sample_window, sample_phase=sample_phase)
                context = replace(ready_context, sources=tuple(
                    b if ref in daily_gauges else ready_context.sources[0] for ref,b in zip(used,bundles)))
                if fixed_area_affine and primary.attrs.get("physical_variable")=="precipitation_amount":
                    # A has only modeled cells. This physical rain constraint
                    # is shared with the historical replay; B separately
                    # preserves every actual gauge measurement.
                    context = replace(context,model_constraints={**context.model_constraints,"nonnegative":True})
            else:
                context = attach_resources(context, declared, scan, resource_graph, registry, primary_row, stack,
                                           full=full, sample_window=sample_window, sample_phase=sample_phase,
                                           uploaded_grid_history=uploaded_grid_history() if grid_history else None)
    if native_monthly_area and monthly_native_area.KEY not in context.parameters:
        raise ValueError("Native monthly-area route has no unique approved earlier area fitted state and actual geometry")
    if daily_sources:
        context = prepare_station_grid_workflow(context, executable, scan, bindings, mapped, stack,
            full=full, sample_phase=sample_phase, resource_bindings=resources)
        if native_area_path:
            context = replace(context,parameters={**context.parameters,exact_native_area.KEY:exact_native_area.TOKEN})
        from ecodata.algorithms import station_grid_native_cubic as native_cubic

        if native_station_geometry==native_cubic.A:
            # Scope-check actual geometry and the bounded current work before
            # allocating any interpolation output, not just when B is reached.
            native_cubic.checked_geometry(primary_ds,context.parameters.get("target_grid"),source_name)
    if c13_kriging:
        if context.observations is not None or len(context.sources)!=1 or scoped:
            raise ValueError("Hourly kriging needs the distinct original station network and no independent scope substitution")
        table=native_station_network(scan,bindings,c13_network_field,"observations",primary_ds,primary_name,stack,
                                     select_dates=False)
        context=replace(context,observations=table,parameters={**context.parameters,"observation_crs":"EPSG:4326"})
    if clip_hour_scope:
        from ecodata.algorithms.metpy_measured_residual import RESOURCE as R,RESULT_TARGET as G
        from ecodata.algorithms.native_metpy_daily import _quantity
        if scoped or context.observations is not None or len(context.sources)!=1:
            raise ValueError("Clipped Cressman uses one modeled PM2.5 source and its separate independently verified station residual port, not a generic fit")
        if "target_grid" not in context.parameters or not _quantity(primary_ds[primary_name],"particulate"):
            raise ValueError("Clipped Cressman needs approved geometry and original modeled physical PM2.5, not a signed anomaly")
        obs=native_station_network(scan,bindings,clip_station_field,"observations",primary_ds,primary_name,stack,select_dates=False)
        context=replace(context,parameters={**context.parameters,R:obs,G:context.parameters["target_grid"],"observation_crs":"EPSG:4326"},
                        model_constraints={**context.model_constraints,"nonnegative":True})
    if c13_fit_mode:
        from ecodata.algorithms.metpy_measured_residual import RESOURCE as c13_r, RESULT_TARGET as c13_g
        from ecodata.algorithms.barnes_verified_calendar_residual import RESOURCE as calendar_rows
        from .workflow_train013 import read_daily_measured

        if len(context.sources)!=1 or context.observations is not None or not isinstance(context.parameters.get("target_grid"),xr.Dataset):
            raise ValueError("C13 residual needs one native model and separately owned measured/geometry resources")
        if c13_fit_mode=="calibrated":
            q=native_station_network(scan,bindings,c13_obs_field,"observations",primary_ds,primary_name,stack,select_dates=False)
            patch={c13_r:q,c13_g:context.parameters["target_grid"],"observation_crs":"EPSG:4326"}
        else:
            q=read_daily_measured(scan,bindings,c13_obs_field,primary_ds,primary_name,stack)
            geo=context.parameters["target_grid"]
            patch={calendar_rows:q,"target_grid":geo.assign_attrs(source_role="target_geometry"),"observation_crs":"EPSG:4326"}
        context=replace(context,parameters={**context.parameters,**patch})
    if eqm_station_native:
        if scoped or context.observations is not None or len(context.sources)!=1:
            raise ValueError("Native EQM Ordinary residual requires one live forecast and a separate current measured residual")
        fids=[eqm_station_field,*[generic_resources[k] for k in
                                   (EQM_ORDINARY_TARGET,"historical_simulation","training_reference")]]
        origin_members=[next(x.get("member_token") for x in bindings if x["field_id"]==fid) for fid in fids]
        origin_members.append(supplied[used[0]].get("member_token"))
        if not all(origin_members) or len(set(origin_members))!=5:
            raise ValueError("EQM and current Ordinary measurements need distinct original application, earlier and geometry files")
        eqm_live=native_station_network(scan,bindings,eqm_station_field,EQM_ORDINARY_OBS,primary_ds,
                                        primary_name,stack,select_dates=False)
        context=replace(context,parameters={**context.parameters,EQM_ORDINARY_OBS:eqm_live,"observation_crs":"EPSG:4326"})
    if native_station_fields:
        first,second=native_metpy
        if "observations" not in native_station_fields or scoped or context.observations is not None or len(context.sources)!=1:
            raise ValueError("Native MetPy needs its original uniquely linked station predictor, separate from the retained training cohorts")
        p=context.parameters
        live=native_station_network(scan,bindings,native_station_fields["observations"],
               "observations",primary_ds,primary_name,stack,select_dates=True)
        if NATIVE_STATION_EARLIER in native_station_fields:
            fids=[native_station_fields[r] for r in ("observations",NATIVE_STATION_EARLIER)]
            fids.extend(generic_resources[r] for r in ("historical_simulation","training_reference"))
            members=[next(x.get("member_token") for x in bindings if x["field_id"]==fid) for fid in fids]
            members.append(supplied[used[0]].get("member_token"))
            if not all(members) or len(set(members))!=5:
                raise ValueError("Earlier and current station/center observation roles need distinct original files")
            past=native_station_network(scan,bindings,native_station_fields[NATIVE_STATION_EARLIER],
                 NATIVE_STATION_EARLIER,primary_ds,primary_name,stack,select_dates=False)
            p={**p,"prior_resources":{**p["prior_resources"],NATIVE_STATION_EARLIER:past}}
        context=replace(context,observations=live,parameters={**p,"observation_crs":"EPSG:4326"})
    context = _verified_native_rain_projection(context, executable, registry)
    if station_fit_resources:
        selected={role:next(b for b in bindings if b["field_id"]==fid) for role,fid in station_fit_resources.items()}
        if len({b.get("member_token") for b in selected.values()})!=len(selected) or any(
                b["id"] in used or b["field_id"] in resources.values() for b in selected.values()):
            raise ValueError("独立站测与地形不能复用上游数值字段")
        context=bind_distinct_stations(context,scan,selected,stack,primary_ds,primary_name,full=full,
                                 sample_window=sample_window,sample_phase=sample_phase,terrain_affine=terrain_affine)
    return context, executable, receipts
