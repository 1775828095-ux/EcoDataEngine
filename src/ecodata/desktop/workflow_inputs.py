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
        if role in {"training_reference", "historical_simulation"} and "split" in raw:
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


def _workflow_measured_parent(scan, binding, stack, *, full, sample_window, sample_phase, strict_train=False, exact_measured_role=None):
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
    return row, field, normalized


def _small_residual_snapshot(row, field, stack, *, projected_calibration=False, max_cells=2_000_000):
    """Retain an authorized small scalar-time grid instead of an unusable strided preview."""
    if row["format"] not in {"NetCDF", "HDF5", "HDF5-NetCDF"}:
        return None
    if (row["ref"][1] or row.get("containers")) and not sampling_plan.member_available(row):
        raise ValueError("Station background snapshot needs a locally seekable field")
    ds = stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row)), cache=False))
    name = field["name"]
    spatial_axes = ({"lat","lon"}, {"y","x"}) if projected_calibration else ({"lat","lon"},)
    if set(ds[name].dims) not in spatial_axes or "time" not in ds.coords or ds.time.ndim:
        return None
    if ds[name].size > max_cells:
        raise ValueError(f"Station grid exceeds the bounded {max_cells:,}-cell snapshot trial; select a smaller explicit region")
    return _subset(ds, field, {}).load()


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


def _monthly_fallback_roots(graph):
    """Only admit a fixed state for the sole directly bound A in this exact chain."""
    if len(graph["nodes"]) != 2:
        return None
    monthly = next((n for n in graph["nodes"] if n["algorithm"] == "bias.prior_series_monthly_ratio"), None)
    fallback = next((n for n in graph["nodes"] if n["algorithm"] == "fusion.series_missing_fallback"), None)
    if (monthly is None or fallback is None or graph["output"] != fallback["id"]
            or monthly["parameters"].get("replay_training_prefix") is True
            or len(monthly["parents"]) != 1 or len(fallback["parents"]) != 2
            or fallback["parameters"].get("primary_index") != 0 or fallback["parents"][0] != monthly["id"]):
        return None
    roots = [monthly["parents"][0], fallback["parents"][1]]
    if len(set(roots)) != 2 or not all(re.fullmatch(r"source:[0-9]+", x) for x in roots):
        return None
    return monthly["id"], *(int(x.split(":")[1]) for x in roots)


def _checked_monthly_fallback_state(context, declared, roots):
    from ecodata.algorithms.resource_preparation import _entity
    from ecodata.algorithms.station_grid_fusion import check_daily_station_parent
    from ecodata.algorithms.station_series import _same_station, _station_location, station_target_from_dataset

    node, model_index, peer_index = roots
    variable = context.variable
    state, receipt = declared["fitted_state"]
    model, peer = (context.sources[idx].dataset for idx in (model_index, peer_index))
    origin = state.attrs.get("calibration_source_id")
    entity, unit = state.attrs.get("retained_entity_id"), state.attrs.get("unit")
    if (not origin or not entity or not unit
            or state.attrs.get("ecodata_resource_for") != origin
            or state.attrs.get("ecodata_resource_variable") != variable):
        raise ValueError("Fixed monthly state needs an explicit source, station, variable and unit")
    matching = [i for i, bundle in enumerate(context.sources) if variable in bundle.dataset
                and bundle.dataset.attrs.get("source_id") == origin
                and str(_entity(bundle.dataset) or "") == str(entity)
                and bundle.dataset[variable].attrs.get("units") == unit]
    if matching != [model_index]:
        raise ValueError("Fixed monthly state must uniquely bind the actual monthly node's original source, station and unit")
    if (not peer.attrs.get("source_id") or peer.attrs["source_id"] == origin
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
    if distinct_route is not None:
        up, _, wanted=distinct_route
        station_fit_snapshot=up["parents"][0]
        bounded_rf_fit=EDK_RESOURCE in wanted or RF_AFFINE_RESOURCE in wanted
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
    from ecodata.algorithms.station_series import SAMPLED_HOURLY_BASELINES, scoped_hourly_station_grid_edge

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
    affine_snapshot_source = None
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
            "bridge.reproject_crs", "station.metpy_barnes", "station.pykrige_universal", "fusion.idw"}
            and pair[1]["algorithm"] == "bias.station_affine"
            and len(pair[0]["parents"]) == 1 and pair[0]["parents"][0].startswith("source:")
            and pair[1]["parents"] == [pair[0]["id"]]):
        affine_snapshot_source = pair[0]["parents"][0]
        affine_snapshot_projected = pair[0]["algorithm"] == "bridge.reproject_crs"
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
    if scoped and full:
        raise ValueError("站点训练窗口只用于试跑；完整执行仍需独立绑定应用期输入")
    if scoped and (not all(b.get("training_view") for b in referenced) or task_parameters):
        raise ValueError("Frozen station trials require all inputs to share the checked training partition")
    from .station_workflow_views import read_training_view
    from .workflow_station_grid import (prepare_station_grid_workflow, read_station_grid_trial,
                                        station_grid_observation_sources, station_grid_sources)
    from ecodata.algorithms.station_grid_fusion import STATION_GRID_ALGORITHMS, check_daily_station_parent

    observation_sources = set() if scoped else residual_observation_sources(graph)
    daily_sources = set() if scoped else station_grid_sources(graph)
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
            row, field, ds = _workflow_measured_parent(scan, binding, stack, full=full,
                                                       sample_window=sample_window, sample_phase=sample_phase)
        else:
            row, field = _field(scan, binding)
            if sample_window is not None:
                from .workflow_sampling import read_window
                ds = read_window(row, field, stack, sample_window)
            else:
                if identifier in daily_sources and not full:
                    ds = read_station_grid_trial(row, field, stack)
                else:
                    affine_snapshot = identifier == affine_snapshot_source
                    ds = (_small_residual_snapshot(row, field, stack, projected_calibration=affine_snapshot and affine_snapshot_projected,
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
    generic_resources = dict(resources)
    if daily_sources and not any(registry.get(node["algorithm"]).spec.requires_training
                                 for node in resource_graph["nodes"] if registry is not None):
        for role in ("training_reference", "historical_simulation", "fitted_state"):
            generic_resources.pop(role, None)
    required_roles = needed_resources(resource_graph, registry)
    required_roles -= station_fit_resources.keys()
    training_nodes = [node for node in resource_graph["nodes"]
                      if registry is not None and registry.get(node["algorithm"]).spec.requires_training]
    fixed_ratio_stage = bool(daily_sources and len(used) - len(daily_gauges) == 1
                             and "fitted_state" in generic_resources and len(training_nodes) == 1
                             and training_nodes[0]["algorithm"] in {
                                 "bias.prior_series_ratio", "bias.prior_series_monthly_ratio"}
                             and len(training_nodes[0]["parents"]) == 1
                             and training_nodes[0]["parents"][0].startswith("source:"))
    fixed_fallback_roots = (_monthly_fallback_roots(executable) if registry is not None and not scoped
                            and not daily_sources and len(bundles) == 2
                            and set(generic_resources) <= {"fitted_state"} else None)
    from ecodata.algorithms.calendar_site_fallback import public_donor_index

    calendar_donor = (public_donor_index(executable) if registry is not None and not scoped
                      and not daily_sources and len(bundles) == 2 else None)
    if calendar_donor is not None:
        if set(generic_resources) - {"training_reference"}:
            raise ValueError("Calendar fallback automatically fits only the independent earlier measured reference")
        required_roles = {"training_reference"}
    if fixed_ratio_stage:
        required_roles -= {"training_reference", "historical_simulation"}
        generic_resources = {role: fid for role,fid in generic_resources.items()
                             if role not in {"training_reference", "historical_simulation"}}
    if fixed_fallback_roots:
        required_roles -= {"training_reference", "historical_simulation"}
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
        from ecodata.algorithms.prior_graph_replay import CALENDAR_REPLAY_ALGORITHMS, OPT_IN
        if (any(node["algorithm"] == "bridge.select_time" for node in executable["nodes"])
                and any(node["algorithm"] in CALENDAR_REPLAY_ALGORITHMS
                        and node["parameters"].get(OPT_IN) is True for node in executable["nodes"])):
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
                _, _, measured = _workflow_measured_parent(scan, {**candidate,"resource_role":"observations"},
                    stack, full=full, sample_window=sample_window, sample_phase=sample_phase)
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
        if role not in {"target_grid", "target_time", "sample_points"}:
            ds = _resource_field(scan, binding, role, stack, full, bindings)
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

            if calendar_donor is not None:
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
            elif fixed_fallback_roots and set(declared) == {"fitted_state"}:
                _, model_index, _ = fixed_fallback_roots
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
            else:
                context = attach_resources(context, declared, scan, resource_graph, registry, primary_row, stack,
                                           full=full, sample_window=sample_window, sample_phase=sample_phase,
                                           uploaded_grid_history=uploaded_grid_history() if grid_history else None)
    if daily_sources:
        context = prepare_station_grid_workflow(context, executable, scan, bindings, mapped, stack,
            full=full, sample_phase=sample_phase, resource_bindings=resources)
    context = _verified_native_rain_projection(context, executable, registry)
    if station_fit_resources:
        selected={role:next(b for b in bindings if b["field_id"]==fid) for role,fid in station_fit_resources.items()}
        if len({b.get("member_token") for b in selected.values()})!=len(selected) or any(
                b["id"] in used or b["field_id"] in resources.values() for b in selected.values()):
            raise ValueError("独立站测与地形不能复用上游数值字段")
        context=bind_distinct_stations(context,scan,selected,stack,primary_ds,primary_name,full=full,
                                 sample_window=sample_window,sample_phase=sample_phase)
    return context, executable, receipts
