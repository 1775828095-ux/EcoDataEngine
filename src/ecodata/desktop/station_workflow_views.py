"""Task-scoped access to the station proposal's frozen training support."""
from copy import deepcopy
from uuid import uuid4

import numpy as np
import pandas as pd
import xarray as xr

from .scan import local_member, member_identity
from .workflow_resources import protected_metadata, reject_protected


def training_protocol(scan, task_id, protocol, execution, trial):
    """Keep raw fields locked. Offer checked training-only aliases after the split."""
    stores = scan.setdefault("station_workflow_views", {})
    stores.pop(task_id, None)
    if not protocol or execution.get("wind_components") or not execution.get("locked_holdout"):
        return protocol
    frames = (trial.training, trial.development, trial.formal)
    columns = {"grid_time", "time", "station", "observed", "background", "matched_observations",
               "latitude", "longitude", "native_t", "native_x", "native_y"}
    if any(f.empty or not columns.issubset(f.columns) for f in frames):
        return protocol
    training, development, formal = frames
    for clock in ("time", "grid_time"):
        if (any(f[clock].isna().any() for f in frames)
                or training[clock].max() >= min(development[clock].min(), formal[clock].min())):
            return protocol
    if (not training.matched_observations.eq(1).all()
            or training.duplicated(["station", "time"]).any()
            or not np.isfinite(training[["observed", "background", "latitude", "longitude"]]).all().all()):
        return protocol
    names = {execution["table_index"]: ("observations", execution["table_name"]),
             execution["grid_index"]: ("background", execution["grid_name"])}
    views = {}
    sources = []
    # Keep whole timestamps and actual native geometry. Bounded trial support is
    # tied to this run; later application needs its own deployment binding.
    times = pd.DatetimeIndex(training.grid_time.unique()).sort_values()
    times = times[np.linspace(0, len(times) - 1, min(len(times), 4), dtype=int)]
    sample = training.loc[training.grid_time.isin(times), sorted(columns | ({"qc_flag"} & set(training)))].copy()
    for source in protocol["sources"]:
        sources.append(source)
        if source.get("reservation") != "station_split" or not source.get("member_token"):
            continue
        field_id = source["field_id"]
        index = int(field_id.split(".")[0][1:]) - 1
        role, name = names.get(index, (None, None))
        if name != source["variable"] or not role:
            continue
        row = scan["rows"][index]
        if role == "observations" and any(f["name"].casefold() == "split" for f in row["fields"]):
            continue  # Pairing cannot certify a source's additional row-level split.
        if role == "background" and row["format"] != "NetCDF":
            continue
        field = row["fields"][int(field_id.split(".F")[1]) - 1]
        if field.get("source_column") or field.get("sheet") or field.get("band"):
            continue
        view = dict(id=uuid4().hex, scope="frozen_station_training", role=role,
                    timestamps=len(times), station_records=len(sample), full_execution=False)
        binding = dict(source, training_view=view)
        views[field_id] = (deepcopy(binding), index, sample, execution["unit"])
        sources[-1] = binding
    if not views:
        return protocol
    stores[task_id] = views
    return dict(protocol, sources=sources, station_partition_policy=(
        "protected protects the original field. A source with training_view is available ONLY on "
        "its frozen training support for local trials. No held-out or full-field reads."))


def read_training_view(scan, task_id, binding, stack):
    record = scan.get("station_workflow_views", {}).get(task_id, {}).get(binding["field_id"])
    identity = ("id", "field_id", "variable", "member_token", "protected", "reservation", "training_view")
    if record is None or any(record[0].get(k) != binding.get(k) for k in identity):
        raise ValueError("Training view is expired or belongs to another task; repeat the station partition")
    _, index, sample, unit = record
    row = scan["rows"][index]
    field = row["fields"][int(binding["field_id"].split(".F")[1]) - 1]
    revisions = {path: stamp for path, *stamp in scan.get("signature", ())}
    if (member_identity(row, revisions) != binding["member_token"] or field["name"] != binding["variable"]
            or any(protected_metadata(item) for item in (row, row.get("metadata", {}), field))):
        raise ValueError("Training source changed or has an independent protection")
    name = field["name"]
    if binding["training_view"]["role"] == "observations":
        # Keep the reported clock on the record axis; no promotion of date
        # labels to a UTC instant, and no invented station/grid dimensions.
        ds = xr.Dataset({name: ("record", sample.observed.to_numpy(copy=True))}, coords={
            "station_id": ("record", sample.station.astype(str).to_numpy()),
            "reported_time": ("record", sample.time.to_numpy(copy=True)),
            "latitude": ("record", sample.latitude.to_numpy(copy=True)),
            "longitude": ("record", sample.longitude.to_numpy(copy=True))},
            attrs={"row_dimension": "record", "source_role": "observations"})
        ds[name].attrs["units"] = unit  # station_grid.load harmonized the observations
        ds[name].attrs["spatial_semantics"] = "point"
        physical = field.get("physical_variable") or field.get("standard_name")
        if physical:
            ds[name].attrs["physical_variable"] = physical
        if "qc_flag" in sample:
            ds["qc_flag"] = ("record", sample.qc_flag.to_numpy(copy=True))
        if row.get("metadata", {}).get("crs"):
            ds.attrs["crs"] = row["metadata"]["crs"]
        clock = field.get("reporting_clock") or row.get("reporting_clock") or {}
        ds.reported_time.attrs["label_basis"] = clock.get("label_basis", "unknown")
        ds.reported_time.attrs["verified_utc_instant"] = int(clock.get("represents_utc_instant") is True)
    else:
        from .workflow_inputs import _subset
        raw = stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row))))
        data = raw[name]
        if data.ndim not in (2, 3) or data.dims[0] != "time" or not np.issubdtype(raw.time.dtype, np.datetime64):
            raise ValueError("Native training grid requires a decoded time axis and native spatial coordinates")
        it, iy, ix = (sample[column].to_numpy(dtype=int) for column in ("native_t", "native_y", "native_x"))
        indices = (it, ix) if data.ndim == 2 else (it, iy, ix)
        if (any(np.any(v < 0) or np.any(v >= n) for v, n in zip(indices, data.shape))
                or not np.array_equal(raw.time.values[it], sample.grid_time.to_numpy())):
            raise ValueError("Frozen station times do not match the native grid")
        times = np.unique(it)
        if data.ndim == 2:
            from .station_grid import grid_geometry_eligible
            if iy.any() or not grid_geometry_eligible(row, field):
                raise ValueError("Frozen native cells require a paired latitude/longitude axis")
            cells = np.unique(ix)
            tile = dict(zip(data.dims, (times, cells)))
            shape = (len(times), len(cells))
            points = (np.searchsorted(times, it), np.searchsorted(cells, ix))
        else:
            tile = dict(zip(data.dims, (times, slice(iy.min(), iy.max() + 1), slice(ix.min(), ix.max() + 1))))
            shape = (len(times), int(np.ptp(iy)) + 1, int(np.ptp(ix)) + 1)
            points = (np.searchsorted(times, it), iy - iy.min(), ix - ix.min())
        if np.prod(shape) > 2_000_000:
            raise ValueError("Frozen native grid footprint exceeds the bounded field trial")
        ds = _subset(raw, field, tile)
        if ds[name].shape != shape or not np.array_equal(ds.time.values, raw.time.values[times]):
            raise ValueError("Source split excludes one or more frozen training coordinates")
        # Keep the native field and its CF geometry. Unrelated auxiliary
        # arrays can contain other periods on separately named dimensions.
        geometry = {str(coord.attrs.get("bounds", "")) for coord in data.coords.values()}
        geometry.add(str(data.attrs.get("grid_mapping", "")))
        ds = ds[[name, *(v for v in ds.data_vars if v in geometry and v != name)]]
        reject_protected(ds)
        # Keep the native grid for downstream spatial operations, but gather
        # only the authorized (time,row,column) tuples. A rectangular geometry
        # can also contain another station's final evaluation cells.
        indexers = {dim: xr.Variable('record', indices) for dim, indices in zip(data.dims, points)}
        measured = ds[name].isel(indexers).to_numpy()
        values = np.full(shape, np.nan, dtype=np.result_type(measured.dtype, np.float32))
        values[points] = measured
        ds[name] = ds[name].copy(data=values)
        ds = ds.load()
    ds.attrs["workflow_partition"] = "frozen_station_training"
    return row, field, ds


def bind_observation_port(context, graph, registry):
    """Provide measured station rows to an explicitly declared observation parent."""
    from dataclasses import replace
    from pyproj import CRS
    from ecodata.core.schemas import EcoDataBundle
    from ecodata.io.structures import table_dataset

    if registry is None:
        return context
    matched = [n for n in graph["nodes"] if registry.get(n["algorithm"]).spec.input_contract.get("source_roles")
               == ["background_field", "observation_bundle"]]
    if not matched:
        return context
    roots = {tuple(n["parents"]) for n in matched}
    if len(roots) != 1 or any(not p.startswith("source:") for p in next(iter(roots))):
        raise ValueError("Observation port needs an explicit background and station source on one training epoch")
    i, j = (int(p.split(":")[1]) for p in next(iter(roots)))
    sources = list(context.sources)
    grid, obs = sources[i].dataset, sources[j].dataset
    variable = context.variable
    if i == j or obs.attrs.get("source_role") != "observations" or "reported_time" not in obs:
        raise ValueError("Observation parent must reference the frozen measured station field")
    reasons = []
    if not obs.reported_time.attrs.get("verified_utc_instant"):
        reasons.append("站点记录没有已核验的 UTC 实测时刻（报告日不能当 UTC 时刻）")
    if {grid[variable].attrs.get("temporal_semantics"), obs[variable].attrs.get("temporal_semantics")} != {"instantaneous"}:
        reasons.append("当前训练观测适配器仅支持同一时刻的瞬时量；累计量需要按已核实的实际起止窗口另行适配")
    if "qc_flag" not in obs:
        reasons.append("源文件没有逐条观测 QC 标志")
    if not obs.attrs.get("crs") or not grid.attrs.get("crs") or (
            not CRS.from_user_input(obs.attrs["crs"]).equals(CRS.from_user_input(grid.attrs["crs"]))):
        reasons.append("站点与网格的坐标参考系未核实一致")
    physical = obs[variable].attrs.get("physical_variable")
    if not physical or physical != grid[variable].attrs.get("physical_variable"):
        reasons.append("站点与网格物理变量未核实一致")
    if not obs[variable].attrs.get("units") or obs[variable].attrs["units"] != grid[variable].attrs.get("units"):
        reasons.append("站点与网格的单位未核实一致")
    if reasons:
        raise ValueError("训练观测端口：" + "；".join(reasons))
    if grid[variable].dims != ("time", "lat", "lon"):
        raise ValueError("A training observation comparison requires a native time/lat/lon field")
    # This adapter consumes one actual epoch. Keep any other consumers of
    # these sources from silently receiving a differently shaped product.
    if any(any(f"source:{pos}" in n["parents"] for pos in (i,j)) for n in graph["nodes"] if n not in matched):
        raise ValueError("Training epoch selection would change another node's raw input")
    valid = obs.qc_flag.to_numpy() == "VALID"
    times = obs.reported_time.to_numpy()
    available = np.intersect1d(grid.time.values, times[valid])
    if not len(available):
        raise ValueError("No QC-accepted observations at an actual training grid time")
    instant = max(available, key=lambda t: np.count_nonzero(valid & (times == t)))
    points = obs.isel(record=np.flatnonzero(valid & (times == instant)))
    training = pd.DataFrame(dict(station_id=points.station_id.values, time=points.reported_time.values,
                                 latitude=points.latitude.values, longitude=points.longitude.values,
                                 value=points[variable].values, unit=obs[variable].attrs["units"],
                                 variable=physical, split="train", qc_flag=points.qc_flag.values))
    sources[i] = EcoDataBundle(grid.sel(time=instant))
    standard = table_dataset(training, crs=obs.attrs["crs"])
    standard.attrs.update(source_role="observations", workflow_partition="frozen_station_training")
    sources[j] = EcoDataBundle(standard)
    return replace(context, sources=tuple(sources), observations=training)
