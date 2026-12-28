"""Prepare a shared, local-only holdout for inspected daily precipitation products."""
from contextlib import ExitStack
from pathlib import Path
from ecodata.core.temporary import TemporaryDirectory
from .scan import assert_current, local_member, scientific

def source_identity(attrs):
    keys = ('source_id','institution','naming_authority','source','title','product_version','version')
    if attrs.get('source_id') or (attrs.get('institution') and (attrs.get('source') or attrs.get('title'))):
        return tuple(str(attrs.get(key,'')) for key in keys)


def precipitation_source(row):
    from .discovery import field_identity
    fields = [field for field in row.get('fields', ()) if not field.get('axis') and
              field_identity(row,field)[0] == 'precipitation' and
              (field.get('standard_name') or field.get('physical_variable'))]
    identity = source_identity(row.get('metadata',{}))
    if row.get('format') == 'NetCDF' and identity and len(fields) == 1:
        return identity, fields[0]['name']


def shard_family(row):
    if row.get('dimensions',{}).get('time') == 1:
        return precipitation_source(row)


def prepare(scan):
    import pandas as pd
    import xarray as xr
    import numpy as np
    from ecodata.core.exceptions import EcoDataError
    from ecodata.core.recovery import coordinate_conflicts
    from ecodata.models.engineering.precipitation_products import inspect_product
    from .grid_preparation import daily_contract

    rows = scan["rows"]
    groups = {}
    for index, row in enumerate(rows):
        if key := shard_family(row):
            groups.setdefault(key, []).append(index)
    groups = {key:members for key,members in groups.items() if len(members)>1}
    if len(groups) != 1:
        return
    (family, field), siblings = next(iter(groups.items()))
    peers = [i for i,row in enumerate(rows) if (peer := precipitation_source(row)) and peer[0] != family]
    if len(peers) != 1 or sum(rows[i]["bytes"] for i in siblings) > 24 * 1024**2:
        return
    peer = peers[0]
    if rows[peer]["bytes"] > 32 * 1024**2:
        return
    assert_current(scan)
    with ExitStack() as stack:
        pieces, audits = [], []
        logical_bytes = 0
        for index in siblings:
            path = stack.enter_context(local_member(rows[index]))
            dataset = stack.enter_context(xr.open_dataset(path, cache=False))
            logical_bytes += dataset.nbytes
            if logical_bytes > 32 * 1024**2:
                return
            if dataset.time.dtype.kind != "M" or coordinate_conflicts(dataset,field):
                return
            product = inspect_product(dataset)
            if product:
                checked = [f for f in product["fields"] if f["field"] == field]
                if len(checked)!=1 or checked[0]["blockers"] or checked[0]["time_basis"]!="UTC" or checked[0]["interval_seconds"]!=86400:
                    return
            else:
                try:
                    _, bounds, _ = daily_contract(dataset,field)
                except (ValueError,EcoDataError):
                    return
                if bounds.shape != (1,2) or bounds.dtype.kind != "M":
                    return
                start, end = bounds.values[0]
                if start != dataset.time.values[0] or pd.Timestamp(start).normalize()!=start or end-start!=np.timedelta64(1,'D'):
                    return
            if dataset.time.attrs.get('bounds') not in dataset:
                return
            pieces.append(dataset)
            audits.append((source_identity(dataset.attrs),dataset.attrs.get('crs'),dataset.attrs.get('time_basis'),
                          dataset[field].attrs.get("units"),dataset.time.attrs["bounds"]))
        if len(set(audits)) != 1:
            return
        for piece in pieces[1:]:
            if set(piece.variables)!=set(pieces[0].variables) or any(
                    not xr.Dataset(attrs=piece[name].attrs).identical(xr.Dataset(attrs=pieces[0][name].attrs))
                    for name in piece.variables):
                return
        merged = xr.concat(pieces, dim="time", data_vars="minimal", coords="minimal", compat="equals",
                           join="exact").sortby("time")
        dates = pd.DatetimeIndex(merged.time.values)
        if dates.has_duplicates:
            raise ValueError("同一来源分片存在重复 UTC 日期")
        other_path = stack.enter_context(local_member(rows[peer]))
        with xr.open_dataset(other_path, cache=False) as other:
            if "time" not in other.coords or other.time.dtype.kind != "M":
                return
            other_dates = pd.DatetimeIndex(other.time.values)
            if other_dates.has_duplicates or other_dates.hasnans:
                return
        common = dates.intersection(other_dates).sort_values()
        if len(common) < 2:
            return
        held = common[max(1, len(common) - max(1, len(common) // 5)):]
        cutoff = held[0].date().isoformat()
        selected_days = [date.date().isoformat() for date in held]
        folder = TemporaryDirectory(prefix="ecodata-precipitation-")
        try:
            path = Path(folder.name) / "daily_precipitation.nc"
            bound = merged.time.attrs["bounds"]
            edges = merged[bound].transpose("time", ...).values
            merged.attrs.update(time_coverage_start=pd.Timestamp(edges[0,0]).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                time_coverage_end=pd.Timestamp(edges[-1,1]).strftime("%Y-%m-%dT%H:%M:%SZ"))
            for clock in (merged.time, merged[bound]):
                clock.encoding.update(units="seconds since 1970-01-01", dtype="float64")
            merged.to_netcdf(path)
            first = rows[siblings[0]]
            combined = dict(first, ref=(path, "", None, None), containers=[], bytes=path.stat().st_size, fields=[])
            scientific(combined, path)
            if not combined["fields"] or combined["bytes"] + rows[peer]["bytes"] > 32 * 1024**2:
                folder.cleanup()
                return
            assert_current(scan)
        except Exception:
            folder.cleanup()
            raise
    # Keep the original member name for references, and record the members used.
    combined.update(recommendation_cutoff=cutoff, precipitation_holdout_days=selected_days,
                    precipitation_members=[rows[i]["name"] for i in siblings])
    rows[siblings[0]] = combined
    rows[peer].update(recommendation_cutoff=cutoff, precipitation_holdout_days=selected_days)
    scan["rows"] = [row for i, row in enumerate(rows) if i not in siblings[1:]]
    scan["precipitation_workspace"] = folder
