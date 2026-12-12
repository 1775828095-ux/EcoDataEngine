"""Bind verified pressure, never a height or an implicit layer choice."""
from dataclasses import replace

import numpy as np

from ecodata.core.exceptions import SchemaError

_SCALES = {"Pa": 1., "hPa": 100., "mbar": 100.}


def _utc_snapshot(ds, field):
    stamp = ds.coords.get("time")
    if stamp is None or stamp.dims != () or stamp.dtype.kind != "M" or np.isnat(stamp.values):
        raise SchemaError("This pressure workflow needs one actual explicitly verified UTC instant")
    clocks = {str(v).strip().casefold() for meta in (ds.attrs, field.attrs, stamp.attrs)
              for key in ("timezone", "time_basis") if (v := meta.get(key)) and str(v).strip()}
    if not clocks or not clocks <= {"utc", "etc/utc", "z", "+00:00"}:
        raise SchemaError("This pressure workflow needs one actual explicitly verified UTC instant")


def _pressure_axes(field):
    return [coord for coord in field.coords.values() if coord.attrs.get("standard_name") == "air_pressure"]


def _verified_values(coord):
    p = np.asarray(coord.values)
    if (coord.name in {"time", "lat", "lon", "x", "y", "point"} or coord.dims not in ((), (coord.name,))
            or p.dtype.kind not in "iuf" or not p.size or not np.isfinite(p).all() or not (p > 0).all()
            or len(np.unique(p)) != p.size or coord.attrs.get("units") not in _SCALES
            or coord.attrs.get("bounds") or coord.encoding.get("bounds")):
        raise SchemaError("An explicit unbounded pressure coordinate in Pa, hPa or mbar is required")
    return p


def selected_metpy_pressure(context, *, keep_profile=False):
    if not context.sources:
        return context, None
    source = context.sources[0]
    ds = source.dataset
    if ds.attrs.get("algorithm_id") != "vertical.metpy":
        return context, None
    field = ds.get(context.variable)
    levels = _pressure_axes(field) if field is not None else []
    if not levels:
        return context,None
    if len(levels) != 1:
        raise SchemaError("Select exactly one actual MetPy pressure level; no metre conversion or layer pooling")
    coord = levels[0]
    p = _verified_values(coord)
    if keep_profile and p.size > 1 and field.dims == (coord.name,"lat","lon"):
        # A profile-capable horizontal consumer has a separate full-profile
        # validation path. Never collapse already computed genuine levels.
        return context,None
    if p.size != 1 or (field.dims, coord.dims) not in ((("lat","lon"),()), ((coord.name,"lat","lon"),(coord.name,))):
        raise SchemaError("Select exactly one actual MetPy pressure level; no metre conversion or layer pooling")
    if "z" in field.coords:
        raise SchemaError("A selected pressure plane must not also assert a metre-height coordinate")
    true_records = [r for r in source.history if r.method == "vertical.metpy"]
    if (not true_records or true_records[-1].parameters.get("vertical_coordinate") != coord.name
            or true_records[-1].parameters.get("output_unit") != coord.attrs["units"]
            or float(p.ravel()[0]) not in true_records[-1].parameters.get("target_levels", ())):
        raise SchemaError("Selected pressure must match the actual upstream MetPy execution record")
    _utc_snapshot(ds, field)
    if coord.ndim:
        ds = ds.isel({coord.name: 0})
        context = replace(context, sources=(replace(source,dataset=ds),*context.sources[1:]))
    return context, ds[coord.name]


def horizontal_pressure_profile(ds, variable, *, method="Nearest"):
    field = ds.get(variable)
    levels = _pressure_axes(field) if field is not None and field.ndim == 3 else []
    if not levels:
        return None
    if len(levels) != 1:
        raise SchemaError(f"{method} raster remapping requires one unambiguous pressure axis")
    coord=levels[0]
    p=_verified_values(coord)
    if (p.size < 2 or field.dims != (coord.name,"lat","lon")
            or not np.isfinite(field.values).all() or "z" in field.coords):
        raise SchemaError(f"{method} profile remapping requires real finite pressure/lat/lon fields on two or more levels")
    _utc_snapshot(ds,field)
    return coord


def verify_calibration_pressure(raw, pressure):
    from ecodata.algorithms.workflow_station_ports import retain_station_training_rows

    if not {"value","split","qc_flag","pressure"}.issubset(raw.variables):
        raise SchemaError("Independent calibration measurements need the same explicitly measured pressure")
    table = retain_station_training_rows(raw,"value")
    axis = table["value"].dims
    if any(table[k].dims not in (axis,()) for k in ("pressure","qc_flag","pressure_unit") if k in table):
        raise SchemaError("Calibration pressure must align with its retained measurement records")
    if table.qc_flag.dims:
        valid=np.char.upper(np.char.strip(np.asarray(table.qc_flag.values,dtype=str))) == "VALID"
        table=table.isel({axis[0]:np.flatnonzero(valid)})
    declarations = {str(v).strip() for v in (raw.attrs.get("pressure_unit"),raw["pressure"].attrs.get("units")) if v}
    if "pressure_unit" in table:
        declarations.update(str(v).strip() for v in np.atleast_1d(table.pressure_unit.values))
    if len(declarations) != 1 or not declarations <= _SCALES.keys():
        raise SchemaError("Independent calibration measurements need the same explicitly measured pressure with a declared pressure unit")
    physical=np.asarray(table.pressure.values,dtype=float)*_SCALES[next(iter(declarations))]
    exact=float(pressure.item())*_SCALES[pressure.attrs["units"]]
    if not table.sizes[axis[0]] or not np.isfinite(physical).all() or not np.all(physical == exact):
        raise SchemaError("Independent calibration measurements need the same explicitly measured pressure")


def scoped_pressure_observations(context, *, purpose):
    """Bind independently measured rows to the actual selected MetPy pressure and UTC."""
    context,pressure = selected_metpy_pressure(context)
    if pressure is None:
        return context,None
    return matching_pressure_observations(context, pressure, purpose=purpose),pressure


def matching_pressure_observations(context, pressure, *, purpose):
    """Check an already verified parent plane against truly measured rows."""
    import pandas as pd
    import xarray as xr
    from pyproj import CRS
    from ecodata.algorithms.workflow_station_ports import _INSTANTANEOUS, checked_observation_parent
    from ecodata.io.structures import table_dataset, table_frame

    ds=context.sources[0].dataset
    obs=context.observations
    if isinstance(obs,pd.DataFrame) and obs.attrs.get("crs"):
        props=dict(obs.attrs)
        if "time" in obs and isinstance(obs.time.dtype,pd.DatetimeTZDtype):
            obs=obs.assign(time=obs.time.map(lambda x:x.isoformat()))
        obs=table_dataset(obs,crs=props["crs"]).assign_attrs(props)
    if not isinstance(obs,xr.Dataset):
        raise SchemaError(f"{purpose} needs a separately identified measured cohort")
    checked=checked_observation_parent(obs,field_metadata={})
    identity,reference=checked.attrs.get("source_id"),ds.attrs.get("source_id")
    if (not isinstance(identity,str) or not identity.strip() or not isinstance(reference,str)
            or not reference.strip() or identity.strip()==reference.strip()):
        raise SchemaError(f"{purpose} needs a distinct measured source identity")
    verify_calibration_pressure(checked,pressure)
    table=table_frame(checked)
    table.attrs.update(checked.attrs)
    field=ds[context.variable]
    temporal = str(field.attrs.get("temporal_semantics",ds.attrs.get("temporal_semantics",""))).casefold()
    if (temporal not in _INSTANTANEOUS or "time_bounds" in ds or ds.time.attrs.get("bounds")
            or ds.time.encoding.get("bounds")):
        raise SchemaError(f"{purpose} requires instantaneous support, not an averaged interval")
    if (not ds.attrs.get("crs") or not CRS.from_user_input(ds.attrs["crs"]).equals(CRS.from_user_input(checked.attrs["crs"]))
            or not field.attrs.get("physical_variable") or set(table.variable)!={field.attrs["physical_variable"]}
            or not field.attrs.get("units") or set(table.unit)!={field.attrs["units"]}):
        raise SchemaError(f"{purpose} requires the same measured quantity, unit and CRS")
    instant=pd.Timestamp(ds.time.values)
    if not pd.to_datetime(table.time).eq(instant).all():
        raise SchemaError(f"{purpose} needs observations at exactly the actual grid epoch")
    if (table.duplicated(["latitude","longitude"]).any()
            or not table.latitude.between(float(ds.lat.min()),float(ds.lat.max())).all()
            or not table.longitude.between(float(ds.lon.min()),float(ds.lon.max())).all()):
        raise SchemaError(f"{purpose} requires distinct measured locations inside actual support")
    return replace(context,observations=table)
