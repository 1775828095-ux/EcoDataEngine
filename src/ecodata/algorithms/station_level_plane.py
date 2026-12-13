"""Strict 2-D views of a genuine, explicitly selected PyKrige 3-D level."""
from dataclasses import replace

import numpy as np

from ecodata.core.exceptions import SchemaError


def selected_kriging_plane(context, *, point=False):
    """Return an exact scalar z view, never choose from multiple actual layers."""
    if not context.sources:
        return context, None
    bundle = context.sources[0]
    data = bundle.dataset
    origin = data.attrs.get("station_interpolation_origin")
    if origin not in {"station.pykrige_ordinary3d", "station.pykrige_universal3d"}:
        return context, None
    field = data.get(context.variable)
    z = data.coords.get("z")
    horizontal = ("point",) if point else ("lat", "lon")
    if (field is None or z is None or z.attrs.get("units") != "m" or z.dtype.kind not in "iuf"
            or z.size != 1 or not np.isfinite(z).all()
            or (field.dims, z.dims) not in ((("z", *horizontal), ("z",)), (horizontal, ()))):
        raise SchemaError("Finite single 2D background required: explicitly select one actual Kriging height in metres; no implicit layer selection")
    height = float(np.asarray(z).ravel()[0])
    records = [record for record in bundle.history if record.method == origin]
    if not records or height not in records[-1].parameters.get("target_elevations_m", ()):
        raise SchemaError("Selected Kriging height must appear in the actual upstream execution record")
    if z.ndim:
        data = data.isel(z=0)
        context = replace(context, sources=(replace(bundle, dataset=data), *context.sources[1:]))
    return context, height


def verify_calibration_height(raw, height, *, purpose="Calibration"):
    """Check only retained, VALID measurements against the actual scalar height."""
    from ecodata.algorithms.workflow_station_ports import retain_station_training_rows

    required = {"value", "split", "qc_flag", "z"}
    if not required.issubset(raw.variables):
        raise SchemaError(f"{purpose} observations need the same explicit physical height in metres")
    train = retain_station_training_rows(raw, "value")
    axes = train["value"].dims
    column = train["z"]
    flags = train["qc_flag"]
    if column.dims not in (axes, ()) or flags.dims not in (axes, ()):
        raise SchemaError(f"{purpose} height and QC must align with retained observations")
    if flags.dims:
        mask = np.char.upper(np.char.strip(np.asarray(flags.values, dtype=str))) == "VALID"
        train = train.isel({axes[0]: np.flatnonzero(mask)})
    units = {str(v).strip() for v in (raw.attrs.get("vertical_unit"), raw["z"].attrs.get("units")) if v}
    if "elevation_unit" in train:
        if train.elevation_unit.dims not in (axes, ()):
            raise SchemaError(f"{purpose} height units must match the retained observation axis")
        units.update(str(v).strip() for v in np.atleast_1d(train.elevation_unit.values))
    heights = np.asarray(train["z"].values, dtype=float)
    if (units != {"m"} or not train.sizes[axes[0]] or not np.isfinite(heights).all()
            or not np.all(heights == height)):
        raise SchemaError(f"{purpose} measurements and upstream Kriging prediction need the same explicit physical height in metres")
