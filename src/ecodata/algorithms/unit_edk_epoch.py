"""Bind EDK to an actual converted drift and independently measured response."""
from dataclasses import replace

import numpy as np

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from ecodata.engines.units import UnitEngine

from .native_nearest_edk import _grid, measured_surface_at_epoch

KEY="_actual_unit_edk_drift"
ALGORITHM="units.harmonize"


def scope(context):
    proof=context.parameters.get(KEY)
    if proof is None:
        return context,None
    src,=context.sources
    ds=src.dataset
    f=ds.get(context.variable)
    conversion=src.history[-1] if src.history else None
    if (not isinstance(proof,dict) or conversion is None or conversion.method!=ALGORITHM
            or conversion.parameters!=proof or context.auxiliaries or context.validation_reference is not None):
        raise SchemaError("Converted drift EDK needs the actual live conversion; no substituted auxiliaries or scoring")
    engine=UnitEngine()
    if f is None or not engine.equivalent(f.attrs.get("units"),proof.get("to_unit")):
        raise SchemaError("Converted drift EDK actual unit must match the live conversion")
    scale,offset=engine.affine(proof.get("from_unit"),proof.get("to_unit"))
    if not np.isfinite([scale,offset]).all() or [scale,offset]!=[proof.get("scale"),proof.get("offset")]:
        raise SchemaError("Converted drift EDK requires the actual verified affine transform")
    if f.dims==("lat","lon") and "time" in f.coords and f.time.ndim==0:
        ds=ds.expand_dims("time")
        context=replace(context,sources=(EcoDataBundle(ds,src.history),))
    f=_grid(ds,context.variable,label="Converted drift EDK")
    if f.sizes["time"]!=1:
        raise SchemaError("Converted drift EDK needs one supplied instantaneous UTC field, not an average over epochs")
    return measured_surface_at_epoch(context,ds,f,label="Converted drift EDK")
