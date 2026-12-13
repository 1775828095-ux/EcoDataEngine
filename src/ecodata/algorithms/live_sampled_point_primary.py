"""Declare primary coefficients on actual matched model point supports, never labels alone."""
import numpy as np

from ecodata.core.exceptions import SchemaError
from ecodata.fusion.workflow_uncertainty import _check_timed_point_estimate, _same_support, _reject_protected
from .native_nearest_edk import _identity
from .native_preprocessed_ratio import _held

G = "bridge.grid_to_points"
MODELED = {"model", "model_estimate", "simulation", "forecast"}


def verified_live_sample_point_peers(context):
    v = context.variable
    sources = context.sources
    if not any(source.history and source.history[-1].method == G
               and v in source.dataset and "point" in source.dataset[v].dims
               for source in sources):
        return False
    first = sources[0].dataset
    seen = set()
    for source in sources:
        ds = source.dataset
        f = ds.get(v)
        if (f is None or f.dims != ("time", "point") or f.attrs.get("spatial_semantics") != "point_estimate"
                or not f.attrs.get("physical_variable") or not f.attrs.get("physical_definition")
                or not f.attrs.get("temporal_semantics") or not f.attrs.get("units")
                or ds.attrs.get("source_role") not in MODELED
                or f.attrs.get("source_role", ds.attrs.get("source_role")) not in MODELED
                or not np.isfinite(f).all()):
            raise SchemaError("Sampled point blending needs finite, typed, independent model estimates on actual timed points")
        _reject_protected(ds)
        if ds.attrs.get("unresolved_sampled_role_fields"):
            raise SchemaError("Sampled point blending cannot resolve original input role labels on the sampled sites")
        if context.validation_reference is not None or _held(ds, f):
            raise SchemaError("Sampled point blending cannot consume protected evaluation references")
        if not (identity := _identity(ds)) or identity in seen:
            raise SchemaError("Sampled point blending requires each independent model identity exactly once")
        seen.add(identity)
        _check_timed_point_estimate(ds, f)
        _same_support(first, first[v], ds, f, sidecar=True)
    return True
