"""Reuse the live, verified per-epoch measured GP support for raster linear."""
from dataclasses import replace

from .raster_linear_baseline_successor import TARGETS, scope


def verified_gp_raster_linear(context, targets, *, allow_exact=False):
    if len(context.sources)!=1:
        return None
    source=context.sources[0]
    event=source.history[-1] if source.history else None
    if (event is None or event.method!="fusion.gp_residual"
            or type(event.parameters.get("verified_native_utc_frames")) is not int):
        return None
    local=replace(context,parameters={**context.parameters,TARGETS:list(targets)})
    checked=scope(local,"linear",identical_ok=allow_exact)
    if checked is None:
        raise ValueError("Raster linear needs actual independently measured native GP UTC supports")
    return local,checked
