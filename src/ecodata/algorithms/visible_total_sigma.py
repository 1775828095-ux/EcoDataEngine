"""Only a live, bounded two-model Visible recipe admits independently calibrated sigma."""
from hashlib import sha256
import json

import numpy as np

from ecodata.core.exceptions import SchemaError

METHOD = "fusion.visible_anchor_residual"
IDS = "verified_visible_sigma_model_contributors"


def record_bridged_visible_recipe(context, fine_index, bridge, output):
    if bridge.get("verified_bridge_fine_origin") != "bridge.select_time":
        return {}
    a, b = (context.sources[k] for k in (fine_index, 1-fine_index))
    # Do not certify composites or unknown historical transforms as two
    # independent original inputs. This scope is only the trusted raw subset.
    if len(a.history)!=1 or b.history:
        return {}
    sources=(a.dataset,b.dataset)
    ids=[ds.attrs.get("source_id") for ds in sources]
    if (not all(isinstance(x,str) and x.strip() for x in ids)
            or len({x.strip().casefold() for x in ids})!=2):
        return {}
    p=context.parameters
    var=context.variable
    if any(ds[var].attrs.get(k) for ds in sources
           for k in ("recovery_mask","ancillary_variables","uncertainty_variable")):
        return {}
    start=sources[0].time.values[0].astype("datetime64[ns]")
    scope=(*sources,output)
    recipe=dict(version="actual-native-two-source-visible-total-error-v1",variable=var,models=ids,
        residual_strength=float(p["residual_strength"]),timed_inputs=[
            dict(role=ds.attrs.get("source_role"),crs=ds.attrs.get("crs"),units=ds[var].attrs.get("units"),
                 physical_variable=ds[var].attrs.get("physical_variable"),support=ds[var].attrs.get("spatial_semantics"),
                 lat=ds.lat.values.tolist(),lon=ds.lon.values.tolist(),
                 relative_clock_ns=(ds.time.values.astype("datetime64[ns]")-start).astype("int64").tolist())
            for ds in scope])
    return {IDS:ids, "uncertainty_recipe_fingerprint":sha256(json.dumps(recipe,sort_keys=True,allow_nan=False).encode()).hexdigest()}


def bridge_sigma_lineage(source):
    event=next((r for r in reversed(source.history) if r.method==METHOD
                and r.parameters.get(IDS) is not None),None)
    if event is None:
        return ()
    ids=event.parameters.get(IDS)
    current=source.dataset.attrs.get("source_id")
    if (not isinstance(ids,(tuple,list)) or len(ids)!=2 or current!=ids[0]
            or any(not isinstance(value,str) or not value.strip() for value in ids)
            or len({s.strip().casefold() for s in ids})!=2
            or not event.parameters.get("verified_actual_utc_overlap_without_extrapolation")
            or not event.parameters.get("uncertainty_recipe_fingerprint")):
        raise SchemaError("Visible total error needs actual independent fine and coarse model recipe identities")
    return tuple(ids)
