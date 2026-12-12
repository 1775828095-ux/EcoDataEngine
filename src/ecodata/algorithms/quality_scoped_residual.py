"""A live observed residual and QA must not fit to the same measurements."""
from dataclasses import replace
from hashlib import sha256
import numpy as np
import pandas as pd

from ecodata.core.exceptions import SchemaError
from .gp_pressure_parent import cohort_receipt
from .gp_scoped_residual_parent import KEY, MEASURED, METHOD
from .pressure_plane import _pressure_axes, _utc_snapshot

_TOKEN = "independent_measured_parent"


def scoped_residual_event(bundle):
    event=next((r for r in reversed(bundle.history) if r.method==METHOD and
                r.parameters.get("measured_observation_parent_used")),None)
    return event


def verify_distinct_residual_qa(context):
    if context.parameters.get("require_verified_quality_observations") is not True:
        return
    found=[(s,scoped_residual_event(s)) for s in context.sources]
    if not any(e or s.dataset.attrs.get("observation_source")==_TOKEN for s,e in found):
        return
    from pyproj import CRS

    obs=context.observations
    columns={"station_id","latitude","longitude","split","qc_flag","variable","time"}
    if (not isinstance(obs,pd.DataFrame) or not columns<=set(obs)
            or obs.attrs.get("source_role") not in MEASURED
            or not obs.attrs.get("crs") or not obs.split.isin({"train","validation"}).all()
            or not obs.qc_flag.eq("VALID").all()
            or obs.station_id.isna().any() or obs.station_id.astype(str).str.strip().eq("").any()
            or not np.isfinite(obs[["latitude","longitude"]].to_numpy(float)).all()):
        raise SchemaError("QA after measured residual needs distinct actual development gauge roles")
    gate=replace(context,parameters={**context.parameters,"observation_crs":obs.attrs["crs"]})
    after=cohort_receipt(gate,obs)
    model_ids=[s.dataset.attrs.get("source_id") for s,_ in found]
    if (any(not isinstance(v,str) or not v.strip() for v in model_ids)
            or len({v.strip().casefold() for v in model_ids})!=len(model_ids)):
        raise SchemaError("QA after measured residual needs distinct actual model-source identities")
    model_hashes={sha256(v.strip().casefold().encode()).hexdigest() for v in model_ids}
    if after["source_fingerprint"] in model_hashes:
        raise SchemaError("QA measured source must be independent of all background models")
    for bundle,event in found:
        ds=bundle.dataset
        if not event and ds.attrs.get("observation_source")!=_TOKEN:
            continue
        field=ds.get(context.variable)
        if (not event or field is None or field.dims!=("lat","lon") or "z" in field.coords or _pressure_axes(field)
                or not field.attrs.get("physical_variable") or not obs.variable.eq(field.attrs["physical_variable"]).all()):
            raise SchemaError("QA needs actual scoped residual fitting provenance on the same surface quantity")
        _utc_snapshot(ds,field)
        before=event.parameters.get(KEY)
        if (not isinstance(before,dict) or before.get("epoch")!=str(field.time.values)
                or not before.get("source_fingerprint") or not before.get("station_keys")
                or not CRS.from_user_input(ds.attrs["crs"]).equals(CRS.from_user_input(obs.attrs["crs"]), ignore_axis_order=True)):
            raise SchemaError("QA needs actual scoped residual fitting provenance and the same measured CRS")
        if (before["source_fingerprint"]==after["source_fingerprint"] or before["source_fingerprint"] in model_hashes
                or set(before["station_keys"]) & set(after["station_keys"])):
            raise SchemaError("QA measured source, station IDs and locations must be disjoint from actual residual fitting stations")
