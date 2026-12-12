"""Uncertainty is not estimated by fixed policy weights; do not invent that lineage."""
import numpy as np
import pandas as pd
from pyproj import CRS

from ecodata.core.exceptions import SchemaError
from .raster_reconstruction_task import _utc_declared
from .station_series import _not_protected


PRIMARY = "fusion.primary_weighted_mean"
RECEIPT = "verified_direct_primary_model_contributors"
_MODEL = {"model_estimate", "simulation", "forecast"}


def native_primary_model_ids(context):
    ids=[]
    epoch=None
    definition=None
    for bundle in context.sources:
        ds=bundle.dataset
        field=ds.get(context.variable)
        retained=ds.attrs.get("source_id")
        time=field.coords.get("time") if field is not None else None
        if (bundle.history or field is None or field.dims!=("lat","lon")
                or set(field.coords)!={"lat","lon","time"} or time is None or time.ndim!=0
                or time.dtype.kind!="M" or np.isnat(time.values) or not _utc_declared(ds,field)
                or time.attrs.get("bounds") or time.encoding.get("bounds")
                or {"time_bounds","time_bnds"} & set(ds.variables)
                or field.attrs.get("spatial_semantics") not in {"grid_estimate","point_estimate"}
                or field.attrs.get("temporal_semantics")!="instantaneous"
                or ds.attrs.get("source_role") not in _MODEL
                or field.attrs.get("source_role",ds.attrs["source_role"]) not in _MODEL
                or ds.attrs.get("fusion_method") or ds.attrs.get("calibration_signature")
                or not isinstance(retained,str) or not retained.strip() or field.size>2_000_000
                or not np.isfinite(field).all()
                or not ds.attrs.get("crs") or not CRS.from_user_input(ds.attrs["crs"]).equals(CRS.from_epsg(4326))):
            return None
        _not_protected(ds,field)
        stamp=time.values[()]
        if epoch is None:epoch=stamp
        if stamp!=epoch:return None
        traits=tuple(field.attrs.get(k) for k in ("physical_variable","units"))
        if definition is None:definition=traits
        if not all(traits) or traits!=definition:return None
        ids.append(retained.strip())
    if len(ids)<2 or len({v.casefold() for v in ids})!=len(ids):
        return None
    return ids


def check_declared_primary_qa(context):
    if context.parameters.get("require_verified_quality_observations") is not True:
        return
    latest=[next((r for r in reversed(bundle.history) if r.method==PRIMARY),None)
            for bundle in context.sources]
    if not any(latest):
        return
    observations=context.observations
    if not isinstance(observations,pd.DataFrame) or observations.attrs.get("source_role") not in {
            "measured","observation","observations","station_observations"}:
        raise SchemaError("QA after declared weighting requires independently identified true observations")
    measured=observations.attrs.get("source_id")
    if not isinstance(measured,str) or not measured.strip():
        raise SchemaError("QA after declared weighting needs a distinct identified measured cohort")
    canonical=lambda v:v.strip().casefold()
    seen={canonical(measured)}
    for bundle,record in zip(context.sources,latest):
        current=bundle.dataset.attrs.get("source_id")
        sites=record.parameters.get(RECEIPT) if record is not None else [current]
        if (not isinstance(current,str) or not current.strip()
                or not isinstance(sites,(tuple,list)) or len(sites)<(2 if record else 1)
                or any(not isinstance(v,str) or not v.strip() for v in sites)
                or canonical(current) not in {canonical(v) for v in sites}
                or record is None and bundle.history):
            raise SchemaError("QA after declared weighting needs actual disjoint contributor identities, not unknown derived peers")
        cohort={canonical(v) for v in sites}
        if len(cohort)!=len(sites) or seen & cohort:
            raise SchemaError("QA peer models or measured cohort reuse a real declared primary-weighted contributor")
        seen.update(cohort)
