"""Only the direct, live scoped surface residual can take a second measured GP cohort."""
from dataclasses import replace

import numpy as np
import pandas as pd
from pyproj import CRS

from ecodata.core.exceptions import SchemaError
from ecodata.io.structures import table_frame
from .gp_pressure_parent import cohort_receipt
from .open_source_stations import verified_station_epoch

METHOD = "fusion.residual"
KEY = "_verified_surface_residual_measured_cohort"
MEASURED = {"measured", "observation", "observations", "station_observations"}


def surface_residual_cohort(context, stations, whole):
    """Record only measured source and location fingerprints from the actual executed rows."""
    df = table_frame(stations)
    df.attrs.update(stations.attrs)
    if df.attrs.get("source_id") is None:
        df.attrs["source_id"] = whole.attrs.get("source_id")
    crs = stations.attrs.get("crs") or whole.attrs.get("crs")
    local = replace(context, observations=df, parameters={**context.parameters, "observation_crs":crs})
    return cohort_receipt(local, df)


def verify_distinct_surface_residual_gp(context):
    source, = context.sources
    ds = source.dataset
    field = ds.get(context.variable)
    if field is None or field.dims != ("lat","lon") or "time" not in field.coords or field.time.ndim != 0:
        return
    event = source.history[-1] if source.history else None
    if event is not None and event.method != METHOD:
        return
    if ((not event or not event.parameters.get("measured_observation_parent_used"))
            and ds.attrs.get("observation_source") != "independent_measured_parent"):
        return
    from .pressure_plane import _pressure_axes, _utc_snapshot
    if "z" in field.coords or _pressure_axes(field):
        # This guard is not permission to replace verified height/pressure rules.
        return
    _utc_snapshot(ds,field)
    before = event.parameters.get(KEY) if event and event.method == METHOD else None
    if (not isinstance(before,dict) or before.get("epoch") != str(field.time.values)
            or not before.get("source_fingerprint") or not before.get("station_keys")):
        raise SchemaError("Surface residual GP requires live, verified residual fitting lineage")
    obs = context.observations
    protected = {"test","final_test","holdout","heldout","validation","evaluation","scoring","acceptance"}
    if (not isinstance(obs,pd.DataFrame) or not {"station_id","latitude","longitude","split"} <= set(obs)
            or not obs.split.eq("train").all()
            or any(str(obs.attrs.get(key,"")).casefold() in protected for key in ("split","partition","source_role","role"))
            or str(obs.attrs.get("protected","")).casefold() in {"true","1"}
            or obs.attrs.get("source_role") not in MEASURED
            or obs.station_id.isna().any() or obs.station_id.astype(str).str.strip().eq("").any()
            or not np.isfinite(obs[["latitude","longitude"]].to_numpy(float)).all()):
        raise SchemaError("Surface residual GP needs an independent verified measured training table")
    if (not obs.attrs.get("crs") or not context.parameters.get("observation_crs")
            or not CRS.from_user_input(obs.attrs["crs"]).equals(
                CRS.from_user_input(context.parameters["observation_crs"]), ignore_axis_order=True)):
        raise SchemaError("Surface residual GP observation CRS must match its explicit measured declaration")
    if (obs.attrs.get("temporal_semantics") not in {"instantaneous","instant","point_in_time"}
            or verified_station_epoch(obs,context) != field.time.values):
        raise SchemaError("Surface residual GP requires the exact verified independent observation time")
    after = cohort_receipt(context,obs)
    if (after["source_fingerprint"] == before["source_fingerprint"]
            or set(after["station_keys"]) & set(before["station_keys"])):
        raise SchemaError("Surface residual GP measured source, station IDs and locations must be disjoint")
