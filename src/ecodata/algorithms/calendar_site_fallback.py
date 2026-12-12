"""A live climatological reconstruction may supply a missing modeled site-day."""
from dataclasses import replace

import numpy as np
import pandas as pd

from ecodata.core.exceptions import SchemaError

CALENDAR = "reconstruction.daily_month_mean"
MODEL_ROLES = {"model_estimate", "forecast", "simulation"}


def public_donor_index(graph):
    """Recognize the exact two-node desktop graph; callers cannot supply an index flag."""
    if len(graph.get("nodes", ())) != 2:
        return None
    fit = next((n for n in graph["nodes"] if n["algorithm"] == CALENDAR), None)
    fallback = next((n for n in graph["nodes"] if n["algorithm"] == "fusion.series_missing_fallback"), None)
    if not fit or not fallback or graph.get("output") != fallback["id"] or len(fit["parents"]) != 1:
        return None
    index = fallback.get("parameters", {}).get("primary_index")
    if type(index) is not int or index not in (0,1) or len(fallback["parents"]) != 2:
        return None
    application, = fit["parents"]
    main, donor = fallback["parents"][index],fallback["parents"][1-index]
    if donor != fit["id"] or {application,main} != {"source:0","source:1"}:
        return None
    return int(application.removeprefix("source:"))


def verified_calendar_fallback(context, primary_index):
    """Use an exact modeled donor but preserve original observations as a separate product."""
    from .station_series import _daily_units, _not_protected, _regular_times, _same_station, _station_location
    from .verified_daily_recovery_output import verified_daily_recovery_output

    primary, donor = (context.sources[primary_index], context.sources[1-primary_index])
    if not donor.history or donor.history[-1].method != CALENDAR:
        return None
    scope = verified_daily_recovery_output(replace(context,sources=(donor,)), CALENDAR)
    if not scope:
        raise SchemaError("Calendar fallback requires the verified same-station target and actual complete earlier independent measured calendar")
    left,right=primary.dataset,donor.dataset
    v=context.variable
    a,b=left[v],right[v]
    _not_protected(left,a)
    origin={str(attrs[key]).strip().casefold() for attrs in (left.attrs,a.attrs)
            for key in ("source_role","ecodata_resource_provenance") if attrs.get(key)}
    partitions=("split","partition","data_split","dataset_split")
    allowed=("application","development","train","training")
    if (left.attrs.get("source_role") not in MODEL_ROLES or not origin <= MODEL_ROLES
            or any(key in left and not np.isin(left[key].values.astype(str),allowed).all() for key in partitions)
            or any(meta.get(key) and str(meta[key]).strip().casefold() not in allowed
                   for meta in (left.attrs,a.attrs) for key in partitions)):
        raise SchemaError("Actual calendar fallback is modeled and requires a non-protected modeled primary, not original measurements")
    same = _station_location(left,v)
    derived = _station_location(right,v)
    _same_station(same,derived)
    fit=donor.history[-1].parameters["verified_calendar_recovery_prior"]
    if (not same["source_id"] or same["source_id"] in {derived["source_id"],fit["measured_source_id"]}
            or (left.attrs.get("workflow_member_token")
                and left.attrs["workflow_member_token"] == right.attrs.get("workflow_member_token"))):
        raise SchemaError("Calendar fallback requires distinct original modeled sources")
    tick=_regular_times(left,a,np.timedelta64(1,"D"))
    _,edges,_,_=_daily_units(left,a,a.attrs.get("units"),tick)
    _,expected,_,_=_daily_units(right,b,b.attrs.get("units"),right.time.values)
    definition=a.attrs.get("physical_definition")
    if (not definition or definition!=b.attrs.get("physical_definition")
            or not np.array_equal(tick,right.time.values) or not np.array_equal(edges.values,expected.values)
            or np.isinf(a.values).any() or np.any(a.values[np.isfinite(a.values)]<0.)):
        raise SchemaError("Calendar fallback requires the same actual UTC day intervals and nonnegative physical precipitation definition")
    return dict(donor_source_id=derived["source_id"],primary_source_id=same["source_id"],
                from_measured_prior_source_id=fit["measured_source_id"],station_id=same["entity_id"],
                filled_values_are_model_estimates=True)
