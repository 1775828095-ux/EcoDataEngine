"""Replay two genuinely collocated model series before fitting one station ratio."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import CRS

from ecodata.core.schemas import EcoDataBundle

A = "fusion.series_missing_fallback"
B = "bias.prior_series_ratio"
DONOR = "historical_fallback_simulation"
KEY = "_checked_model_fallback_ratio_replay"
TOKEN = object()
MODELED = {"model", "model_estimate", "forecast", "simulation"}


def ancestor(nodes, parents):
    pending, visited = list(parents), set()
    while pending:
        k = pending.pop()
        if k in visited:
            continue
        visited.add(k)
        row = nodes[k]
        if row["operation"] == A:
            return True
        pending.extend(row["parents"])
    return False


def recipe(records, key):
    row = records[key]
    if row["operation"] != B or not ancestor(records, row["parents"]):
        return None
    if len(row["parents"]) != 1:
        raise ValueError("Fallback ratio requires one live fallback application parent")
    wanted = records[row["parents"][0]]
    primary = wanted["parameters"].get("primary_index")
    parents = wanted["parents"]
    if (wanted["operation"] != A or set(wanted["parameters"]) != {"primary_index"}
            or type(primary) is not int or primary not in (0, 1)
            or len(set(parents)) != 2 or any(records[p]["operation"] != "source" for p in parents)
            or row["parameters"].get("replay_training_prefix") is False):
        raise ValueError("Fallback ratio needs exact same-prefix earlier replay of two original raw model parents")
    sources = tuple(int(records[p]["parameters"]["source"][6:]) for p in parents)
    return dict(model_fallback_ratio=True, roots=sources, primary_index=primary)


def _identity(ds):
    value = ds.attrs.get("source_id")
    return value.strip().casefold() if isinstance(value, str) and value.strip().casefold() not in {"", "none", "nan", "unknown"} else ""


def _source(ds, variable, *, measured=False, gaps=False):
    from .native_nearest_edk import _protected, _ROLE_LABELS, _PROTECTED
    from .station_series import _intervals, _not_protected, _regular_times, _station_location

    field = ds[variable]
    _not_protected(ds,field)
    allowed={"measured", "observation", "observations", "station_observations"} if measured else MODELED
    groups=(ds.attrs,field.attrs)
    if (_protected(*groups) or any(
            any(str(value).strip().casefold() in _PROTECTED for value in ds[key].values.ravel())
            for key in _ROLE_LABELS if key in ds)):
        raise ValueError("Held or protected daily values cannot supply model fallback or prior fitting")
    declarations={str(m[k]).strip().casefold() for m in groups for k in ("source_role","ecodata_resource_provenance") if m.get(k)}
    if (not declarations or not declarations <= allowed or not _identity(ds)
            or not ds.attrs.get("crs") or not CRS.from_user_input(ds.attrs["crs"]).equals(CRS.from_epsg(4326))
            or field.dims != ("time",) or set(field.coords) != {"time","lat","lon"}
            or field.dtype.kind not in "iuf" or not 3 <= field.size <= 10_000
            or field.attrs.get("spatial_semantics") != "point"
            or field.attrs.get("temporal_semantics") != "accumulation"
            or field.attrs.get("physical_variable") != "precipitation_amount" or field.attrs.get("units") != "mm/day"
            or any(m.get(k) for m in groups for k in ("calibration_signature","bias_adjustment_applied",
                   "fusion_method","recovery_mask","distribution_transform","modeled_fallback_mask"))
            or np.isinf(field).any() or (field.values[np.isfinite(field.values)]<0).any()
            or (not gaps and not np.isfinite(field).all())):
        raise ValueError("Fallback ratio needs original nonnegative daily rain at one point, separately identified modeled and measured sources, with no previous calibration")
    stamp=np.timedelta64(1,"D")
    times=_regular_times(ds,field,stamp)
    _,edges,position=_intervals(ds,times,stamp,required=True)
    if position!=0 or not np.array_equal(edges.values[:,0],edges.values[:,0].astype("datetime64[D]")):
        raise ValueError("Fallback ratio requires actual native daily UTC start labels and contiguous midnight intervals")
    return _station_location(ds,variable,measured=measured),edges.values


def _verify_application(context, actual, primary, donor, variable, primary_index):
    from .station_series import _same_station

    event=context.sources[0].history[-1] if context.sources[0].history else None
    lp,t=_source(primary,variable,gaps=True)
    right,s=_source(donor,variable)
    _same_station(lp,right)
    if not np.array_equal(t,s):
        raise ValueError("Fallback ratio application needs identical original UTC intervals")
    got,clock=_source(actual,variable)
    _same_station(lp,got)
    if (event is None or event.method!=A or
            not np.array_equal(t,clock) or _identity(actual)!=_identity(primary)):
        raise ValueError("Fallback ratio requires the actual live, same-site and same-UTC fallback result")
    mask=~np.isfinite(primary[variable].values)
    expected=np.where(mask,donor[variable].values,primary[variable].values)
    proof=event.parameters
    if (not mask.any() or proof.get("filled")!=int(mask.sum()) or proof.get("primary_index")!=primary_index
            or proof.get("contributing_fallback_source_id")!=donor.attrs["source_id"]
            or proof.get("retained_values_unchanged") is not True or not np.array_equal(actual[variable],expected)):
        raise ValueError("Fallback ratio must actually use the distinct model donor only in original missing slots")
    return lp,t,int(mask.sum())


def bind(context, executor, detail):
    from .prior_graph_replay import _training_only,_window
    from .series_fusion import SeriesMissingFallback
    from .station_series import _same_station

    variable=context.variable
    lookup=context.parameters
    archive=lookup.get("prior_resources")
    if not isinstance(archive,dict) or not all(k in archive for k in ("historical_simulation",DONOR,"training_reference")):
        raise ValueError("Fallback ratio requires historical_simulation, historical_fallback_simulation and independent measured training_reference")
    if (lookup.get("fitted_state") is not None or lookup.get("observation_state_update") is not None
            or executor.context.parameters.get("fitted_state") is not None or context.validation_reference is not None):
        raise ValueError("Fallback ratio requires a fresh same-prefix prior, never a pre-fitted state")
    root=detail["roots"]
    pidx=detail["primary_index"]
    pri,alt=(executor.context.sources[root[i]].dataset for i in (pidx,1-pidx))
    acted=context.sources[0].dataset
    past,alternate,measured=(archive[k] for k in ("historical_simulation",DONOR,"training_reference"))
    if (_identity(pri)!=_identity(past) or _identity(alt)!=_identity(alternate)
            or len({_identity(pri), _identity(alt), _identity(measured)})!=3):
        raise ValueError("Fallback ratio needs the two distinct matching model identities and a third independent measured source")
    station,clock,app_count=_verify_application(context,acted,pri,alt,variable,pidx)
    declared=lookup.get("verified_station_target")
    if declared:
        _same_station(station,declared)
    originals=(("historical_simulation",past,pri), (DONOR,alternate,alt), ("training_reference",measured,pri))
    for role,ds,matching in originals:
        _training_only(ds,variable,role)
        _window(ds,variable,pd.Timestamp(clock[0,0]))
        if (ds.attrs.get("ecodata_resource_for")!=matching.attrs["source_id"] or
                ds.attrs.get("ecodata_resource_variable")!=variable):
            raise ValueError("Fallback ratio earlier source role or explicit original variable binding does not match")
    p,t=_source(past,variable,gaps=True);q,u=_source(alternate,variable);r,w=_source(measured,variable,measured=True)
    for point in (p,q,r):
        _same_station(station,point)
    if len(t)<30 or not np.array_equal(t,u) or not np.array_equal(t,w):
        raise ValueError("Fallback ratio needs at least 30 measured/calibration days sharing actual earlier UTC intervals")
    historical=(past,alternate) if pidx==0 else (alternate,past)
    contained=replace(context,sources=tuple(EcoDataBundle(ds) for ds in historical),parameters={"primary_index":pidx},
        observations=None,auxiliaries=(),validation_reference=None)
    earlier=SeriesMissingFallback().run(contained)
    n=earlier.report.get("filled")
    z=earlier.data.dataset[variable].values
    raw=past[variable].values
    if (n!=int((~np.isfinite(raw)).sum()) or not n or not np.isfinite(z).all()
            or not np.array_equal(z,np.where(np.isfinite(raw),raw,alternate[variable].values))):
        raise ValueError("Earlier same-prefix replay must actually use the historical donor to replace only original missing values")
    den=float(z.sum())
    if not np.isfinite(den) or den<=0:
        raise ValueError("Earlier replayed model rain total must be positive")
    ratio=float(measured[variable].sum())/den
    if not np.isfinite(ratio) or ratio<=0:
        raise ValueError("Earlier measured rain must define a positive finite calibration ratio")
    prefix=sha256(json.dumps({"operation":A,"primary_index":pidx,
        "source_ids":[_identity(d) for d in (pri,alt)]},sort_keys=True).encode()).hexdigest()
    state=xr.Dataset(dict(mean_ratio=xr.DataArray(ratio)),attrs=dict(
        calibration_source_id=pri.attrs["source_id"],training_end=str(pd.Timestamp(t[-1,0])),
        unit="mm/day",retained_entity_id=station["entity_id"],replay_fit_method="ratio",replay_prefix_sha256=prefix))
    proof=dict(status="REFITTED_ON_REPLAYED_HISTORY",operations=[A],training_records=len(t),prefix_sha256=prefix,
        historical_fallback_added=n,application_fallback_added=app_count,used_application_values_for_fitting=False,
        independent_measured_source=measured.attrs["source_id"])
    prep=dict(lookup.get("resource_preparation",{}),prior_graph_replay=proof)
    return replace(context,parameters={**lookup,"fitted_state":state,"resource_preparation":prep,KEY:TOKEN})
