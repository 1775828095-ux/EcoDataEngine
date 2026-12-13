"""Apply genuine per-native-centre Extreme before ordinary in-domain interpolation."""
from dataclasses import replace

import numpy as np
import xarray as xr

from .native_nearest_edk import _identity,_protected
from .spatial_quantile_prior import _field_check
from .native_median_extreme import check_tail

A="bias.xsdba_extreme"
B="spatial.bilinear"
BILINEAR=frozenset({B,"spatial.regrid.bilinear"})
STATION="station.metpy_linear"
KEY="_executor_native_original_extreme_lattice"
PRIOR="_verified_native_original_extreme_lattice"
TOKEN=object()


def public(graph):
    if len(graph["nodes"])!=2:
        return None
    a,b=graph["nodes"]
    if (a["algorithm"]==A and b["algorithm"] in BILINEAR and len(a["parents"])==1
            and b["parents"]==[a["id"]] and graph["output"]==b["id"] and not b["parameters"]):
        return a,b


def root(rows,which,*,daily_station=False):
    a=rows[which]
    if (len(rows)==3 and a["operation"]==A and len(a["parents"])==1
            and rows[a["parents"][0]]["operation"]=="source"
            and any(b["operation"] in (BILINEAR | {STATION} if daily_station else BILINEAR) and not b["parameters"] and b["parents"]==[which] for b in rows.values())):
        name=rows[a["parents"][0]]["parameters"]["source"]
        if name.startswith("source") and name[6:].isdigit():
            return int(name[6:])


def bind(context,origin):
    from .prior_graph_replay import validate_replay_binding, _same_support, _clock

    p=context.parameters
    raw=origin.dataset
    v=context.variable
    f=raw.get(v)
    if f is None or f.dims==("time",):
        return context  # A scalar series is never promoted to a spatial grid.
    history=p.get("prior_resources") or {}
    target=p.get("target_grid")
    if (origin.history or context.validation_reference is not None or context.observations is not None or context.auxiliaries
            or p.get("fitted_state") is not None or p.get("observation_state_update")
            or p.get("adjustment_kind","+")!="+"
            or not all(isinstance(history.get(r),xr.Dataset) for r in ("training_reference","historical_simulation"))
            or not isinstance(target,xr.Dataset) or target.data_vars or set(target.coords)!={"lat","lon"}
            or raw.attrs.get("crs")!="EPSG:4326" or not _identity(raw)
            or raw.attrs.get("source_role") not in {"model","forecast","simulation","model_estimate"}
            or target.attrs.get("crs")!="EPSG:4326" or not _identity(target)
            or _identity(target)==_identity(raw) or _protected(target.attrs,raw.attrs,f.attrs)
            or any(f.attrs.get(k) or raw.attrs.get(k) for k in
                   ("bias_adjustment_applied","calibration_signature","fusion_method","recovery_mask","distribution_transform"))):
        raise ValueError("Native Extreme bilinear needs original matched earlier independent measurements and a distinct geometry; cannot use a fabricated grid")
    _field_check(raw,v,"grid_estimate")
    if not 365<=f.time.size<=4096 or not 2<=f.sizes["lat"]*f.sizes["lon"]<=16:
        raise ValueError("Native Extreme bilinear needs at least 365 original UTC days and a small complete centre grid")
    for axis,limit in (("lat",90),("lon",180)):
        a=f[axis];g=target[axis]
        if (a.dims!=(axis,) or g.dims!=(axis,) or min(a.size,g.size)<2 or g.size>16
                or not np.isfinite(a).all() or not (np.diff(a)>0).all() or not np.isfinite(g).all()
                or not (np.diff(g)>0).all() or (abs(a)>=limit).any()
                or not a.values[0]<g.values[0]<=g.values[-1]<a.values[-1]
                or not np.array_equal(g,context.target_lat if axis=="lat" else context.target_lon)):
            raise ValueError("Native Extreme bilinear needs real strictly interior distinct target centres, not extrapolation")
    hist,ref=(history[k] for k in ("historical_simulation","training_reference"))
    if _identity(target) in {_identity(ref),_identity(hist)}:
        raise ValueError("Geometry must not double as earlier truth or model source")
    for role,ds,support in (("historical_simulation",hist,"grid_estimate"),("training_reference",ref,"point")):
        if ds.attrs.get("crs")!="EPSG:4326" or not 365<=ds.sizes.get("time",0)<=4096:
            raise ValueError("Native Extreme prior must include at least 365 complete earlier UTC days and actual centres")
        validate_replay_binding(role,ds,raw,v,min(_clock(f)[0],np.datetime64(p.get("prior_replay_application_start",f.time.values[0]))))
        _same_support(raw,ds,v,confirmed_station_point_pair=role=="training_reference")
        _field_check(ds,v,support)
    if not np.array_equal(hist.time_bounds,ref.time_bounds):
        raise ValueError("Earlier original Extreme model and independent measured centres need actual matching UTC bounds")
    check_tail(p,ref[v],hist[v],f)
    info=dict(status="FROZEN_EARLIER_NATIVE_CENTRES",matched_earlier_days=hist.time.size,
            independent_measured_source=ref.attrs["source_id"],per_independent_centre=True,
            actual_new_bilinear_target=not p.get("_executor_extreme_followed_by_daily_station"),
            actual_distinct_station_target=bool(p.get("_executor_extreme_followed_by_daily_station")),
            used_application_values_for_fitting=False,
            used_acceptance_labels_for_fitting=False,unlabeled_application_tail_used_in_adjustment=True)
    return replace(context,parameters={**p,PRIOR:TOKEN,"training_reference":ref[v].assign_attrs(split="train"),
                     "historical_simulation":hist[v].assign_attrs(split="train"),
                     "calibration_source_id":raw.attrs["source_id"],
                     "resource_preparation":{**p.get("resource_preparation",{}),"prior_graph_replay":info}})
