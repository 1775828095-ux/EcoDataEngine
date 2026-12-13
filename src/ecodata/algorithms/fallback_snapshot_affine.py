"""Affine fit may use an actual two-model native snapshot and a third measured original."""
from dataclasses import dataclass, replace

import numpy as np

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity, _protected
from .station_rf_fallback_background import FALLBACK, PROOF

AFFINE="bias.station_affine"
REGRESSION="station.pykrige_regression"
DONOR="native_affine_fallback_donor"
KEY="_affine_original_native_fallback"
BOUND="_affine_native_gap_snapshot_live"


@dataclass(frozen=True)
class VerifiedNativeFallback:
    filled: int


def confirmed_count(context):
    record=context.parameters.get(BOUND)
    return record.filled if isinstance(record,VerifiedNativeFallback) else 0


def public_pair(graph):
    if len(graph["nodes"])!=2:
        return None
    by={r["id"]:r for r in graph["nodes"]}
    b=by.get(graph["output"],{})
    if b.get("algorithm")!=AFFINE or len(b.get("parents",[]))!=1:
        return None
    a=by.get(b["parents"][0],{})
    parents=a.get("parents",[])
    i=a.get("parameters",{}).get("primary_index")
    if (a.get("algorithm")==FALLBACK and len(parents)==2 and type(i) is int and i in (0,1)
            and len(set(parents))==2 and all(p.startswith("source:") for p in parents)):
        return parents[i],parents[1-i],1-i
    return None


def compilation(row,records):
    if len(row["parents"])!=1:
        return None
    a=records[row["parents"][0]]
    if a["operation"]!=FALLBACK or len(a["parents"])!=2:
        return None
    parents=[records[k] for k in a["parents"]]
    i=a["parameters"].get("primary_index")
    if (type(i) is not int or i not in (0,1) or set(a["parameters"])-{"primary_index","_ape_resources"}
            or any(r["operation"]!="source" for r in parents)):
        return None
    return tuple(int(parents[j]["parameters"]["source"][6:]) for j in (i,1-i))


def bind(context,originals,scope,meta):
    bundle,=context.sources
    orig=bundle.dataset;v=context.variable
    if meta.get("algorithm")==REGRESSION and orig[v].attrs.get("physical_variable")=="air_temperature":
        from .gp_observation_interpolation_parent import scope as station_fit,RESOURCE

        cal=context.parameters.get("calibration_observations")
        verified,proof=station_fit(replace(context,parameters={**context.parameters,RESOURCE:cal}))
        if not proof:
            raise SchemaError("Regression-affine needs the real disjoint station cohorts and verified original A-only elevation")
        return replace(verified,parameters=context.parameters)
    if scope is None:
        return context
    p,d=(originals[i] for i in scope)
    a,b=p.dataset,d.dataset
    if any(s[v].dims!=("lat","lon") or s[v].attrs.get("physical_variable")!="air_temperature" for s in (a,b)):
        return context  # located series are not a raster; unrelated paths are unchanged
    cal=context.parameters.get("calibration_observations")
    e=bundle.history[-1] if len(bundle.history)==1 else None
    proof=e.parameters.get(PROOF) if e and e.method==FALLBACK else None
    if (not isinstance(proof,dict) or meta.get("algorithm")!=FALLBACK
            or tuple(proof["source_ids"])!=tuple(_identity(s) for s in (a,b)) or proof["measured_values_used"] is not False
            or _identity(orig)!=_identity(a) or not _identity(cal) or _identity(cal) in proof["source_ids"]
            or cal.attrs.get("ecodata_resource_for")!=a.attrs["source_id"]
            or cal.attrs.get("ecodata_resource_variable")!=v or _protected(cal.attrs)
            or cal.attrs.get("physical_definition")!=a[v].attrs.get("physical_definition")
            or cal.attrs.get("temporal_semantics")!="instantaneous"
            or proof["actual_epoch"]!=str(orig.time.values)):
        raise SchemaError("Fallback affine requires real distinct original native model contributors, same-UTC finite filled cells and a third independent measured station source")
    mask=~np.isfinite(a[v].values)
    if (int(mask.sum())!=proof["filled"] or not np.array_equal(orig[v],np.where(mask,b[v],a[v]))
            or any(not np.array_equal(orig[k],a[k]) for k in ("time","lat","lon"))):
        raise SchemaError("Fallback affine requires the actual complete live filled model field on its original support")
    return replace(context,parameters={**context.parameters,BOUND:VerifiedNativeFallback(proof["filled"])})
