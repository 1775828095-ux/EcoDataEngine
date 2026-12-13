"""Safe use of actual visible-centre or area-extreme results as modeled gap donors."""
from dataclasses import dataclass

import numpy as np

from .native_nearest_edk import _identity, _ROLE_LABELS, _PROTECTED
from .raster_reconstruction_task import _utc_declared, grid_edges

ACTIONS={"spatial.xarray_max":"cell_max","spatial.xarray_min":"cell_min",
         "fusion.visible_anchor_residual":"grid_estimate"}
COMPILED="_modeled_spatial_fallback_source_path"
BOUND="_modeled_spatial_fallback_live"
MASK="modeled_spatial_fallback_mask"
_MODEL={"model","model_estimate","forecast","simulation"}
_PARTITIONS={*_ROLE_LABELS,"role","dataset_split","ecodata_resource_role","workflow_resource_role"}
_RESERVED={*_PROTECTED,"reference","validation_reference","acceptance_reference"}


@dataclass(frozen=True)
class CheckedDonor:
    method: str
    raw_a: tuple[str,...]


def compile_path(records,key):
    row=records[key]
    i=row["parameters"].get("primary_index")
    if type(i) is not int or i not in (0,1) or len(row["parents"])!=2:
        return None
    a=records[row["parents"][1-i]]
    if a["operation"] not in ACTIONS or records[row["parents"][i]]["operation"]!="source":
        return None
    roots=tuple(records[k] for k in a["parents"])
    if not roots or any(r["operation"]!="source" for r in roots):
        return None
    return (a["operation"],tuple(int(r["parameters"]["source"][6:]) for r in roots),
            int(records[row["parents"][i]]["parameters"]["source"][6:]))


def _held(d,f):
    return (any(str(m.get(k,"")).strip().casefold() in _RESERVED or
                str(m.get("protected","")).strip().casefold() in {"1","true"}
                for m in (d.attrs,f.attrs) for k in _PARTITIONS)
            or any(np.isin(np.char.lower(np.char.strip(d[k].values.astype(str))),list(_RESERVED)).any()
                   for k in _PARTITIONS if k in d))


def check_raw(roots,primary,var):
    """Fail compile before a held raw input reaches A or B."""
    if any(_held(d,d[var]) for d in (*roots,primary)):
        raise ValueError("Held scoring fields cannot be used in modeled spatial fallback")
    identities=[_identity(d) for d in (*roots,primary)]
    if not all(identities) or len(set(identities))!=len(identities):
        raise ValueError("Modeled spatial fallback must have distinct independent original sources")
    if any(d.attrs.get("source_role") not in _MODEL for d in (*roots,primary)):
        raise ValueError("Modeled spatial fallback requires original modeled inputs, not purported measured values")
    return tuple(identities[:-1])


def checked(context):
    proof=context.parameters.get(BOUND)
    if not isinstance(proof,CheckedDonor):
        return None
    primary=context.parameters["primary_index"]
    v=context.variable
    first, donor=(context.sources[j].dataset for j in (primary,1-primary))
    a,b=first[v],donor[v]
    support=ACTIONS[proof.method]
    if _held(first,a) or _held(donor,b):
        raise ValueError("Held scoring fields cannot be used in modeled spatial fallback")
    if (not _identity(first) or _identity(first) in proof.raw_a or _identity(donor) not in proof.raw_a
            or any(d.attrs.get("source_role") not in _MODEL or f.attrs.get("source_role",d.attrs["source_role"]) not in _MODEL
                   for d,f in ((first,a),(donor,b))) or any(d.attrs.get("crs")!="EPSG:4326" for d in (first,donor))):
        raise ValueError("Modeled spatial fallback needs distinct original modeled sources on the same WGS84 grid")
    if not a.attrs.get("physical_definition") or a.attrs["physical_definition"]!=b.attrs.get("physical_definition"):
        raise ValueError("Modeled spatial fallback needs the same actual physical definition")
    if (a.attrs.get("spatial_semantics")!=support or b.attrs.get("spatial_semantics")!=support
            or any(f.dims not in {("lat","lon"),("time","lat","lon")} or "time" not in f.coords
                   or f.time.dtype.kind!="M" or np.isnat(f.time).any() or not _utc_declared(d,f)
                   for d,f in ((first,a),(donor,b)))):
        raise ValueError("Modeled spatial fallback requires the same actual UTC support; visible centre estimates are not areal observations")
    for axis in ("lat","lon"):
        names=[d[axis].attrs.get("bounds") or d[axis].encoding.get("bounds") for d in (first,donor)]
        if any(names) or support!="grid_estimate":
            if (not all(name and name in d for name,d in zip(names,(first,donor))) or
                    not np.allclose(grid_edges(first,axis),grid_edges(donor,axis),rtol=0,atol=1e-10)):
                raise ValueError("Modeled spatial fallback requires identical actual declared cell footprints")
    if MASK in first:
        raise ValueError("Existing modeled fill provenance cannot be overwritten")
    return dict(verified_modeled_spatial_donor=proof.method,modeled_fallback_mask=MASK,
                modeled_values_are_not_observations=True)
