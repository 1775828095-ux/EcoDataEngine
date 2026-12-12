"""Use a selected actual forest field, keeping its verified fit archive out of B."""
from dataclasses import dataclass
import re

import numpy as np
import pandas as pd

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import _utc_declared

FOREST = "reconstruction.prior_grid_forest"
SELECT = "bridge.select_time"
MASK = "prior_grid_forest_recovered"


@dataclass(frozen=True)
class ForestPlane:
    parent_index: int
    plane: object
    recovery_mask: object
    archive_id: str


def verified_plane(context):
    matches=[(i,src) for i,src in enumerate(context.sources) if len(src.history)>=2 and
             (src.history[-2].method,src.history[-1].method)==(FOREST,SELECT)]
    if not matches:
        return None
    if len(matches)!=1:
        raise SchemaError("Forest feature stack needs exactly one actual selected prior forest input")
    (idx,src),=matches;ds=src.dataset
    select=src.history[-1].parameters
    report=src.history[-2].parameters
    v=ds.attrs.get("workflow_field_name")
    f=ds.get(v) if isinstance(v,str) else None
    mask=ds.get(MASK)
    # Only the actual bound one-row plane can be exposed. No arbitrary
    # squeeze, label movement, or mixing unknown clock/pressure into this edge.
    t=f.coords.get("time") if f is not None else None
    if (f is None or f.dims!=("time","lat","lon") or f.sizes["time"]!=1
            or select.get("selected_steps")!=1 or select.get("interpolated") is not False
            or f.size>2_000_000 or f.dtype.kind not in "fiu" or not np.isfinite(f).all()
            or t is None or t.dtype.kind!="M" or np.isnat(t.values[0]) or not _utc_declared(ds,f)
            or t.attrs.get("bounds") or t.encoding.get("bounds") or {"time_bounds","time_bnds"}&set(ds)
            or f.attrs.get("temporal_semantics")!="instantaneous" or not _identity(ds)
            or _protected(ds.attrs,f.attrs) or set(f.coords)!={"time","lat","lon"}
            or f.attrs.get("prior_grid_forest_recovery_mask")!=MASK or mask is None or mask.dims!=f.dims
            or mask.dtype.kind not in "bui" or not np.isin(mask.values,(0,1)).all()
            or not 0<int(mask.sum())<=report.get("forest_recovered_cells",0)):
        raise SchemaError("Prior forest feature stack needs the actual selected recovered UTC plane and its native recovery mask")
    if any(not np.array_equal(ds[axis],requested) for axis,requested in
              (("lat",context.target_lat),("lon",context.target_lon))):
        raise SchemaError("Prior forest recovery evidence must stay on the same verified native plane")
    epoch=t.values[0]
    origin=_identity(ds)
    archive,=context.auxiliaries if len(context.auxiliaries)==1 else (None,)
    aid=_identity(archive) if archive is not None else ""
    end=pd.Timestamp(report.get("training_end"))
    target=archive.get("training_target") if archive is not None else None
    names=report.get("features",())
    if (not aid or aid==origin or aid!=report.get("verified_prior_covariate_archive_id")
            or report.get("reference_used") is not False or report.get("visible_values_preserved") is not True
            or not re.fullmatch(r"[a-f0-9]{64}",str(ds.attrs.get("prior_grid_fit_signature","")))
            or not pd.notna(end) or end.tzinfo is not None or end>=pd.Timestamp(epoch)
            or target is None or target.attrs.get("split")!="train"
            or target.attrs.get("source_role") not in {"measured","observation","observations"}
            or _protected(archive.attrs,target.attrs) or not names
            or set(archive.data_vars)!={"training_target",*names}
            or any(_protected(archive[k].attrs) or archive[k].attrs.get("feature_role")!="covariate" for k in names)
            or any(not np.array_equal(archive[axis],ds[axis]) for axis in ("lat","lon"))
            or not np.isin(epoch,archive.time.values)
            or tuple(target.attrs.get(k) for k in ("physical_variable","units"))
                !=tuple(f.attrs.get(k) for k in ("physical_variable","units"))):
        raise SchemaError("Prior forest fitting archive requires the exact independent archive previously used by A, not a B feature")
    identities={origin,aid}
    peers=0
    for i,other in enumerate(context.sources):
        if i==idx:
            continue
        od=other.dataset;oid=_identity(od)
        if not oid or oid in identities:
            raise SchemaError("Prior forest feature stack needs an independent same-UTC physical feature, not its archived training inputs")
        identities.add(oid)
        for field in od.data_vars.values():
            if not {"lat","lon"}<=set(field.dims):
                continue
            stamp=field.coords.get("time")
            if (field.dims!=("lat","lon") or stamp is None or stamp.ndim or stamp.dtype.kind!="M"
                    or stamp.values!=epoch or not _utc_declared(od,field)
                    or stamp.attrs.get("bounds") or stamp.encoding.get("bounds")
                    or {"time_bounds","time_bnds"}&set(od) or set(field.coords)!={"time","lat","lon"}
                    or _protected(od.attrs,field.attrs) or field.attrs.get("temporal_semantics")!="instantaneous"):
                raise SchemaError("Prior forest feature stack needs a distinct real instantaneous peer at the actual selected UTC")
            peers+=1
    if not peers:
        raise SchemaError("Prior forest feature stack needs a genuine independent same-UTC B source")
    plane=ds.isel(time=0,drop=False)
    return ForestPlane(idx,plane.drop_vars(MASK),plane[MASK],aid)
