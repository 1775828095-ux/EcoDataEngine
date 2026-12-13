"""Simultaneous original and independent nonredundant coarse-area constraints."""
import numpy as np
import xarray as xr
from scipy import sparse

from .native_nearest_edk import _identity
from .coarse_station_affine_restore import _held
from .qp_conservative_area import A as QP
from .workflow_station_ports import MEASURED

KEY="_executor_live_original_QP_coarse_area"
INDEX="_compiled_original_QP_coarse_root"


def root_index(records,key):
    row=records[key]
    if row["operation"]!="raster_task.coarse_consistency" or len(row["parents"])!=1:
        return None
    qp=records[row["parents"][0]]
    if qp["operation"]!=QP or len(qp["parents"])!=1:
        return None
    raw=records[qp["parents"][0]]
    if raw["operation"]=="source":
        return int(raw["parameters"]["source"][6:])


def extra_areas(context,new_operator):
    root=context.parameters.get(KEY)
    if root is None:
        return
    from .raster_reconstruction_task import _utc_declared, grid_edges, overlap_weights

    s,=context.sources;f=s.dataset;v=context.variable
    dst=context.parameters.get("coarse_reference")
    grid=context.parameters.get("target_grid")
    measured=context.observations
    event=s.history[-1] if s.history else None
    if (not isinstance(dst,xr.Dataset) or not isinstance(grid,xr.Dataset) or not isinstance(root,xr.Dataset)
            or event is None or not event.method.startswith("downscale.") or event.parameters.get("solver")!="OSQP"
            or set(event.parameters.get("solver_statuses",()))!={"optimal"}
            or f.attrs.get("coarse_consistency_operator")!="verified_spherical_cell_area"
            or v not in root or root[v].dims!=("time","lat","lon") or root.sizes["time"]!=1
            or f[v].dims!=("lat","lon") or f[v].size>4096 or v not in dst or "time" not in dst.coords
            or not _identity(measured) or _held(measured)):
        raise ValueError("Second coarse projection needs the actual converged native spherical QP and independent original measured areas")
    ds=(root,dst,grid,measured)
    identities=tuple(_identity(d) for d in ds)
    if not all(identities) or len(set(identities))!=4:
        raise ValueError("Second coarse projection needs unlike original measured area, independent station, target and new coarse sources")
    clock=root.time.values[0]
    for raw in (root,dst,f):
        var=raw[v]
        stamp=raw.time.values
        if (_held(raw,var) or raw.attrs.get("crs")!="EPSG:4326" or raw.time.dtype.kind!="M"
                or not _utc_declared(raw,var) or raw.time.attrs.get("bounds") or "time_bounds" in raw
                or not np.all(stamp==clock) or var.attrs.get("temporal_semantics")!="instantaneous"
                or var.attrs.get("spatial_semantics")!="cell_mean"
                or any(not root[v].attrs.get(k) or var.attrs.get(k)!=root[v].attrs.get(k) for k in ("units","physical_variable"))
                or var.attrs.get("physical_definition")!=root[v].attrs.get("physical_definition")):
            raise ValueError("Second coarse projection needs matched actual scalar UTC, physical values and explicit cell-mean support")
    for obs in (root,dst):
        if (obs.attrs.get("source_role") not in MEASURED or obs[v].attrs.get("source_role",obs.attrs["source_role"]) not in MEASURED
                or any(obs.attrs.get(k) for k in ("algorithm_id","processing_stage","fusion_method")) or not np.isfinite(obs[v]).all()):
            raise ValueError("Both coarse constraints must be original measured area sums normalized to cell means, not estimates")
    if _held(grid):
        raise ValueError("Second coarse projection refuses locked geometry")
    mats=[]
    for axis in ("lat","lon"):
        for ds in (root,dst,f,grid):
            if (name:=ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")) not in ds:
                raise ValueError("Second coarse projection needs all real declared area edges")
        fine,old,new,geo=(grid_edges(ds,axis) for ds in (f,root,dst,grid))
        if (not np.array_equal(fine,geo) or not np.array_equal(f[axis],grid[axis])
                or dst.sizes[axis]>root.sizes[axis]
                or not np.allclose(fine[[0,-1]],old[[0,-1]],atol=1e-10,rtol=0)
                or not np.allclose(fine[[0,-1]],new[[0,-1]],atol=1e-10,rtol=0)):
            raise ValueError("Second coarse areas must completely cover the known original same footprint on a coarser lattice")
        mats.append(overlap_weights(fine,old,axis=="lat"))
    operator=sparse.kron(*mats,format="csr")
    q=root[v].values[0].ravel()
    if np.max(np.abs(operator@f[v].values.ravel()-q))>1e-6:
        raise ValueError("First live QP did not retain the original measured spherical-area equality")
    if max(operator.shape[0]+new_operator.shape[0],operator.shape[1])>1024:
        raise ValueError("Second coarse verified independence is bounded to small actual area systems")
    r=np.linalg.matrix_rank(operator.toarray(),tol=1e-10)
    r2=np.linalg.matrix_rank(sparse.vstack([operator,new_operator]).toarray(),tol=1e-10)
    if r2<=r:
        raise ValueError("Second coarse rows add no independent area constraint, or conflict with original measured anchors")
    return operator,q,int(r2-r)
