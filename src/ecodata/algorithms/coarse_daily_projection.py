"""Complete, independently observed daily coarse constraints, one solve per true UTC day."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from .raster_reconstruction_task import _utc_declared


def daily_projection_inputs(context):
    if not context.sources:
        return None
    bundle = context.sources[0]
    src = bundle.dataset
    peer = context.parameters.get("coarse_reference")
    if (not isinstance(peer,xr.Dataset) or src.sizes.get("time",0) < 2
            or peer.sizes.get("time",0) < 2):
        return None
    name = context.variable
    shape = ("time","lat","lon")
    if (name not in src or name not in peer or src[name].dims != shape or peer[name].dims != shape
            or "time" not in src.coords or "time" not in peer.coords):
        raise ValueError("Daily coarse projection requires actual time-lat-lon model and measured grids")
    if (src.sizes["time"] > 366 or src[name].size > 120_000 or peer[name].size > 120_000):
        raise ValueError("Daily coarse projection exceeds the bounded native solver budget")
    ids = tuple(str(ds.attrs.get("source_id", "")).strip().casefold() for ds in (src,peer))
    if not all(ids) or ids[0] == ids[1]:
        raise ValueError("Daily coarse projection requires truly independent model and measured source identities")
    def role(ds):
        return str(ds.attrs.get("ecodata_resource_provenance") or ds.attrs.get("source_role") or "").strip().casefold()
    if (role(src) not in {"model_estimate","simulation","forecast","model"}
            or role(peer) not in {"measured","observed","observation","measurement","in_situ"}):
        raise ValueError("Daily coarse projection requires modeled input and independently measured coarse coverage")
    from .native_complete_constrained_hours import KEY,preflight

    native_hourly=context.parameters.get(KEY) is True
    def support(ds):
        if native_hourly:
            _,b=preflight(ds,name)
            if b is None:
                raise ValueError("Original measured hourly coarse support must be a real bounded interval")
            return b.name,b.values
        clock=ds.time
        bounds=clock.attrs.get("bounds") or clock.encoding.get("bounds")
        meaning=ds[name].attrs.get("temporal_semantics",ds.attrs.get("temporal_semantics"))
        if (not _utc_declared(ds,ds[name]) or clock.dtype.kind != "M" or not bounds or bounds not in ds
                or meaning not in {"mean","interval_mean"}):
            raise ValueError("Daily coarse projection requires actual UTC interval means with declared bounds")
        packet=ds[bounds]
        if packet.ndim != 2 or packet.dims[0] != "time" or packet.shape != (clock.size,2) or packet.dtype.kind != "M":
            raise ValueError("Daily coarse projection requires two actual native bounds per daily value")
        stamps=clock.values
        start,end=packet.values.T
        one_day=np.timedelta64(1,"D")
        if (np.isnat(packet.values).any() or np.isnat(stamps).any()
                or not np.array_equal(stamps,start) or not np.array_equal(stamps,stamps.astype("datetime64[D]"))
                or not np.all(end-start==one_day) or not np.array_equal(start[1:],end[:-1])):
            raise ValueError("Daily coarse projection needs exact contiguous midnight UTC daily windows")
        return bounds,packet.values
    bn, edges=support(src)
    rn, redges=support(peer)
    if not np.array_equal(edges,redges):
        raise ValueError("Daily coarse projection needs matching actual model and observed daily windows")

    def local(i):
        def select(ds,key):
            a=ds.isel(time=i,drop=False).copy(deep=False)
            a.time.attrs={**a.time.attrs,"bounds":key}
            return a
        model=EcoDataBundle(select(src,bn),bundle.history)
        return replace(context,sources=(model,*context.sources[1:]),parameters={
                       **context.parameters,"coarse_reference":select(peer,rn)})
    return src,bn,local


def daily_projection_output(context, projection, plan, started, *, anchored=False):
    from .open_source_spatial import finish

    source,bounds,local=plan
    out=[]; errors=[]
    for i in range(source.sizes["time"]):
        result=projection.run(local(i))
        out.append(result.data.dataset.drop_vars(bounds))
        errors.append(result.report["coarse_max_abs_error"])
    merged=out[0].drop_vars([context.variable,"time"]).assign_coords(time=source.time)
    field=xr.concat([x[context.variable].drop_vars("time") for x in out],dim=source.time,
                    coords="minimal",compat="equals",join="exact")
    merged[context.variable]=field.transpose("time","lat","lon")
    merged[bounds]=source[bounds]
    merged.time.attrs={**source.time.attrs,"bounds":bounds}
    merged.time.encoding={k:v for k,v in source.time.encoding.items() if k != "bounds"}
    from .native_complete_constrained_hours import KEY

    scope=({"native_hourly_solves":len(out)} if context.parameters.get(KEY) is True else {"native_daily_solves":len(out)})
    if anchored:
        from .raster_reconstruction_task import grid_edges, overlap_weights
        from scipy import sparse

        coarse=context.parameters["coarse_reference"]
        constraint=sparse.kron(
            overlap_weights(grid_edges(merged,"lat"),grid_edges(coarse,"lat"),latitude=True),
            overlap_weights(grid_edges(merged,"lon"),grid_edges(coarse,"lon")),format="csr")
        values=merged[context.variable].values.reshape(len(source.time),-1)
        goal=coarse[context.variable].values.reshape(len(source.time),-1)
        err=float(np.max(np.abs((constraint@values.T).T-goal)))
        if not np.isfinite(err) or err>1.e-7:
            raise ValueError("Fixed original coarse anchor verification failed on published fine cells")
        scope=dict(original_qp_anchor_preserved=True,verified_native_interval_solves=len(out),
                   actual_spherical_overlap=True,coarse_max_abs_error_after_publication=err,
                   fine_measurement_created=False, identical_original_spatial_and_temporal_support=True)
        roles=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                   spatial_support_basis="Modeled fine cells constrained to the trusted original measured coarse cell means")
        merged.attrs.update(roles, original_trusted_coarse_measurement_source_id=coarse.attrs["source_id"])
        merged[context.variable].attrs.update(roles)
    return finish(context,projection.spec,merged,dict(**scope,
        actual_coarse_source_id=context.parameters["coarse_reference"].attrs["source_id"],
        coarse_max_abs_error=max(errors),physical_total_conservation_asserted=False),started)
