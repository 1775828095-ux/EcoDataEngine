"""Only sample actual bracketed UTC donors from live spatiotemporal detail."""
import numpy as np
import pandas as pd

from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

DETAIL="fusion.spatiotemporal_detail"
KEY="_live_detail_utc_nearest_parent"
LINEAR_KEY="_live_detail_utc_linear_parent"


def _scope(context,targets,*,key,method):
    from dataclasses import replace
    from .raster_linear_instant_scope import checked_scope,KEY as LIVE_CLOCK

    bundle=context.sources[0]
    ds=bundle.dataset
    proof=context.parameters.get(key)
    if ds.attrs.get("data_role")!="spatiotemporal_reconstruction" and not proof:
        return None
    if not isinstance(proof,dict) or proof.get("coarse_constraint")!="exact declared cell-mean operator" or proof.get("reference_used") is not False:
        raise ValueError(f"Detail raster {method} requires the actual live detail result, not a detached derived field")
    if ds.attrs.get("data_role")!="spatiotemporal_reconstruction" or ds.attrs.get("crs")!="EPSG:4326":
        raise ValueError(f"Detail raster {method} requires the verified native physical grid")
    f=ds[context.variable]
    if (f.dims!=("time","lat","lon") or set(f.coords)!=set(f.dims)
            or not f.attrs.get("units") or not f.attrs.get("physical_variable")
            or "time_bnds" in ds or any(key in f.attrs for key in ("uncertainty_variable","ancillary_variables","recovery_mask"))
            or not all(isinstance(s,(str,np.datetime64)) and len(str(s))>=13 and ":" in str(s) for s in targets)):
        raise ValueError(f"Detail raster {method} needs actual instant-labelled native UTC requests and a physical field")
    clock=checked_scope(replace(context,parameters={**context.parameters,LIVE_CLOCK:True}),targets,min_targets=1)
    return ds,pd.DatetimeIndex(f.time.values),pd.DatetimeIndex(targets),clock


def prepare(context,targets):
    planned=_scope(context,targets,key=KEY,method="nearest")
    if planned is None:
        return None
    ds,anchor,desired,clock=planned
    old=anchor.to_numpy(dtype="datetime64[ns]").astype("int64")
    new=desired.to_numpy(dtype="datetime64[ns]").astype("int64")
    r=np.searchsorted(old,new,side="left")
    l=np.maximum(r-1,0)
    i=np.where(new-old[l]<=old[r]-new,l,r)
    return ds,i,desired,anchor[ i ].values,clock


def _retain_detail_recovery(source,output,variable):
    """Retain the original hourly input mask, never as the new target clock."""
    key=source[variable].attrs.get("native_temporal_recovery_provenance")
    if key is None:
        return
    if key!=variable+"__native_temporal_recovery":
        raise ValueError("Unexpected native Detail recovery provenance variable")
    mask=source.get(key)
    if (mask is None or mask.dims!=("time","recovery_source_lat","recovery_source_lon")
            or mask.size>2_000_000 or mask.dtype.kind not in "bui" or not np.isin(mask.values,[0,1]).all()
            or not np.array_equal(mask.time,source.time)):
        raise ValueError("Cannot detach the actual original Detail hourly input recovery footprint")
    output[key]=mask.rename({"time":"detail_recovery_source_time"})
    output[key].attrs.update(provenance="original hourly Detail input cells and UTC; not interpolated destination labels or missingness")


def result(context,plan,spec,started):
    from .open_source_spatial import finish

    ds,i,want,donors,clock=plan
    v=context.variable
    out=ds[[v]].isel(time=i).assign_coords(time=want)
    out.time.attrs.update(clock)
    support=dict(data_role="detail_nearest_time_estimate",source_role="model_estimate",
                 spatial_semantics="grid_estimate",ecodata_resource_provenance="model_estimate",
                 areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                 spatial_support_basis="copied from actual native detail donors; not a new observed area mean")
    out.attrs.update(support)
    out[v].attrs.update(support)
    out["detail_nearest_native_utc_donor"]=("time",donors,{"time_basis":"UTC"})
    _retain_detail_recovery(ds,out,v)
    r=finish(context,spec,out,dict(reference_used=False,method="nearest",
          detail_native_utc_donors_verified=True,temporal_extrapolation=False,
          exact_coarse_constraint_claimed_at_new_UTC=False),started)
    for axis in ("lat","lon"):
        k=r.data.dataset[axis].attrs.get("bounds") or r.data.dataset[axis].encoding.get("bounds")
        if k and k not in r.data.dataset:
            r.data.dataset[axis].attrs.pop("bounds",None)
            r.data.dataset[axis].encoding.pop("bounds",None)
    return r

def prepare_linear(context,targets):
    planned=_scope(context,targets,key=LINEAR_KEY,method="linear")
    if planned is None:
        return None
    ds,anchor,desired,clock=planned
    new=desired.to_numpy(dtype="datetime64[ns]").astype("int64")
    old=anchor.to_numpy(dtype="datetime64[ns]").astype("int64")
    if int(old[-1])-int(old[0])>np.iinfo(np.int64).max:
        raise ValueError("Detail raster linear anchors span more than the checked calendar can represent")
    r=np.searchsorted(old,new,side="left")
    exact=old[r]==new
    if np.all(exact):
        raise ValueError("Detail already has all requested exact UTC labels; use exact time selection rather than linear interpolation")
    l=np.where(exact,r,r-1)
    # Each target lies between two real anchors; no synthetic extra date is
    # eligible. Express deltas from the left anchor, not huge epoch floats.
    w=np.divide(new-old[l],old[r]-old[l],out=np.zeros(len(new)),where=~exact)
    return ds,desired,anchor.values[l],anchor.values[r],l,r,w,clock


def linear_result(context,plan,spec,started):
    from .open_source_spatial import finish

    ds,want,left,right,l,r,w,clock=plan
    v=context.variable
    field=ds[v]
    shape=(len(w),1,1)
    values=field.values[l]*(1-w.reshape(shape))+field.values[r]*w.reshape(shape)
    out=ds[[v]].isel(time=l).assign_coords(time=want)
    out[v]=out[v].copy(data=values)
    out.time.attrs.update(clock)
    support=dict(data_role="detail_linear_time_estimate",source_role="model_estimate",
                 spatial_semantics="grid_estimate",ecodata_resource_provenance="model_estimate",
                 areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                 spatial_support_basis="convex interpolation between native detail instants; not an observed area/time average")
    out.attrs.update(support)
    out[v].attrs.update(support)
    out["detail_linear_left_native_utc"]=("time",left,{"time_basis":"UTC"})
    out["detail_linear_right_native_utc"]=("time",right,{"time_basis":"UTC"})
    out["detail_linear_right_weight"]=("time",w,{"units":"1"})
    _retain_detail_recovery(ds,out,v)
    for axis in ("lat","lon"):
        key=ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")
        if key and key in ds:
            out[key]=ds[key]
    return finish(context,spec,out,dict(reference_used=False,method="linear",
        detail_native_utc_donors_verified=True,extrapolation="forbidden; verified UTC brackets",
        temporal_extrapolation=False,exact_coarse_constraint_claimed_at_new_UTC=False),started)
