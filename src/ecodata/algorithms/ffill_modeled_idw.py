"""Use actually recovered model centres as IDW donors, never as instruments."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle,TransformRecord
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from .live_station_residual_surface import surface
from .native_nearest_edk import _identity,_protected
from .raster_reconstruction_task import _utc_declared

A="baseline.temporal_ffill"
NEAREST="baseline.temporal_nearest"
PRODUCERS={A,NEAREST}
B="fusion.idw"
KEY="_compiled_forward_filled_model_idw"


def prepare(ctx,metadata,original):
    src,=ctx.sources
    ds=src.dataset;f=surface(ds,ds.get(ctx.variable),cube=True)
    old=src.history[-1] if src.history else None
    expected=surface(original.dataset,original.dataset.get(ctx.variable),cube=True)
    geom=ctx.parameters.get("target_grid")
    stamp=geom.coords.get("time") if isinstance(geom,xr.Dataset) else None
    report=metadata.get("report") or {}
    marker=ds.get(f.attrs.get("recovery_mask",""))
    op=metadata.get("algorithm")
    if (ctx.observations is not None or ctx.auxiliaries or ctx.validation_reference is not None or original.history
            or not old or old.method!=op or op not in PRODUCERS or old.parameters!=report
            or _identity(ds)!=_identity(original.dataset)
            or original.dataset.attrs.get("source_role") not in {"simulation","forecast"}
            or f.attrs.get("source_role")!="model_estimate" or not report.get("native_hourly_grid")
            or report.get("per_original_cell") is not True or report.get("temporal_extrapolation") is not False
            or not report.get("filled") or not np.isfinite(f).all() or marker is None
            or expected.attrs.get("recovery_mask") or marker.dims!=f.dims or not np.isin(marker.values,[0,1]).all()
            or not np.array_equal(marker.values,np.isnan(expected.values))
            or not np.array_equal(f.values[~marker.values.astype(bool)],expected.values[~marker.values.astype(bool)])
            or any(not np.array_equal(f[k],expected[k]) for k in ("time","lat","lon"))
            or not isinstance(geom,xr.Dataset) or geom.data_vars or set(geom.coords)!={"time","lat","lon"}
            or geom.attrs.get("crs")!="EPSG:4326" or not _identity(geom) or _identity(geom)==_identity(ds)
            or _protected(geom.attrs,geom.lat.attrs,geom.lon.attrs)
            or stamp is None or stamp.ndim or stamp.dtype.kind!="M" or np.isnat(stamp.values)
            or _protected(stamp.attrs) or not _utc_declared(geom,stamp) or stamp.values not in f.time.values):
        raise SchemaError("Forward-filled IDW needs the live hourly model result, a separate eligible exact-UTC target and no independent observations substitution")
    if op==NEAREST:
        # Verify the actual replay at the original grid; no detached restored product.
        from .temporal_native_grid import recover_native_hourly

        again=recover_native_hourly(replace(ctx,sources=(original,)),"nearest",NEAREST)
        if again.report!=report or not np.array_equal(again.data.dataset[ctx.variable],f):
            raise SchemaError("Nearest IDW requires actual native original nearest donor computation")
    plane=f.sel(time=stamp)
    if (not marker.sel(time=stamp).any() or plane.size*geom.lat.size*geom.lon.size>750_000
            or any(geom[k].dims!=(k,) or not 2<=geom[k].size<=64 or not np.isfinite(geom[k]).all()
                   or not np.all(np.diff(geom[k])>0) or geom[k].values[0]<plane[k].values[0] or geom[k].values[-1]>plane[k].values[-1]
                   or not np.array_equal(geom[k],go) for k,go in (("lat",ctx.target_lat),("lon",ctx.target_lon)))
            or all(np.array_equal(geom[k],plane[k]) for k in ("lat","lon"))):
        raise SchemaError("Model-only IDW needs an actual restored hour and a bounded distinct in-domain target")
    yy,xx=np.meshgrid(plane.lat.values,plane.lon.values,indexing="ij")
    donors=pd.DataFrame(dict(latitude=yy.ravel(),longitude=xx.ravel(),value=plane.values.ravel(),split="train",
                             unit=plane.attrs["units"],source_role="model_estimate"))
    donors.attrs.update(source_id=_identity(ds),source_role="model_estimate",crs="EPSG:4326")
    window=ds.sel(time=stamp)
    window=window.drop_vars(marker.name)
    return replace(ctx,sources=(EcoDataBundle(window,src.history),),observations=donors,
                   parameters={**ctx.parameters,"observation_crs":"EPSG:4326"}),(plane,marker.sel(time=stamp),op)


def finish(ctx,result,proof):
    plane,mask,op=proof
    ds=result.data.dataset
    f=ds[ctx.variable]
    if (f.dims!=("lat","lon") or not np.isfinite(f).all()
            or any(not np.array_equal(f[k],x) for k,x in (("lat",ctx.target_lat),("lon",ctx.target_lon)))):
        raise SchemaError("Model-only IDW output lacks actual in-domain estimates")
    attrs=dict(plane.attrs)
    attrs.pop("recovery_mask",None)
    attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                 temporal_semantics="instantaneous",spatial_semantics="grid_estimate",
                 areal_support_status=UNVERIFIED_CENTRE_SUPPORT)
    out=f.assign_attrs(attrs).to_dataset(name=ctx.variable).assign_coords(time=plane.time)
    out.attrs.update(ds.attrs,source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                     time_basis="UTC",areal_support_status=UNVERIFIED_CENTRE_SUPPORT)
    tag="forward_filled" if op==A else "nearest_filled"
    out["original_model_donor_was_"+tag]=mask.rename(lat="native_lat",lon="native_lon").assign_attrs(
        long_name="Original modeled donor cell was temporally estimated; not an observation or target-cell mask")
    r=dict(result.report,actual_A_modeled_centres_used=True,independent_measured_donors_created=False,
           actual_source_utc=str(plane.time.values),actual_model_donor_temporal_method=op,
           **{tag+"_model_donor_cells":int(mask.sum())})
    h=ctx.sources[0].history
    return replace(result,data=EcoDataBundle(out,(*h,TransformRecord(B,r,plane.size,f.size))),report=r)
