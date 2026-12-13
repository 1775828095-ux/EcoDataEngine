"""Apply the real horizontal PCHIP kernel at distinct original UTC instants."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmResult
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle,TransformRecord
from .live_station_residual_surface import surface
from .native_nearest_edk import _identity,_protected,_ROLE_LABELS,_PROTECTED
from .raster_reconstruction_task import _utc_declared

A="raster_task.pchip"
B="fusion.visible_anchor_residual"
PEER="_executor_native_PCHIP_visible_raw_coarse"
RECEIPT="actual_native_PCHIP_anchors_for_visible_residual"


def pairs(records,row):
    if row["operation"]!=B or len(row["parents"])!=2:
        return None
    idx=row["parameters"].get("fine_index")
    if type(idx) is not int or idx not in (0,1):
        return None
    owner,peer=row["parents"][idx],records[row["parents"][1-idx]]
    r=records[owner]
    if (r["operation"]!=A or len(r["parents"])!=1 or peer["operation"]!="source"
            or records[r["parents"][0]]["operation"]!="source"):
        return None
    return owner,int(peer["parameters"]["source"][6:]),idx


def _clock_and_coarse(context, fine, f, coarse):
    q=coarse.get(context.variable)
    measured={"measured","observation","original_measurement"}
    role=coarse.attrs.get("source_role")
    roles=measured if role in measured else {"simulation","forecast","model_estimate"}
    if (q is None or q.dims!=("time","lat","lon") or set(q.coords)!={"time","lat","lon"}
            or q.dtype.kind not in "fiu" or q.size>385000 or not 2<=len(q.time)<=24
            or role not in roles or q.attrs.get("source_role",role) not in roles
            or coarse.attrs.get("crs")!="EPSG:4326" or _protected(coarse.attrs,q.attrs,q.time.attrs)
            or q.time.dtype.kind!="M" or np.isnat(q.time.values).any() or not _utc_declared(coarse,q)
            or not np.all(np.diff(q.time.values)>np.timedelta64(0,"ns"))
            or q.attrs.get("temporal_semantics")!="instantaneous"
            or "time_bounds" in coarse or "time_bnds" in coarse or q.time.attrs.get("bounds") or q.time.encoding.get("bounds")
            or any(len(q[k])<3 or not np.isfinite(q[k]).all() or not np.all(np.diff(q[k])>0)
                   or np.max(abs(q[k]))>lim for k,lim in (("lat",90),("lon",180)))):
        raise SchemaError("Visible PCHIP needs independent original WGS84 surface data with a verified actual UTC time axis")
    for key in (*_ROLE_LABELS,"dataset_split","protected"):
        if key in coarse.variables and (coarse[key].size>385000 or
                np.isin(np.char.lower(np.char.strip(coarse[key].values.astype(str))),
                         list(_PROTECTED if key!="protected" else {"true","yes","1"})).any()):
            raise SchemaError("Visible PCHIP excludes held coarse measurements and models")
    if (not _identity(fine) or not _identity(coarse) or _identity(fine)==_identity(coarse)
            or any(q.attrs.get(k)!=f.attrs[k] for k in ("units","physical_variable","physical_definition"))
            or not np.isfinite(f).all() or not np.isfinite(q).all()
            or not np.isin(f.time.values,q.time.values).all()):
        raise SchemaError("Visible PCHIP must use distinct original finite coarse epochs with the same quantity, native units and exact UTC")
    original=np.asarray(f.time.values,dtype="datetime64[ns]")
    anchors=np.asarray(q.time.values,dtype="datetime64[ns]")
    wanted=context.parameters.get("raster_target_times")
    wanted=(np.asarray(wanted,dtype="datetime64[ns]") if wanted is not None else
            anchors[(anchors>=original[0])&(anchors<=original[-1])])
    if (len(original)<2 or wanted.ndim!=1 or not wanted.size or np.isnat(wanted).any()
            or not (np.diff(wanted)>np.timedelta64(0,"ns")).all()
            or not np.isin(wanted,anchors).all() or wanted[0]<original[0] or wanted[-1]>original[-1]
            or np.isin(wanted,original).all()):
        raise SchemaError("Visible PCHIP needs actual coarse target epochs bracketed by fine anchors, including genuinely new forecast times")
    return list(map(str,wanted))


def native_slices(context):
    coarse=context.parameters.get(PEER)
    if coarse is None:
        return None
    root=context.sources[0]
    ds=root.dataset
    if root.history or context.auxiliaries or context.validation_reference is not None or context.observations is not None:
        raise SchemaError("PCHIP anchors need only the two authentic original modeled/physical rasters, not fit labels or detached products")
    f=surface(ds,ds.get(context.variable),cube=True)
    wanted=_clock_and_coarse(context,ds,f,coarse)
    ty,tx=(np.asarray(context.target_lat),np.asarray(context.target_lon))
    for axis,query in (("lat",ty),("lon",tx)):
        if (query.ndim!=1 or len(query)<3 or not np.isfinite(query).all() or not np.all(np.diff(query)>0)
                or float(query[0])<=float(f[axis][0]) or float(query[-1])>=float(f[axis][-1])
                or float(query[0])<float(coarse[axis][0]) or float(query[-1])>float(coarse[axis][-1])):
            raise SchemaError("PCHIP must stay strictly inside its original native geometry and inside separate coarse coverage")
    if (len(ty)*len(tx)<=coarse.sizes["lat"]*coarse.sizes["lon"]
            or len(ty)*len(tx)*len(f.time)>128000):
        raise SchemaError("Visible PCHIP needs a bounded actual finer interpolation lattice than the independent coarse field")
    p={k:z for k,z in context.parameters.items() if k not in (PEER,"raster_target_times","timestamps")}
    return [replace(context,sources=(EcoDataBundle(ds.isel(time=i)),),parameters=p) for i in range(len(f.time))],wanted


def stacked(context,slices,wanted,run):
    original=context.sources[0].dataset
    v=context.variable
    results=[run(local) for local in slices]
    for i,result in enumerate(results):
        ds=result.data.dataset
        f=ds[v]
        if (f.dims!=("lat","lon") or f.time.values!=original.time.values[i]
                or f.attrs.get("spatial_semantics")!="grid_estimate" or not np.isfinite(f).all()
                or any(not np.array_equal(f[k],q) for k,q in (("lat",context.target_lat),("lon",context.target_lon)))):
            raise SchemaError("PCHIP native fine anchors must keep each original UTC and actual moved modeled centres")
    first=results[0].data.dataset
    combined=xr.concat([r.data.dataset[v] for r in results],dim=original.time).to_dataset(name=v)
    combined.attrs.update(first.attrs,source_role="model_estimate")
    combined[v].attrs.update(first[v].attrs,source_role="model_estimate")
    combined.time.attrs.update(original.time.attrs,time_basis="UTC")
    from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
    combined[v].attrs["areal_support_status"]=UNVERIFIED_CENTRE_SUPPORT
    for ax in ("lat","lon"):
        if not (name:=combined[ax].attrs.pop("bounds",None)):
            continue
        combined[ax].encoding.pop("bounds",None)
    proof=dict(original_model=_identity(original),original_coarse=_identity(context.parameters[PEER]),
       native_PCHIP_spatial_epochs=list(map(str,original.time.values)),wanted_actual_coarse_times=wanted,
       temporal_interpolation_in_A=False,fine_used_only_as_model_estimate=True)
    report={RECEIPT:proof,"original_PCHIP_backend_runs":len(results),"backend":"SciPy PCHIP"}
    return AlgorithmResult(EcoDataBundle(combined,(TransformRecord(A,report,original[v].size,combined[v].size),)),A,report)


def prepare_visible(context,idx,metadata):
    proof=(metadata.get("report") or {}).get(RECEIPT)
    fine,coarse=context.sources[idx],context.sources[1-idx]
    ds=fine.dataset;f=surface(ds,ds.get(context.variable),cube=True)
    wanted=_clock_and_coarse(context,ds,f,coarse.dataset)
    if (metadata.get("algorithm")!=A or not isinstance(proof,dict) or not fine.history
            or fine.history[-1].method!=A or fine.history[-1].parameters.get(RECEIPT)!=proof
            or coarse.history or proof.get("original_coarse")!=_identity(coarse.dataset)
            or proof.get("original_model")!=_identity(ds) or proof.get("wanted_actual_coarse_times")!=wanted
            or proof.get("native_PCHIP_spatial_epochs")!=list(map(str,f.time.values))
            or f.attrs.get("spatial_semantics")!="grid_estimate" or f.attrs.get("source_role")!="model_estimate"
            or not 0<float(context.parameters.get("residual_strength",0))<=1):
        raise SchemaError("Visible residual needs the live PCHIP estimated fine series and original distinct coarse field; no bypass or invented moments")
    return replace(context,parameters={**context.parameters,"raster_target_times":wanted})
