"""Bounded repeated original station fits, with fixed metric coordinates per cohort."""
from dataclasses import dataclass,replace
from time import perf_counter

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle,TransformRecord
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from .contracts import AlgorithmResult
from .native_nearest_edk import _identity,_protected,_PROTECTED,_ROLE_LABELS


@dataclass(frozen=True)
class FixedNetwork:
    first: pd.DataFrame
    values: np.ndarray


def checked_network(raw,ds,f):
    from .metpy_measured_residual import _checked
    from .workflow_station_ports import MEASURED

    cols=("time","station_id","latitude","longitude","value","qc_flag","unit","variable","split")
    if (not isinstance(raw,pd.DataFrame) or not set(cols)<=set(raw) or len(raw)>32_768
            or raw.attrs.get("time_basis")!="UTC" or raw.attrs.get("temporal_semantics")!="instantaneous"
            or raw.attrs.get("crs")!="EPSG:4326" or not _identity(raw) or _identity(raw)==_identity(ds)
            or _protected(raw.attrs) or {"z","pressure","height","elevation_unit","pressure_unit"}&set(raw)):
        raise SchemaError("Repeated MetPy needs a bounded independent original measured network at actual UTC")
    if (not raw.split.eq("train").all() or not raw.qc_flag.eq("VALID").all()
            or not raw.unit.eq(f.attrs["units"]).all() or not raw.variable.eq(f.attrs["physical_variable"]).all()
            or any(raw[k].astype(str).str.strip().str.casefold().isin(_PROTECTED).any() for k in _ROLE_LABELS if k in raw)
            or ("protected" in raw and raw.protected.astype(str).str.strip().str.casefold().isin({"true","yes","1"}).any())
            or ("source_role" in raw and not raw.source_role.astype(str).str.strip().str.casefold().isin(MEASURED).all())
            or ("temporal_semantics" in raw and not raw.temporal_semantics.eq("instantaneous").all())
            or raw.station_id.isna().any()):
        raise SchemaError("Repeated MetPy cannot use protected or invalid observations, mismatched amounts or biased truth")
    t=pd.to_datetime(raw.time,errors="raise",utc=True,format="mixed").dt.tz_localize(None)
    q=raw.assign(time=t,station_id=raw.station_id.astype(str)).sort_values(["time","station_id"],kind="stable").reset_index(drop=True)
    unique=np.unique(q.time)
    n=len(unique);count,left=divmod(len(q),n) if n else (0,1)
    if left or not 5<=count<=32 or not np.array_equal(unique,f.time.values) or not np.array_equal(q.time.values,np.repeat(unique,count)):
        raise SchemaError("Repeated MetPy needs each real UTC cohort complete before fitting any earlier tails")
    ids=q.station_id.to_numpy(dtype=str).reshape(n,count)
    coords=q[["latitude","longitude"]].to_numpy(float).reshape(n,count,2)
    if len(set(ids[0]))!=count or np.any(ids!=ids[0]) or not np.array_equal(coords,np.broadcast_to(coords[0],coords.shape)):
        raise SchemaError("Repeated MetPy needs the same measured station IDs and true locations at every real UTC epoch")
    first=q.iloc[:count].copy()
    first.attrs.update(raw.attrs)
    screened=_checked(first)
    if len(screened)!=count or not np.isfinite(q.value.to_numpy(float)).all():
        raise SchemaError("Repeated MetPy cannot fill from an invalid measured cohort")
    values=q.value.to_numpy(float).reshape(n,count)
    if not np.array_equal(screened.station_id.to_numpy(),first.station_id.to_numpy()):
        raise SchemaError("Measured station normalization unexpectedly changed the fixed station order")
    return FixedNetwork(first,values)


def run_actual(context,plugin,spec):
    """Call the official numerical kernel for every timestamp; only reuse geometry."""
    from metpy.interpolate import interpolate_to_points
    from .open_source_stations import station_inputs,verified_station_epoch
    from .native_metpy_daily import RECEIPT,BARNES,CRESSMAN,ORDINARY
    from .station_live_drift import UNIVERSAL

    started=perf_counter()
    f,g,rows=spec
    method=plugin.spec.id
    pykrige=method in {ORDINARY,UNIVERSAL}
    if method not in {BARNES,CRESSMAN,ORDINARY,UNIVERSAL} or rows.values.shape[0]!=f.time.size:
        raise SchemaError("The fixed station batch requires an explicitly reviewed actual station estimator")
    initial=replace(context,sources=(EcoDataBundle(context.sources[0].dataset.isel(time=0)),),observations=rows.first)
    _,_,axes,train,points,query,outside,dropped=station_inputs(initial,4) if pykrige else station_inputs(initial)
    if (axes!=("lat","lon") or outside.any() or dropped or len(train)!=rows.values.shape[1]
            or not np.array_equal(train.station_id.values,rows.first.station_id.values)
            or verified_station_epoch(train,initial)!=f.time.values[0]):
        raise SchemaError("Repeated MetPy output requires all targets inside the actual measured hull at every UTC")
    if pykrige:
        from pykrige.ok import OrdinaryKriging
        from pykrige.uk import UniversalKriging

        solver=OrdinaryKriging if method==ORDINARY else UniversalKriging
        opts=dict(variogram_model=context.parameters.get("variogram_model","linear"),pseudo_inv=True)
        if method==UNIVERSAL:
            opts["drift_terms"]=["regional_linear"]
        out=[]
        for z in rows.values:
            estimator=solver(points[:,0],points[:,1],z,**opts)
            predicted,variance=estimator.execute("points",query[:,0],query[:,1])
            if np.ma.getmaskarray(predicted).any() or not np.isfinite(variance).all():
                raise SchemaError("An actual PyKrige cohort could not produce estimates on all supplied centres")
            out.append(np.asarray(predicted))
        result=np.stack(out)
    else:
        result=np.stack([interpolate_to_points(points,v,query,interp_type=plugin.method) for v in rows.values])
    result=result.reshape((f.time.size,g.lat.size,g.lon.size))
    if not np.isfinite(result).all():
        raise SchemaError("Repeated MetPy failed actual observed neighbour coverage; no fabricated temporal or spatial fills")
    support=dict(spatial_semantics="grid_estimate",source_role="model_estimate",
                 ecodata_resource_provenance="model_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                 spatial_support_basis="fixed phase modelled centres computed from the actual measured cohort per UTC")
    output=xr.Dataset({context.variable:(f.dims,result,{**f.attrs,**support})},
                      coords=dict(time=f.time,lat=g.lat,lon=g.lon),attrs={**context.sources[0].dataset.attrs,**support})
    report={RECEIPT:dict(operator=plugin.spec.id,times=f.time.size,temporal_interpolation=False,
        training_observations_used=True,held_observations_used=False), "backend":"PyKrige" if pykrige else "MetPy",
        "each_epoch_fitted_actual_variogram":pykrige,
        "station_geometry_reused_but_each_value_epoch_run":True,
        "measured_stations_per_epoch":rows.values.shape[1]}
    return AlgorithmResult(EcoDataBundle(output,context.sources[0].history+(TransformRecord(plugin.spec.id,
               report,f.size,result.size,perf_counter()-started),)),plugin.spec.id,report)


def frozen_dynamic(context,reference,earlier,receipt):
    from .primary_dynamic_prior import _KEY,_Prior

    f=reference[context.variable]
    old=earlier[context.variable]
    q=reference.get("station_id")
    proof=receipt.copy()
    valid=np.asarray(q.values,dtype=str) if q is not None else np.asarray([])
    if (min(f.lat.size,f.lon.size)<6 or f.time.size<24 or q is None or q.dims!=("lat","lon")
            or valid.size!=len(set(np.char.lower(np.char.strip(valid)).ravel()))
            or np.isin(np.char.lower(np.char.strip(valid)),["","unknown","nan","none"]).any()
            or (reference.get("qc_flag") is not None and not np.all(reference.qc_flag.values=="VALID"))):
        raise ValueError("Frozen Barnes dynamic fit needs distinct verified original earlier surveyed target sensors in at least a 6×6 mosaic")
    lon,lat=np.meshgrid(f.lon.values,f.lat.values)
    obs=f.mean("time")
    fitted=old.mean("time")
    groups=np.arange(lon.shape[0])[:,None]//2*((lon.shape[1]+1)//2)+np.arange(lon.shape[1])[None,:]//2
    positions=pd.DataFrame(dict(latitude=lat.ravel(),longitude=lon.ravel(),value=obs.values.ravel(),
             station_id=valid.ravel(),split="train",qc_flag="VALID",unit="K"))
    proof.update(earlier_spatial_blocks=int(np.unique(groups).size),surveyed_centres=lon.size,
                 application_used_for_fitting=False,used_acceptance_labels_for_fitting=False)
    p=context.parameters
    return replace(context,observations=positions,parameters={**p,_KEY:_Prior(fitted,groups.ravel(),proof),
                    "resource_preparation":{**p.get("resource_preparation",{}),"prior_graph_replay":proof}})
