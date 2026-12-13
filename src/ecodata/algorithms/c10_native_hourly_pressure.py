"""Exact temporal recovery on each genuinely observed model pressure coordinate."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmResult
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import TransformRecord
from ecodata.engines.units import UnitEngine
from .live_temporal_geometry import _held
from .native_nearest_edk import _identity
from .pressure_plane import _pressure_axes,_verified_values
from .raster_reconstruction_task import _utc_declared

A="baseline.temporal_linear"
B="vertical.metpy"
KEY="_c10_native_pressure_temporal_axis"
PROOF="actual_original_hourly_pressure_recovery"


def plans(records,context):
    producers={}; consumers={}
    for k,node in records.items():
        if node["operation"]!=B or len(node["parents"])!=1:continue
        prev,=node["parents"];a=records[prev]
        if a["operation"]!=A or len(a["parents"])!=1:continue
        root=records[a["parents"][0]]
        if root["operation"]!="source":continue
        native=context.sources[int(root["parameters"]["source"][6:])].dataset.get(context.variable)
        if native is not None and native.ndim==4:
            axis=node["parameters"].get("vertical_coordinate")
            if axis is None:
                declared=_pressure_axes(native)
                axis=declared[0].name if len(declared)==1 else ""
            producers[prev]=axis
            consumers[k]=axis
    return producers,consumers


def prepare(context,axis):
    if axis is None:return None
    src,=context.sources;d=src.dataset;f=d[context.variable]
    actual=_pressure_axes(f)
    roles={"forecast","simulation","model_estimate"}
    if (not isinstance(axis,str) or not axis or len(actual)!=1 or actual[0].name!=axis
            or f.dims!=("time",axis,"lat","lon") or set(f.coords)!=set(f.dims)
            or src.history or not _identity(d) or d.attrs.get("crs")!="EPSG:4326" or _held(d,f)
            or d.attrs.get("source_role") not in roles or f.attrs.get("source_role",d.attrs["source_role"]) not in roles
            or f.attrs.get("temporal_semantics")!="instantaneous"
            or f.attrs.get("spatial_semantics") not in {"grid_estimate","cell_mean"}
            or not f.attrs.get("physical_variable") or not f.attrs.get("units")
            or f.dtype.kind!="f" or f.size>262144 or f.sizes["time"]<3
            or f.time.dtype.kind!="M" or not _utc_declared(d,f) or np.isnat(f.time.values).any()
            or not np.all(np.diff(f.time.values)==np.timedelta64(1,"h"))
            or {"time_bounds","time_bnds"} & set(d.data_vars) or f.time.attrs.get("bounds") or f.time.encoding.get("bounds")
            or context.observations is not None or context.auxiliaries):
        raise SchemaError("Pressure recovery needs original unprotected finite physical pressure coordinates and true regular UTC hours, not a station or time intervals")
    UnitEngine.parse(f.attrs["units"])
    p=_verified_values(actual[0])
    if not 2<=p.size<=64 or any(not np.isfinite(f[k]).all() or not np.all(np.diff(f[k])>0) for k in ("lat","lon")):
        raise SchemaError("Pressure recovery needs actual unique ordered horizontal cells and multiple original pressure levels")
    vals=f.values
    missing=np.isnan(vals)
    if (not missing.any() or np.isinf(vals).any() or missing[0].any() or missing[-1].any()
            or np.any(missing[:-2]&missing[1:-1]&missing[2:])):
        raise SchemaError("Pressure recovery only supports bracketed internal gaps up to two UTC hours at each actual pressure/cell")
    return f,missing,axis


def run(context,scope):
    f,missing,axis=scope
    src=context.sources[0];d=src.dataset
    dates=pd.DatetimeIndex(f.time.values)
    vals=f.values
    points=vals.reshape(len(dates),-1)
    # Pandas fixed time interpolation is the existing temporal-linear kernel.
    result=pd.DataFrame(points,index=dates).interpolate(method="time",limit_area="inside").to_numpy().reshape(f.shape)
    if not np.isfinite(result).all() or not np.array_equal(result[~missing],vals[~missing]):
        raise SchemaError("Pressure time recovery changed a real donor or left an unsupported gap")
    out=d.copy(deep=False)
    out[context.variable]=f.copy(data=result)
    name=context.variable+"__recovered_original_pressure"
    out[name]=(f.dims,missing.astype("uint8"))
    tags=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    out.attrs.update(tags)
    out[context.variable].attrs.update(tags,recovery_mask=name)
    report={PROOF:True,"pressure_axis":axis,"pressure_unit":f[axis].attrs["units"],"filled":int(missing.sum()),
            "method":"linear","no_layer_mixing":True,"no_extrapolation":True,"reference_used":False}
    rec=TransformRecord(A,report,int(f.size),int(f.size))
    return AlgorithmResult(replace(src,dataset=out,history=src.history+(rec,)),A,report)


def finish(context,result,parent,axis):
    if axis is None:return result
    source=context.sources[0];native=source.dataset
    proof=parent.get("report") or {}
    v=context.variable
    dataset=result.data.dataset
    mask=native.get(native[v].attrs.get("recovery_mask"))
    if (parent.get("algorithm")!=A or proof.get(PROOF) is not True or proof.get("pressure_axis")!=axis
            or mask is None or not np.array_equal(dataset.time,native.time)
            or any(not np.array_equal(dataset[a],native[a]) for a in ("lat","lon"))
            or dataset[axis].attrs.get("units")!=result.report.get("output_unit")):
        raise SchemaError("MetPy needs actual recovered same-clock pressure columns, not inferred or archived pressure evidence")
    # The mask describes the original PRESSURE inputs, not the new output layer.
    name=mask.name
    filtered=dataset.copy(deep=False)
    var=filtered[v]
    var.attrs.pop("recovery_mask",None)
    destination="temporal_recovery_input_pressure"
    renamed=mask.rename({axis:destination})
    filtered[name]=renamed
    filtered[v].attrs["prior_temporal_pressure_recovery"]=name
    report={**result.report,"actual_temporal_linear_pressure_donors_used":True,
            "original_pressure_gap_provenance":name,"same_actual_UTC_clock":True}
    return replace(result,data=replace(result.data,dataset=filtered),report=report)
