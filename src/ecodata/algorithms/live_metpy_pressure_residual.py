from dataclasses import replace
import numpy as np
from ecodata.core.exceptions import SchemaError
from .live_temporal_geometry import _held
from .native_nearest_edk import _identity,_protected,_PROTECTED
from .pressure_plane import (_pressure_axes,_verified_values,_utc_snapshot,
                             verify_calibration_pressure,selected_metpy_pressure)
from .workflow_station_ports import checked_observation_parent

A="vertical.metpy"
B="fusion.residual"
KEY="_compiled_live_metpy_pressure_residual_root"

def root(records,row):
    if row["operation"]!=B or len(row["parents"])!=2:return None
    a,peer=(records[k] for k in row["parents"])
    if a["operation"]!=A or peer["operation"]!="source" or len(a["parents"])!=1:return None
    origin=records[a["parents"][0]]
    return int(origin["parameters"]["source"][6:]) if origin["operation"]=="source" else None

def bind(ctx,original,meta):
    source,point=ctx.sources
    d,raw,p=source.dataset,original.dataset,point.dataset
    f=d.get(ctx.variable); orig=raw.get(ctx.variable)
    axes=_pressure_axes(f) if f is not None else []
    before=_pressure_axes(orig) if orig is not None else []
    receipt=meta.get("report") or {}
    event=source.history[-1] if source.history else None
    if (original.history or point.history or not event or meta.get("algorithm")!=A
        or event.method!=A or event.parameters!=receipt or d.attrs.get("algorithm_id")!=A
        or not _identity(raw) or _identity(raw)!=_identity(d) or not _identity(p) or _identity(p)==_identity(raw)
        or len(axes)!=1 or len(before)!=1 or axes[0].name!=before[0].name
        or len(axes[0])>12 or orig.size>262144 or f.size>262144 or not np.isfinite(f).all()
        or f.dims!=(axes[0].name,"lat","lon") or "z" in f.coords
        or _held(d,f) or _held(raw,orig) or d.attrs.get("crs")!="EPSG:4326" or raw.attrs.get("crs")!="EPSG:4326"
        or not all(np.array_equal(f[k],orig[k]) for k in ("time","lat","lon"))
        or orig.attrs.get("temporal_semantics")!="instantaneous" or f.attrs.get("temporal_semantics")!="instantaneous"
        or not orig.attrs.get("physical_definition") or any(f.attrs.get(k)!=orig.attrs.get(k) for k in ("physical_definition","physical_variable","units"))
        or any(s in d or s in raw for s in ("time_bounds","time_bnds"))
        or "value" not in p or not 3<=p.value.size<=192 or "z" in p.variables or "height" in p.variables
        or _protected(p.attrs,p.value.attrs,*(x.attrs for x in p.coords.values()))
        or p.attrs.get("physical_definition")!=f.attrs.get("physical_definition")
        or any(np.isin(np.char.lower(np.char.strip(p[k].values.astype(str))),list(_PROTECTED)).any()
               for k in ("split","partition","source_role","data_role","dataset_split") if k in p)
        or ctx.model_constraints.get("require_uncertainty")):
        raise SchemaError("Residual needs actual original model MetPy pressure and distinct unscored independent measured data; no implicit surface or moved clocks")
    _utc_snapshot(raw,orig);_utc_snapshot(d,f)
    _verified_values(before[0]); x=axes[0]; points=_verified_values(x)
    if receipt.get("vertical_coordinate")!=x.name or receipt.get("output_unit")!=x.attrs.get("units") or not np.array_equal(points,receipt.get("target_levels",())):
        raise SchemaError("Live MetPy pressure levels do not match the actual executed numeric route")
    sensed=checked_observation_parent(p,field_metadata={})
    if (sensed.value.size!=p.value.size or not np.all(sensed.time.values==f.time.values)
        or set(sensed.unit.values)!={f.attrs["units"]} or set(sensed.variable.values)!={f.attrs["physical_variable"]}):
        raise SchemaError("Independent residual observations must all match the real UTC, quantity and unit")
    matches=[]
    for j in range(len(points)):
        try:verify_calibration_pressure(sensed,x.isel({x.name:j}))
        except SchemaError:continue
        matches.append(j)
    if len(matches)!=1:raise SchemaError("Independent measured residual needs the same explicitly measured pressure as one actual produced MetPy level")
    layer=d.isel({x.name:[matches[0]]})
    layer=layer.drop_vars([k for k in ("uncertainty","kriging_variance","sigma") if k in layer and k!=ctx.variable])
    local=replace(ctx,sources=(replace(source,dataset=layer),replace(point,dataset=sensed)))
    selected,_=selected_metpy_pressure(local)
    return selected
