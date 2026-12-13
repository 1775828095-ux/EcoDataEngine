"""One live native model calibration followed by a distinct measured linear residual."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity, _protected, _ROLE_LABELS, _PROTECTED
from .native_modeled_fallback import _declared_model
from .raster_reconstruction_task import _utc_declared

DYNAMIC="bias.dynamic_regime"
SCALING="bias.xsdba_scaling"
LINEAR="station.metpy_linear"
PRODUCERS={DYNAMIC,SCALING}
KEY="_c13_native_calibration_producer"
RECEIPT="checked_independent_native_calibration"


def plan(rows, ctx):
    from .metpy_measured_residual import RESOURCE
    if len(rows)!=3 or ctx.parameters.get(RESOURCE) is None:
        return {}
    for b in rows.values():
        if b["operation"]!=LINEAR or len(b["parents"])!=1:
            continue
        key,=b["parents"];a=rows[key]
        if a["operation"] in PRODUCERS and len(a["parents"])==1 and rows[a["parents"][0]]["operation"]=="source":
            return {key:a["operation"]}
    return {}


def _surface(ds,v,role):
    f=ds.get(v)
    if (f is None or f.dims!=("time","lat","lon") or set(f.coords)!=set(f.dims)
            or not 6<=f.sizes["lat"]<=25 or not 6<=f.sizes["lon"]<=25 or f.size>165000
            or not _identity(ds) or ds.attrs.get("crs")!="EPSG:4326" or not _utc_declared(ds,f)
            or f.attrs.get("temporal_semantics")!="instantaneous" or f.attrs.get("physical_variable")!="air_temperature"
            or f.attrs.get("units")!="K" or not f.attrs.get("physical_definition")
            or f.attrs.get("spatial_semantics")!=("point" if role=="measured" else "grid_estimate")
            or not np.isfinite(f).all() or not 150<float(f.min())<=float(f.max())<350
            or any(k in ds for k in ("time_bounds","time_bnds","lat_bnds","lon_bnds"))
            or f.time.attrs.get("bounds") or f.time.encoding.get("bounds")
            or _protected(ds.attrs,f.attrs,f.time.attrs) or any(_PROTECTED & {
                 str(s).strip().casefold() for s in ds[k].values.ravel()} for k in (*_ROLE_LABELS,"dataset_split") if k in ds)
            or any(m.get(k) for m in (ds.attrs,f.attrs) for k in ("bias_adjustment_applied","calibration_signature",
                        "fusion_method","distribution_transform","recovery_mask","protected"))
            or any(f[a].dims!=(a,) or not np.isfinite(f[a]).all() or not (np.diff(f[a])>0).all() or
                 (abs(f[a])>=lim).any() or f[a].attrs.get("bounds") or f[a].encoding.get("bounds")
                 for a,lim in (("lat",90),("lon",180)))):
        raise SchemaError("Native Linear residual needs complete same-quantity positive K instantaneous fields at real WGS84 centers, not held or altered data")
    if role=="measured":
        origins={str(m[k]).strip().casefold() for m in (ds.attrs,f.attrs)
                 for k in ("source_role","ecodata_resource_provenance") if m.get(k)}
        if not origins or not origins<={"measured","observation","observations","station_observations","original_measurement"}:
            raise SchemaError("Native Linear residual requires distinct actual earlier measured temperature, not an earlier model as truth")
        st=ds.get("station_id")
        ids=np.char.lower(np.char.strip(st.values.astype(str).ravel())) if st is not None else np.array([])
        if (st is None or st.dims!=("lat","lon") or len(set(ids))!=st.size
                or bool(set(ids)&{"","none","nan","unknown"})
                or ("qc_flag" in ds and not np.all(ds.qc_flag.values=="VALID"))):
            raise SchemaError("Native Linear residual requires verified independent measured identities and quality at actual earlier centers")
    elif not _declared_model(ds,f):
        raise SchemaError("Native calibration starts on one actual modeled temperature and the same earlier simulation")
    return f


def prepare(context, op, resources):
    from .metpy_measured_residual import _checked, RESOURCE, RESULT_TARGET
    from .primary_dynamic_prior import _KEY as DYNAMIC_PRIOR, _Prior
    from .prior_graph_replay import _clock,_same_support,validate_replay_binding

    src,=context.sources
    v,p=context.variable,context.parameters
    raw=src.dataset
    if (src.history or context.observations is not None or context.auxiliaries or context.validation_reference is not None
            or p.get("require_uncertainty") or context.model_constraints.get("require_uncertainty")
            or p.get("adjustment_kind","+")!="+" or p.get("fitted_state") is not None or p.get("observation_state_update")):
        raise SchemaError("Native calibration needs one original model and separately verified pre-application training, not an old fitted state")
    f=_surface(raw,v,"model")
    prior=resources.get("prior_resources") or {}
    h,r=(prior.get(k) for k in ("historical_simulation","training_reference"))
    target=resources.get(RESULT_TARGET)
    if not all(isinstance(x,xr.Dataset) for x in (h,r,target)) or resources.get(RESOURCE) is None:
        raise SchemaError("Native Linear residual needs historical model, earlier measured centres, current independent stations and separate geometry")
    old=_surface(h,v,"model");truth=_surface(r,v,"measured")
    b_rows=_checked(resources[RESOURCE])
    cut=_clock(f)
    if (len(cut)!=1 or not 32<=len(old.time)<=366 or not _clock(old).equals(_clock(truth))
            or not np.all(np.diff(old.time.values)==np.timedelta64(1,"D"))
            or np.any((old.time.values-old.time.values.astype("datetime64[D]"))!=
                     (f.time.values[0]-f.time.values[0].astype("datetime64[D]")))):
        raise SchemaError("Native Linear residual requires one actual epoch and paired earlier complete daily samples at the same real UTC phase")
    for role,ds in (("historical_simulation",h),("training_reference",r)):
        validate_replay_binding(role,ds,raw,v,min(cut[0],pd.Timestamp(p.get("prior_replay_application_start",cut[0]))))
        _same_support(raw,ds,v,confirmed_station_point_pair=role=="training_reference")
    if (len({_identity(raw),_identity(r),_identity(b_rows),_identity(target)})!=4
            or not _identity(target) or set(target.coords) not in ({"lat","lon"},{"lat","lon","time"})
            or target.data_vars or target.attrs.get("crs")!="EPSG:4326"
            or _protected(target.attrs,*(a.attrs for a in target.coords.values()))
            or set(b_rows.station_id.str.strip().str.casefold()) & set(np.char.lower(np.char.strip(r.station_id.values.astype(str).ravel())))
            or b_rows.duplicated(["latitude","longitude"]).any()):
        raise SchemaError("Native Linear needs earlier and current independent measured source and station identities with distinct geometry")
    receipt=dict(actual_original_model=_identity(raw),independent_earlier_reference=_identity(r),
        current_independent_stations=_identity(b_rows),prior_mean_only=True,earlier_source_count=int(old.time.size),
        begin=str(old.time.values[0]),end=str(old.time.values[-1]),application_utc=str(f.time.values[0]),
        used_application_values_for_fitting=False,used_acceptance_labels_for_fitting=False)
    p={**p,"resource_preparation":{**p.get("resource_preparation",{}),RECEIPT:receipt}}
    if op==SCALING:
        # The collocated instrument values are viewed on the already
        # verified model-centre index only for the inner Scaling fit. No
        # measurement dataset or product is relabelled as areal support.
        fit_view=truth.assign_attrs(split="train",spatial_semantics="grid_estimate",
                                   original_reference_support="independent measurements at exact model centres")
        p.update(training_reference=fit_view,historical_simulation=old.assign_attrs(split="train"),
                 calibration_source_id=raw.attrs["source_id"])
        return replace(context,parameters=p)
    lo,la=np.meshgrid(truth.lon.values,truth.lat.values)
    block=np.arange(lo.shape[0])[:,None]//2*((lo.shape[1]+1)//2)+np.arange(lo.shape[1])[None,:]//2
    receipt.update(distinct_spatial_blocks=int(len(np.unique(block))))
    frame=pd.DataFrame(dict(latitude=la.ravel(),longitude=lo.ravel(),value=truth.mean("time").values.ravel(),
             unit="K",variable="air_temperature",split="train",qc_flag="VALID",station_id=r.station_id.values.ravel()))
    return replace(context,observations=frame,
                   parameters={**p,DYNAMIC_PRIOR:_Prior(old.mean("time"),block.ravel(),receipt)})


def consume(context,raw,parent,rows,target):
    v=context.variable
    live,=context.sources
    d=live.dataset;op=parent["algorithm"];event=live.history[-1] if live.history else None
    report=parent.get("report") or {}
    p=context.parameters
    resources=p.get("prior_resources") or {}
    fitted,historical=(resources.get(k) for k in ("training_reference","historical_simulation"))
    f=d.get(v)
    if (op not in PRODUCERS or not event or event.method!=op or event.parameters!=report
            or f is None or f.dims!=("time","lat","lon") or f.time.size!=1
            or not all(isinstance(obj,xr.Dataset) for obj in (target,fitted,historical))
            or context.validation_reference is not None or context.auxiliaries or context.observations is not None
            or d.attrs.get("bias_adjustment_applied")!=op or not np.isfinite(f).all()
            or _identity(d)!=_identity(raw) or _identity(rows) in {_identity(raw),_identity(fitted),_identity(target)}
            or any(not np.array_equal(f[a],raw[a]) for a in f.dims)
            or all(np.array_equal(target[a],raw[a]) for a in ("lat","lon"))
            or any(k in d for k in ("time_bounds","time_bnds"))):
        raise SchemaError("Linear residual requires genuinely live checked calibrated model values and independently measured same-UTC stations")
    if op==SCALING:
        expect=raw[v]+(fitted[v].mean("time")-historical[v].mean("time"))
        if (report.get("training_application_overlap")!=0 or report.get("test_used_for_fitting") is not False
                or not np.allclose(expect,f,atol=1e-9,rtol=0)):
            raise SchemaError("Linear residual needs the actual same-centre official earlier-only Scaling fit, not a detached forecast")
    else:
        receipt=report.get("verified_primary_dynamic",{})
        if (receipt.get("actual_original_model")!=_identity(raw)
                or receipt.get("independent_earlier_reference")!=_identity(fitted)
                or receipt.get("current_independent_stations")!=_identity(rows)
                or receipt.get("application_utc")!=str(f.time.values[0])
                or receipt.get("used_acceptance_labels_for_fitting") is not False
                or receipt.get("used_application_values_for_fitting") is not False
                or report.get("fit_scope")!="earlier_development_only"):
            raise SchemaError("Linear residual needs the actual strict-earlier frozen Dynamic regime fit, not current observed labels")
    plane=d.isel(time=0)
    return replace(context,sources=(replace(live,dataset=plane),)),raw.isel(time=0)
