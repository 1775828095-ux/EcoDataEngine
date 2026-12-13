"""Independent earlier exact-recipe total errors; never conditional Kriging variance."""
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json

import numpy as np

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import TransformRecord
from .native_nearest_edk import _identity,_protected,_ROLE_LABELS,_PROTECTED
from .raster_reconstruction_task import _utc_declared

OP="raster_task.station.pykrige_ordinary"
STAMP="raster_ordinary_total_error_recipe"
RECIPE="uncertainty_recipe_fingerprint"
METRIC="independent_earlier_matched_centre_rmse"
MODELED={"simulation","forecast","model_estimate"}


def protected(ds,field):
    attrs=(ds.attrs,field.attrs,*(c.attrs for c in field.coords.values()))
    return (_protected(*attrs)
            or any(str(a.get("dataset_split","")).strip().casefold() in _PROTECTED
                   or str(a.get("protected","")).strip().casefold() in {"true","1","yes"} for a in attrs)
            or any(ds[k].size>65_536 or np.isin(np.char.lower(np.char.strip(ds[k].values.astype(str))),
                       list(_PROTECTED)).any() for k in (*_ROLE_LABELS,"dataset_split") if k in ds and k!=field.name))


def surface(ds,f):
    return (f is not None and f.dims==("lat","lon") and set(f.coords)=={"lat","lon","time"}
            and not f.time.ndim and f.time.dtype.kind=="M" and not np.isnat(f.time.values)
            and not f.time.attrs.get("bounds") and not f.time.encoding.get("bounds")
            and not {"time_bounds","time_bnds"} & set(ds.variables) and _utc_declared(ds,f)
            and ds.attrs.get("crs")=="EPSG:4326" and f.attrs.get("temporal_semantics")=="instantaneous"
            and all(f.attrs.get(k) for k in ("units","physical_variable","physical_definition"))
            and not protected(ds,f) and np.isfinite(f).all()
            and all(f[d].dims==(d,) and f[d].dtype.kind in "iuf" and np.isfinite(f[d]).all()
                    and np.all(np.diff(f[d])>0) and float(abs(f[d]).max())<=m for d,m in (("lat",90),("lon",180))))


def mark(context, output):
    """A forensic marker applies to ordinary products; proof only to a bounded raw operation."""
    source,=context.sources
    ds, dst=source.dataset,output.data.dataset
    f,g=(d[context.variable] for d in (ds,dst))
    dst.attrs["centre_estimate_algorithm"]=OP  # Retained in NetCDF, not evidence of execution.
    site=context.parameters.get("target_grid")
    variogram=context.parameters.get("variogram_model","linear")
    if (source.history or context.auxiliaries or context.observations is not None
            or not surface(ds,f) or not surface(dst,g)
            or not _identity(ds) or ds.attrs.get("source_role") not in MODELED
            or f.attrs.get("source_role",ds.attrs.get("source_role")) not in MODELED
            or f.attrs.get("spatial_semantics") not in {"grid_estimate","point_estimate"}
            or g.attrs.get("spatial_semantics")!="grid_estimate"
            or not 9<=f.size<=128 or not 4<=g.size<=512 or g.time.values!=f.time.values
            or output.report.get("boundary_extended_pixels")!=0
            or not isinstance(variogram,str) or not getattr(site,"coords",None)
            or set(site.coords) not in ({"lat","lon"},{"lat","lon","time"})
            or site.data_vars or not _identity(site) or _identity(site)==_identity(ds)
            or _protected(site.attrs,*(c.attrs for c in site.coords.values()))
            or not all(np.array_equal(site[d],g[d]) and f[d].values[0]<g[d].values[0]
                        <=g[d].values[-1]<f[d].values[-1] for d in ("lat","lon"))):
        return output
    if "time" in site.coords and (site.time.ndim or site.time.dtype.kind!="M"
            or not _utc_declared(site,site.time) or site.time.values!=f.time.values):
        raise SchemaError("Raster Ordinary total-error target must have the actual UTC instant")
    desc=dict(recipe="bounded-wgs84-centre-pykrige-total-error-v1",package=version("pykrige"),
              source_axes={d:f[d].values.tolist() for d in ("lat","lon")},
              target_axes={d:g[d].values.tolist() for d in ("lat","lon")},
              fields={k:f.attrs.get(k) for k in ("units","physical_variable","physical_definition",
                                                "temporal_semantics","spatial_semantics")},
              version=1,variogram=variogram,pseudo_inv=True)
    proof=sha256(json.dumps(desc,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    attrs=dict(source_role="model_estimate",areal_support_status="unverified_centre_estimate")
    dst.attrs.update(attrs); g.attrs.update(attrs)
    report={**output.report,RECIPE:proof,STAMP:True,"conditional_kriging_variance_not_total_error":True}
    history=(*output.data.history,TransformRecord(OP,report,int(f.size),int(g.size)))
    return replace(output,data=replace(output.data,history=history),report=report)


def lineage(source,variable):
    ds=source.dataset
    f=ds.get(variable)
    event=source.history[-1] if source.history else None
    if (not event or event.method!=OP or event.parameters.get(STAMP) is not True
            or not event.parameters.get(RECIPE) or ds.attrs.get("centre_estimate_algorithm")!=OP
            or not surface(ds,f) or f.attrs.get("source_role")!="model_estimate"):
        raise SchemaError("Raster Ordinary weighting needs the actual live exact-date centre recipe, not a detached output")
    return event.parameters[RECIPE]


def calibrate(application, earlier, variable, archive_identity):
    """Build a same-support sigma from 8–128 independent earlier-day paired runs.

    Earlier values come from live executions and a separately identified native
    measurement network at the exact target centres. No acceptance values are read.
    """
    return _calibrate(application,earlier,variable,archive_identity,proof_for=lineage,operation=OP)


def _calibrate(application,earlier,variable,archive_identity,*,proof_for,operation,check_independent=None):
    app=application.dataset
    fp=proof_for(application,variable)
    first=app[variable]
    timestamps=[]; date_labels=[]; errors=[]; reference_id=None
    for prediction, actual in earlier:
        est=prediction.dataset
        p,r=est[variable],actual.get(variable)
        current=_identity(actual)
        if (proof_for(prediction,variable)!=fp or _identity(est)!=_identity(app)
                or not surface(actual,r) or not current or current in {_identity(app),str(archive_identity).strip().casefold()}
                or actual.attrs.get("source_role") not in {"measured","observation","original_measurement"}
                or r.attrs.get("source_role",actual.attrs["source_role"]) not in {"measured","observation","original_measurement"}
                or r.attrs.get("spatial_semantics")!="point"
                or (reference_id is not None and reference_id!=current)
                or p.time.values!=r.time.values or p.time.values>=first.time.values
                or any(r.attrs.get(a)!=p.attrs.get(a) for a in ("units","physical_variable","physical_definition"))
                or not all(np.array_equal(r[d],p[d]) for d in ("lat","lon")) or len(errors)>=128
                or check_independent is not None and not check_independent(actual)):
            raise SchemaError("Raster Ordinary calibration needs distinct earlier native centre measurements and the same executed recipe")
        reference_id=current
        timestamps.append(p.time.values.astype("datetime64[D]"))
        date_labels.append(p.time.values)
        errors.append(np.asarray(p-r,dtype=float))
    if (not 8<=len(errors)==len(set(timestamps))<=128 or not isinstance(archive_identity,str)
            or archive_identity.strip().casefold() in {"","unknown","nan","none",*_PROTECTED,_identity(app),reference_id}):
        raise SchemaError("Raster Ordinary calibration needs at least eight distinct earlier UTC days and an independent archive identity")
    sigma=np.sqrt(np.mean(np.square(errors),axis=0))
    if not np.all(np.isfinite(sigma)&(sigma>0)):
        raise SchemaError("Earlier measurement differences do not establish positive finite output uncertainty")
    dimension_metadata={key:first.attrs[key] for key in ("units","physical_variable","physical_definition",
                                                         "temporal_semantics","spatial_semantics")}
    result=first.coords.to_dataset()
    result["uncertainty"]=(first.dims,sigma,{**dimension_metadata,"uncertainty_kind":"standard_deviation"})
    result.attrs=dict(crs=app.attrs["crs"],source_id=archive_identity,time_basis="UTC",
        ecodata_resource_role="output_uncertainty",ecodata_resource_provenance="independent_calibration",
        ecodata_resource_for=app.attrs["source_id"],ecodata_resource_variable=variable,uncertainty_for_algorithm=operation,
        calibration_reference_source_id=reference_id,calibration_reference_role="measured",
        calibration_end=str(max(date_labels)),
        calibration_error_metric=METRIC,calibration_independent_days=len(errors),
        uncertainty_recipe_fingerprint=fp,split="development")
    return result


def verify_external(candidate,sigma,source_ids,*,label="Raster Ordinary"):
    reference=str(candidate.attrs.get("calibration_reference_source_id") or "").strip().casefold()
    archive=_identity(candidate)
    count=candidate.attrs.get("calibration_independent_days")
    if (not reference or not archive or archive==reference or
            {reference,archive}&({"unknown","nan","none"}|{str(x).strip().casefold() for x in source_ids}) or
            candidate.attrs.get("calibration_reference_role")!="measured" or protected(candidate,sigma)
            or candidate.attrs.get("calibration_error_metric")!=METRIC
            or not isinstance(count,(int,np.integer)) or not 8<=count<=128):
        raise SchemaError(f"{label} needs a distinct measured calibration archive with earlier independent-day total centre errors")
