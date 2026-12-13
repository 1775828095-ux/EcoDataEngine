"""Precisely repeat the actual station kernel at independently measured times."""
from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmResult
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle, TransformRecord
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from .live_station_residual_surface import surface
from .native_nearest_edk import _identity,_protected
from .station_spatial_hourly_successor import _role_rows

SELECT="bridge.select_time"
SEM="temporal.semantic_resample"
BARNES="station.metpy_barnes"
LINEAR="station.metpy_linear"
IDW="fusion.idw"
UNIVERSAL="station.pykrige_universal"
ENDPOINTS={BARNES:SELECT, LINEAR:SELECT, UNIVERSAL:SELECT, IDW:SEM}
KEY="_executor_actual_measured_spatial_time_route"
RECEIPT="actual_independent_measured_spatial_epochs"


def compiled(records):
    if len(records)!=3:
        return {}
    out={}
    for b,row in records.items():
        if len(row["parents"])!=1:
            continue
        a,=row["parents"]
        lead=records[a]
        if (ENDPOINTS.get(lead["operation"])!=row["operation"] or len(lead["parents"])!=1
                or records[lead["parents"][0]]["operation"]!="source"):
            continue
        out[a]=("produce",lead["operation"])
        out[b]=("consume",lead["operation"])
    return out


def plan(ctx,method):
    source,=ctx.sources
    ds=source.dataset;f=ds.get(ctx.variable)
    scalar=(f is not None and f.dims==("lat","lon"))
    f=surface(ds,f,cube=not scalar)
    if scalar:
        if method==IDW:
            raise SchemaError("Instantaneous temporal IDW needs multiple actual station epochs; a single origin is not a time series")
        f=f.expand_dims(time=np.atleast_1d(f.time.values))
    if (source.history or ctx.auxiliaries or ctx.validation_reference is not None or not np.isfinite(f).all()
            or not 1<=len(f.time)<=24 or ctx.parameters.get("paired_target") or ctx.parameters.get("require_uncertainty")
            or ctx.model_constraints.get("require_uncertainty")
            or ctx.parameters.get("observation_crs")!="EPSG:4326"):
        raise SchemaError("Station time endpoints require a bounded original complete physical development geometry with validated stations")
    target=ctx.parameters.get("target_grid")
    if (not isinstance(target,xr.Dataset) or target.data_vars or set(target.coords)!={"lat","lon"}
            or target.attrs.get("crs")!="EPSG:4326" or _protected(target.attrs,target.lat.attrs,target.lon.attrs)
            or not _identity(target) or not isinstance(ctx.observations,pd.DataFrame) or not _identity(ctx.observations) or
            len({_identity(target),_identity(ctx.observations),_identity(ds)})!=3):
        raise SchemaError("Station time endpoints need independent approved geometry and independently identified original measurements")
    for dim,requested in (("lat",ctx.target_lat),("lon",ctx.target_lon)):
        a=target[dim].values
        if (target[dim].dims!=(dim,) or not 2<=len(a)<=32 or not np.isfinite(a).all() or not (np.diff(a)>0).all()
                or not np.array_equal(a,requested) or a[0]<f[dim].values[0] or a[-1]>f[dim].values[-1]):
            raise SchemaError("Actual station estimate centres must stay inside the original WGS84 geometry")
    rows=_role_rows(ctx.observations,ds,f,max_rows=768)
    if any(len(x)*target.lat.size*target.lon.size>1_000_000 for x in rows):
        raise SchemaError("Station time endpoint distance computation exceeds the bounded tile")
    return f,target,rows,scalar


def run(ctx,plugin,info):
    f,target,rows,scalar=info
    src=ctx.sources[0].dataset;v=ctx.variable;method=plugin.spec.id
    from .station_rf_separate_model_fit import FOREST_FIT_SCOPE
    param={k:z for k,z in ctx.parameters.items() if k not in (KEY,"timestamps","target_time_frequency")}
    # IDW otherwise has legacy geometry-only use cases; the witnessed real
    # station receipt also checks the geometry is inside the hull.
    param[FOREST_FIT_SCOPE]=True
    values=[];receipts=[]
    for j,q in enumerate(rows):
        local=replace(ctx,sources=(EcoDataBundle(src if scalar else src.isel(time=j)),),observations=q,parameters=param)
        result=plugin.run(local)
        ds=result.data.dataset;x=ds[v];audit=result.report
        if (x.dims!=("lat","lon") or not np.isfinite(x).all() or "time" not in x.coords
                or x.time.ndim or x.time.values!=f.time.values[j]
                or audit.get("training_count")!=len(q) or not audit.get("verified_observation_epoch")
                or np.datetime64(audit["verified_observation_epoch"])!=x.time.values
                or audit.get("outside_station_hull_fraction")!=0 or audit.get("dropped_records",0)!=0
                or any(not np.array_equal(x[dim],target[dim]) for dim in ("lat","lon"))):
            raise SchemaError("Actual station fit must return the original UTC and every approved centre without coverage substitution")
        values.append(x.values)
        receipts.append([str(x.time.values.astype("datetime64[ns]")),len(q)])
    attrs={k:z for k,z in f.attrs.items() if k in {"physical_variable","units","physical_definition","standard_name","long_name","data_kind","temporal_semantics"}}
    attrs.update(time_basis="UTC",source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                 areal_support_status=UNVERIFIED_CENTRE_SUPPORT,spatial_semantics="grid_estimate" if method==IDW else "point_estimate")
    dims=("lat","lon") if scalar else ("time","lat","lon")
    dates=xr.DataArray(f.time.values[0] if scalar else f.time.values,dims=() if scalar else ("time",),attrs={"time_basis":"UTC"})
    d=xr.Dataset({v:(dims,values[0] if scalar else np.stack(values),attrs)},
                  coords={"lat":target.lat,"lon":target.lon,"time":dates},
                  attrs={**src.attrs,"source_role":"model_estimate","station_interpolation_origin":method})
    report={RECEIPT:receipts,"backend":plugin.spec.backend,"unscored_measured_cohorts_only":True,
            "geometry_furnished_no_numeric_values":True,"no_A_temporal_interpolation":True}
    return AlgorithmResult(EcoDataBundle(d,(TransformRecord(method,report,f.size,d[v].size,perf_counter()),)),method,report)


def check_consumer(ctx,metadata,method):
    from .raster_reconstruction_task import _utc_declared

    source,=ctx.sources
    d=source.dataset; f=d.get(ctx.variable)
    old=source.history[-1] if source.history else None
    report=metadata.get("report") or {}
    seen=report.get(RECEIPT)
    if (not old or old.method!=method or old.parameters.get(RECEIPT)!=seen or not seen or f is None
            or f.attrs.get("source_role")!="model_estimate" or not _utc_declared(d,f)
            or [str(t) for t in np.atleast_1d(f.time.values).astype("datetime64[ns]")]!=[entry[0] for entry in seen]):
        raise SchemaError("Time consumer requires actual live spatial station fits at original dates")
    if method==IDW:
        from pandas.tseries.frequencies import to_offset

        step=to_offset(ctx.parameters.get("target_time_frequency"))
        if (step is None or not hasattr(step,"nanos") or step.nanos<=0
                or (int(f.time.values[-1].astype("datetime64[ns]").astype("int64"))-
                    int(f.time.values[0].astype("datetime64[ns]").astype("int64")))//step.nanos>128
                or ctx.parameters.get("temporal_interpolation","linear") not in {"linear","nearest"}):
            raise SchemaError("Instantaneous station IDW requires a bounded physical target clock; it cannot create interval means or totals")


def exact_no_change(ctx,metadata,method):
    if method not in {BARNES,LINEAR,UNIVERSAL}:
        return None
    audit=(metadata.get("report") or {}).get(RECEIPT)
    if not audit:
        return None
    check_consumer(ctx,metadata,method)
    f=ctx.sources[0].dataset[ctx.variable]
    wanted=ctx.parameters.get("timestamps")
    if not isinstance(wanted,(list,tuple)) or not wanted:
        return None
    # Explicit stamps, not calendar-day text or invented clocks.
    import re
    if any(not isinstance(v,str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?",v) for v in wanted):
        return None
    if np.array_equal(np.asarray(wanted,dtype="datetime64[ns]"),np.atleast_1d(f.time.values)):
        return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                     retained_values=f.size,reason_code="EXACT_EXISTING_MEASURED_SPATIAL_UTC_SELECTION",
                     reason="All requested true UTC station estimates are already present; do not recalculate or duplicate them.")
    return None
