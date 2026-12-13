"""Use genuine earlier station observations left unchanged by the actual A quality recipe."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from .native_nearest_edk import _identity
from .native_preprocessed_ratio import _held
from .station_series import _hourly_definition,_regular_times,_same_station,_station_location

SPIKE="quality.robust_spike_mask"
RANGE="constraint.declared_range_projection"
MEDIAN="baseline.temporal_hour_median"
KNN="baseline.temporal_calendar_knn"
PAIRS={(SPIKE,MEDIAN),(RANGE,KNN)}
KEY="_verified_native_hourly_quality_history"


def compile_at(rows,b,context):
    if len(b["parents"])!=1:
        return None
    a=rows[b["parents"][0]]
    if (a["operation"],b["operation"]) not in PAIRS or len(a["parents"])!=1:
        return None
    raw=rows[a["parents"][0]]
    if raw["operation"]!="source":
        return None
    i=int(raw["parameters"]["source"][6:])
    f=context.sources[i].dataset.get(context.variable)
    if (f is None or f.dims!=("time",) or f.attrs.get("spatial_semantics")!="point"
            or f.attrs.get("physical_variable")!="air_temperature" or f.attrs.get("units")!="K"):
        return None
    return i,a["operation"]


def _check(ds,v,measured):
    f=ds[v]
    site=_station_location(ds,v,measured=measured)
    times=_regular_times(ds,f,np.timedelta64(1,"h"))
    meaning,bounds,orientation=_hourly_definition(ds,f,times)
    if (f.dims!=("time",) or f.attrs.get("spatial_semantics")!="point"
            or f.attrs.get("physical_variable")!="air_temperature" or f.attrs.get("units")!="K"
            or not f.attrs.get("physical_definition") or not _identity(ds) or _held(ds,f) or f.size>16384
            or np.isinf(f).any() or any(a.get(k) for a in (ds.attrs,f.attrs) for k in
                ("calibration_signature","recovery_mask","bias_adjustment_applied","fusion_method"))):
        raise SchemaError("Native hourly QC needs the original unestimated same-site Kelvin series")
    if measured and (ds.attrs.get("split")!="train" or f.attrs.get("split") not in (None,"train")
            or ("split" in ds and not (ds.split=="train").all())
            or ("qc_flag" in ds and not (ds.qc_flag=="VALID").all())):
        raise SchemaError("Hourly history must be original, valid and train-only")
    return site,times,meaning,bounds,orientation


def bind(context,original,op,registry):
    v=context.variable; p=context.parameters
    now,=context.sources
    raw,application=original.dataset,now.dataset
    prior=(p.get("prior_resources") or {}).get("training_reference")
    if prior is None:
        prior=p.get("training_reference")
    last=now.history[-1] if now.history else None
    if (not isinstance(prior,xr.Dataset) or len(now.history)!=1 or original.history or last.method!=op
            or not p.get("allow_training") or context.validation_reference is not None
            or not _identity(prior) or _identity(prior) in {_identity(raw),_identity(application)}
            or _identity(raw)!=_identity(application)
            or prior.attrs.get("ecodata_resource_for")!=raw.attrs.get("source_id")
            or prior.attrs.get("ecodata_resource_variable")!=v):
        raise SchemaError("Native hourly QC requires actual A and separately identified earlier measured history")
    site,t,m,b,o=_check(raw,v,False)
    hs,h,hm,hb,ho=_check(prior,v,True)
    _same_station(site,hs)
    cutoff=pd.Timestamp(t[0] if b is None else b.values[0,0])
    if p.get("station_history_application_start") is not None:
        cutoff=min(cutoff,pd.Timestamp(p["station_history_application_start"]))
    if (pd.Timestamp(h[-1] if hb is None else hb.values[-1,1])>=cutoff or (m,o)!=(hm,ho)
            or prior[v].attrs["physical_definition"]!=raw[v].attrs["physical_definition"]
            or len(h)<7*24 or not np.isfinite(prior[v]).all()):
        raise SchemaError("Hourly QC history must be complete, strictly earlier and have the same UTC interval convention")
    if (not np.array_equal(application.time,raw.time)
            or any(not np.array_equal(application[k],raw[k]) for k in ("lat","lon"))
            or (b is not None and not np.array_equal(application[b.name],b))
            or np.any(np.isnan(raw[v]) & np.isfinite(application[v]))):
        raise SchemaError("Hourly QC must retain actual site/clocks and cannot create values at missing times")
    params=({"k_sigma":last.parameters["k_sigma"],"clip_mode":last.parameters["clip_mode"]}
            if op==SPIKE else {"target_valid_range":last.parameters["declared_bounds"]})
    if op==SPIKE and not 6<=params["k_sigma"]<=12:
        raise SchemaError("Hourly historical replay only uses verified robust settings")
    old=prior[v]
    actual=registry.get(op).run(replace(context,sources=(EcoDataBundle(prior),),parameters=params)).data.dataset[v]
    valid=np.isfinite(actual)&(actual==old)
    # Filter eligibility, never fit a clipped/replaced number as a measurement.
    fit_view=prior.assign({v:old.where(valid)})
    audit=dict(operation=op,excluded_earlier_nonoriginal_or_flagged_hours=int((~valid).sum()),
                earlier_raw_measured_source=prior.attrs["source_id"],used_clipped_measurements_for_fit=False)
    return replace(context,parameters={**p,"prior_resources":{**(p.get("prior_resources") or {}),"training_reference":fit_view},
               "verified_station_target":hs,"station_history_application_start":cutoff.isoformat()}),audit
