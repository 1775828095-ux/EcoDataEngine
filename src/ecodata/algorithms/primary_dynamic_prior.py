"""Frozen prior dynamic calibration of one live two-model declared primary blend."""
from dataclasses import dataclass,replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.schemas import EcoDataBundle

A="fusion.primary_weighted_mean"
B="bias.dynamic_regime"
SECOND_HISTORY="declared_primary_second_history"
_KEY="_actual_native_primary_dynamic_prior"


@dataclass(frozen=True)
class _Prior:
    background: xr.DataArray
    block_ids: np.ndarray
    receipt: dict


def compile_exact(records,key):
    row=records[key]
    if row["operation"]!=B or len(row["parents"])!=1:
        return None
    a=records[row["parents"][0]]
    if (a["operation"]!=A or len(a["parents"])!=2 or a["parents"][0]==a["parents"][1]
            or set(a["parameters"])!={"primary_index","primary_share"}):
        return None
    roots=[records[i] for i in a["parents"]]
    if any(d["operation"]!="source" for d in roots):
        return None
    keys=[d["parameters"]["source"] for d in roots]
    if not all(k.startswith("source") and k[6:].isdigit() for k in keys):
        return None
    return dict(sources=tuple(int(k[6:]) for k in keys),weights=a["parameters"],
                enabled=row["parameters"].get("replay_training_prefix") is not False)


def active(context):
    """Require the in-process prior on dated declared-weighted surface fields."""
    from ecodata.core.exceptions import SchemaError

    bundle=context.sources[0]
    d=bundle.dataset
    f=d.get(context.variable)
    value=context.parameters.get(_KEY)
    if isinstance(value,_Prior):
        return value
    if (f is not None and f.dims==("time","lat","lon")
            and (d.attrs.get("fusion_method")=="declared_primary_weighted_mean"
                 or any(r.method==A for r in bundle.history))):
        raise SchemaError("Dynamic calibration of a dated declared blend needs both original earlier models, identical weights and independent surveyed center measurements")
    from .native_metpy_daily import BARNES,RECEIPT

    if (f is not None and f.dims==("time","lat","lon") and
            (d.attrs.get("station_interpolation_origin")==BARNES or
             any(r.method==BARNES and r.parameters.get(RECEIPT) for r in bundle.history))):
        raise SchemaError("Dynamic calibration of dated Barnes estimates needs actual earlier same-station interpolation and distinct surveyed centres, not current values")
    return None


def _native(ds,v,*,measured=False):
    from .native_nearest_edk import _identity,_protected,_PROTECTED,_ROLE_LABELS
    from .native_modeled_fallback import _declared_model
    from .prior_graph_replay import _bounds,_clock,_MEASURED

    f=ds[v]
    roles={str(a.get(k,"")).strip().casefold() for a in (ds.attrs,f.attrs)
           for k in ("source_role","ecodata_resource_provenance")} - {""}
    if (_protected(ds.attrs,f.attrs)
            or any(np.isin(np.char.lower(np.char.strip(ds[k].values.astype(str))),list(_PROTECTED)).any()
                   for k in _ROLE_LABELS if k in ds)
            or (measured and (not roles or not roles <= _MEASURED))
            or (not measured and not _declared_model(ds,f))):
        raise ValueError("Dated primary replay requires independent original measured and modeled fields, not held-out rows or donated model truth")
    if (f.dims!=("time","lat","lon") or set(f.coords)!={"time","lat","lon"}
            or f.size>2_000_000 or not 24<=len(f.time)<=730
            or f.attrs.get("spatial_semantics")!=("point" if measured else "grid_estimate")
            or f.attrs.get("temporal_semantics")!="interval_mean"
            or f.attrs.get("physical_variable")!="air_temperature" or f.attrs.get("units")!="K"
            or not f.attrs.get("physical_definition") or f.attrs.get("time_basis")!="UTC"
            or ds.attrs.get("time_basis")!="UTC" or ds.attrs.get("crs")!="EPSG:4326"
            or not _identity(ds) or not np.isfinite(f).all() or float(f.min())<=0.
            or any(d.attrs.get(k) for d in (ds,f) for k in (
                "calibration_signature","bias_adjustment_applied","fusion_method","distribution_transform","recovery_mask"))
            or any(name in ds for name in ("lat_bnds","lon_bnds","latitude_bounds","longitude_bounds"))):
        raise ValueError("Dated primary replay needs native positive Kelvin center estimates and point temperature means, not areal/grid measurements")
    for axis,limit in (("lat",90),("lon",180)):
        c=f[axis]
        if (c.dims!=(axis,) or c.size<6 or not np.isfinite(c).all() or np.any(abs(c.values)>limit)
                or not np.all(np.diff(c.values)>0) or c.attrs.get("bounds") or c.encoding.get("bounds")):
            raise ValueError("Dated primary replay needs explicit increasing original centers with a complete surveyed field")
    t,b=_clock(f).values,_bounds(ds,v)
    if (b is None or (f.time.attrs.get("bounds") or f.time.encoding.get("bounds"))!="time_bounds"
            or not np.array_equal(t,b[:,0]) or not np.array_equal(t,t.astype("datetime64[D]"))
            or not np.all((b[:,1]-b[:,0])==np.timedelta64(1,"D"))
            or not np.array_equal(b[:-1,1],b[1:,0])):
        raise ValueError("Dated primary replay requires complete bounded UTC days on both original models and survey")
    if measured:
        qc=ds.get("qc_flag")
        if qc is not None and (not set(qc.dims)<=set(f.dims) or not np.all(qc.values=="VALID")):
            raise ValueError("Earlier surveyed temperatures contain rejected or unsupported measurement QC")
        sites=ds.get("station_id")
        ids=np.char.strip(np.asarray(sites.values).astype(str).ravel()) if sites is not None else np.array([])
        if (sites is None or sites.dims!=("lat","lon") or sites.dtype.kind not in "OUS" or ids.dtype.kind!="U"
                or len(np.unique(np.char.lower(ids)))!=f.lat.size*f.lon.size
                or bool(set(np.char.lower(ids)) & {"","nan","none","unknown"})):
            raise ValueError("Each confirmed surveyed grid center needs an original distinct station identifier")
    return b


def _prove_blend(sources,out,v,weights):
    expect=sum(w*d[v].values for w,d in zip(weights,sources))
    if (out.attrs.get("fusion_method")!="declared_primary_weighted_mean"
            or out.attrs.get("source_count")!=2 or out.attrs.get("uncertainty_estimated") != False
            or out[v].dims!=("time","lat","lon") or not np.isfinite(out[v]).all()
            or not np.array_equal(out.time_bounds,sources[0].time_bounds)
            or any(not out[c].equals(sources[0][c]) for c in ("lat","lon","time"))
            or not np.allclose(out[v].values,expect,rtol=1e-12,atol=1e-10)):
        raise ValueError("The actual declared weighted field must demonstrably combine both original numeric contributors and retain its clock")
    return out[v]


def bind(context,executor,spec):
    from .native_nearest_edk import _identity
    from .prior_graph_replay import _same_support,validate_replay_binding

    src,=context.sources
    v,p=context.variable,context.parameters
    if src.dataset[v].dims!=("time","lat","lon"):
        return context  # Preserve the separate same-epoch snapshot path.
    prior=p.get("prior_resources") or {}
    earlier=[prior.get("historical_simulation"),prior.get(SECOND_HISTORY)]
    survey=prior.get("training_reference")
    if (not spec["enabled"] or not all(isinstance(d,xr.Dataset) for d in (*earlier,survey))
            or any(x.get("fitted_state") is not None or x.get("observation_state_update")
                   for x in (p,executor.context.parameters))):
        raise ValueError("Dynamic calibration of a dated declared blend needs both original earlier models, identical weights and independent surveyed center measurements; not an old state")
    raw=[executor.context.sources[i] for i in spec["sources"]]
    if any(d.history for d in raw) or not src.history:
        raise ValueError("Dynamic recalibration requires actual live declared weighting, not saved lookalikes")
    models=[q.dataset for q in raw]
    current=[_native(d,v) for d in models]
    past=[_native(d,v) for d in earlier]
    truth=_native(survey,v,measured=True)
    cutoff=pd.Timestamp(current[0][0,0])
    for live,old in zip(models,earlier):
        validate_replay_binding("historical_simulation",old,live,v,cutoff)
    validate_replay_binding("training_reference",survey,models[0],v,cutoff)
    if len({_identity(q) for q in (*models,survey)})!=3:
        raise ValueError("Primary dynamic replay needs two distinct original models and a third independent surveyed source")
    _same_support(*models,v)
    _same_support(earlier[0],survey,v,confirmed_station_point_pair=True)
    if not np.array_equal(*current) or not np.array_equal(*past) or not np.array_equal(past[0],truth):
        raise ValueError("Each earlier and application primary mixture needs matched UTC days and the actual same earlier measured UTC intervals")
    controls=spec["weights"]
    share=controls["primary_share"]
    weights=[share if i==controls["primary_index"] else 1-share for i in range(2)]
    if min(weights)<.02:
        raise ValueError("Both native model contributors must have material declared weight")
    _prove_blend(models,src.dataset,v,weights)
    previous=replace(context,sources=tuple(EcoDataBundle(d) for d in earlier),parameters=controls,
                     observations=None,auxiliaries=(),validation_reference=None,validation_role=None,input_quality=None)
    historical=executor.registry.get(A).run(previous).data.dataset
    old_model=_prove_blend(earlier,historical,v,weights).mean("time")
    obs=survey[v].mean("time")
    lon,lat=np.meshgrid(obs.lon.values,obs.lat.values)
    block=np.arange(lon.shape[0])[:,None]//2*((lon.shape[1]+1)//2)+np.arange(lon.shape[1])[None,:]//2
    receipt=dict(actual_earlier_declared_weighting_replayed=True,
                 source_ids=[d.attrs["source_id"] for d in models],declared_blend_weights=weights,
                 independent_measured_source_id=survey.attrs["source_id"],matched_earlier_days=len(survey.time),
                 surveyed_centres=lon.size,distinct_spatial_blocks=int(len(np.unique(block))),
                 used_application_values_for_fitting=False,used_acceptance_labels_for_fitting=False,
                 constant_ratio_per_site_frozen_on_earlier_spatial_means=True)
    frame=pd.DataFrame(dict(latitude=lat.ravel(),longitude=lon.ravel(),value=obs.values.ravel(),
        split="train",qc_flag="VALID",station_id=survey.station_id.values.ravel(),unit="K"))
    return replace(context,observations=frame,parameters={**p,_KEY:_Prior(old_model,block.ravel(),receipt),
        "resource_preparation":{**p.get("resource_preparation",{}),"verified_primary_dynamic":receipt}})
