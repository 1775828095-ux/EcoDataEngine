"""Fit the exact daily rain QDM/DQM only after replaying both real modeled streams."""
from dataclasses import replace
from hashlib import sha256

import numpy as np
import xarray as xr

from ecodata.core.schemas import EcoDataBundle

A = "fusion.series_missing_fallback"
B = "bias.xsdba_qdm"
DQM = "bias.xsdba_dqm"
CONSUMERS={B,DQM}
DONOR_HISTORY = "fallback_donor_history"
FILL_COUNT = "ecodata_fallback_actual_fill_count"
_DONOR_ID = "ecodata_fallback_original_donor_id"
_KEY = "_verified_native_paired_fallback_qdm"
_TOKEN = object()


def compile_exact(records, key):
    """Only two live original application streams, no silent upstream reconstruction."""
    row = records[key]
    if row['operation'] not in CONSUMERS or len(row["parents"]) != 1:
        return None
    a = records[row["parents"][0]]
    index = a["parameters"].get("primary_index")
    if (a["operation"] != A or type(index) is not int or index not in (0,1)
            or set(a["parameters"]) != {"primary_index"} or len(a["parents"]) != 2
            or a["parents"][0] == a["parents"][1]):
        return None
    inputs = [records[p] for p in a["parents"]]
    if any(row["operation"] != "source" for row in inputs):
        return None
    names = [row["parameters"].get("source", "") for row in inputs]
    if not all(name.startswith("source") and name[6:].isdigit() for name in names):
        return None
    return dict(indices=[int(name[6:]) for name in names], primary_index=index,
                consumer=row["operation"],allow_replay=row["parameters"].get("replay_training_prefix") is not False)


def filled_history(bundle):
    return [e for e in bundle.history if e.method == A and e.parameters.get("filled", 0)]


def require_replay(context,consumer=B):
    src, = context.sources
    if (filled_history(src) or FILL_COUNT in src.dataset.attrs
            or FILL_COUNT in src.dataset[context.variable].attrs):
        if context.parameters.get(_KEY) is not _TOKEN:
            raise ValueError(f"{consumer.rsplit('_',1)[-1].upper()} requires same-method earlier replay of both contributing fallback sources")


def _identity(dataset):
    from .native_nearest_edk import _identity as read_id

    return read_id(dataset)


def _daily(d, v, *, phase, gaps_allowed):
    from .prior_graph_replay import _bounds, _clock
    from .native_modeled_fallback import _declared_model
    from .native_nearest_edk import _protected

    f = d[v]
    if _protected(d.attrs, f.attrs):
        raise ValueError("Protected evaluation values cannot enter a two-stream QDM fit or training replay")
    if (f.dims != ("time",) or f.attrs.get("units") != "mm"
            or f.attrs.get("physical_variable") not in {"precipitation_amount","rainfall_amount"}
            or f.attrs.get("spatial_semantics") != "point" or f.attrs.get("temporal_semantics") != "interval_total"
            or f.attrs.get("time_basis", d.attrs.get("time_basis")) != "UTC"
            or d.attrs.get("crs") != "EPSG:4326" or not d.attrs.get("entity_id")
            or not _identity(d)
            or not f.attrs.get("physical_definition")
            or any(d[a].dims or not np.isfinite(d[a].values) for a in ("lat","lon"))
            or (phase in {"model_current","model_history"} and not _declared_model(d, f))
            or any(d.attrs.get(marker) for marker in ("calibration_signature","bias_adjustment_applied","fusion_method",FILL_COUNT))):
        raise ValueError("Two-stream QDM requires original identified modeled and independent gauge daily rain at one named WGS84 point")
    if phase in {"model_current","model_history"} and any(
            d.attrs.get(k) or f.attrs.get(k)
            for k in ("recovery_mask","modeled_fallback_mask","distribution_transform",_DONOR_ID)):
        raise ValueError("Earlier fallback source must be the unfilled original stream")
    vals = f.values
    if np.isinf(vals).any() or (vals[np.isfinite(vals)] < 0).any() or (not gaps_allowed and not np.isfinite(vals).all()):
        raise ValueError("Two-stream QDM requires nonnegative original rain with gaps allowed only in the primary")
    b = _bounds(d, v)
    t = _clock(f).values
    if (b is None or len(t) < 2 or not np.array_equal(t,t.astype("datetime64[D]"))
            or not np.array_equal(t,b[:,0]) or not np.array_equal(b[:,1]-b[:,0],np.repeat(np.timedelta64(1,"D"),len(t)))
            or not np.array_equal(b[1:,0],b[:-1,1])):
        raise ValueError("Two-stream QDM requires the same complete UTC midnight-to-midnight daily rain intervals")
    return t,b


def _check_numerical(raw, donor, out, v, report):
    a,b=(d[v].values for d in (raw, donor))
    filled=~np.isfinite(a)&np.isfinite(b)
    if (not filled.any() or report.get("filled") != int(filled.sum())
            or report.get("contributing_fallback_source_id") != donor.attrs.get("source_id")
            or not np.array_equal(out[v].values,np.where(np.isfinite(a),a,b))
            or not np.array_equal(out.time,raw.time) or _identity(out)!=_identity(raw)):
        raise ValueError("Two-stream QDM requires actual independently identified fallback values on both live and earlier windows")
    return int(filled.sum())


def bind(context, executor, spec):
    """Keep measured reference untouched; execute real A on two separately linked earlier originals."""
    from .prior_graph_replay import _same_support, validate_replay_binding

    source, = context.sources
    v = context.variable
    used = filled_history(source)
    if not used:
        return context
    if not spec["allow_replay"] or len(used) != 1 or source.history[-1] is not used[0]:
        raise ValueError("QDM needs the exact actual two-stream earlier fallback replay, not disabled or intervening transforms")
    params = context.parameters
    prior = params.get("prior_resources") or {}
    if not all(isinstance(prior.get(name), xr.Dataset) for name in
                   ("historical_simulation", DONOR_HISTORY, "training_reference")):
        raise ValueError("QDM requires same-method earlier replay of both contributing fallback sources and a separate measured training reference")
    if (params.get("adjustment_kind","+") != "+" or params.get("fitted_state") is not None
            or executor.context.parameters.get("fitted_state") is not None
            or params.get("observation_state_update") or executor.context.parameters.get("observation_state_update")):
        raise ValueError("Two-stream QDM requires additive adjustment and will not reuse stale fitting state")
    i = spec["primary_index"]
    raw = [executor.context.sources[j].dataset for j in spec["indices"]]
    earlier = [None,None]
    earlier[i],earlier[1-i]=prior["historical_simulation"],prior[DONOR_HISTORY]
    observed = prior["training_reference"]
    if len({_identity(raw[i]), _identity(raw[1-i]), _identity(observed)}) != 3:
        raise ValueError("Two-stream QDM requires distinct original source identities and separate prior gauge measurements")
    for j in range(2):
        _,b0=_daily(raw[j],v,phase="model_current",gaps_allowed=j==i)
        _,b1=_daily(earlier[j],v,phase="model_history",gaps_allowed=j==i)
        cutoff=min(raw[0].time.values[0],raw[1].time.values[0])
        if params.get("prior_replay_application_start") is not None:
            cutoff=min(cutoff,np.datetime64(params["prior_replay_application_start"]))
        validate_replay_binding("historical_simulation",earlier[j],raw[j],v,cutoff)
        if b1[-1,1]>b0[0,0]:
            raise ValueError("Fallback histories must be strictly earlier than both live applications")
    validate_replay_binding("training_reference",observed,raw[i],v,cutoff)
    to,_=_daily(observed,v,phase="observed_history",gaps_allowed=False)
    for x,y in ((raw[0],raw[1]),(earlier[0],earlier[1]),(earlier[i],observed)):
        _same_support(x,y,v)
        if not np.array_equal(x.time,y.time) or not np.array_equal(x.time_bounds,y.time_bounds):
            raise ValueError("Fallback contributors and measured prior need matching same-period native UTC bounds")
    if len(to)<max(20,int(params.get("nquantiles",20))*2) or np.unique(observed[v].values).size<3:
        raise ValueError("Two-stream QDM needs adequately varied, complete paired earlier daily rain")
    prior_ctx=replace(context,sources=tuple(EcoDataBundle(d) for d in earlier),observations=None,auxiliaries=(),
                      validation_reference=None,validation_role=None,input_quality=None,
                      parameters={"primary_index":i})
    actual=executor.registry.get(A).run(prior_ctx)
    old_merged=actual.data.dataset
    now_merged=source.dataset
    earlier_fills=_check_numerical(earlier[i],earlier[1-i],old_merged,v,actual.report)
    later_fills=_check_numerical(raw[i],raw[1-i],now_merged,v,used[0].parameters)
    if np.unique(old_merged[v].values).size < 3:
        raise ValueError("Two-stream QDM earlier modeled mixture has insufficient varying rain samples")
    proof={"primary_original_id":raw[i].attrs["source_id"],"donor_original_id":raw[1-i].attrs["source_id"],
           "independent_gauge_id":observed.attrs["source_id"],"actual_live_filled_days":later_fills,
           "actual_earlier_filled_days":earlier_fills,"matched_earlier_pairs":len(to),"same_real_fallback_used":True,
           "used_application_values_for_fitting":False,
           "earlier_day_labels_sha256":sha256(to.astype("<M8[ns]").tobytes()).hexdigest()}
    proof.update(consumer=spec["consumer"],earlier_reference_untouched=True,
                 used_unlabeled_application_distribution_for_adjustment=True,
                 used_acceptance_labels_for_fitting=False)
    label="verified_native_fallback_"+spec["consumer"].rsplit("_",1)[-1]
    return replace(context,parameters={**params,_KEY:_TOKEN,
        "historical_simulation":old_merged[v].assign_attrs(split="train"),"training_reference":observed[v].assign_attrs(split="train"),
        "calibration_source_id":raw[i].attrs["source_id"],"resource_preparation":{
            **params.get("resource_preparation",{}),label:proof}})
