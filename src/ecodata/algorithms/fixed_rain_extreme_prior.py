"""Earlier measured and modeled rainfall on the exact same fixed-duration periods."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.schemas import EcoDataBundle

A = "temporal.xclim_statistics"
B = "bias.xsdba_extreme"
KEY = "_verified_fixed_rain_extreme_replay"
TOKEN = object()


def compile_exact(records, key):
    row = records[key]
    if row["operation"] != B or len(row["parents"]) != 1:
        return None
    aggregation = records[row["parents"][0]]
    if aggregation["operation"] != A:
        return None
    if len(aggregation["parents"]) != 1:
        raise ValueError("Rain period ExtremeValues requires exactly one original daily source")
    original = records[aggregation["parents"][0]]
    params = aggregation["parameters"]
    freq = params.get("target_frequency")
    if (not isinstance(freq, str) or freq not in {"2D","3D"}
            or params != dict(statistic="sum",target_frequency=freq,temporal_semantics="interval_total",
                              ape_complete_periods=True)
            or original["operation"] != "source"
            or row["parameters"].get("replay_training_prefix") is False):
        raise ValueError("ExtremeValues after xclim supports only complete fixed 2D or 3D UTC rain totals with the same earlier replay; no calendar-month or derived statistics")
    source = original["parameters"]["source"]
    if not source.startswith("source") or not source[6:].isdigit():
        raise ValueError("Fixed rain replay cannot identify the original daily source")
    return dict(source=int(source[6:]), days=int(freq[0]), parameters=params)


def _periods(dataset, variable, days, *, modeled):
    from .inverse_variance_extreme_prior import _daily
    from .native_nearest_edk import _PROTECTED,_ROLE_LABELS

    if any(np.isin(np.char.lower(np.char.strip(dataset[k].values.astype(str))),list(_PROTECTED)).any()
           for k in _ROLE_LABELS if k in dataset):
        raise ValueError("Protected acceptance records cannot supply daily gauge or model values to fixed rain replay")
    qc=dataset.get("qc_flag")
    if qc is not None and (qc.dims!=("time",) or not np.all(qc.values=="VALID")):
        raise ValueError("Fixed rain replay requires complete valid original UTC daily values, without invalid QC records")
    bounds = _daily(dataset, variable, modeled)
    if (str(dataset[variable].attrs.get("time_basis")) != "UTC"
            or dataset[variable].time.attrs.get("bounds", dataset[variable].time.encoding.get("bounds"))
               != "time_bounds"):
        raise ValueError("Fixed rain periods require explicit original UTC day bounds")
    if len(bounds) % days or len(bounds) // days < 365:
        raise ValueError("Fixed rain replay needs at least 365 complete original periods on both windows")
    return np.column_stack((bounds[::days,0],bounds[days-1::days,1]))


def _check_product(original, bundle, variable, days, spans):
    from .prior_graph_replay import _bounds

    d, f, raw = bundle.dataset, bundle.dataset[variable], original[variable]
    evidence = bundle.history[-1]
    counts = d.get("contributing_sample_count")
    total = raw.values.reshape(-1,days).sum(axis=1)
    if (evidence.method != A or evidence.parameters.get("statistic") != "sum"
            or evidence.parameters.get("target_frequency") != f"{days}D"
            or f.dims != ("time",) or not f.lat.identical(raw.lat) or not f.lon.identical(raw.lon)
            or f.attrs.get("units") != "mm" or f.attrs.get("temporal_semantics") != "interval_total"
            or not np.array_equal(f.time.values,spans[:,0]) or not np.array_equal(_bounds(d,variable),spans)
            or counts is None or counts.dims != ("time",) or not np.all(counts.values == days)
            or not np.allclose(f.values,total,rtol=1e-12,atol=1e-12)):
        raise ValueError("Official xclim output differs from the actual complete fixed-window daily rain totals")
    return f


def bind(context, executor, spec):
    from .prior_graph_replay import _same_support, validate_replay_binding

    p, v = context.parameters, context.variable
    src, = context.sources
    raw_bundle = executor.context.sources[spec["source"]]
    raw = raw_bundle.dataset
    days = spec["days"]
    if raw_bundle.history or len(src.history) != 1 or src.history[-1].method != A:
        raise ValueError("ExtremeValues needs actual live xclim summation of an original daily model, not a saved lookalike")
    prior = p.get("prior_resources") or {}
    earlier, measured = (prior.get(k) for k in ("historical_simulation","training_reference"))
    if not all(isinstance(d,xr.Dataset) for d in (earlier,measured)):
        raise ValueError("Fixed rain replay needs original earlier daily model and independently measured native daily gauge")
    if (p.get("adjustment_kind","+") != "+" or any(q.get("fitted_state") is not None or q.get("observation_state_update")
                                                  for q in (p,executor.context.parameters))):
        raise ValueError("Fixed rain ExtremeValues requires rebuilding the earlier fit, not using a stale state")
    application_spans = _periods(raw,v,days,modeled=True)
    cutoff = pd.Timestamp(application_spans[0,0])
    validate_replay_binding("historical_simulation",earlier,raw,v,cutoff)
    validate_replay_binding("training_reference",measured,raw,v,cutoff)
    if raw.attrs["source_id"].strip().casefold() == measured.attrs["source_id"].strip().casefold():
        raise ValueError("Fixed rain replay needs a distinct original measured gauge")
    _same_support(earlier,measured,v)
    hist_spans = _periods(earlier,v,days,modeled=True)
    obs_spans = _periods(measured,v,days,modeled=False)
    phase = (application_spans[0,0]-hist_spans[0,0])/np.timedelta64(1,"D")
    if not np.array_equal(hist_spans,obs_spans) or phase % days != 0:
        raise ValueError("Earlier and application fixed rain windows need the same UTC phase and earlier gauge day pairing")
    actual = _check_product(raw,src,v,days,application_spans)
    def declare_total(f):
        # xclim inherits the original series' prose. Do not call these
        # modeled multi-day totals native daily gauge measurements.
        return f.assign_attrs(
            physical_definition=f"rainwater depth accumulated at the same site over each verified {days}-day UTC interval",
            native_days_per_total=days)
    src = replace(src,dataset=src.dataset.assign({v:declare_total(actual)}))
    def replay(d, spans):
        ctx = replace(context,sources=(EcoDataBundle(d),),parameters=spec["parameters"],
                      observations=None,auxiliaries=(),validation_reference=None,validation_role=None,input_quality=None)
        # Its data are explicitly original and the identical xclim sum runs
        # again, separately for modeled and measured actual daily observations.
        checked=_check_product(d,executor.registry.get(A).run(ctx).data,v,days,spans)
        return declare_total(checked).assign_attrs(split="train")
    h = replay(earlier,hist_spans)
    r = replay(measured,obs_spans)
    proof = dict(actual_earlier_xclim_replayed=True, native_days_per_total=days,
                 source_ids=[raw.attrs["source_id"],measured.attrs["source_id"]],
                 original_historical_daily_samples=len(earlier.time),
                 earlier_matched_complete_totals=len(h.time),
                 application_complete_totals=len(application_spans),
                 used_application_values_for_historical_model_gauge_fit=False,
                 application_tail_distribution_estimated_from_unlabeled_modeled_values=True,
                 used_acceptance_labels_for_fitting=False,fixed_utc_interval_total_mm=True)
    return replace(context,sources=(src,),parameters={**p,KEY:TOKEN,"historical_simulation":h,"training_reference":r,
        "calibration_source_id":raw.attrs["source_id"],"resource_preparation":{
            **p.get("resource_preparation",{}),"verified_fixed_rain_extreme":proof}})
