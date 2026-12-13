"""For one exact UTC subset, retain earlier native support without re-dating it."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

A="bridge.select_time"
B="bias.xsdba_extreme"
KEY="_actual_selected_native_extreme"
TOKEN=object()


def compile_exact(records,key):
    row=records[key]
    if row["operation"]!=B or len(row["parents"])!=1:
        return None
    a=records[row["parents"][0]]
    if a["operation"]!=A:
        return None
    if len(a["parents"])!=1 or set(a["parameters"])!={"timestamps"}:
        raise ValueError("Selected ExtremeValues needs one exact UTC selector over an original station series")
    raw=records[a["parents"][0]]
    source=raw["parameters"].get("source","")
    # This exact route is defined only for an original station model.
    # Let the established ancestry checks reject or handle other prefixes.
    if raw["operation"]!="source":
        return None
    if not source.startswith("source") or not source[6:].isdigit():
        raise ValueError("Selected ExtremeValues requires one actual original station input")
    return dict(root=int(source[6:]),labels=a["parameters"]["timestamps"])


def bind(context,executor,spec):
    from .inverse_variance_extreme_prior import _daily
    from .native_nearest_edk import _identity
    from .prior_graph_replay import _same_support,validate_replay_binding
    from .raster_reconstruction_task import _utc_declared

    actual,=context.sources
    orig=executor.context.sources[spec["root"]]
    app,raw=actual.dataset,orig.dataset
    p,v=context.parameters,context.variable
    if (orig.history or len(actual.history)!=1 or actual.history[-1].method!=A
            or actual.history[-1].parameters.get("interpolated") is not False
            or p.get("adjustment_kind","+")!="+"):
        raise ValueError("Selected ExtremeValues requires a live exact otherwise unmodified UTC station window")
    past=p.get("prior_resources") or {}
    h,m=(past.get(name) for name in ("historical_simulation","training_reference"))
    if not all(isinstance(d,xr.Dataset) for d in (h,m)):
        raise ValueError("Selected ExtremeValues requires separate earlier original model and independent measured gauge datasets")
    if any(q.get("fitted_state") is not None or q.get("observation_state_update")
           for q in (p,executor.context.parameters)):
        raise ValueError("Selected ExtremeValues needs original independently matched earlier data, not a fitted state")
    if app[v].sizes.get("time",0)<365:
        raise ValueError("Selected ExtremeValues needs at least 365 complete selected daily samples and adequate modeled tails")
    full=_daily(raw,v,True)
    selected=_daily(app,v,True)
    old=_daily(h,v,True)
    measured=_daily(m,v,False)
    if (any(not _utc_declared(d,d[v]) for d in (raw,app,h,m))
            or abs(float(raw.lat))>90 or abs(float(raw.lon))>180):
        raise ValueError("Selected ExtremeValues needs one correctly located WGS84 station and unambiguous UTC on every input")
    event=actual.history[-1].parameters
    if event.get("original_steps")!=len(full) or event.get("selected_steps")!=len(selected):
        raise ValueError("Selected ExtremeValues requires the live UTC subset receipt from the actual source")
    cutoff=pd.Timestamp(full[0,0])
    for role,d in (("historical_simulation",h),("training_reference",m)):
        validate_replay_binding(role,d,raw,v,cutoff)
        qc=d.get("qc_flag")
        if qc is not None and (qc.dims!=("time",) or not np.all(qc.values=="VALID")):
            raise ValueError("Selected ExtremeValues needs all earlier matching valid rain measurements and models")
    if _identity(raw)==_identity(m):
        raise ValueError("Selected ExtremeValues needs a separate earlier independent measured gauge")
    for d in (h,m,app):
        _same_support(d,raw,v)
    if not np.array_equal(old,measured):
        raise ValueError("Selected ExtremeValues requires independent measured data on the exact same earlier UTC daily intervals")
    requested=pd.DatetimeIndex(pd.to_datetime(spec["labels"],errors="raise"))
    ids=pd.DatetimeIndex(raw.time.values).get_indexer(requested)
    if (np.any(ids<0) or not requested.equals(pd.DatetimeIndex(app.time.values))
            or not np.array_equal(selected,full[ids])
            or not np.array_equal(app[v].values,raw[v].values[ids])):
        raise ValueError("Selected ExtremeValues needs the actual original selected values and date bounds, never transformed values")
    proof=dict(selected_rows_value_preserving=True,selected_utc_days=len(requested),
               whole_original_cutoff_checked=True, original_application_start=str(cutoff),
               earlier_paired_model_gauge_days=len(old),new_calendar_dates_created=False,
               historical_input_kept_native_no_absolute_application_timestamps_reused=True,
               only_unlabeled_selected_models_for_application_tail=True,
               earlier_reference_source_id=m.attrs["source_id"],source_id=raw.attrs["source_id"],
               used_application_for_historical_model_gauge_fit=False,used_acceptance_labels_for_fitting=False)
    return replace(context,parameters={**p,KEY:TOKEN,
        "historical_simulation":h[v].assign_attrs(split="train"),
        "training_reference":m[v].assign_attrs(split="train"),
        "calibration_source_id":raw.attrs["source_id"],
        "resource_preparation":{**p.get("resource_preparation",{}),"verified_selected_native_extreme":proof}})
