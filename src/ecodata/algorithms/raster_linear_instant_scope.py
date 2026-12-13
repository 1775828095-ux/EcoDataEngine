"""Live raster-linear scoped successors must use actual supported UTC instants."""
import numpy as np
import pandas as pd

KEY = "_verified_raster_linear_semantic_successor"
STACK_KEY = "_verified_raw_linear_before_native_feature_stack"


def raw_linear_stack_parents(records):
    """Exact reachable raw→linear→one existing scalar plane→typed stack."""
    eligible=set()
    for row in records.values():
        if row["operation"]!="scale.semantic_stack":
            continue
        for parent in row["parents"]:
            scalar=records[parent]
            if scalar["operation"]!="raster_task.spatial.nearest" or len(scalar["parents"])!=1:
                continue
            before,=scalar["parents"]
            choose=records[before]
            if choose["operation"]=="bridge.select_time" and len(choose["parents"])==1:
                before,=choose["parents"]
            producer=records[before]
            if (producer["operation"]=="temporal.raster_linear" and len(producer["parents"])==1
                    and records[producer["parents"][0]]["operation"]=="source"):
                eligible.add(before)
    return eligible

CONSUMERS = {"baseline.temporal_ffill", "baseline.temporal_linear", "baseline.temporal_nearest", "bias.xsdba_qdm", "bias.xsdba_scaling", "bias.xsdba_eqm", "bias.xsdba_dqm", "bridge.select_time", "temporal.semantic", "temporal.semantic_resample", "units.harmonize"}


def checked_scope(context, requested, *, min_targets=2):
    """Scope only reachable reviewed time consumers, not legacy standalone recovery."""
    scoped_stack=context.parameters.get(STACK_KEY) is True
    if context.parameters.get(KEY) is not True and not scoped_stack:
        return None
    if scoped_stack and context.parameters.get(KEY) is not True:
        min_targets=1  # A single explicitly requested interior UTC is a valid feature plane.
    from .raster_reconstruction_task import _utc_declared

    source, = context.sources
    ds = source.dataset
    field = ds[context.variable]
    clock = field.time
    semantics = field.attrs.get("temporal_semantics", ds.attrs.get("temporal_semantics"))
    if (semantics != "instantaneous" or clock.dtype.kind != "M"
            or clock.attrs.get("bounds") or clock.encoding.get("bounds") or "time_bounds" in ds
            or scoped_stack and "time_bnds" in ds
            or not _utc_declared(ds, field)):
        raise ValueError("Raster-linear to the requested temporal operation needs true instantaneous UTC values; known interval means/totals may not be treated as point samples")
    anchors, targets = pd.DatetimeIndex(clock.values), pd.DatetimeIndex(requested)
    if (anchors.hasnans or not anchors.is_unique or not anchors.is_monotonic_increasing
            or len(anchors) < 2 or targets.hasnans or targets.tz is not None
            or not targets.is_unique or not targets.is_monotonic_increasing or len(targets) < min_targets
            or targets[0] < anchors[0] or targets[-1] > anchors[-1]
            or field.size > 2_000_000 or len(targets)*field.sizes["lat"]*field.sizes["lon"] > 2_000_000
            or not bool(np.isfinite(field).all())):
        raise ValueError("Raster-linear to the requested temporal operation needs small finite actual native UTC anchors bracketing all requested instants; don't synthesize unavailable dates")
    retained = {key: value for key, value in clock.attrs.items()
                if key in {"time_basis", "timezone", "axis", "standard_name"}}
    if not {"timezone", "time_basis"} & set(retained):
        retained["time_basis"] = "UTC"
    return retained


def check_quantile_fit_clock(context, parent_evidence, *, method="QDM", nearest=False):
    """A numerically accepted old hourly axis is not matching half-hour support."""
    from .raster_reconstruction_task import _utc_declared

    if nearest:
        from .raster_new_clock_scopes import NEAREST_RECEIPT

        verified = (parent_evidence.get(NEAREST_RECEIPT) is True
                    and parent_evidence.get("temporal_extrapolation") is False)
    else:
        verified = parent_evidence.get("extrapolation") == "forbidden; verified UTC brackets"
    if not verified:
        raise ValueError(f"{method} requires the actual prior raster interpolation's verified bracketing receipt")
    source=context.sources[0].dataset
    field=source[context.variable]
    if ("time_bounds" in source or not _utc_declared(source,field)
            or field.attrs.get("temporal_semantics")!="instantaneous"):
        raise ValueError(f"{method} after raster interpolation requires genuine UTC instantaneous support")

    def clock(array):
        if (array is None or array.dims!=field.dims or array.attrs.get("temporal_semantics")!="instantaneous"
                or any(d not in array.coords or not array[d].equals(field[d]) for d in field.dims if d!="time")
                or "time" not in array.coords or array.time.dims!=("time",)
                or array.time.dtype.kind!="M" or len(array.time)<2 or "bounds" in array.time.attrs
                or "bounds" in array.time.encoding):
            raise ValueError(f"{method} historical pair must match actual raster support and true instantaneous dates")
        labels=pd.DatetimeIndex(array.time.values)
        claims={str(attrs[key]).strip().upper() for attrs in (array.attrs,array.time.attrs)
                for key in ("time_basis","timezone") if attrs.get(key)}
        if labels.hasnans or not labels.is_unique or not labels.is_monotonic_increasing or claims!={"UTC"}:
            raise ValueError(f"{method} raster interpolation needs genuine ordered UTC fitting and application dates")
        epochs=labels.to_numpy(dtype="datetime64[ns]").astype("int64")
        delta=np.diff(epochs)
        if np.unique(delta).size!=1:
            raise ValueError(f"{method} raster interpolation requires matching regular UTC cadence; missing epochs cannot be relabeled")
        return epochs,delta[0]

    application, interval=clock(field)
    sim,sampling=clock(context.parameters.get("historical_simulation"))
    obs,measure=clock(context.parameters.get("training_reference"))
    if (sampling!=interval or measure!=interval or sim[-1]>=application[0] or not np.array_equal(sim,obs)
            or (sim[0]-application[0]) % interval):
        raise ValueError(f"{method} prior data must use the same interpolated UTC cadence and phase, strictly earlier, never the old raw clock")
