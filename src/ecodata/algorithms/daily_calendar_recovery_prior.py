"""Attest exact historic day/month means for a complete-UTC-month consumer."""
import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import EcoDataError


def verified_prior_receipt(context, state, *, matched_modeled_point=False):
    """Only independently measured original UTC dates can attest this edge."""
    from .prior_graph_replay import validate_replay_binding, _bounds
    from .resource_preparation import _prior_series
    from .station_series import _same_station, _station_location

    dataset = context.sources[0].dataset
    variable = context.variable
    resources = context.parameters.get("prior_resources") or {}
    reference = resources.get("training_reference")
    if not isinstance(reference, xr.Dataset):
        return None
    try:
        app = _station_location(dataset, variable)
        observed_site = _station_location(reference, variable, measured=True)
        _same_station(app, observed_site)
        app_edges = _bounds(dataset, variable)
        edges = _bounds(reference, variable)
        if app_edges is None or edges is None:
            return None
        active = dataset[variable]
        allowed = {"application","development","train","training"}
        if ("split" in dataset and not np.isin(dataset.split.values.astype(str), sorted(allowed)).all()
                or not np.array_equal(active.time.values,app_edges[:,0])
                or not np.array_equal(app_edges[:,0],app_edges[:,0].astype("datetime64[D]"))):
            return None
        for ds in (dataset,reference):
            axes=(ds.attrs,ds[variable].attrs,ds.time.attrs)
            if any(str(group[key]).strip().upper() not in {"UTC","ETC/UTC","Z","+00:00"}
                   for group in axes for key in ("time_basis","timezone") if group.get(key)):
                return None
        validate_replay_binding("training_reference", reference, dataset, variable, pd.Timestamp(app_edges[0, 0]))
        actual = _prior_series(reference, dataset, variable, matched_modeled_point=matched_modeled_point)
        starts, stops = edges.T
        clock = pd.DatetimeIndex(starts)
        end = pd.Timestamp(stops[-1])
        # One or more wholly observed UTC calendar years; no missing
        # seasonal data, centre-derived geography, skipped day or score rows.
        if (len(actual) < 365 or not np.isfinite(actual).all() or (actual < 0).any()
                or not np.array_equal(actual.index.values, starts)
                or not np.array_equal(starts, starts.astype("datetime64[D]"))
                or not np.all(stops-starts == np.timedelta64(1, "D"))
                or not np.array_equal(stops[:-1], starts[1:])
                or (clock[0].month, clock[0].day, end.month, end.day) != (1, 1, 1, 1)
                or state.attrs.get("calibration_source_id") != app["source_id"]
                or state.attrs.get("retained_entity_id") != app["entity_id"]
                or pd.Timestamp(state.attrs["training_end"]) != clock[-1]):
            return None
        expected = actual.groupby(clock.month).mean().reindex(range(1, 13))
        means = state["month_mean"]
        if (means.dims != ("month",) or not np.array_equal(means.month.values, np.arange(1, 13))
                or not np.allclose(means.values, expected.values, rtol=0, atol=1e-10)):
            return None
        return dict(station_id=app["entity_id"], application_source_id=app["source_id"],
                    measured_source_id=observed_site["source_id"], training_window_end_utc=str(end),
                    verified_native_measured_days=len(actual), used_current_or_scored_labels=False)
    except (EcoDataError, ValueError, TypeError, KeyError, IndexError):
        return None
