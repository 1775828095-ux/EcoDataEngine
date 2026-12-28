"""Bind task resources from declared uploads and derive state on retained inputs."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import CRS


UPLOAD_RESOURCES = {"observations", "auxiliary", "state", "training_reference", "historical_simulation",
                    "coarse_reference", "target"}


def upload_role(role, dataset, metadata):
    """An auxiliary upload may explicitly declare its more specific resource role."""
    declared = {value for value in (metadata.get("resource_role"), dataset.attrs.get("ecodata_resource_role"))
                if value is not None}
    if not declared:
        return role
    if len(declared) != 1 or not declared <= UPLOAD_RESOURCES:
        raise ValueError("Conflicting or unsupported uploaded resource role")
    selected = declared.pop()
    if role not in {"auxiliary", selected}:
        raise ValueError("Declared resource role conflicts with the selected input role")
    return selected


def _clock(field):
    if "time" not in field.dims or field.sizes["time"] == 0 or field.time.dtype.kind != "M":
        raise ValueError("Actual dated time labels are required")
    times = pd.DatetimeIndex(field.time.values)
    if times.hasnans or times.has_duplicates or not times.is_monotonic_increasing:
        raise ValueError("Training/application clocks must be unique and increasing")
    return times


def _entity(dataset):
    return dataset.attrs.get("entity_id") or dataset.attrs.get("station_id") or dataset.attrs.get("station")


def _metadata(dataset, field, key):
    return field.attrs.get(key, dataset.attrs.get(key))


def is_training_history(dataset, field):
    """Accept equivalent training labels, never validation, test or unlabeled data."""
    labels = [v for v in (dataset.attrs.get("split"), field.attrs.get("split")) if v is not None]

    def training(value):
        return isinstance(value, str) and value.strip().casefold() in {"train", "training"}

    if not labels or not all(training(v) for v in labels):
        return False
    if "split" in dataset:
        rows = np.asarray(dataset["split"].values)
        if not rows.size or not all(training(v) for v in rows.flat):
            return False
    return True


def _prior_series(dataset, source, variable, *, simulation=False, matched_modeled_point=False):
    from ecodata.algorithms.platform_search import _original_observations

    original = dataset[variable]
    target = source[variable]
    field, _ = _original_observations(dataset, variable)
    if not is_training_history(dataset, original):
        raise ValueError("Prior fields must explicitly carry split=train without conflicting roles")
    if _entity(dataset) is None or _entity(dataset) != _entity(source):
        raise ValueError("Prior and application fields need the same declared station/entity")
    if simulation and (not source.attrs.get("source_id") or dataset.attrs.get("source_id") != source.attrs["source_id"]):
        raise ValueError("Historical simulation must bind the application source_id")
    source_support=_metadata(source,target,"spatial_semantics")
    if matched_modeled_point:
        if (simulation or source_support!="point_estimate"
                or target.attrs.get("source_role")!="model_estimate"
                or _metadata(dataset,original,"spatial_semantics")!="point"):
            raise ValueError("Prior point geometry cannot replace the model estimates or the original measured input")
    elif _metadata(dataset,original,"spatial_semantics")!=source_support:
        raise ValueError("Prior and application variable, unit, support and clock basis must match explicitly")
    if any(_metadata(dataset, original, key) in (None, "", "UNKNOWN") or
           _metadata(dataset, original, key) != _metadata(source, target, key)
           for key in ("units", "physical_variable", "temporal_semantics", "time_basis")):
        raise ValueError("Prior and application variable, unit, support and clock basis must match explicitly")
    if _metadata(dataset, original, "physical_definition") != _metadata(source, target, "physical_definition"):
        raise ValueError("Prior and application physical definitions differ")
    if not matched_modeled_point and target.attrs.get("spatial_semantics") != "point":
        raise ValueError("Station prior estimation requires declared point support")
    for series in (field, target):
        if "time" not in series.dims or any(series.sizes[dim] != 1 for dim in series.dims if dim != "time"):
            raise ValueError("A station prior must use one actual series")
    for axis in ("lat", "lon"):
        if (axis in field.coords) != (axis in target.coords) or (
                axis in field.coords and not field[axis].equals(target[axis])):
            raise ValueError("Prior and application station coordinates differ")
    prior_crs,active_crs=dataset.attrs.get("crs"), source.attrs.get("crs")
    if bool(prior_crs)!=bool(active_crs) or (prior_crs and not CRS.from_user_input(prior_crs).equals(CRS.from_user_input(active_crs))):
        raise ValueError("Prior and application station CRS must match")
    if not _clock(field)[-1] < _clock(target)[0]:
        raise ValueError("Training must finish before the first application timestamp")
    if target.attrs["temporal_semantics"] != "instantaneous":
        if "time_bounds" in dataset or "time_bounds" in source:
            if "time_bounds" not in dataset or "time_bounds" not in source:
                raise ValueError("Both interval inputs must carry explicit time bounds")
            prior_bounds, active_bounds = dataset.time_bounds.values, source.time_bounds.values
            if (prior_bounds.shape != (field.sizes["time"],2) or active_bounds.shape != (target.sizes["time"],2)
                    or not prior_bounds[:,1].max() <= active_bounds[:,0].min()):
                raise ValueError("Prior and application intervals overlap or have invalid bounds")
            widths = np.unique(np.r_[np.diff(prior_bounds,axis=1).ravel(),np.diff(active_bounds,axis=1).ravel()])
            if len(widths) != 1 or widths[0] <= np.timedelta64(0,"ns"):
                raise ValueError("Prior and application interval lengths must match")
        elif (
            not _metadata(dataset, original, "interval_seconds")
            or _metadata(dataset, original, "interval_seconds") != _metadata(source, target, "interval_seconds")
        ):
            raise ValueError("Prior and application intervals need matching declared duration")
    return field.to_series().reset_index(drop=True).set_axis(_clock(field))


def _fit_history(observed, variable, unit, entity):
    from sklearn.neighbors import KNeighborsRegressor
    from ecodata.algorithms.mixed_gap_dag import calendar_features

    times = observed.index
    if len(times) < 24 or not np.all(np.diff(times.values) == np.timedelta64(1, "h")):
        raise ValueError("Hourly history needs a regular clock and at least 24 training samples")
    observed = observed[np.isfinite(observed)]
    if len(observed) < 24:
        raise ValueError("Hourly history needs at least 24 finite retained observations")
    by_hour = observed.groupby(observed.index.hour)
    medians = by_hour.median().reindex(range(24))
    medians[by_hour.count().reindex(range(24),fill_value=0)<30] = float(observed.median())
    knn = KNeighborsRegressor(n_neighbors=24,weights="distance")
    knn.fit(calendar_features(observed.index),observed.to_numpy())
    return {entity: dict(medians=medians.to_numpy(),knn=knn,training_end=str(observed.index.max()),
                        variable=variable,unit=unit,training_count=len(observed))}


def _derive_priors(context, resources, params, receipt):
    from ecodata.algorithms.paired_station_search import fitted_prior

    if not params.get("allow_training") or "training_reference" not in resources:
        return
    if len(context.sources) != 1:
        receipt["prior"] = {"status":"BLOCKED","reason":"Prior derivation needs one actual application entity"}
        return
    source = context.sources[0].dataset
    variable = context.variable
    try:
        observed = _prior_series(resources["training_reference"],source,variable)
    except (KeyError, ValueError, TypeError) as exc:
        receipt["prior"] = {"status":"BLOCKED","reason":str(exc)}
        return
    unit = source[variable].attrs["units"]
    entity = _entity(source)
    if params.get("fitted_state") is None:
        try:
            history = resources.get("historical_simulation")
            training = pd.DataFrame(dict(grid_time=observed.index,observed=observed.to_numpy()))
            if history is not None:
                simulated = _prior_series(history,source,variable,simulation=True)
                if not observed.index.equals(simulated.index):
                    raise ValueError("Retained reference/simulation timestamps differ")
                reference = resources["training_reference"]
                if ("time_bounds" in history)!=("time_bounds" in reference) or (
                        "time_bounds" in history and not history.time_bounds.equals(reference.time_bounds)):
                    raise ValueError("Retained reference/simulation intervals differ")
                training["background"] = simulated.to_numpy()
            elif unit != "mm/day" or source[variable].attrs["temporal_semantics"] != "accumulation":
                raise ValueError("Prior calibration needs a paired historical simulation")
            columns = ["observed","background"] if history is not None else ["observed"]
            training = training.loc[np.isfinite(training[columns]).all(axis=1)]
            if len(training)<2:
                raise ValueError("At least two finite retained training records are required")
            state = fitted_prior(training,source_id=source.attrs.get("source_id") or str(entity),
                                 unit=unit,station=entity,calibration=history is not None)
            field=source[variable]
            if unit!="mm/day" or field.attrs.get("physical_variable")!="precipitation_amount" or (
                    np.any(training.observed<0) or not np.all(np.diff(observed.index.values) % np.timedelta64(1,"D")==np.timedelta64(0,"D"))):
                state=state.drop_vars("month_mean",errors="ignore")
            if history is not None and ((training[columns]<0).any().any() or not context.model_constraints.get("nonnegative")):
                state=state.drop_vars(["mean_ratio","monthly_ratio"],errors="ignore")
            if not state.data_vars:
                raise ValueError("The retained training period does not cover all required months")
            state.attrs["retained_entity_id"] = str(entity)
            if "lat" in source.coords and "lon" in source.coords:
                state.attrs.update(retained_latitude=float(source.lat.item()), retained_longitude=float(source.lon.item()))
            params["fitted_state"] = state
            if history is not None:
                params.setdefault("calibration_source_id",source.attrs["source_id"])
            reference = resources["training_reference"]
            receipt["fitted_state"] = dict(status="DERIVED",records=len(training),fields=list(state.data_vars),
                method="retained paired calibration" if history is not None else "retained daily calendar statistics",
                source_id=reference.attrs.get("source_id"), provider=reference.attrs.get("resource_provider"),
                training_start=str(training.grid_time.iloc[0]), training_end=str(training.grid_time.iloc[-1]),
                quality="finite retained values, matching station and strictly prior clock")
        except (KeyError, ValueError, TypeError) as exc:
            receipt["fitted_state"] = {"status":"BLOCKED","reason":str(exc)}
    if params.get("entity_history") is None and source[variable].dims == ("time",):
        try:
            params["entity_history"] = _fit_history(observed,variable,unit,entity)
            receipt["entity_history"] = dict(status="DERIVED",records=params["entity_history"][entity]["training_count"])
        except (ValueError, TypeError) as exc:
            receipt["entity_history"] = {"status":"BLOCKED","reason":str(exc)}


def coarse_operator(coarse, variable, target_lat, target_lon, target_grid=None):
    from scipy import sparse
    from ecodata.algorithms.raster_reconstruction_task import edges, grid_edges, overlap_weights

    if not coarse.attrs.get("crs") or not CRS.from_user_input(coarse.attrs["crs"]).equals(CRS.from_epsg(4326)):
        raise ValueError("Area observation operator requires declared WGS84")
    if (variable not in coarse or set(coarse[variable].dims)!={"lat","lon"} or
        coarse[variable].attrs.get("spatial_semantics") not in {"cell_mean","flux"} or
        not np.isfinite(coarse[variable]).all()):
        raise ValueError("Coarse reference requires a finite 2D pixel-average or flux field")
    coarse = coarse.sortby(["lat","lon"])
    target_edges = {}
    for axis, desired in (("lat", target_lat), ("lon", target_lon)):
        if target_grid is not None:
            if axis not in target_grid.coords or not np.array_equal(np.sort(target_grid[axis]), np.sort(desired)):
                raise ValueError("Declared target grid must carry the exact target coordinate labels")
            target_edges[axis] = grid_edges(target_grid.sortby(axis), axis)
        else:
            target_edges[axis] = edges(np.sort(desired))
    ay=overlap_weights(target_edges["lat"],grid_edges(coarse,"lat"),True)
    ax=overlap_weights(target_edges["lon"],grid_edges(coarse,"lon"))
    return coarse,sparse.kron(ay,ax,format="csr")


def prepare(context, resources, coarse, request, *, input_variable):
    params = dict(context.parameters)
    receipt = {}
    if context.observations is not None:
        receipt["observations"] = dict(status="BOUND",records=len(context.observations))
    if context.auxiliaries:
        receipt["auxiliaries"] = dict(status="BOUND",datasets=len(context.auxiliaries))
    for key in resources:
        receipt[key] = {"status":"BOUND"}
    for key in ("fitted_state","entity_history","reconstruction","coarse_reference","degradation_operator"):
        if params.get(key) is not None:
            receipt[key] = {"status":"BOUND"}
    _derive_priors(context,resources,params,receipt)
    requirements = request.get("requirements",{})
    required = requirements.get("require_coarse_consistency",False)
    existing_reference = params.get("coarse_reference")
    if coarse is None:
        coarse = existing_reference
    elif existing_reference is not None and not coarse.identical(existing_reference):
        raise ValueError("Uploaded and prebound coarse references conflict")
    coarse_requested = required or requirements.get("try_coarse_consistency",False) or coarse is not None
    if coarse_requested and not all(params.get(key) is not None for key in ("coarse_reference","degradation_operator")):
        try:
            if request["task"]!="spatial" or context.semantic_type!="continuous" or context.target_lat is None or context.target_lon is None:
                raise ValueError("Declared coarse consistency requires a continuous spatial target grid")
            primary = context.sources[0].dataset
            if coarse is None:
                raise ValueError("Provide a separate original coarse observation resource; no fallback to the application field")
            attrs = primary[input_variable].attrs
            target = coarse[input_variable]
            if any(not attrs.get(k) or attrs[k]!=target.attrs.get(k) for k in ("physical_variable","units","spatial_semantics")):
                raise ValueError("Coarse reference and application variable, unit and pixel support must match")
            if ("time" in primary.coords)!=("time" in coarse.coords) or (
                    "time" in primary.coords and not primary.time.equals(coarse.time)):
                raise ValueError("Coarse reference and application must bind the same actual time")
            reference,operator = coarse_operator(coarse, input_variable, context.target_lat, context.target_lon,
                                                 target_grid=params.get("target_grid"))
            existing_operator = params.get("degradation_operator")
            if existing_operator is not None:
                from scipy.sparse import csr_matrix

                if existing_operator.shape != operator.shape or np.any(
                        np.abs((csr_matrix(existing_operator)-operator).data) >= 1e-8):
                    raise ValueError("Prebound observation operator does not match actual coarse and target coordinates")
        except (KeyError, ValueError, TypeError, AssertionError) as exc:
            if required:
                raise ValueError("Required coarse observation operator could not be derived: "+str(exc)) from exc
            receipt["degradation_operator"] = {"status":"BLOCKED","reason":str(exc)}
        else:
            params["coarse_reference"] = reference
            if existing_operator is None:
                params["degradation_operator"] = operator
                receipt["degradation_operator"] = dict(status="DERIVED",coarse_cells=operator.shape[0],target_cells=operator.shape[1])
            receipt["coarse_reference"] = {"status":"BOUND"}
    if request.get("complementary_observation_operator") and params.get("reconstruction") is None:
        from ecodata.algorithms.spatiotemporal_detail import Reconstruction

        if len(context.sources)!=2:
            raise ValueError("Complementary observation operator requires two declared sources")
        candidates = [source.dataset for source in context.sources]
        sizes = [ds.sizes["lat"]*ds.sizes["lon"] for ds in candidates]
        if sizes[0] == sizes[1]:
            raise ValueError("Complementary observation operator needs distinct fine and coarse supports")
        large = int(np.argmax(sizes))
        geometry = dict(request,target_lat=context.target_lat,target_lon=context.target_lon)
        params["reconstruction"] = Reconstruction(candidates[large],candidates[1-large],geometry)
        receipt["reconstruction"] = {"status":"DERIVED"}
    if receipt:
        params["resource_preparation"] = receipt
    return replace(context,parameters=params)
