"""Reusable train-station affine calibration over an actual background field."""
from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import CRS, Transformer

from ecodata.algorithms.contracts import AlgorithmSpec, Compatibility
from ecodata.algorithms.open_source_stations import station_inputs, training_station_keys, verified_station_epoch
from ecodata.algorithms.open_source_spatial import finish
from ecodata.algorithms.quality_aware import fit_affine_source
from ecodata.core.exceptions import SchemaError


RF_AFFINE_KEY="_checked_live_background_rf_affine"
RF_AFFINE_TOKEN=object()
RF_BACKGROUND="fusion.station_rf_background"
RF_AFFINE_PARENTS={RF_BACKGROUND,"fusion.station_rf_weather","fusion.station_rf_joint"}


def background_stations(context):
    """No evaluation labels, deletion, extrapolation, or guessed time/identity."""
    if len(context.sources) != 1 or context.semantic_type != "continuous" or context.auxiliaries:
        raise SchemaError("One continuous background and station observations required")
    source, target, axes, train, points, query, outside, dropped = station_inputs(context, 3)
    if axes != ("lat", "lon") or not CRS.from_user_input(source.attrs["crs"]).equals(CRS.from_epsg(4326)):
        raise SchemaError("Reviewed background/observation sampling requires EPSG:4326 lat/lon")
    if source[context.variable].dims != axes or not np.isfinite(source[context.variable]).all():
        raise SchemaError("Finite single 2D background required")
    if dropped or not context.observations.split.eq("train").all():
        raise SchemaError("Only finite train observations allowed; no cohort deletion")
    if "time" not in source.coords or source.time.size != 1 or "time" not in train or train.time.isna().any():
        raise SchemaError("Explicit single background/observation time required")
    stamp = pd.to_datetime(np.asarray(source.time).ravel()[0], utc=True)
    if pd.isna(stamp) or not pd.to_datetime(train.time, utc=True).eq(stamp).all():
        raise SchemaError("Background and observation times differ")
    actual_warp = any(record.method == "bridge.reproject_crs" and record.parameters.get("from_crs")
                      and not record.parameters.get("skipped") for record in context.sources[0].history)
    if actual_warp:
        from ecodata.algorithms.workflow_station_ports import _INSTANTANEOUS, _utc_basis

        field = source[context.variable]
        semantics = str(field.attrs.get("temporal_semantics", source.attrs.get("temporal_semantics", ""))).casefold()
        if (context.parameters.get("calibration_observations") is None
                or semantics not in _INSTANTANEOUS or "time_bounds" in source or source.time.attrs.get("bounds")
                or not _utc_basis(source.attrs, field.attrs, source.time.attrs)):
            raise SchemaError("CRS-warped background calibration requires an explicit UTC instantaneous background and separately checked measured calibration stations")
    history = context.sources[0].history
    if history and history[-1].method == "fusion.idw":
        from ecodata.algorithms.workflow_station_ports import _INSTANTANEOUS, _utc_basis

        proved = history[-1].parameters
        earlier_id = proved.get("uncertainty_measured_source_id")
        distinct_id = context.observations.attrs.get("source_id")
        field = source[context.variable]
        epoch = verified_station_epoch(train, context)
        if (context.parameters.get("calibration_observations") is None
                or not isinstance(earlier_id, str) or not earlier_id.strip()
                or not isinstance(distinct_id, str) or not distinct_id.strip()
                or earlier_id.strip().casefold() == distinct_id.strip().casefold()
                or not proved.get("training_station_keys")):
            raise SchemaError("IDW affine requires a named independent measured calibration network, not the same IDW training observations")
        if (epoch is None or pd.to_datetime(proved.get("verified_observation_epoch"), utc=True, errors="coerce") != stamp
                or epoch != stamp.tz_localize(None).to_datetime64()
                or field.attrs.get("temporal_semantics") not in _INSTANTANEOUS
                or not _utc_basis(source.attrs, field.attrs, source.time.attrs)
                or field.attrs.get("spatial_semantics") != "grid_estimate"
                or "time_bounds" in source or source.time.attrs.get("bounds") or source.time.encoding.get("bounds")):
            raise SchemaError("IDW affine requires the actual verified instantaneous UTC modelled background and matching station clock")
        if set(proved["training_station_keys"]).intersection(training_station_keys(train, context)):
            raise SchemaError("IDW affine calibration station IDs/coordinates overlap the original IDW training cohort")

    if history and history[-1].method == "fusion.quality_aware":
        from ecodata.algorithms.workflow_station_ports import _utc_basis

        proved = history[-1].parameters
        forecast = source[context.variable]
        actual = verified_station_epoch(train, context)
        earlier = proved.get("verified_affine_quality_station_source")
        distinct = context.observations.attrs.get("source_id")
        old_keys = proved.get("verified_affine_quality_station_keys")
        if (context.parameters.get("calibration_observations") is None
                or not all(isinstance(v, str) and v.strip() for v in (earlier, distinct))
                or earlier.strip().casefold() == distinct.strip().casefold() or not old_keys):
            raise SchemaError("Quality-aware affine needs its verified original quality cohort and a separately named independent measurement source")
        if (actual is None or actual != stamp.tz_localize(None).to_datetime64()
                or pd.to_datetime(proved.get("verified_affine_quality_epoch"), utc=True, errors="coerce") != stamp
                or forecast.attrs.get("temporal_semantics") != "instantaneous"
                or not _utc_basis(source.attrs, forecast.attrs, source.time.attrs)
                or "time_bounds" in source or source.time.attrs.get("bounds") or source.time.encoding.get("bounds")):
            raise SchemaError("Quality-aware affine needs the same actual verified UTC instantaneous background and measured time")
        if set(old_keys).intersection(training_station_keys(train, context)):
            raise SchemaError("Quality-aware affine station IDs or coordinates overlap the original quality fit or weighting cohort")

    origin = source.attrs.get("station_interpolation_origin") or source.attrs.get("algorithm_id", "")
    if origin == "station.metpy_barnes":
        from ecodata.algorithms.workflow_station_ports import _INSTANTANEOUS, _utc_basis

        field = source[context.variable]
        records = [record for record in context.sources[0].history if record.method == origin]
        latest = records[-1].parameters if records else {}
        proved = pd.to_datetime(latest.get("verified_observation_epoch"), utc=True, errors="coerce")
        epoch = verified_station_epoch(train, context)
        semantics = str(field.attrs.get("temporal_semantics", source.attrs.get("temporal_semantics", ""))).casefold()
        if (context.parameters.get("calibration_observations") is None or epoch is None
                or stamp != proved or epoch != stamp.tz_localize(None).to_datetime64()
                or not _utc_basis(source.attrs, field.attrs, source.time.attrs) or semantics not in _INSTANTANEOUS
                or "time_bounds" in source or source.time.attrs.get("bounds")):
            raise SchemaError("Barnes calibration requires the actual verified UTC instant and a separately checked measured calibration cohort")
        prior_keys = latest.get("training_station_keys")
        if not prior_keys or set(prior_keys).intersection(training_station_keys(train, context)):
            raise SchemaError("Calibration station IDs/locations overlap the Barnes training cohort or that cohort is unverified")
    if str(origin).startswith("station.pykrige_"):
        epoch = verified_station_epoch(train, context)
        if epoch is None or epoch != stamp.tz_localize(None).to_datetime64():
            raise SchemaError("Kriging calibration requires an independent train cohort with a verified UTC epoch")
        records = [record for record in context.sources[0].history if record.method == origin]
        prior_keys = records[-1].parameters.get("training_station_keys") if records else None
        if not prior_keys:
            raise SchemaError("Kriging interpolation cohort is unavailable; cannot verify independent calibration")
        if set(prior_keys).intersection(training_station_keys(train, context)):
            raise SchemaError("Calibration observations overlap the stations used by Kriging; bind an independent train cohort")
    physical = source[context.variable].attrs.get("physical_variable")
    if not physical or "variable" not in train or not train.variable.eq(physical).all():
        raise SchemaError("Explicit matching physical_variable and observation variable required")
    tx = Transformer.from_crs(context.parameters["observation_crs"], "EPSG:4326", always_xy=True)
    lon, lat = tx.transform(train.longitude.to_numpy(float), train.latitude.to_numpy(float))
    sampled = source[context.variable].interp(lon=xr.DataArray(lon, dims="station"), lat=xr.DataArray(lat, dims="station"))
    if not np.isfinite(sampled).all():
        raise SchemaError("Background must cover every station; no extrapolation")
    return source, train, sampled.values


class StationAffineCalibrationPlugin:
    spec = AlgorithmSpec(
        id="bias.station_affine", name="Train-station affine background calibration", version="1",
        category="bias_correction", status="available", input_kinds=("rectilinear_grid", "station_table"),
        semantic_types=("continuous",), requires_observations=True, requires_training=True,
        capabilities=("bias_correction",), backend="existing fit_affine_source / NumPy least squares",
        license="project", preconditions=("train_only", "same_time", "same_variable", "same_unit"),
        input_contract={"source_arity": 1, "requires_observations": True}, output_contract={"kind": "rectilinear_grid"},
        verification_evidence=("tests/test_collaboration.py",),
        notes="Fits the explicitly available train stations at the input hour; not a future forecast or guaranteed accuracy improvement.")

    @staticmethod
    def _exact_recovered_instant(context):
        from ecodata.algorithms.raster_reconstruction_task import _selection_context
        from ecodata.algorithms.workflow_station_ports import _INSTANTANEOUS

        source = context.sources[0]
        history = source.history
        if not history:
            return context, False
        last = history[-1]
        ds = source.dataset
        q = ds[context.variable]
        if last.method in {"reconstruction.grid_gap_cubic", "reconstruction.grid_gap_nearest"}:
            method = last.method.rsplit("_", 1)[-1]
            proof = last.parameters.get(f"verified_single_utc_{method}_interior")
            if not proof:
                return context, False
            if ("time" not in q.dims or q.sizes["time"] != 1
                    or proof.get("epoch") != str(q.time.values[0])
                    or last.parameters.get("visible_values_preserved") is not True
                    or last.parameters.get("boundary_nearest_cells") != 0):
                raise SchemaError(f"Recovered-grid affine requires the actual same-UTC {method} repair receipt")
            expected = proof.get("reconstructed")
            if method == "nearest" and last.parameters.get("bounded_interior_cells_estimated") != expected:
                raise SchemaError("Recovered-grid affine requires explicit bounded nearest repair, not any nearest extrapolation")
        elif last.method == "reconstruction.grid_gap_linear":
            expected = last.parameters.get("bounded_interior_cells_estimated")
        else:
            return context, False
        if not expected:
            return context, False
        semantic = q.attrs.get("temporal_semantics",ds.attrs.get("temporal_semantics"))
        modeled = {"model_estimate", "simulation", "forecast"}
        mask = ds.get("grid_gap_recovered")
        if (q.dims != ("time","lat","lon") or q.sizes["time"] != 1
                or semantic not in _INSTANTANEOUS
                or q.attrs.get("spatial_semantics") not in {"grid_estimate", "point_estimate"}
                or ds.attrs.get("source_role") not in modeled
                or q.attrs.get("source_role",ds.attrs["source_role"]) not in modeled
                or "time_bounds" in ds
                or ds.time.attrs.get("bounds") or ds.time.encoding.get("bounds")
                or context.parameters.get("calibration_observations") is None
                or mask is None or mask.dims != q.dims or not np.isin(mask.values,[0,1]).all()
                or int(mask.sum()) != expected):
            raise SchemaError("Recovered-grid affine requires one actual UTC instantaneous raster of model centre estimates, its true recovery mask, and named independent measurements")
        return _selection_context(context), True

    def local_context(self, context):
        if not context.sources or not {"lat","lon"} <= set(context.sources[0].dataset.coords):
            raise SchemaError("Station affine calibration requires explicit lat/lon coordinates")
        context, recovered_instant = self._exact_recovered_instant(context)
        source_bundle=context.sources[0]
        original=source_bundle.dataset
        from .prior_graph_replay import DOUBLE_CORRECTION, is_bias_correction

        previous=original.attrs.get("bias_adjustment_applied")
        if (original.attrs.get("calibration_signature")
                or isinstance(previous,str) and is_bias_correction(previous)
                or original.attrs.get("algorithm_id")=="bias.station_affine"):
            raise SchemaError(DOUBLE_CORRECTION)
        if original.attrs.get("edk_named_affine_requires_live_parent") in (True,1):
            from .station_rf_surface_edk import RECEIPT

            if (not source_bundle.history or source_bundle.history[-1].method!="fusion.kriging_edk"
                    or not source_bundle.history[-1].parameters.get(RECEIPT)):
                raise SchemaError("EDK station affine requires the actual disjoint fit, not a detached artifact")
        is_background_forest=(original.attrs.get("algorithm_id") in RF_AFFINE_PARENTS
                              or bool(source_bundle.history and source_bundle.history[-1].method in RF_AFFINE_PARENTS))
        if is_background_forest and context.parameters.get(RF_AFFINE_KEY) is not RF_AFFINE_TOKEN:
            raise SchemaError("Background RF affine requires the actual live forest and a separate independently checked station network; not a detached fit")
        if any(original[axis].dims != (axis,) for axis in ("lat", "lon")):
            raise SchemaError("Station affine calibration needs separate lat/lon raster axes, not a located station time series")
        from ecodata.algorithms.station_level_plane import selected_kriging_plane, verify_calibration_height

        from ecodata.algorithms.pressure_plane import selected_metpy_pressure, verify_calibration_pressure

        context, height = selected_kriging_plane(context)
        context, pressure = selected_metpy_pressure(context)
        source = context.sources[0].dataset
        selected = context.parameters.get("calibration_observations")
        upstream = context.sources[0].history
        if upstream and upstream[-1].method == "fusion.uncertainty_weighted":
            weights = upstream[-1].parameters
            contributors = weights.get("direct_weighted_source_identities", ())
            identities = {item.strip().casefold() for item in contributors
                          if isinstance(item, str) and item.strip()}
            if (selected is None or source.attrs.get("fusion_method") != "inverse_variance"
                    or len(identities) != weights.get("source_count") or len(identities) < 2):
                raise SchemaError("Weighted affine needs confirmed actual weighted contributors and an independent named station calibration source")
            name = selected.attrs.get("source_id") if isinstance(selected, (xr.Dataset, pd.DataFrame)) else None
            if (not isinstance(name, str) or not name.strip()
                    or name.strip().casefold() in identities | {"unknown", "none", "nan"}):
                raise SchemaError("Weighted affine needs a distinct station calibration source, not any of the weighted contributors")
        from .station_rf_separate_model_fit import AFFINE_INPUT_KEY, verified_affine_original

        if context.parameters.get(AFFINE_INPUT_KEY) is True:
            verified_affine_original(context,source)
        if pressure is not None and selected is None:
            raise SchemaError("Selected-pressure affine needs separately named independent measured calibration observations")
        if height is not None and selected is None:
            raise SchemaError("A selected Kriging height needs separately named independent measured calibration observations")
        if selected is not None:
            from ecodata.algorithms.workflow_station_ports import checked_observation_parent
            from ecodata.io.structures import table_dataset, table_frame
            if isinstance(selected, pd.DataFrame):
                frame = selected
                needed = {"station_id","time","latitude","longitude","variable","value","unit","qc_flag","split"}
                if not needed <= set(frame.columns) or not frame.attrs.get("crs"):
                    raise SchemaError("Named calibration observations need explicit measured station columns and CRS")
                # xarray stores timezone-aware Pandas time columns as objects;
                # retain an explicit offset rather than losing the verified clock.
                if isinstance(frame.time.dtype, pd.DatetimeTZDtype):
                    frame = frame.assign(time=frame.time.map(lambda value: value.isoformat()))
                selected = table_dataset(frame, crs=frame.attrs["crs"]).assign_attrs(frame.attrs)
            if not isinstance(selected, xr.Dataset):
                raise SchemaError("Named calibration observations must be an independent measured station table")
            if height is not None:
                verify_calibration_height(selected, height)
            checked = checked_observation_parent(selected, field_metadata={})
            if recovered_instant:
                model, measured = source.attrs.get("source_id"), checked.attrs.get("source_id")
                if any(not isinstance(x,str) or not x.strip() for x in (model,measured)) or model.strip()==measured.strip():
                    raise SchemaError("Recovered-grid affine needs a distinct identified measured calibration source")
            if pressure is not None:
                one,two=source.attrs.get("source_id"),checked.attrs.get("source_id")
                if not isinstance(one,str) or not one.strip() or not isinstance(two,str) or not two.strip() or one.strip()==two.strip():
                    raise SchemaError("Selected-pressure affine requires an identified independent calibration source")
                verify_calibration_pressure(checked,pressure)
            frame = table_frame(checked)
            frame.attrs.update(time_basis="UTC", source_role="measured")
            if checked.attrs.get("source_id"):
                frame.attrs["source_id"] = checked.attrs["source_id"]
            context = replace(context, observations=frame, parameters=dict(
                context.parameters, observation_crs=checked.attrs["crs"], observation_time_basis="UTC"))
        return replace(context, target_lat=tuple(source.lat.values), target_lon=tuple(source.lon.values))

    def compatibility(self, context):
        try:
            background_stations(self.local_context(context))
        except (SchemaError, KeyError, IndexError, ValueError, TypeError) as exc:
            return Compatibility(False, (str(exc),))
        return Compatibility(True)

    def run(self, context):
        started = perf_counter()
        local=self.local_context(context)
        source, train, sampled = background_stations(local)
        slope, intercept = fit_affine_source(sampled, train.value.to_numpy(float))
        output = source.copy(deep=True)
        output[context.variable] = slope * source[context.variable] + intercept
        output[context.variable].attrs = dict(source[context.variable].attrs)
        selected_height = float(source.z.values) if source.attrs.get("station_interpolation_origin") in {
            "station.pykrige_ordinary3d", "station.pykrige_universal3d"} else None
        receipt = {}
        from ecodata.algorithms.raster_reconstruction_task import _utc_declared

        field=source[context.variable]
        measured=local.observations.attrs
        background_id=source.attrs.get("source_id")
        network_id=measured.get("source_id")
        if (context.parameters.get("calibration_observations") is not None
                and isinstance(background_id,str) and background_id.strip()
                and isinstance(network_id,str) and network_id.strip()
                and background_id.strip().casefold()!=network_id.strip().casefold()
                and measured.get("source_role") in {"measured","observations","station_observations"}
                and field.attrs.get("temporal_semantics")=="instantaneous" and source.time.dims==()
                and _utc_declared(source,field) and not source.time.attrs.get("bounds")
                and not source.time.encoding.get("bounds") and "time_bounds" not in source
                and verified_station_epoch(train,local)==source.time.values):
            receipt["verified_station_affine_utc"]=str(source.time.values)
            from .gp_pressure_parent import cohort_receipt
            from .station_rf_model_feature import _checked_raw_station

            native=context.sources[0]
            original=context.parameters.get("calibration_observations")
            if isinstance(original,xr.Dataset):
                from ecodata.io.structures import table_frame

                originals=table_frame(original)
                originals.attrs.update(original.attrs)
                original=originals
            if (not native.history and field.attrs.get("spatial_semantics")=="grid_estimate"
                    and source.attrs.get("source_role") in {"simulation","forecast","model_estimate"}
                    and _checked_raw_station(original,field) and len(original)==len(train)):
                receipt["_verified_station_affine_native_fit"]=dict(
                    cohort_receipt(local,train),epoch=str(source.time.values))
        from .spatial_affine_exact import (TOKEN as LIVE_SPATIAL_AFFINE, ConfirmedSpatialAffine,
                                          VERIFY as CERTIFIED_AREA, qualified_native_area)
        from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

        spatial=context.parameters.get(LIVE_SPATIAL_AFFINE)
        if isinstance(spatial,ConfirmedSpatialAffine):
            if receipt.get("verified_station_affine_utc")!=spatial.epoch:
                raise SchemaError("Affine output must preserve the actual scoped model and measured UTC")
            receipt["verified_live_spatial_affine_input"]={"producer":spatial.operation,
                                                          "upstream_support":spatial.a_support}
            if spatial.operation=="spatial.xarray_mean":
                for attrs in (output.attrs,output[context.variable].attrs):
                    attrs.update(spatial_semantics="grid_estimate",source_role="model_estimate",
                                 spatial_statistic="station_fit_from_model_sample_mean",
                                 areal_support_status=UNVERIFIED_CENTRE_SUPPORT)
            if spatial.a_support=="cell_max":
                for attrs in (output.attrs,output[context.variable].attrs):
                    attrs.update(spatial_semantics="grid_estimate",source_spatial_semantics="cell_max",
                                 spatial_statistic="station_fit_from_model_maximum",
                                 source_role="model_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT)
        if field.attrs.get("spatial_semantics")=="cell_mean" and field.attrs.get("physical_variable")=="air_temperature":
            native_area = qualified_native_area(context,source,field,
                    verified_station_epoch(train,local) if "verified_station_affine_utc" in receipt else None,
                    network_id,slope,intercept)
            if native_area is not None:
                receipt[CERTIFIED_AREA]=native_area
                for attrs in (output.attrs,output[context.variable].attrs):
                    attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                                 modelled_cell_mean_under_uniform_station_affine="verified_live")
            else:
                for attrs in (output.attrs,output[context.variable].attrs):
                    attrs.pop("modelled_cell_mean_under_uniform_station_affine",None)
                    attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                                 areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                                 spatial_support_basis="station affine without independent original native area footprint proof")
        if context.parameters.get(RF_AFFINE_KEY) is RF_AFFINE_TOKEN:
            if "verified_station_affine_utc" not in receipt:
                raise SchemaError("Background RF affine must preserve the checked actual single UTC")
            fitted_parent = context.sources[0].history[-1].method
            key = "background" if fitted_parent == RF_BACKGROUND else "weather"
            receipt[f"verified_disjoint_live_{key}_rf_affine"]=True
        prior_history = context.sources[0].history
        if (prior_history and prior_history[-1].method == "reconstruction.grid_gap_linear"
                and prior_history[-1].parameters.get("bounded_interior_cells_estimated")):
            receipt.update(calibrated_original_recovery_mask="grid_gap_recovered",
                           independently_checked_instant=str(source.time.values))
        if source.attrs.get("algorithm_id") == "vertical.metpy":
            pressure = next((q for q in source[context.variable].coords.values()
                             if q.attrs.get("standard_name") == "air_pressure"),None)
            if pressure is not None:
                receipt["selected_pressure"] = dict(coordinate=pressure.name,value=float(pressure.item()),unit=pressure.attrs["units"])
        if selected_height is not None and "kriging_variance" in output:
            # This upstream variance has no verified units or calibrated
            # interpretation. Do not pass it on as uncertainty of a*x+b.
            output = output.drop_vars("kriging_variance")
            receipt.update(excluded_uncertainty=["kriging_variance"],
                           uncertainty_exclusion_reason="uncalibrated upstream Kriging variance")
        if prior_history and prior_history[-1].method == "fusion.quality_aware":
            # The original QA spread is not a confidence statement about
            # post-affine predictions using another independently fitted cohort.
            output = output.drop_vars("fusion_uncertainty", errors="ignore")
            receipt.update(independent_quality_affine_cohort_verified=True,
                           excluded_quality_spread="fusion_uncertainty")
        # Propagate an explicitly supplied input standard deviation under y=a*x+b.
        name = context.parameters.get("uncertainty_variable", "uncertainty")
        if name in output:
            output[name] = abs(slope) * source[name]
            output[name].attrs = dict(source[name].attrs, uncertainty_scope="scaled input uncertainty only; excludes calibration parameter error")
        from .fallback_snapshot_affine import confirmed_count

        if (native_count:=confirmed_count(context)):
            receipt["actual_native_same_utc_fallback"]=native_count
        return finish(context, self.spec, output, dict(slope=slope, intercept=intercept,
            training_count=len(train), fit_split="train", reference_used=False,
            scoped_calibration_observations=context.parameters.get("calibration_observations") is not None,
            selected_height_m=selected_height, **receipt), started)
