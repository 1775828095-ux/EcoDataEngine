"""Bind evidenced uncertainty to the exact field produced by a workflow edge.

This code deliberately does not derive uncertainty from temperatures/rainfall,
interpolate sigma data or copy a precursor's uncertainty onto its output.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr
from rasterio.crs import CRS

from ecodata.algorithms.joint_rf_total_uncertainty import JOINT_RF, CONTRIBUTORS as JOINT_RF_CONTRIBUTORS
from ecodata.algorithms.detail_total_error import DETAIL, CONTRIBUTORS as DETAIL_CONTRIBUTORS, verified_calibration as detail_calibration
from ecodata.algorithms.qp_total_error import QP, RECEIPT as QP_RECEIPT, MODELED as QP_MODELED, contributing as qp_contributing
from ecodata.algorithms.point_grid_total_error import METHOD as ORIGINAL_GRID, source_certification as point_grid_lineage
from ecodata.algorithms.calibrated_native_fusion import (
    PRIMARY as CALIBRATED_PRIMARY, MONTHLY as CALIBRATED_MONTHLY, lineage as calibrated_lineage,
    check_peer as calibrated_peer, check_calibration_identity,
)
from ecodata.algorithms.raster_ordinary_total_error import (
    OP as RASTER_ORDINARY, lineage as ordinary_lineage, verify_external as ordinary_external,
    protected as ordinary_protected, MODELED as ORDINARY_PEER_ROLES)
from ecodata.algorithms.metpy_centre_total_error import (
    NATURAL as METPY_NATURAL, lineage as metpy_lineage, verify_external as metpy_external)
from ecodata.core.exceptions import SchemaError
from ecodata.engines.units import UnitEngine
from ecodata.fusion.weighted import SUPPORT_VARIABLES

_PROTECTED = {"test", "final_test", "holdout", "heldout", "formal", "validation", "independent_validation"}
_SAFE_SELECTION = {"bridge.select_time"}
_SPIKE_QC = "quality.robust_spike_mask"
_GRID_SAMPLE = "bridge.grid_to_points"
_QA = "fusion.quality_aware"
_IDW = "fusion.idw"
_RECIPE_SCOPED = {_SPIKE_QC: "Spike QC", _GRID_SAMPLE: "Grid-to-point sampling",
                  _QA: "Quality-aware fusion", _IDW: "Measured IDW", JOINT_RF: "Joint station forest", DETAIL: "Bounded native Detail",
                  QP: "Spherical QP", RASTER_ORDINARY:"Raster Ordinary", METPY_NATURAL:"Natural Neighbor MetPy"}
_FALLBACK = "fusion.series_missing_fallback"
_ORDINARY3D = "station.pykrige_ordinary3d"
_GP = "fusion.gp_residual"
_STATION_GRID_METHODS = {"ratio", "monthly_ratio", "affine"}
_PROTECTED_STATION_PRODUCTS = {"station_grid_prior_" + method for method in _STATION_GRID_METHODS}
_PROTECTED_STATION_OPERATIONS = {"fusion.station_grid_" + method for method in _STATION_GRID_METHODS}
_UNKNOWN = {None, "", "unknown", "UNKNOWN"}


def _metadata(ds, field, key):
    return field.attrs.get(key, ds.attrs.get(key))


def _entity(ds, field):
    for key in ("station_id", "entity_id", "station"):
        if key in field.coords and field.coords[key].ndim == 0:
            return str(field.coords[key].item())
        if (_id := _metadata(ds, field, key)) not in _UNKNOWN:
            return str(_id)
    return None


def _point(ds, field):
    return _metadata(ds, field, "spatial_semantics") == "point"


def _timed_point_estimate(dataset, field):
    return ({"point", "time"} <= set(field.dims)
            and _metadata(dataset, field, "spatial_semantics") == "point_estimate")


def _check_timed_point_estimate(dataset, field):
    """A native point tensor is meaningful only on its actual surveyed geometry."""
    if not _timed_point_estimate(dataset, field):
        return
    if set(field.dims) != {"time", "point"} or not dataset.attrs.get("crs"):
        raise SchemaError("Timed point fusion needs actual time/point axes and an explicit CRS")
    _time_index(dataset)
    utc = {str(meta[key]).strip().casefold() for meta in (dataset.attrs, field.attrs, dataset.time.attrs)
           for key in ("timezone", "time_basis") if meta.get(key)}
    if not utc or not utc <= {"utc", "etc/utc", "z", "+00:00"}:
        raise SchemaError("Timed point fusion needs an explicit verified UTC clock")
    axes = ("lat", "lon") if {"lat", "lon"} <= set(field.coords) else ("latitude", "longitude")
    if any(axis not in field.coords or field[axis].dims != ("point",)
           or field[axis].dtype.kind not in "fiu" for axis in axes):
        raise SchemaError("Timed point fusion needs actual coordinates on its point axis")
    positions = np.column_stack([field[axis].values for axis in axes])
    if (not len(positions) or not np.isfinite(positions).all()
            or len(np.unique(positions, axis=0)) != len(positions)):
        raise SchemaError("Timed point fusion needs finite unique physical locations")


def _declares_pressure(field):
    return any(name == "air_pressure" or coord.attrs.get("standard_name") == "air_pressure"
               for name, coord in field.coords.items())


def _normalize_station(ds, name):
    field = ds[name]
    if not _point(ds, field):
        return ds
    if set(field.dims) not in ({"time"}, {"time", "lat", "lon"}):
        raise SchemaError("Point fusion needs one located station and a time axis")
    if not all(axis in field.coords and field[axis].size == 1 for axis in ("lat", "lon")):
        raise SchemaError("Point fusion needs exact latitude and longitude for a single station")
    if not all(np.isfinite(float(field[axis].values.reshape(-1)[0])) for axis in ("lat", "lon")):
        raise SchemaError("Point fusion needs finite station coordinates")
    if _entity(ds, field) is None:
        raise SchemaError("Point fusion needs an explicit station identity")
    indexers = {axis: 0 for axis in ("lat", "lon") if axis in field.dims}
    if indexers:
        ds = ds.isel(indexers)
    return ds


def _time_index(ds):
    if "time" not in ds.indexes or not np.issubdtype(ds.time.dtype, np.datetime64):
        raise SchemaError("Uncertainty needs an actual datetime clock")
    index = pd.DatetimeIndex(ds.time.values)
    if index.empty or index.hasnans or index.has_duplicates or not index.is_monotonic_increasing:
        raise SchemaError("Uncertainty needs a nonempty and strictly increasing datetime clock")
    return index


def _utc(stamp):
    parsed = pd.Timestamp(stamp)
    if pd.isna(parsed):
        raise SchemaError("Uncertainty calibration needs a dated cutoff")
    return parsed.tz_localize("UTC") if parsed.tzinfo is None else parsed.tz_convert("UTC")


def _interval_names(ds, field):
    names = set(SUPPORT_VARIABLES) & set(ds.data_vars)
    for coord in field.coords.values():
        if bound := coord.attrs.get("bounds"):
            if bound not in ds.data_vars:
                raise SchemaError(f"Declared support bounds {bound!r} are missing")
            names.add(bound)
    return names


def _same_pressure_labels(left, right):
    """Equal raw labels can describe different pressures (e.g. 925 hPa vs Pa)."""
    for name, coord in left.coords.items():
        other = right.coords[name]
        if name != "air_pressure" and not any(
                label.attrs.get("standard_name") == "air_pressure" for label in (coord, other)):
            continue
        engine = UnitEngine()
        unit, other_unit = coord.attrs.get("units"), other.attrs.get("units")
        if not unit or not other_unit:
            raise SchemaError("Pressure-level uncertainty and peers need explicit pressure coordinate units")
        try:
            engine.affine(unit, "Pa")
            engine.affine(other_unit, "Pa")
        except SchemaError as exc:
            raise SchemaError("Pressure-level uncertainty and peers need physical pressure coordinate units") from exc
        if not engine.equivalent(unit, other_unit):
            raise SchemaError("Pressure-level uncertainty and peers need the same pressure coordinate scale; align explicitly")
        if coord.dtype.kind not in "fiu" or not np.isfinite(coord).all() or bool((coord <= 0).any()):
            raise SchemaError("Pressure-level uncertainty and peers need positive finite coordinate labels")


def _same_height_labels(left, right):
    """Do not treat identical height numbers as same support before validating their reference."""
    height_names = {"height", "altitude", "height_above_reference_ellipsoid", "height_above_mean_sea_level"}
    for name, label in left.coords.items():
        other = right.coords[name]
        kinds = {coord.attrs.get("standard_name") for coord in (label, other)}
        if "air_pressure" in kinds or (name != "z" and not kinds & height_names):
            continue
        unit, other_unit = label.attrs.get("units"), other.attrs.get("units")
        engine = UnitEngine()
        if not (kinds & height_names or any(axis.attrs.get("vertical_datum") for axis in (label, other))):
            # A z index can also be pressure, model-layer number, etc.
            visible_height = False
            for measure in (unit, other_unit):
                if measure:
                    try:
                        engine.affine(measure, "m")
                    except SchemaError:
                        continue
                    visible_height = True
            if not visible_height:
                continue
        try:
            engine.affine(unit, "m")
            engine.affine(other_unit, "m")
        except SchemaError as exc:
            raise SchemaError("Height-level uncertainty and peers need explicit physical length coordinate units") from exc
        if not engine.equivalent(unit, other_unit):
            raise SchemaError("Height-level uncertainty and peers need the same height coordinate scale; align explicitly")
        datum = str(label.attrs.get("vertical_datum") or "").strip()
        other_datum = str(other.attrs.get("vertical_datum") or "").strip()
        if (not datum or not other_datum or datum.casefold() in {"unknown", "none", "nan"}
                or datum != other_datum):
            raise SchemaError("Height-level uncertainty and peers need the same explicit vertical datum")
        if label.dtype.kind not in "fiu" or not np.isfinite(label).all():
            raise SchemaError("Height-level uncertainty and peers need finite coordinate labels")


def _same_support(left, value, right, peer, *, sidecar=False):
    keys = ("physical_variable", "physical_definition", "spatial_semantics", "temporal_semantics", "time_basis")
    for key in keys:
        a, b = _metadata(left, value, key), _metadata(right, peer, key)
        if a != b:
            raise SchemaError(f"Uncertainty/fusion fields disagree on {key}")
        if sidecar and key in {"physical_variable", "spatial_semantics", "temporal_semantics"} and a in _UNKNOWN:
            raise SchemaError(f"Output uncertainty needs explicit {key}")
    if "time" in value.coords:
        if "time" in value.dims:
            _time_index(left)
            _time_index(right)
        elif (value.time.ndim or not np.issubdtype(value.time.dtype, np.datetime64)
              or np.isnat(value.time.values)):
            raise SchemaError("A raster validity time must be an exact datetime")
        if _metadata(left, value, "time_basis") in _UNKNOWN and (sidecar or _point(left, value)):
            raise SchemaError("Output uncertainty needs an explicit clock basis")
    crs, peer_crs = left.attrs.get("crs"), right.attrs.get("crs")
    spatial = _point(left, value) or any(dim in value.dims for dim in ("lat", "lon", "x", "y"))
    if spatial and (not crs or not peer_crs):
        raise SchemaError("Output uncertainty needs an explicit CRS")
    if (crs or peer_crs) and (not crs or not peer_crs or CRS.from_user_input(crs) != CRS.from_user_input(peer_crs)):
        raise SchemaError("Uncertainty/fusion fields disagree on CRS")
    if spatial and any(not np.isfinite(value[axis].values).all() for axis in ("lat", "lon", "x", "y")
                       if axis in value.coords):
        raise SchemaError("Spatial support coordinates must be finite")
    if _point(left, value) and _entity(left, value) != _entity(right, peer):
        raise SchemaError("Uncertainty/fusion fields refer to different stations")
    if set(value.dims) != set(peer.dims) or set(value.coords) != set(peer.coords):
        raise SchemaError("Uncertainty/fusion fields do not have the same support axes")
    if any(not value[c].variable.equals(peer[c].variable) for c in value.coords):
        raise SchemaError("Uncertainty/fusion fields do not have exactly matching coordinate labels")
    _same_pressure_labels(value, peer)
    _same_height_labels(value, peer)
    for ds, da in ((left, value), (right, peer)):
        for dim in da.dims:
            if dim not in da.coords or da[dim].dims != (dim,) or not da.get_index(dim).is_unique:
                raise SchemaError(f"Uncertainty needs explicit unique labels on axis {dim!r}")
        if _metadata(ds, da, "temporal_semantics") == "accumulation" and "time" in da.dims:
            name = da.time.attrs.get("bounds", "time_bounds")
            if name not in ds or not np.issubdtype(ds[name].dtype, np.datetime64):
                raise SchemaError("Accumulated values need explicit datetime interval bounds")
            bounds = ds[name]
            if bounds.ndim != 2 or bounds.dims[0] != "time" or bounds.shape[1] != 2:
                raise SchemaError("Invalid accumulation interval bounds")
            start, end = bounds.values.T
            if np.isnat(bounds.values).any() or np.any(start >= end) or np.any((da.time.values < start) | (da.time.values > end)):
                raise SchemaError("Invalid accumulation interval labels or duration")
    names = _interval_names(left, value)
    if names != _interval_names(right, peer) or any(not left[name].variable.equals(right[name].variable) for name in names):
        raise SchemaError("Uncertainty/fusion fields need exactly matching interval and cell bounds")


def _reject_protected(ds):
    for attrs in (ds.attrs, *(var.attrs for var in ds.data_vars.values())):
        if (any(str(attrs.get(key, "")).casefold() in _PROTECTED for key in ("split", "partition", "data_split", "dataset_split"))
                or str(attrs.get("protected", "")).casefold() in {"1", "true"}):
            raise SchemaError("Held-out data cannot provide workflow uncertainty")
    for key in ("split", "partition", "data_split", "dataset_split"):
        if key in ds and _PROTECTED & {str(value).casefold() for value in np.asarray(ds[key]).ravel()}:
            raise SchemaError("Held-out rows cannot provide workflow uncertainty")


def _eligible_sidecar(candidate, ds, variable, producer, source_uncertainty, app_start, expected_recipe, recipe_label=None,
                      *, joint_contributors=(), detail_proof=None, peer_origins=(), qp_contributors=(), native_contributors=(), metpy_fitter=None):
    _reject_protected(candidate)
    if label := (recipe_label or _RECIPE_SCOPED.get(producer)):
        if not expected_recipe:
            raise SchemaError(f"Actual {label[0].lower()+label[1:]} producer has no verified uncertainty recipe fingerprint")
        declared_recipe = candidate.attrs.get("uncertainty_recipe_fingerprint")
        if not declared_recipe:
            raise SchemaError(f"{label} output uncertainty requires a recipe fingerprint")
        if declared_recipe != expected_recipe:
            raise SchemaError(f"{label} output uncertainty does not match the actual recipe fingerprint")
    if source_uncertainty not in candidate:
        raise SchemaError("Uncertainty sidecar lacks the declared sigma variable")
    candidate = _normalize_station(candidate, source_uncertainty)
    field = ds[variable]
    if "time" in field.dims and "time" in candidate[source_uncertainty].dims:
        times, available = _time_index(ds), _time_index(candidate)
        if not times.isin(available).all():
            raise SchemaError("Uncertainty does not cover every output timestamp")
        candidate = candidate.sel(time=ds["time"])
    sigma = candidate[source_uncertainty]
    _same_support(ds, field, candidate, sigma, sidecar=True)
    if sigma.attrs.get("uncertainty_kind") != "standard_deviation":
        raise SchemaError("Output uncertainty must declare uncertainty_kind=standard_deviation")
    provenance = candidate.attrs.get("ecodata_resource_provenance")
    if (recipe_label or producer in {_QA,_IDW,JOINT_RF,DETAIL,QP,RASTER_ORDINARY,METPY_NATURAL}) and provenance != "independent_calibration":
        raise SchemaError("This output needs separately calibrated total error from earlier same-recipe evaluations")
    if provenance == "independent_calibration":
        if producer == JOINT_RF:
            identity=candidate.attrs.get("calibration_reference_source_id")
            if (not isinstance(identity,str) or identity.strip().casefold() in {"","none","nan","unknown",*joint_contributors}
                    or candidate.attrs.get("calibration_reference_role")!="measured"):
                raise SchemaError("Joint station forest needs a separately identified earlier measured error reference, not an original fit contributor")
        if producer == RASTER_ORDINARY:
            ordinary_external(candidate,sigma,peer_origins)
        if producer == METPY_NATURAL:
            metpy_external(candidate,sigma,peer_origins,metpy_fitter)
        if producer == QP:
            aliases={str(x).strip().casefold() for x in {*qp_contributors,*peer_origins}}
            reference=str(candidate.attrs.get("calibration_reference_source_id") or "").strip().casefold()
            archive=str(candidate.attrs.get("source_id") or "").strip().casefold()
            if (reference in aliases|{"","none","nan","unknown"} or archive in aliases|{"","none","nan","unknown",reference}
                    or candidate.attrs.get("calibration_reference_role")!="measured"):
                raise SchemaError("Spherical QP needs a separately identified earlier measured error reference, not a fit contributor or peer")
        if native_contributors and producer in {CALIBRATED_PRIMARY,CALIBRATED_MONTHLY,ORIGINAL_GRID}:
            check_calibration_identity(candidate,{str(x).strip().casefold()
                                                  for x in {*native_contributors,*peer_origins}})
        ends = candidate.attrs.get("calibration_end")
        if not isinstance(ends, str) or not ends.strip():
            raise SchemaError("Independent uncertainty requires a calibration cutoff")
        starts = [] if app_start is None else [_utc(app_start)]
        if "time" in field.coords:
            bounds_name = field.time.attrs.get("bounds", "time_bounds")
            first_label = ds.time.values if ds.time.ndim == 0 else ds.time.values[0]
            earliest = ds[bounds_name].values.reshape(-1).min() if bounds_name in ds else first_label
            starts.append(_utc(earliest))
        if not starts or _utc(ends) >= min(starts):
            raise SchemaError("Independent calibration must precede the original application interval")
    elif provenance == "propagated":
        if not str(candidate.attrs.get("uncertainty_method", "")).strip():
            raise SchemaError("Propagated uncertainty needs a declared method")
    else:
        raise SchemaError("Output uncertainty needs independent calibration or declared propagation")
    if not sigma.attrs.get("units"):
        raise SchemaError("Output uncertainty must declare its units")
    receipt = {"provenance": provenance, "source_id": ds.attrs["source_id"], "algorithm": producer,
               "resource_id": str(candidate.attrs.get("source_id", ""))}
    if producer == DETAIL:
        receipt.update(detail_calibration(candidate,sigma,detail_proof or {},peer_origins))
    if producer in _RECIPE_SCOPED:
        receipt["uncertainty_recipe_fingerprint"] = expected_recipe
    return sigma, receipt


def _matching_declaration(candidate, source_id, variable, producer):
    return (source_id and candidate.attrs.get("ecodata_resource_role") == "output_uncertainty"
            and candidate.attrs.get("ecodata_resource_for") == source_id
            and candidate.attrs.get("ecodata_resource_variable") == variable
            and candidate.attrs.get("uncertainty_for_algorithm") == producer)


def _producer(source, declared):
    # Exact selection changes no value/support at an existing label; it may
    # consume a previously validated wider sidecar without re-estimating sigma.
    history = (record.method for record in reversed(source.history) if
               record.method != _FALLBACK or record.parameters.get("filled"))
    for name in (declared, *history):
        if name and name not in _SAFE_SELECTION:
            return name
    return "raw"


def _convert(field, unit, *, deviations=False):
    source = field.attrs.get("units")
    engine = UnitEngine()
    engine.parse(source)
    if source == unit:
        return field
    if not deviations:
        return engine.convert(field, unit)
    scale, _ = engine.affine(source, unit)
    return (field * abs(scale)).assign_attrs({**field.attrs, "units": unit})


def _has_gp_output(source):
    return (source.dataset.attrs.get("algorithm_id") == _GP
            or any(record.method == _GP for record in source.history))


def _has_quality_output(source):
    return (source.dataset.attrs.get("fusion_method") == _QA
            or any(record.method == _QA for record in source.history))


def _has_idw_output(source):
    return (source.dataset.attrs.get("fusion_method") == "IDW"
            or any(record.method == _IDW for record in source.history))


def _has_actual_grid_recovery(source):
    """Source sigma is not calibrated at a newly estimated native cell."""
    return any(
        (record.method in {"reconstruction.grid_gap_nearest", "reconstruction.grid_gap_linear",
                           "reconstruction.grid_gap_cubic"} and record.parameters.get("grid_gap_recovered_cells",0) > 0)
        or (record.method == "reconstruction.prior_grid_forest"
            and record.parameters.get("forest_recovered_cells",0) > 0)
        for record in source.history)


def _reject_duplicate_native_model_sigma_sources(context, variable, uncertainty):
    """Narrow safety check even on the non-sidecar path for raw UTC model cubes."""
    from ecodata.algorithms.raster_reconstruction_task import _utc_declared

    seen = set()
    for source in context.sources:
        ds = source.dataset
        model_id = ds.attrs.get("source_id")
        field = ds.get(variable)
        sigma = ds.get(uncertainty)
        if (source.history or not isinstance(model_id, str) or not model_id.strip()
                or ds.attrs.get("source_role") not in {"model", "model_estimate", "simulation", "forecast"}
                or field is None or field.dims != ("time", "lat", "lon")
                or sigma is None or sigma.dims != field.dims
                or sigma.attrs.get("uncertainty_kind") != "standard_deviation"
                or sigma.attrs.get("uncertainty_for_variable") != variable
                or not field.attrs.get("units") or sigma.attrs.get("units") != field.attrs["units"]
                or "time" not in field.coords or field.time.dtype.kind != "M"
                or not _utc_declared(ds, field)):
            continue
        identity = model_id.strip().casefold()
        if identity in seen:
            raise SchemaError("The same source cannot be counted twice as independent evidence")
        seen.add(identity)


def prepared_workflow_sources(context):
    """Return (sources, receipts) only for the strict workflow/station path."""
    variable = context.variable
    # Station-grid recovery returns a mixed product: original gauge values
    # plus estimates only at missing rows. No variance model authorizes an
    # average that rewrites original measured rows of that product.
    if any(any(str(source.dataset.attrs.get(key, "")) in _PROTECTED_STATION_PRODUCTS
               for key in ("fusion_method", "calibration_signature"))
           or any(record.method in _PROTECTED_STATION_OPERATIONS for record in source.history)
           for source in context.sources):
        raise SchemaError("Station-grid products protect retained observations; weighted fusion requires a separate modeled estimate field")
    for source in context.sources:
        ds=source.dataset
        field=ds.get(variable)
        event=source.history[-1] if source.history else None
        for short,label in (("min","minimum"),("max","maximum")):
            method=f"spatial.xarray_{short}"
            if (field is not None and field.attrs.get("spatial_semantics")==f"cell_{short}"
                    and (ds.attrs.get("algorithm_id")==method or event is not None and event.method==method)
                    and (event is None or event.method!=method
                        or event.parameters.get(f"actual_destination_{label}_bounds_preserved") is not True
                        or any(axis not in field.coords or not field[axis].attrs.get("bounds")
                               or field[axis].attrs["bounds"] not in ds
                               for axis in ("lat","lon")))):
                raise SchemaError(f"Derived cell {label} needs actual complete target-bin bounds and live numerical provenance for inverse variance")
    candidates = context.parameters.get("workflow_uncertainty_candidates", ())
    declarations = context.parameters.get("_workflow_weighted_parent_algorithms", ())
    has_gp = any(_has_gp_output(source) for source in context.sources)
    uncertainty = context.parameters.get("uncertainty_variable", "uncertainty")
    if has_gp and uncertainty == "residual_gp_std":
        raise SchemaError("Conditional residual GP sigma excludes background and parameter errors; supply separately evidenced total output uncertainty")
    has_quality = any(_has_quality_output(source) for source in context.sources)
    ordinary=[source.dataset.attrs.get("centre_estimate_algorithm")==RASTER_ORDINARY
              or any(event.method==RASTER_ORDINARY for event in source.history)
              or (i<len(declarations) and declarations[i]==RASTER_ORDINARY)
              for i,source in enumerate(context.sources)]
    if any(ordinary):
        if uncertainty=="kriging_variance":
            raise SchemaError("Conditional Kriging variance is not total output uncertainty")
        if sum(ordinary)!=1 or len(context.sources)!=2:
            raise SchemaError("Raster Ordinary uncertainty needs one actual estimate and one independent original model")
        j=ordinary.index(True)
        ordinary_lineage(context.sources[j],variable)
        peer=context.sources[1-j]
        pf=peer.dataset.get(variable)
        if (peer.history or pf is None or _metadata(peer.dataset,pf,"source_role") not in ORDINARY_PEER_ROLES
                or ordinary_protected(peer.dataset,pf)):
            raise SchemaError("Raster Ordinary peer needs an independent original modeled field, not held or fitted data")
    metpy=[]
    for i,source in enumerate(context.sources):
        producer=_producer(source,declarations[i] if i<len(declarations) else None)
        archived=producer=="raw" and any(source.dataset.attrs.get(k)==METPY_NATURAL
                                          for k in ("station_interpolation_origin","algorithm_id"))
        metpy.append(producer==METPY_NATURAL or archived)
    fitter=None
    if any(metpy):
        from hashlib import sha256
        from ecodata.algorithms.native_nearest_edk import _identity

        if sum(metpy)!=1 or len(context.sources)!=2:
            raise SchemaError("Weighted MetPy needs one actual Natural Neighbor estimate and one independent original matched model")
        i=metpy.index(True)
        _,receipt=metpy_lineage(context.sources[i],variable)
        fitter=receipt["source_fingerprint"]
        peer=context.sources[1-i]; desc=peer.dataset.get(variable)
        if (peer.history or desc is None or not _identity(peer.dataset) or
                sha256(_identity(peer.dataset).encode()).hexdigest()==fitter or
                _metadata(peer.dataset,desc,"source_role") not in ORDINARY_PEER_ROLES or ordinary_protected(peer.dataset,desc)):
            raise SchemaError("Weighted MetPy peer needs an independent modeled estimate, not the original fitter or protected data")
    joint = [next((r for r in reversed(source.history) if r.method==JOINT_RF),None)
             for source in context.sources]
    if any(record is None and source.dataset.attrs.get("algorithm_id")==JOINT_RF
           for source,record in zip(context.sources,joint)):
        raise SchemaError("Joint station forest needs live recipe and measured contributor evidence, not a detached archive")
    has_joint=any(joint)
    qp=[source.history[-1] if source.history and source.history[-1].method.startswith("downscale.") else None
        for source in context.sources]
    looks_qp=[s.dataset.attrs.get("processing_stage")=="constrained_downscaled" or event is not None
              for s,event in zip(context.sources,qp)]
    if any(looks_qp):
        if sum(looks_qp)!=1 or len(context.sources)!=2:
            raise SchemaError("Weighted QP needs one live bounded spherical estimate and one independent model")
        i=looks_qp.index(True)
        origins=qp_contributing(qp[i],context.sources[i],variable)
        peer=context.sources[1-i]
        from ecodata.algorithms.native_nearest_edk import _identity, _protected

        pf=peer.dataset.get(variable)
        if (peer.history or not _identity(peer.dataset) or _identity(peer.dataset) in origins or pf is None
                or peer.dataset.attrs.get("source_role") not in QP_MODELED
                or pf.attrs.get("source_role",peer.dataset.attrs["source_role"]) not in QP_MODELED
                or _protected(peer.dataset.attrs,pf.attrs)):
            raise SchemaError("Weighted QP peer needs a distinct original modeled estimate on the same support, not a held or reused contributor")
    else:
        origins=()
    native=[(ids,ORIGINAL_GRID) if (ids:=point_grid_lineage(source,variable)) else calibrated_lineage(source)
            for source in context.sources]
    if any(method for _,method in native):
        live=[i for i,(_,method) in enumerate(native) if method]
        if len(native)!=2 or len(live)!=1:
            raise SchemaError("Native calibrated weighting needs exactly one actual derived output and one distinct original model")
        i,=live
        calibrated_peer(context.sources[1-i],variable,set(native[i][0]))
    detail=[next((r for r in reversed(source.history) if r.method==DETAIL),None)
            for source in context.sources]
    if any(record is None and source.dataset.attrs.get("data_role")=="spatiotemporal_reconstruction"
           for source,record in zip(context.sources,detail)):
        raise SchemaError("Detail total error needs a live actual recipe and contributors, not a detached archive")
    has_detail=any(detail)
    peer_origins={str(source.dataset.attrs.get("source_id") or "").strip().casefold() for source in context.sources}
    for i,record in enumerate(detail):
        if record is None:
            continue
        raw_peers={str(source.dataset.attrs.get("source_id") or "").strip().casefold()
                   for j,source in enumerate(context.sources) if j!=i}
        if raw_peers.intersection(record.parameters.get(DETAIL_CONTRIBUTORS,())):
            raise SchemaError("A Detail contributor cannot be counted twice as independent evidence")
    from ecodata.algorithms.exact_raster_uncertainty import live_exact_sigma

    from ecodata.algorithms.visible_total_sigma import bridge_sigma_lineage

    exact_native = [live_exact_sigma(source,variable,uncertainty) for source in context.sources]
    visible_origins = [bridge_sigma_lineage(source) for source in context.sources]
    if has_quality and uncertainty == "fusion_uncertainty":
        raise SchemaError("Weighted QA source spread is not total output uncertainty; use independently calibrated errors")
    scoped = bool(declarations or candidates or has_gp or has_quality or has_joint or has_detail or any(ordinary) or any(metpy)
                  or any(exact_native) or any(visible_origins) or bool(origins) or any(method for _,method in native)
                  or any(_has_idw_output(source) or _has_actual_grid_recovery(source)
                         for source in context.sources)) or any(
        (variable in source.dataset and (_point(source.dataset, source.dataset[variable])
         or _timed_point_estimate(source.dataset, source.dataset[variable])
         or _declares_pressure(source.dataset[variable])))
        or any(record.method in {_ORDINARY3D, _GRID_SAMPLE} or
               (record.method == _FALLBACK and record.parameters.get("filled")) for record in source.history)
        for source in context.sources)
    if not scoped:
        _reject_duplicate_native_model_sigma_sources(context, variable, uncertainty)
        return None
    if len(context.sources) < 2 or (declarations and len(context.sources) != len(declarations)):
        raise SchemaError("Uncertainty fusion needs at least two actual sources")
    if not all(isinstance(candidate, xr.Dataset) for candidate in candidates):
        raise SchemaError("Invalid workflow uncertainty resource")
    first, reference, unit, physical = None, None, None, None
    prepared, receipts, finite_values = [], [], []
    identities = set()
    for index, source in enumerate(context.sources):
        if variable not in source.dataset:
            raise SchemaError("Fusion source is missing its declared value")
        ds = _normalize_station(source.dataset, variable)
        field = ds[variable]
        _check_timed_point_estimate(ds, field)
        if first is None:
            first, reference = ds, field
            unit, physical = field.attrs.get("units"), _metadata(ds, field, "physical_variable")
            if not unit or physical in _UNKNOWN:
                raise SchemaError("Fusion needs explicit units and a physical variable")
        else:
            _same_support(first, reference, ds, field)
        source_id = ds.attrs.get("source_id")
        if source_id in _UNKNOWN:
            raise SchemaError("Fusion needs a declared source identity")
        lineage = {source_id}
        if _has_quality_output(source):
            prior_quality = next((r for r in reversed(source.history) if r.method==_QA),None)
            contributors = prior_quality.parameters.get("uncertainty_contributors") if prior_quality else None
            if (not isinstance(contributors,(list,tuple)) or len(set(contributors))<3 or source_id not in contributors):
                raise SchemaError("Quality-aware recipient needs verified actual model and station contributor identities")
            lineage.update(contributors)
        if _has_idw_output(source):
            origin = next((r for r in reversed(source.history) if r.method==_IDW),None)
            if (origin is None or not origin.parameters.get("verified_observation_epoch")
                    or "time" not in ds.coords or ds.time.ndim != 0 or str(ds.time.values) != origin.parameters["verified_observation_epoch"]
                    or not origin.parameters.get("uncertainty_measured_source_id")):
                raise SchemaError("IDW weighting needs actual verified UTC measured source, support and recipe")
            lineage.add(origin.parameters["uncertainty_measured_source_id"])
        for record in source.history:
            if record.method == _FALLBACK and record.parameters.get("filled"):
                fallback_id = record.parameters.get("contributing_fallback_source_id")
                if not isinstance(fallback_id, str) or not fallback_id.strip():
                    raise SchemaError("Weighted fusion needs the actual contributing fallback source identity")
                lineage.add(fallback_id)
        lineage.update(visible_origins[index])
        if record := joint[index]:
            contributors=record.parameters.get(JOINT_RF_CONTRIBUTORS)
            if (not isinstance(contributors,(tuple,list)) or len(set(contributors))!=3
                    or not all(isinstance(s,str) and s.strip() for s in contributors)
                    or str(source_id).strip().casefold() not in contributors):
                raise SchemaError("Joint station forest needs verified actual independent model, measured fit, and covariate contributors")
            lineage.update(contributors)
        if record := detail[index]:
            members=record.parameters.get(DETAIL_CONTRIBUTORS)
            if (not isinstance(members,(tuple,list)) or len(set(members))!=2
                    or not all(isinstance(s,str) and s.strip() for s in members)
                    or str(source_id).strip().casefold() not in members):
                raise SchemaError("Detail weighting needs the live same-recipe bounded raw fine model and its verified original coarse measurement")
            lineage.update(members)
        if (identities & lineage or (any(visible_origins) or has_joint or has_detail or any(ordinary) or any(metpy)) and
                {str(s).strip().casefold() for s in identities} & {str(s).strip().casefold() for s in lineage}):
            raise SchemaError("The same source cannot be counted twice as independent evidence")
        identities.update(lineage)
        producer = _producer(source, declarations[index] if declarations else None)
        if ordinary[index]:
            producer=RASTER_ORDINARY
        if metpy[index]:
            producer=METPY_NATURAL
        if looks_qp[index]:
            producer=QP
        native_inputs,native_method=native[index]
        if native_method:
            producer=native_method
        if detail[index] and (source.history[-1].method!=DETAIL or producer!=DETAIL):
            raise SchemaError("Detail total error binds only the exact direct live Detail output, not a changed successor or producer alias")
        if visible_origins[index] and producer == "raw":
            producer = "fusion.visible_anchor_residual"
        if producer == "raw" and _has_gp_output(source):
            producer = _GP
        if producer == "raw" and _has_quality_output(source):
            producer = _QA
        if producer == "raw" and _has_idw_output(source):
            producer = _IDW
        # The expected fingerprint comes only from the executed parent's
        # TransformRecord; attributes supplied by the sidecar cannot set it.
        expected_recipe = next((record.parameters.get("uncertainty_recipe_fingerprint")
                                for record in reversed(source.history) if record.method == producer or producer==QP and record.parameters.get(QP_RECEIPT)), None)
        matches, invalid = [], []
        available = list(candidates)
        if uncertainty in ds and _matching_declaration(ds, source_id, variable, producer):
            available.append(ds)
        for candidate in available:
            if not _matching_declaration(candidate, source_id, variable, producer):
                continue
            try:
                matches.append(_eligible_sidecar(candidate, ds, variable, producer, uncertainty,
                                                 context.parameters.get("workflow_application_start"), expected_recipe,
                                                 recipe_label=("Measured point grid" if native_method==ORIGINAL_GRID else
                                                               "Native monthly mean" if native_method==CALIBRATED_MONTHLY else
                                                               "Native fixed primary blend" if native_method==CALIBRATED_PRIMARY else
                                                               "Visible residual transfer" if visible_origins[index] and producer=="fusion.visible_anchor_residual" else None),
                                                 joint_contributors=tuple(joint[index].parameters.get(JOINT_RF_CONTRIBUTORS,())) if joint[index] else (),
                                                 detail_proof=detail[index].parameters if detail[index] else None,
                                                 peer_origins=peer_origins,qp_contributors=origins,native_contributors=native_inputs,
                                                 metpy_fitter=fitter))
            except (SchemaError, ValueError, TypeError, KeyError) as exc:
                invalid.append(str(exc))
        if len(matches) > 1:
            raise SchemaError(f"Ambiguous output uncertainty for source {source_id}: multiple exact matches")
        if matches:
            sigma, receipt = matches[0]
        elif invalid:
            raise SchemaError(f"Invalid output uncertainty for source {source_id}: " + "; ".join(sorted(set(invalid))))
        elif exact_native[index] and producer == "temporal.raster_nearest":
            sigma = ds[uncertainty]
            receipt = {"provenance":"native_source_sigma_exact_unchanged_intervals",
                       "source_id":source_id,"algorithm":producer}
        elif producer == "raw" and uncertainty in ds:
            sigma = ds[uncertainty]
            if sigma.attrs.get("uncertainty_kind", "standard_deviation") != "standard_deviation":
                raise SchemaError("Source uncertainty must be a standard deviation, not variance or another statistic")
            if set(sigma.dims) != set(field.dims):
                raise SchemaError("Raw source uncertainty must match every value axis; no scalar fallback")
            receipt = {"provenance": "native_source_sigma", "source_id": source_id, "algorithm": producer}
        else:
            raise SchemaError(f"Missing evidenced output uncertainty for {producer} / source {source_id}")
        field = _convert(field, unit).assign_attrs(physical_variable=physical)
        sigma = _convert(sigma, unit, deviations=True)
        present = np.isfinite(field)
        if np.any((present & (~np.isfinite(sigma) | (sigma <= 0))).values):
            raise SchemaError(f"Positive finite uncertainty is required for each available value: {source_id}")
        finite_values.append(np.asarray(present.transpose(*reference.dims), dtype=bool))
        assigned = ds.assign({variable: field, uncertainty: sigma.assign_attrs(units=unit,
                             uncertainty_kind="standard_deviation")})
        prepared.append(replace(source, dataset=assigned))
        receipts.append(receipt)
    shared = np.sum(finite_values, axis=0) >= 2
    if any(not np.any(present & shared) for present in finite_values):
        raise SchemaError("Each fusion source needs finite observations on shared physical support")
    return tuple(prepared), receipts
