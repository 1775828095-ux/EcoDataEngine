"""Aligned-series missing fallback and explicitly prior fitted corrections."""
import numpy as np
import pandas as pd
import xarray as xr
from ecodata.algorithms.contracts import AlgorithmSpec,Compatibility,AlgorithmResult
from ecodata.core.schemas import EcoDataBundle, TransformRecord
from ecodata.core.exceptions import SchemaError, SemanticError


def _native_xclim_month(source, variable):
    """Use only the last executed original complete-calendar aggregate."""
    if source.history and source.history[-1].method == "temporal.xclim_statistics":
        field = source.dataset.get(variable)
        if field is not None and field.attrs.get("xclim_monthly_support"):
            return field
    return None


def _check_xclim_fallback_support(sources, variable):
    from .xclim_monthly_support import _one_period_per_selected_month

    for i, source in enumerate(sources):
        verified = _native_xclim_month(source, variable)
        if verified is None:
            continue
        expected = _one_period_per_selected_month(verified)
        statistic = verified.attrs["statistic"]
        for item in (source, sources[1 - i]):
            ds = item.dataset
            field = ds[variable]
            reducer = field.attrs.get("statistic")
            if reducer != statistic:
                raise SchemaError("Complete xclim month fallback requires the same explicitly declared statistical reducer")
            name = ds.time.attrs.get("bounds", "time_bounds")
            if name not in ds or not np.array_equal(ds[name].values, expected):
                raise SchemaError("Complete xclim month fallback needs exactly matching actual calendar month boundaries")
            clocks = {str(attrs[key]).strip().casefold()
                      for attrs in (ds.attrs, field.attrs, ds.time.attrs)
                      for key in ("time_basis", "timezone") if attrs.get(key)}
            if not clocks or not clocks <= {"utc", "etc/utc", "z", "+00:00"}:
                raise SchemaError("Complete xclim month fallback requires a verified UTC clock on both sources")


def _pressure_profile_fallback(datasets, fields):
    """The same horizontal/vertical sampled volume and exact clock, never a broadcast."""
    from .pressure_plane import _pressure_axes, _utc_snapshot, _verified_values

    coordinates=[_pressure_axes(field) for field in fields]
    if not any(level.ndim for family in coordinates for level in family):
        return None
    if any(len(family)!=1 for family in coordinates):
        raise SchemaError("Pressure-profile fallback requires one explicit real pressure axis on both sources")
    axes=[family[0] for family in coordinates]
    left,right=axes
    levels=[_verified_values(level) for level in axes]
    if (left.attrs["units"] != right.attrs["units"] or left.name != right.name
            or not np.array_equal(*levels) or levels[0].size < 2
            or any(field.dims!=(axis.name,"lat","lon") or "z" in field.coords
                   for field,axis in zip(fields,axes))):
        raise SchemaError("Pressure-profile fallback requires the same labelled real pressure levels and pressure units")
    identities=[ds.attrs.get("source_id") for ds in datasets]
    if (any(not isinstance(i,str) or not i.strip() for i in identities)
            or identities[0].strip()==identities[1].strip()):
        raise SchemaError("Pressure-profile fallback needs distinct verified source identities")
    protected={"test","final_test","holdout","validation","independent_validation","acceptance","evaluation"}
    for ds,field in zip(datasets,fields):
        if any(str(meta.get(key,"")).strip().casefold() in protected
               for meta in (ds.attrs,field.attrs) for key in ("split","data_role","source_role")):
            raise SchemaError("Locked scoring fields cannot feed pressure-profile fallback")
        _utc_snapshot(ds,field)
        behavior=str(field.attrs.get("temporal_semantics",ds.attrs.get("temporal_semantics",""))).casefold()
        if (behavior not in {"instantaneous","instant","point_in_time"} or "time_bounds" in ds
                or ds.time.attrs.get("bounds") or ds.time.encoding.get("bounds")):
            raise SchemaError("Pressure-profile fallback requires instantaneous fields without time intervals")
    if datasets[0].time.values != datasets[1].time.values:
        raise SchemaError("Pressure-profile fallback requires the same actual UTC instant on both sources")
    return dict(coordinate=left.name,units=left.attrs["units"],levels=levels[0].tolist(),UTC=str(datasets[0].time.values))


def _verified_paired_fallback(context, arrays):
    """Positional point indexes do not establish physical co-location."""
    if "point" not in arrays[0].dims:
        return None
    datasets=[bundle.dataset for bundle in context.sources]
    for axis in ("lat","lon","x","y","latitude","longitude"):
        coords=[field.coords.get(axis) for field in arrays]
        if any(c is not None and c.dims==("point",) for c in coords):
            if (any(c is None or c.dims!=("point",) or c.dtype.kind not in "iuf"
                    or not np.isfinite(c.values).all() for c in coords)
                    or not np.array_equal(coords[0].values,coords[1].values)):
                raise SchemaError("Fallback requires identical actual coordinates for each paired physical point, not just matching point indexes")
    histories=[item.history for item in context.sources]
    live=[i for i,h in enumerate(histories) if h and h[-1].method=="bridge.grid_to_points"]
    if not live or arrays[0].dims != ("time","point"):
        return None
    from .native_nearest_edk import _identity, _protected, _PROTECTED, _ROLE_LABELS
    from .raster_reconstruction_task import _utc_declared

    identities=[_identity(d) for d in datasets]
    modeled={"model_estimate","forecast","simulation","model"}
    if (not all(identities) or len(set(identities))!=2):
        raise SchemaError("Sampled paired-point fallback requires distinct independent modeled source identities")
    for ds,field in zip(datasets,arrays):
        if (_protected(ds.attrs,field.attrs) or any(
                np.isin(np.char.lower(np.char.strip(ds[k].values.astype(str))),list(_PROTECTED)).any()
                for k in _ROLE_LABELS if k in ds)):
            raise SchemaError("Held or protected evaluation values cannot enter sampled paired-point fallback")
        if (not (origins:={str(meta[k]).strip().casefold() for meta in (ds.attrs,field.attrs)
                          for k in ("source_role","ecodata_resource_provenance") if meta.get(k)})
                or not origins<=modeled):
            raise SchemaError("Sampled paired-point fallback requires separately identified modeled values, not measured targets")
        if (ds.attrs.get("crs")!="EPSG:4326" or any(k not in field.coords or field[k].dims!=("point",) for k in ("lat","lon"))
                or np.max(np.abs(field.lat.values))>90 or np.max(np.abs(field.lon.values))>180
                or field.coords.get("time") is None or field.time.dims!=("time",) or field.time.dtype.kind!="M"
                or field.time.size<2 or np.isnat(field.time.values).any() or not _utc_declared(ds,field)
                or not np.all(np.diff(field.time.values)>np.timedelta64(0,"ns"))
                or len(np.unique(np.column_stack((field.lat.values,field.lon.values)),axis=0))!=field.sizes["point"]):
            raise SchemaError("Sampled paired-point fallback needs documented same actual time and one-to-one physical WGS84 coordinates")
    return dict(verified_paired_modeled_fallback=True,paired_source_identities=identities,
                sampled_parent_indexes=live,paired_sites=arrays[0].sizes["point"])


def _verified_ratio_observed_backup(context):
    """Protect a genuinely calibrated point estimate and identify newly measured gaps."""
    i=context.parameters.get('primary_index')
    if type(i) is not int or i not in (0,1) or len(context.sources)!=2:
        return None
    source,backup=context.sources[i],context.sources[1-i]
    h=source.history
    from .station_affine_measured_fallback import RECEIPT as EARLIER_AFFINE

    scoped_affine=(h[-1].parameters.get(EARLIER_AFFINE) if h and h[-1].method=="bias.prior_series_affine" else None)
    if (not h or h[-1].method!='bias.prior_series_ratio') and not scoped_affine:
        field=source.dataset.get(context.variable)
        if (field is not None and field.attrs.get(EARLIER_AFFINE)):
            raise SchemaError("Measured fallback requires the actual scoped live affine before the independent backup, not a reopened forecast")
        return None
    from .calendar_site_fallback import verified_calendar_fallback
    from .native_modeled_fallback import checked_modeled_fallback
    if verified_calendar_fallback(context,i) or checked_modeled_fallback(context,i):
        return None  # Verified modeled donors retain their existing distinct provenance.
    from .native_nearest_edk import _identity, _protected, _PROTECTED, _ROLE_LABELS
    from .station_series import _same_station, _station_location, station_target_from_dataset
    from .station_grid_fusion import check_daily_station_parent, canonical_daily_bounds, declared_utc_day, _daily

    v=context.variable
    in_model, raw=source.dataset,backup.dataset
    a=in_model[v]
    if a.dims!=('time','lat','lon') or a.shape[1:]!=(1,1) or a.attrs.get('spatial_semantics')!='point':
        return None  # not this exact native station route
    if any(_protected(ds.attrs,ds[v].attrs) or any(np.isin(
            np.char.lower(np.char.strip(ds[key].values.astype(str))),list(_PROTECTED)).any()
            for key in _ROLE_LABELS if key in ds) for ds in (in_model,raw)):
        raise SchemaError('Held or protected station values cannot be used as fallback inputs')
    modeled={'model','model_estimate','forecast','simulation'}
    _daily(in_model,v)
    declared_utc_day(in_model,v)
    initial=_station_location(in_model,v)
    expected="prior_series_affine" if scoped_affine else "prior_series_ratio"
    if (in_model.attrs.get('calibration_signature')!=expected
            or (scoped_affine and (scoped_affine.get("actual_original_model")!=_identity(in_model)
                or scoped_affine.get("independent_current_gauge")!=_identity(raw)))
            or h[-1].parameters.get('reference_used') is not False
            or h[-1].parameters.get('prior_entity')!=initial['entity_id']
            or h[-1].parameters.get('prior_source_id')!=in_model.attrs.get('source_id')
            or h[-1].parameters.get('prior_unit')!=a.attrs.get('units')
            or in_model.attrs.get('source_role') not in modeled
            or a.attrs.get('source_role',in_model.attrs['source_role']) not in modeled or not _identity(in_model)):
        raise SchemaError('Station ratio fallback needs the actual independently fitted native forecast source and station')
    if (backup.history or not _identity(raw) or _identity(raw)==_identity(in_model)):
        raise SchemaError('Station ratio fallback needs a distinct independent original measured source')
    measured=check_daily_station_parent(raw,v)
    _same_station(initial,station_target_from_dataset(measured,v))
    historic=canonical_daily_bounds(in_model)
    if (not np.array_equal(historic.time_bounds,measured.time_bounds)
            or not a.attrs.get('physical_definition')
            or a.attrs['physical_definition']!=measured[v].attrs.get('physical_definition')):
        raise SchemaError('Station ratio fallback requires identical original UTC intervals and physical definition')
    if v+'__fallback_observed' in in_model:
        raise SchemaError('Do not overwrite existing independently measured fallback provenance')
    return _identity(measured), bool(scoped_affine)


def _raw_daily_observation_fallback(primary, support, variable, replaced):
    """Only certify a bounded paired original measured station route, never a model estimate."""
    from .station_series import _intervals, _regular_times, _same_station, _station_location

    if primary.history or support.history:
        return None
    identities = []
    clocks = []
    bounds = []
    for bundle in (primary, support):
        dataset = bundle.dataset
        field = dataset[variable]
        if (field.dims != ("time", "lat", "lon") or field.shape[1:] != (1, 1)
                or not 2 <= field.sizes["time"] <= 400
                or field.attrs.get("spatial_semantics") != "point"
                or field.attrs.get("physical_variable") != "precipitation_amount"
                or field.attrs.get("temporal_semantics") not in {
                    "mm/day": {"rate", "interval_mean", "accumulation"},
                    "mm": {"interval_total"},
                }.get(field.attrs.get("units"), set())
                or not field.attrs.get("physical_definition")
                or field.attrs.get("recovery_mask")
                or ("split" in dataset and not np.isin(dataset["split"].values.astype(str),
                                                       ["application", "development", "train", "training"]).all())
                or any(dataset.attrs.get(key) for key in
                       ("calibration_signature", "bias_adjustment_applied", "fusion_method"))):
            return None
        if np.isinf(field.values).any() or np.any(field.values[np.isfinite(field.values)] < 0):
            return None
        station = _station_location(dataset, variable, measured=True)
        times = _regular_times(dataset, field, np.timedelta64(1, "D"))
        _, intervals, position = _intervals(dataset, times, np.timedelta64(1, "D"), required=True)
        if position != 0 or not np.array_equal(times, times.astype("datetime64[D]")):
            return None
        identities.append(station)
        bounds.append(intervals.values)
        clocks.append(times)
    try:
        _same_station(*identities)
    except SchemaError:
        return None
    sources = [item["source_id"].strip() for item in identities]
    if (not all(sources) or sources[0] == sources[1]
            or not np.array_equal(*clocks) or not np.array_equal(*bounds)
            or primary.dataset[variable].attrs["physical_definition"] != support.dataset[variable].attrs["physical_definition"]):
        return None
    return dict(primary_source_id=sources[0], fallback_source_id=sources[1],
                station_id=identities[0]["entity_id"], time_basis="UTC",
                fallback_added_new_values=bool(replaced.any()),
                replaced_utc_days=[str(pd.Timestamp(day).date()) for day in clocks[0][replaced.values[:,0,0]]],
                supplying_roles=["independent_primary_measurements", "independent_fallback_measurements"])


class SeriesMissingFallback:
    spec=AlgorithmSpec('fusion.series_missing_fallback','Preserve primary observations and fill missing from support','1',
        'multi_source_fusion','available',('aligned_series',),('continuous','categorical'),
        input_contract=dict(source_arity=2,requires_parameters=['primary_index']),
        capabilities=('missing_fallback','retained_observation_protection'),backend='xarray where; no new interpolation kernel')
    def parameter_proposals(self,context,rng):
        return [dict(primary_index=i) for i in range(2)] if len(context.sources)==2 else []
    def compatibility(self,context):
        from .station_fallback import SCOPE, check_pair

        if SCOPE in context.parameters:
            from .station_series import _ERRORS

            try:
                primary, support = check_pair(context)
                array = primary[context.variable]
                if bool(array.isnull().any()) and not bool((array.isnull() & support[context.variable].notnull()).any()):
                    raise ValueError('The independent measured source has no valid value for an actual remaining gap')
            except _ERRORS as error:
                return Compatibility(False, (str(error),))
        if len(context.sources)!=2 or context.parameters.get('primary_index') not in (0,1):
            return Compatibility(False,('Two sources and an explicit primary index required',))
        try:
            from ecodata.fusion.weighted import aligned_fields

            arrays = aligned_fields(context.sources, context.variable)
            datasets = [s.dataset for s in context.sources]
            _pressure_profile_fallback(datasets, arrays)
            _verified_paired_fallback(context,arrays)
            for name in ('units','physical_variable','spatial_semantics','temporal_semantics'):
                values=[a.attrs.get(name) for a in arrays]
                if None in values or len(set(values))!=1:raise ValueError('Unknown or unequal '+name)
            # xr.align checks indexed labels only. Broadcast, different scalar
            # station positions and different sampling intervals are not valid
            # substitutes for a missing value on a known support.
            for axis in ("lat", "lon", "x", "y"):
                left, right = (f.coords.get(axis) for f in arrays)
                if any(a is not None and a.ndim == 0 for a in (left, right)) and (
                        left is None or right is None or left.ndim or right.ndim
                        or not np.array_equal(left.values, right.values)):
                    raise ValueError("Fallback requires the same actual scalar coordinates: " + axis)
            times = [f.coords.get("time") for f in arrays]
            if any(t is not None and t.ndim > 0 for t in times):
                bounds = []
                for d, t in zip(datasets, times):
                    key = (t.attrs.get("bounds") if t is not None else None) or (
                        "time_bounds" if "time_bounds" in d else None)
                    if key and (key not in d or t is None or d[key].shape != (t.size, 2)
                                or bool(d[key].isnull().any())):
                        raise ValueError("Fallback requires the same declared time interval with actual valid bounds")
                    bounds.append(d[key].values if key else None)
                left, right = bounds
                if (left is None) != (right is None) or (left is not None and (
                        not np.array_equal(left, right) or not np.all(left[:,0] < left[:,1]))):
                    raise ValueError("Fallback requires the same declared time interval")
            from .categorical_fallback import check_categorical_fallback

            check_categorical_fallback(context, arrays)
            _check_xclim_fallback_support(context.sources, context.variable)
            from .calendar_site_fallback import verified_calendar_fallback

            index=context.parameters["primary_index"]
            verified_calendar_fallback(context,index)
            from .native_modeled_fallback import checked_modeled_fallback

            checked_modeled_fallback(context,index)
            _verified_ratio_observed_backup(context)
            from .modeled_spatial_fallback import checked as checked_spatial_fill

            checked_spatial_fill(context)
            from .station_snapshot_fallback import checked as checked_station_snapshot

            checked_station_snapshot(context)
        except (KeyError,ValueError,SchemaError,SemanticError) as exc:return Compatibility(False,(str(exc),))
        return Compatibility(True,())
    def no_operation(self, context):
        from .station_fallback import SCOPE
        from .station_snapshot_fallback import checked as checked_station_snapshot

        if len(context.sources)==2 and (i:=context.parameters.get("primary_index")) in (0,1):
            if (np.isfinite(context.sources[i].dataset[context.variable]).all() and self.compatibility(context).eligible
                    and checked_station_snapshot(context)):
                return dict(status="SKIPPED_NO_NEW_INFORMATION",reason="Verified primary snapshot already has all actual values",
                            preserved_source_index=i,executed=False)
        if SCOPE in context.parameters and self.compatibility(context).eligible:
            i = context.parameters['primary_index']
            a = context.sources[i].dataset[context.variable]
            if bool(np.isfinite(a).all()):
                return dict(status='SKIPPED_NO_NEW_INFORMATION',
                            reason='Verified station-grid result has no remaining gaps; retain the actual upstream product',
                            preserved_source_index=i, executed=False, retained_values=int(a.size))
        if len(context.sources) == 2 and (i := context.parameters.get("primary_index")) in (0, 1):
            a = _native_xclim_month(context.sources[i], context.variable)
            if a is not None and bool(np.isfinite(a).all()) and self.compatibility(context).eligible:
                return dict(status="SKIPPED_NO_NEW_INFORMATION",
                            reason="完整日值已汇总为有效月份，没有可补缺口；保留实际 xclim 主产物",
                            preserved_source_index=i, executed=False, retained_values=int(a.size))
        if len(context.sources)==2 and (i:=context.parameters.get("primary_index")) in (0,1):
            from .calendar_site_fallback import CALENDAR, verified_calendar_fallback

            from .native_modeled_fallback import DONORS,ORDINARY3D,checked_modeled_fallback
            from .modeled_spatial_fallback import BOUND as SPATIAL_FILL, checked as checked_spatial_fill

            primary_history=context.sources[i].history
            finite_primary=np.isfinite(context.sources[i].dataset[context.variable]).all()
            if (primary_history and primary_history[-1].method==ORDINARY3D and finite_primary
                    and self.compatibility(context).eligible and checked_modeled_fallback(context,1-i)):
                return dict(status="SKIPPED_NO_NEW_INFORMATION",preserved_source_index=i,executed=False,
                            reason="Live Ordinary3D already has every original target height/cell at the matched UTC",
                            retained_values=context.sources[i].dataset[context.variable].size)
            donor_history=context.sources[1-i].history
            if (SPATIAL_FILL in context.parameters and "_workflow_calendar_window" not in context.parameters
                    and np.isfinite(context.sources[i].dataset[context.variable]).all()
                    and self.compatibility(context).eligible and checked_spatial_fill(context)):
                return dict(status="SKIPPED_NO_NEW_INFORMATION",preserved_source_index=i,executed=False,
                            reason="The independently modeled primary already has every original cell; no gaps to fill")
            if ("_workflow_calendar_window" not in context.parameters
                    and np.isfinite(context.sources[i].dataset[context.variable]).all()
                    and self.compatibility(context).eligible and _verified_ratio_observed_backup(context)):
                return dict(status="SKIPPED_NO_NEW_INFORMATION",preserved_source_index=i,executed=False,
                            reason="The actual calibrated point series has no gaps for an independent measured source")
            if (donor_history and donor_history[-1].method in DONORS and self.compatibility(context).eligible
                    and checked_modeled_fallback(context,i) and np.isfinite(context.sources[i].dataset[context.variable]).all()):
                return dict(status="SKIPPED_NO_NEW_INFORMATION",preserved_source_index=i,executed=False,
                            reason="Verified modeled primary has no native missing values; modeled fallback adds nothing")
            if (donor_history and donor_history[-1].method==CALENDAR
                    and self.compatibility(context).eligible and verified_calendar_fallback(context,i)):
                a=context.sources[i].dataset[context.variable]
                if np.isfinite(a).all():
                    return dict(status="SKIPPED_NO_NEW_INFORMATION",preserved_source_index=i,executed=False,
                                reason="Verified modeled primary already holds each native UTC day; calendar fallback adds no values")
        return None

    def run(self,context):
        check=self.compatibility(context)
        if not check.eligible:raise ValueError(str(check.reasons))
        from .station_fallback import SCOPE, apply_measured_fallback, check_pair

        if SCOPE in context.parameters:
            output, report = apply_measured_fallback(context, *check_pair(context))
            replaced = output[report["new_observed_fallback_mask"]].astype(bool)
            return self._result(context, output, report, replaced)
        i=context.parameters['primary_index'];variable=context.variable
        source=context.sources[i].dataset;support=context.sources[1-i].dataset
        output=source.copy(deep=True);a=source[variable];b=support[variable]
        output[variable]=xr.where(np.isfinite(a),a,b)
        output[variable].attrs=dict(a.attrs)
        replaced = ~np.isfinite(a) & np.isfinite(b)
        report = dict(primary_index=i, filled=int(replaced.sum()), retained_values_unchanged=True)
        from .station_snapshot_fallback import MASK as SNAP_MASK, checked as checked_station_snapshot

        if snapshot:=checked_station_snapshot(context):
            output[SNAP_MASK]=replaced.astype("uint8").assign_attrs(
                units="1",long_name="Native modeled gaps estimated by live same-UTC station prediction")
            output[variable].attrs["modeled_fallback_mask"]=SNAP_MASK
            for attrs in (output.attrs,output[variable].attrs):
                attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
            report.update(snapshot)
        from .modeled_spatial_fallback import MASK as SPATIAL_FILL_MASK, checked as checked_spatial_fill

        if spatial:=checked_spatial_fill(context):
            output[SPATIAL_FILL_MASK]=replaced.astype("uint8").assign_attrs(
                units="1",long_name="Original model gaps filled by the actual independent modeled spatial donor")
            origin=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
            output.attrs.update(origin)
            output[variable].attrs.update(origin,modeled_fallback_mask=SPATIAL_FILL_MASK)
            if spatial["verified_modeled_spatial_donor"]=="fusion.visible_anchor_residual":
                from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

                output.attrs.update(areal_support_status=UNVERIFIED_CENTRE_SUPPORT)
                output[variable].attrs.update(areal_support_status=UNVERIFIED_CENTRE_SUPPORT)
            report.update(spatial)
        if backup:=_verified_ratio_observed_backup(context):
            ratio_peer,affine_backup=backup
        if backup and (report["filled"] or not affine_backup):
            name=variable+"__fallback_observed"
            output[name]=replaced.astype("uint8").assign_attrs(
                units="1",long_name="Actual gaps filled only using independent original measured station observations",source_id=ratio_peer)
            origin=dict(source_role="mixed_observation_and_model_estimate",ecodata_resource_provenance="mixed_observation_and_model_estimate")
            output.attrs.update(origin)
            output[variable].attrs.update(origin,independent_observation_fallback_mask=name)
            proof_name=("verified_prior_affine_independent_measured_backup" if affine_backup
                        else "verified_prior_ratio_independent_measured_backup")
            report.update({proof_name:True},independent_measured_source_id=ratio_peer,
                          new_observed_fallback_mask=name)
        if paired:=_verified_paired_fallback(context,[s.dataset[variable] for s in context.sources]):
            model=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",spatial_semantics="point_estimate")
            output.attrs.update(model)
            output[variable].attrs.update(model)
            report.update(paired)
        from .calendar_site_fallback import verified_calendar_fallback

        if (calendar:=verified_calendar_fallback(context,i)) is not None:
            donor=output[variable]
            if "modeled_calendar_fallback" in output or "modeled_calendar_estimated_day" in output:
                raise SchemaError("Ambiguous existing modeled-calendar fallback provenance")
            estimated=replaced & support[variable+"__recovered"].astype(bool)
            output["modeled_calendar_fallback"] = replaced.astype("uint8")
            output["modeled_calendar_estimated_day"] = estimated.astype("uint8")
            donor.attrs["modeled_calendar_fallback_mask"]="modeled_calendar_fallback"
            donor.attrs["modeled_calendar_estimated_day_mask"]="modeled_calendar_estimated_day"
            report["verified_modeled_calendar_fallback"] = dict(calendar,
                actual_calendar_filled_utc_days=[str(pd.Timestamp(day).date()) for day in
                       output.time.values[estimated.values[:,0,0]]])
        from .native_modeled_fallback import MASK,checked_modeled_fallback

        if (native:=checked_modeled_fallback(context,i)) is not None:
            if MASK in output:
                raise SchemaError("Existing modeled fallback mask cannot be overwritten")
            output[MASK]=replaced.astype("uint8").assign_attrs(
                units="1",long_name="true missing modeled values filled by independent checked model donor, not observations")
            model=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
            output.attrs.update(model)
            output[variable].attrs.update(model,modeled_fallback_mask=MASK)
            report.update(native,modeled_fallback_mask=MASK)
        from .station_rf_fallback_background import PROOF,original_native_surface_receipt

        if original:=original_native_surface_receipt(context,output,replaced,i):
            report[PROOF]=original
        pressure=_pressure_profile_fallback((source,support),(a,b))
        if a.dims == ("time", "lat", "lon") and a.shape[1:] == (1,1):
            try:
                daily_proof = _raw_daily_observation_fallback(context.sources[i],context.sources[1-i],variable,replaced)
            except (SchemaError, KeyError, ValueError, TypeError):
                daily_proof = None  # A generic fallback need not be a verified daily station product.
            if daily_proof is not None:
                report["verified_daily_observation_fallback"] = daily_proof
        if pressure is not None:
            report.update(verified_pressure_profile=pressure,vertical_interpolation=False)
        return self._result(context, output, report, replaced)

    def _result(self, context, output, report, replaced):
        variable = context.variable
        i = report["primary_index"]
        primary, support = context.sources[i], context.sources[1-i]
        history = primary.history
        if report["filled"]:
            history += support.history
            # Store contributor identity in an executed TransformRecord, not
            # just a caller-controlled attribute on the delivered field.
            report["contributing_fallback_source_id"] = support.dataset.attrs.get("source_id")
            from .fallback_quantile_prior import FILL_COUNT, _DONOR_ID

            # Carry actual mixed-stream lineage through export/readback.
            for attrs in (output.attrs,output[variable].attrs):
                attrs[FILL_COUNT] = report["filled"]
                if report["contributing_fallback_source_id"]:
                    attrs[_DONOR_ID] = report["contributing_fallback_source_id"]
            name = context.parameters.get("uncertainty_variable", "uncertainty")
            sigma = primary.dataset.get(name) if name != variable else None
            if (sigma is not None and set(sigma.dims) == set(output[variable].dims)
                    and sigma.dtype.kind in "fiu" and sigma.attrs.get("uncertainty_kind") == "standard_deviation"
                    and sigma.attrs.get("uncertainty_for_variable", variable) == variable):
                output[name] = sigma.where(~replaced).assign_attrs({**sigma.attrs,
                    "uncertainty_scope": "inherited at unchanged values; not the fallback output uncertainty"})
                report["stale_replaced_sigma_cleared"] = int((replaced & sigma.notnull()).sum())
        record = TransformRecord(self.spec.id, report,
            primary.dataset[variable].size + support.dataset[variable].size, output[variable].size)
        return AlgorithmResult(EcoDataBundle(output, history + (record,)), self.spec.id, report)


def singleton_raster_projection(context):
    '''Preserve the one real interpolation epoch when the next operation requires a named axis.'''
    from dataclasses import replace
    from .unchanged_time_support import _matches_time_coordinate

    if len(context.sources) != 1 or context.model_constraints.get("nonnegative") is not True:
        return context
    bundle = context.sources[0]
    ds = bundle.dataset
    field = ds.get(context.variable)
    if field is None or field.dims != ("lat","lon") or "time" not in field.coords:
        return context
    time = field.time
    if time.dims or time.dtype.kind != "M" or np.isnat(time.values):
        return context
    clocks = {str(group[key]).strip().casefold() for group in (ds.attrs,field.attrs,time.attrs)
              for key in ("timezone","time_basis") if group.get(key)}
    if not clocks or not clocks <= {"utc","etc/utc","z","+00:00"}:
        return context
    name = time.attrs.get("bounds") or time.encoding.get("bounds")
    if not name or name not in ds or not _matches_time_coordinate(time, ds[name]):
        return context
    # Promote exactly the actual coordinate, field, and its interval. Do not
    # replicate a snapshot or put unrelated spatial bounds onto the time axis.
    axis = xr.DataArray(np.atleast_1d(time.values),dims=("time",),attrs=dict(time.attrs))
    axis.encoding = dict(time.encoding)
    out = ds.drop_vars([context.variable, name, "time"]).assign_coords(time=axis)
    out[context.variable] = field.expand_dims("time")
    out[name] = ds[name].expand_dims("time")
    return replace(context,sources=(replace(bundle,dataset=out),))


class SeriesNonnegative:
    spec=AlgorithmSpec('constraint.series_nonnegative','Explicit nonnegative series projection','1',
        'raster_constraint','available',('time_series',),('continuous',),
        input_contract=dict(source_arity=1,parameter_domains={}),backend='Existing NumPy nonnegative projection on named time axes')
    def no_operation(self, context):
        from .raster_reconstruction_task import _utc_declared

        if len(context.sources)!=1 or context.model_constraints.get("nonnegative") is not True:
            return None
        bundle=context.sources[0]
        ds=bundle.dataset
        field=ds.get(context.variable)
        event=bundle.history[-1] if bundle.history else None
        if event and event.method == "reconstruction.daily_month_mean":
            from .verified_daily_recovery_output import verified_daily_recovery_output

            try:
                lawful = verified_daily_recovery_output(context,event.method)
            except (ValueError,TypeError,KeyError,SchemaError):
                lawful = None
            if lawful is not None:
                return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                            reason="The actual earlier-calendar modeled rain recovery is already nonnegative",
                            reason_code="VERIFIED_CALENDAR_DAY_RAIN_ALREADY_NONNEGATIVE",clipped_values=0,
                            recovery_mask_preserved=True,retained_values=field.size)
        if (event is None or event.method!="spatial.xarray_fractions" or field is None
                or field.dims!=("category","time","lat","lon") or not field.size
                or field.attrs.get("units")!="1" or field.attrs.get("spatial_semantics")!="category_fraction"
                or field.time.dtype.kind!="M" or not _utc_declared(ds,field)
                or np.isnat(field.time.values).any() or not np.all(field.time.values[1:]>field.time.values[:-1])
                or not np.isfinite(field).all() or bool(((field<0.) | (field>1.)).any())
                or not np.allclose(field.sum("category"),1.,rtol=0,atol=1e-9)):
            return None
        return dict(status="SKIPPED_NO_NEW_INFORMATION",reason_code="VERIFIED_CATEGORY_FRACTIONS_ALREADY_NONNEGATIVE",
                    reason="The actual time-labelled category fractions are already nonnegative and sum to one",
                    preserved_source_index=0,executed=False,clipped_values=0,retained_values=int(field.size))

    def already_nonnegative_qp(self, context):
        """Only the executor may use this for an actually executed direct QP parent."""
        from .raster_reconstruction_task import _utc_declared

        if len(context.sources) != 1 or context.model_constraints.get("nonnegative") is not True:
            return None
        bundle = context.sources[0]
        ds = bundle.dataset
        f = ds.get(context.variable)
        last = bundle.history[-1] if bundle.history else None
        if (f is None or f.dims != ("time", "lat", "lon") or f.dtype.kind not in "fiu" or not f.size
                or last is None or not last.method.startswith("downscale.")
                or ds.attrs.get("processing_stage") != "constrained_downscaled"
                or "time" not in f.coords or f.time.dtype.kind != "M"
                or not _utc_declared(ds, f)):
            return None
        times = f.time.values
        if (np.isnat(times).any() or not (times[1:] > times[:-1]).all()
                or not np.isfinite(f.values).all() or bool(np.any(f.values < 0))):
            return None
        return dict(status="SKIPPED_NO_NEW_INFORMATION",
                    reason="已核验 QP 实际输出全部非负，没有需要截为零的值，保留原结果",
                    reason_code="FINITE_TIMED_QP_ALREADY_NONNEGATIVE", clipped_values=0,
                    preserved_source_index=0, executed=False, retained_values=f.size)

    def compatibility(self,context):
        field = context.sources[0].dataset.get(context.variable) if len(context.sources) == 1 else None
        if (context.semantic_type == "categorical"
                or field is not None and (field.attrs.get("data_kind") == "categorical"
                         or field.attrs.get("spatial_semantics") in {"cell_category", "category", "categorical"})):
            return Compatibility(False, ("Nominal category codes are not physical values for nonnegative projection",))
        authorized = context.model_constraints.get("nonnegative")
        if authorized is None and field is not None:
            from .station_grid_workflow import is_scoped_station_grid_projection

            if is_scoped_station_grid_projection(context):
                authorized = True
        if authorized is None and field is not None:
            source = context.sources[0].dataset
            # This is a quantity contract, not an inference from names, observed
            # minima or model-generated recommendations. A measured gauge is
            # never automatically relabelled or "repaired" by clipping.
            from .prior_graph_replay import _bounds, _unit_has_zero_origin
            from .resource_preparation import _entity
            from ecodata.core.exceptions import EcoDataError
            from ecodata.engines.units import UnitEngine

            try:
                if (source.attrs.get("source_role") not in {"model_estimate", "simulation", "forecast"}
                        or not _entity(source) or field.attrs.get("spatial_semantics") != "point"
                        or any(field.sizes[d] != 1 for d in field.dims if d != "time")
                        or any(a not in field.coords or field[a].size != 1 for a in ("lat", "lon"))
                        or not source.attrs.get("crs")
                        or field.attrs.get("physical_variable") not in {"precipitation_amount", "rainfall_amount"}
                        or field.attrs.get("temporal_semantics") != "accumulation"):
                    raise ValueError("Not a confirmed located daily precipitation forecast")
                clocks = {str(attrs["time_basis"]).strip().upper() for attrs in (
                    source.attrs, field.attrs, field.time.attrs) if attrs.get("time_basis")}
                bounds = _bounds(source, context.variable)
                unit = field.attrs.get("units")
                authorized = (clocks == {"UTC"} and bounds is not None
                    and np.all(np.diff(bounds, axis=1) == np.timedelta64(1,"D"))
                    and any(_unit_has_zero_origin(UnitEngine(), unit, known) for known in ("mm","mm/day")))
            except (EcoDataError, KeyError, TypeError, ValueError, AttributeError):
                authorized = False
        ok = bool(field is not None and "time" in field.dims and authorized)
        return Compatibility(ok,() if ok else ("An explicitly nonnegative timed task or a confirmed daily precipitation forecast is required",))

    def run(self,context):
        import json

        bundle = context.sources[0]
        source = bundle.dataset
        output = source.copy(deep=True)
        field = source[context.variable]
        if np.isinf(field.values).any():
            raise ValueError("Nonnegative projection cannot repair infinite source values")
        output[context.variable] = field.clip(min=0)
        signature = json.dumps(dict(operation=self.spec.id, lower=0,
            prior_transform=field.attrs.get("distribution_transform")), sort_keys=True)
        output[context.variable].attrs = dict(field.attrs, distribution_transform=signature, series_nonnegative_projected=1)
        clipped = field < 0
        clipped_count = int(np.count_nonzero(clipped.values))
        report = dict(projection="Nonnegative; no resampling", clipped_values=clipped_count,
                      distribution_transform=signature)
        if clipped_count:
            # A deterministic projection is not a propagation of the full
            # error distribution. Don't publish the old sigma with new zeros.
            name = context.parameters.get("uncertainty_variable", "uncertainty")
            sigma = source.get(name) if name != context.variable else None
            if (sigma is not None and set(sigma.dims) == set(field.dims) and sigma.dtype.kind in "fiu"
                    and sigma.attrs.get("uncertainty_kind") == "standard_deviation"
                    and sigma.attrs.get("uncertainty_for_variable", context.variable) == context.variable):
                output[name] = sigma.where(~clipped).assign_attrs(
                    {**sigma.attrs, "uncertainty_scope": "inherited at unmodified values; no post-projection uncertainty model"})
                report.update(estimated_projection_uncertainty=False, clipped_sigma_unknown=clipped_count,
                              stale_sigma_cleared=int(np.count_nonzero((clipped & sigma.notnull()).values)))
        record = TransformRecord(self.spec.id, report, field.size, output[context.variable].size)
        return AlgorithmResult(EcoDataBundle(output, bundle.history + (record,)), self.spec.id, report)


# Passed only by the internal station-grid adapter after validating and
# refitting both actual clipped grid branches. Not a graph parameter.
_VERIFIED_STATION_GRID_PROJECTION_STATE = object()
SELECTED_RATIO_KEY = "_native_selected_ratio_proof"


class PriorSeriesCalibration:
    def __init__(self,method):
        self.method=method
        self.spec=AlgorithmSpec('bias.prior_series_'+method,'Prior series '+method+' calibration','1',
            'bias_correction','available',('daily_series',),('continuous',),
            input_contract=dict(source_arity=1,parameter_domains={'replay_training_prefix':[True,False]}),requires_training=True,
            capabilities=('bias_correction',),backend='Existing fit_affine_source state / NumPy prior multiplicative scaling',
            notes='Prior fit precedes application and binds its source. Authorized observation-state parents may supply exact-epoch coefficients; no target evaluation labels')
    def compatibility(self,context):
        state=context.parameters.get('fitted_state');reasons=[]
        if len(context.sources)!=1:return Compatibility(False,('One source required',))
        ds=context.sources[0].dataset
        dates = ds.coords.get("time")
        has_series_clock = dates is not None and dates.dims == ("time",) and bool(dates.size) and dates.dtype.kind == "M"
        if not has_series_clock:
            reasons.append("Prior series calibration needs a genuine dated time axis; a scalar interpolated snapshot is not a time series")
        if state is None or state.attrs.get('calibration_source_id')!=ds.attrs.get('source_id'):
            reasons.append('Prior state must bind this actual source')
        elif has_series_clock and pd.Timestamp(state.attrs['training_end'])>=pd.Timestamp(dates.values[0]):
            reasons.append('Prior fitting must precede application')
        from . import two_original_station_affine as paired_affine
        from .fallback_quantile_prior import FILL_COUNT

        paired=(context.parameters.get("two_model_station_affine_receipt")
                if context.parameters.get(paired_affine.KEY) is paired_affine.TOKEN else None)
        calibration=self.spec.id
        verified_producer=(paired.get("operation") if isinstance(paired,dict)
                and paired.get("calibration")==calibration
                and paired.get("operation") in paired_affine.RECIPES.get(calibration,()) else None)
        unproved_fusion=(ds.attrs.get("fusion_method") and not (
            ds.attrs["fusion_method"]=="declared_primary_weighted_mean" and verified_producer==paired_affine.WEIGHTED))
        if ds.attrs.get('calibration_signature') or ds.attrs.get('bias_adjustment_applied') or unproved_fusion:
            reasons.append('Already calibrated distribution has no matching training pair')
        if (self.method in {"affine","monthly_ratio"} and (FILL_COUNT in ds.attrs
                or (context.variable in ds and FILL_COUNT in ds[context.variable].attrs)
                or any(e.method==paired_affine.FALLBACK and e.parameters.get("filled") for e in context.sources[0].history))
                and verified_producer!=paired_affine.FALLBACK):
            reasons.append("Fallback prior calibration needs actual earlier replay of both original modeled contributors; no mixed measured or stale product")
        field = ds.get(context.variable)
        if self.method == "monthly_ratio":
            from .grid_gap_quantile_prior import require_replay
            from . import native_preprocessed_ratio

            if (native_preprocessed_ratio.needs_proof(context.sources[0],context.variable,monthly=True)
                    and context.parameters.get(native_preprocessed_ratio.KEY) is not native_preprocessed_ratio.TOKEN):
                reasons.append("Preprocessed monthly station ratio requires actual same-prefix earlier replay; no stale or detached state")
            try:
                require_replay(context, self.spec.id)
            except ValueError as exc:
                reasons.append(str(exc))
        if self.method == "ratio":
            from .fallback_quantile_prior import FILL_COUNT
            from .fallback_ratio_replay import A as FALLBACK, KEY as FALLBACK_KEY, TOKEN as FALLBACK_TOKEN
            from .spike_ratio_replay import A as MAD, KEY, TOKEN
            from . import native_preprocessed_ratio

            if (native_preprocessed_ratio.needs_proof(context.sources[0],context.variable)
                    and context.parameters.get(native_preprocessed_ratio.KEY) is not native_preprocessed_ratio.TOKEN):
                reasons.append("Preprocessed station ratio requires actual same-prefix earlier replay; no stale or detached state")

            mixed = (FILL_COUNT in ds.attrs or (field is not None and FILL_COUNT in field.attrs)
                     or any(event.method == FALLBACK for event in context.sources[0].history))
            if (mixed
                    and context.parameters.get(FALLBACK_KEY) is not FALLBACK_TOKEN):
                reasons.append("Model fallback ratio needs the actual same-prefix earlier replay, not a pre-fitted state")
            if (context.sources[0].history and context.sources[0].history[-1].method == MAD
                    and context.parameters.get(KEY) is not TOKEN):
                reasons.append("MAD ratio needs the actual reviewed same-prefix earlier replacement and independent measured rain, not a pre-fitted state")
        if field is not None and (
                field.attrs.get("spatial_semantics") in {"category", "cell_category", "category_fraction", "category_fraction_estimate"}
                or field.attrs.get("data_kind") == "categorical" or "category" in field.dims):
            reasons.append("Scalar prior calibration cannot adjust nominal classes or closed category composition; preserve all class fractions summing to one")
        if (self.method in {"affine","ratio","monthly_ratio"} and field is not None and field.dims == ("time","point") and field.sizes["point"] == 1
                and context.sources[0].history and context.sources[0].history[-1].method == "bridge.grid_to_points"):
            from .prior_graph_replay import _VERIFIED_STATION_GRID_SERIES_REPLAY

            if context.parameters.get("_verified_station_grid_series_replay") is not _VERIFIED_STATION_GRID_SERIES_REPLAY:
                reasons.append("A sampled surveyed station rain calibration needs the actual same-prefix earlier replay, not a pre-fitted state")
        if (self.method in {"affine","ratio","monthly_ratio"} and field is not None and field.attrs.get("spatial_semantics") == "point_estimate"
                and ds.attrs.get("entity_id") and all(size == 1 for dim,size in field.sizes.items() if dim != "time")):
            from .prior_graph_replay import _VERIFIED_STATION_GRID_SERIES_REPLAY

            if context.parameters.get("_verified_station_grid_series_replay") is not _VERIFIED_STATION_GRID_SERIES_REPLAY:
                reasons.append("A grid-derived station model estimate requires an actual same-prefix receipt for the prior fit")
        if self.method == "affine":
            from .timed_points_grid_prior import AFFINE, guard

            try:
                guard(context, AFFINE)
            except ValueError as exc:
                reasons.append(str(exc))
        if field is not None and field.attrs.get("series_nonnegative_projected"):
            from .prior_graph_replay import (
                NONNEGATIVE_SERIES_PROJECTION, _VERIFIED_NONNEGATIVE_AFFINE_REPLAY,
                _VERIFIED_NONNEGATIVE_MONTHLY_REPLAY,
            )

            proof = context.parameters.get("resource_preparation", {}).get("prior_graph_replay", {})
            signature = field.attrs.get("distribution_transform")
            has_matching_state = bool(signature) and state is not None and state.attrs.get("distribution_transform") == signature
            matching_replay = (state is not None and state.attrs.get("replay_fit_method") == self.method
                               and proof.get("status") == "REFITTED_ON_REPLAYED_HISTORY"
                               and proof.get("operations") == [NONNEGATIVE_SERIES_PROJECTION]
                               and proof.get("prefix_sha256") == state.attrs.get("replay_prefix_sha256")
                               and proof.get("distribution_transform") == signature)
            replayed_affine = (self.method == "affine" and matching_replay
                and context.parameters.get("_verified_nonnegative_affine_replay") is _VERIFIED_NONNEGATIVE_AFFINE_REPLAY)
            replayed_monthly = (self.method == "monthly_ratio" and matching_replay
                and context.parameters.get("_verified_nonnegative_monthly_replay") is _VERIFIED_NONNEGATIVE_MONTHLY_REPLAY)
            verified_station_grid = (context.parameters.get("_internal_projection_state")
                                     is _VERIFIED_STATION_GRID_PROJECTION_STATE)
            if not (has_matching_state and ((self.method == "ratio" and matching_replay)
                                             or replayed_affine or replayed_monthly or verified_station_grid)):
                if self.method == "affine":
                    reasons.append("A nonnegative projected series requires a new affine fit from the same earlier projection")
                elif self.method == "monthly_ratio":
                    reasons.append("A nonnegative projected series requires new monthly ratios from the same earlier projection")
                else:
                    reasons.append("A nonnegative projected series requires a new ratio from the same earlier projection")
        if context.parameters.get('observation_state_update') and self.method in ('monthly_ratio','wet_ratio','wet_monthly_ratio'):
            reasons.append('Monthly ratio has no concurrent observation-state update contract')
        if self.method.startswith('wet_'):
            from .precipitation_response import amount
            if not amount(context.variable,ds[context.variable].attrs.get('temporal_semantics')):
                reasons.append('Wet-day calibration requires accumulated precipitation')
            if state is not None and any(k in state and (state[k].ndim or float(state[k])<0)
                                         for k in ('dry_cutoff','wet_scale')):
                reasons.append('Invalid wet-day coefficient')
        fields={'wet_ratio':['dry_cutoff','wet_scale'],'wet_monthly_ratio':['dry_cutoff','monthly_ratio'],'affine':['affine_slope','affine_intercept'],'ratio':['mean_ratio'],
                'monthly_ratio':['monthly_ratio']}[self.method]
        if state is None or any(k not in state or not np.isfinite(state[k]).all() for k in fields):
            reasons.append('Finite explicit fitted coefficients required')
        if state is not None:
            if (target := context.parameters.get("verified_station_target")) and context.variable in ds and (
                    ds[context.variable].attrs.get("spatial_semantics") == "point"):
                from .station_series import _ERRORS, _same_station, _station_location

                try:
                    station = _station_location(ds, context.variable)
                    _same_station(station, target)
                    if (state.attrs.get("retained_entity_id") != station["entity_id"]
                            or state.attrs.get("unit") != ds[context.variable].attrs.get("units")):
                        raise ValueError("Prior coefficients do not match the actual station or physical unit")
                    proof = context.parameters.get("resource_preparation", {}).get("prior_graph_replay", {})
                    replay_verified = (proof.get("status") == "REFITTED_ON_REPLAYED_HISTORY"
                                       and state.attrs.get("replay_prefix_sha256") == proof.get("prefix_sha256"))
                    if not replay_verified:
                        _same_station(station, dict(entity_id=state.attrs["retained_entity_id"], crs=station["crs"],
                            lat=state.attrs["retained_latitude"], lon=state.attrs["retained_longitude"]))
                except _ERRORS as exc:
                    reasons.append(f"Unverified station prior: {exc}")
            if state.attrs.get('replay_fit_method'):
                from .resource_preparation import _entity

                if state.attrs.get('unit') != ds[context.variable].attrs.get('units'):
                    reasons.append('Refitted state unit differs from the actual source field')
                if (state.attrs.get('retained_entity_id')
                        and state.attrs['retained_entity_id'] != str(_entity(ds))):
                    reasons.append('Refitted state does not match the actual station identity')
            if self.method=='monthly_ratio' and 'monthly_ratio' in state:
                ratio = state.monthly_ratio
                if 'month' not in ratio.dims or not np.array_equal(ratio.month.values, np.arange(1,13)):
                    reasons.append('Retained monthly state needs each of the 12 real months in order')
                if ratio.dims != ('month',):
                    target = ds[context.variable]
                    spatial = tuple(dim for dim in target.dims if dim != 'time')
                    if (state.attrs.get('replay_grid_support') != 'exact_post_transform'
                            or ratio.dims != ('month', *spatial)
                            or any(axis not in ratio.coords or axis not in target.coords or
                                   not ratio[axis].equals(target[axis]) for axis in spatial)):
                        reasons.append('Monthly grid coefficient support differs from the actual application grid')
            for name in fields:
                if name in state and state[name].ndim and self.method not in ('monthly_ratio','wet_monthly_ratio'):
                    if (state[name].dims!=('time',) or state.attrs.get('state_update_mode')!='contemporaneous_analysis'
                            or not np.array_equal(state.time.values,ds.time.values)):
                        reasons.append('Observation state requires exact actual source epochs')
                    if not context.parameters.get('_observation_state_bound',False):
                        reasons.append('Updated state requires its actual observation-state producer parent')
        return Compatibility(not reasons,tuple(reasons))
    def run(self,context):
        check=self.compatibility(context)
        if not check.eligible:raise ValueError(str(check.reasons))
        state=context.parameters['fitted_state'];source=context.sources[0].dataset
        prior_model_receipt={}
        if self.method=="affine":
            from .station_rf_prior_affine import attest
            prior_model_receipt=attest(context,source,state)
        if self.method=="monthly_ratio":
            from .station_rf_prior_monthly import attest

            prior_model_receipt=attest(context,source,state)
        output=source.copy(deep=True);a=source[context.variable]
        def coefficient(name):
            coefficient=state[name]
            if coefficient.ndim==0:return float(coefficient)
            if coefficient.dims!=('time',) or state.attrs.get('state_update_mode')!='contemporaneous_analysis':
                raise ValueError('Time-indexed calibration requires an explicit observation-state contract')
            if not np.array_equal(coefficient.time.values,source.time.values):raise ValueError('State epochs differ from actual source periods')
            return coefficient
        if self.method=='affine':value=coefficient('affine_slope')*a+coefficient('affine_intercept')
        elif self.method=='ratio':value=coefficient('mean_ratio')*a
        elif self.method=='wet_ratio':value=coefficient('wet_scale')*a
        else:
            months = xr.DataArray(pd.DatetimeIndex(a.time.values).month, dims='time', coords={'time':a.time})
            ratio = state.monthly_ratio.sel(month=months)
            if 'month' in ratio.coords:
                ratio = ratio.reset_coords('month', drop=True)
            value=(ratio*a).transpose(*a.dims)
        if self.method.startswith('wet_'):
            value=value.where(~(a<=coefficient('dry_cutoff')),0.)
        if context.model_constraints.get('nonnegative'):value=value.clip(min=0)
        output[context.variable]=value;output[context.variable].attrs=dict(a.attrs)
        removed_stale_sigma = []
        fallback_ratio = False
        if self.method == "ratio":
            from .fallback_ratio_replay import KEY as FALLBACK_KEY, TOKEN as FALLBACK_TOKEN
            from .spike_ratio_replay import KEY, TOKEN

            fallback_ratio = context.parameters.get(FALLBACK_KEY) is FALLBACK_TOKEN
            if fallback_ratio or context.parameters.get(KEY) is TOKEN:
                var = context.variable
                selected = context.parameters.get("uncertainty_variable", "uncertainty")
                sigma_names = {selected, "uncertainty", a.attrs.get("uncertainty_variable")}
                sigma_names.update(name for name, field in output.data_vars.items()
                    if field.attrs.get("uncertainty_kind") == "standard_deviation"
                    and field.attrs.get("uncertainty_for_variable") == var)
                removed_stale_sigma = sorted(name for name in sigma_names if name and name != var and name in output)
                output = output.drop_vars(removed_stale_sigma)
                for name in ("uncertainty_variable","ancillary_variables"):
                    output[var].attrs.pop(name,None)
        from .station_affine_measured_fallback import RECEIPT as EARLIER_AFFINE,STATE,TOKEN
        from . import two_original_station_affine as paired_affine
        affine_measured=context.parameters.get(STATE) is TOKEN
        affine_paired=context.parameters.get(paired_affine.KEY) is paired_affine.TOKEN
        if affine_measured or affine_paired:
            selected={a.attrs.get("uncertainty_variable"),context.parameters.get("uncertainty_variable","uncertainty")}
            selected.update(name for name,field in output.data_vars.items() if
                            field.attrs.get("uncertainty_kind")=="standard_deviation" and
                            field.attrs.get("uncertainty_for_variable")==context.variable)
            removed_affine_sigma=sorted(name for name in selected if name and name!=context.variable and name in output)
            output=output.drop_vars(removed_affine_sigma)
            for name in ("uncertainty_variable","ancillary_variables"):
                output[context.variable].attrs.pop(name,None)
        output.attrs['calibration_signature']='prior_series_'+self.method
        if state.attrs.get('state_update_mode'):
            output.attrs.update(fusion_method='authorized_concurrent_observation_conditioning',state_update_mode=state.attrs['state_update_mode'])
        report = dict(fitted_on='Bound prior and authorized exact-period other-station observations' if state.attrs.get('state_update_mode') else 'Explicit prior state only',
            training_end=state.attrs['training_end'],method=self.method,reference_used=False,
            **({'state_update_mode':state.attrs['state_update_mode']} if state.attrs.get('state_update_mode') else {}),
            **prior_model_receipt)
        if affine_measured:
            report[EARLIER_AFFINE]=context.parameters[EARLIER_AFFINE]
            output[context.variable].attrs[EARLIER_AFFINE]="scoped live fit; never detach for use as original backup"
        if affine_paired:
            label=("verified_actual_two_model_station_affine" if self.method=="affine"
                   else "verified_actual_two_model_station_ratio")
            report[label]=context.parameters["two_model_station_affine_receipt"]
        if affine_measured or affine_paired:
            report["excluded_unpropagated_affine_uncertainty"]=removed_affine_sigma
        if proof:=context.parameters.get(SELECTED_RATIO_KEY):
            report["verified_native_selected_ratio"]=proof
        if self.method == "monthly_ratio" and state.monthly_ratio.dims == ("month",):
            report.update(global_monthly_ratios=state.monthly_ratio.values.tolist(),
                          prior_source_id=state.attrs["calibration_source_id"])
        if fallback_ratio:
            report.update(verified_same_prefix_model_fallback=True,
                          excluded_unpropagated_fallback_ratio_uncertainty=removed_stale_sigma)
        elif removed_stale_sigma:
            report["excluded_unpropagated_MAD_ratio_uncertainty"]=removed_stale_sigma
        if state.attrs.get("retained_entity_id") is not None:
            report.update(prior_entity=state.attrs["retained_entity_id"], prior_unit=state.attrs.get("unit"),
                          prior_source_id=state.attrs.get("calibration_source_id"))
        receipt = TransformRecord(self.spec.id, report, a.size, output[context.variable].size)
        return AlgorithmResult(EcoDataBundle(output, context.sources[0].history + (receipt,)), self.spec.id, report)
