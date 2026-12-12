"""Visible-only raster time interpolation and cross-sensor anomaly transfer.

These are scientific nodes, not a graph pool. Independent optical sensors do
not share an exact cell-mean observation operator, so no exact conservation
claim or use of the complementary_observation_operator is made here.
"""
import numpy as np
import pandas as pd
import xarray as xr
from ecodata.algorithms.contracts import AlgorithmSpec,Compatibility,AlgorithmResult
from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import SchemaError
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT


def time_field(field,targets,method):
    field=field.transpose('time','lat','lon')
    source=pd.DatetimeIndex(field.time.values);target=pd.DatetimeIndex(targets)
    if source.has_duplicates or not source.is_monotonic_increasing or len(source)<2:
        raise ValueError('At least two increasing unique visible dates required')
    queue=source.union(target).sort_values()
    values=pd.DataFrame(field.values.reshape(len(source),-1),index=source).reindex(queue)
    if method=='linear':values=values.interpolate(method='time',limit_direction='both')
    elif method=='nearest':values=values.interpolate(method='nearest',limit_direction='both').ffill().bfill()
    else:raise ValueError('Unknown raster time interpolation')
    result=values.loc[target].to_numpy().reshape(len(target),field.sizes['lat'],field.sizes['lon'])
    return xr.DataArray(result,dims=field.dims,coords=dict(time=target,lat=field.lat,lon=field.lon),attrs=dict(field.attrs),name=field.name)


def check(context,arity):
    if len(context.sources)!=arity or context.semantic_type!='continuous':raise ValueError('Continuous timed raster parents required')
    targets=context.parameters.get('raster_target_times')
    if not targets:raise ValueError('Explicit raster target dates required')
    for source in context.sources:
        if context.variable not in source.dataset:
            raise ValueError(f'Timed raster is missing {context.variable}')
        if source.dataset[context.variable].dims!=('time','lat','lon'):raise ValueError('Timed rectilinear raster required')
    return targets


_VERIFIED_STATION_RASTER_NEAREST = object()
_VERIFIED_MONTHLY_STATION_RASTER_NEAREST = object()


def _exact_bounded_nearest(source, variable, targets, *, checked_station_recovery=False, station_target=None):
    """Nearest may select verified input intervals, not shift their support."""
    from ecodata.algorithms.raster_reconstruction_task import _utc_declared

    field = source[variable]
    time = field.time
    semantics = field.attrs.get("temporal_semantics", source.attrs.get("temporal_semantics"))
    if semantics not in {"mean", "interval_mean", "accumulation", "interval_total"}:
        return None
    key = time.attrs.get("bounds") or time.encoding.get("bounds")
    if (time.dtype.kind != "M" or not _utc_declared(source, field)
            or not key or key not in source):
        raise ValueError("Raster nearest interval means/totals require actual declared UTC bounds")
    edges = source[key]
    if edges.ndim != 2 or edges.dims[0] != "time" or edges.shape != (time.size, 2) or edges.dtype.kind != "M":
        raise ValueError("Raster nearest interval means/totals require actual declared UTC bounds")
    start, stop = edges.values.T
    if np.isnat(edges.values).any() or not np.all((start < stop) & (start <= time.values) & (time.values <= stop)):
        raise ValueError("Raster nearest interval bounds must enclose the actual UTC labels in order")
    visible, wanted = pd.DatetimeIndex(time.values), pd.DatetimeIndex(targets)
    if (visible.hasnans or not visible.is_unique or not visible.is_monotonic_increasing or wanted.hasnans
            or wanted.tz is not None or not wanted.is_unique or not wanted.is_monotonic_increasing):
        raise ValueError("Raster nearest requires unique ordered queries in the actual UTC convention")
    positions = visible.get_indexer(wanted)
    if (positions < 0).any():
        raise ValueError("Raster nearest cannot move an interval mean/total to a different labelled date")
    keep = [variable, key]
    marker = None
    if checked_station_recovery:
        marker = field.attrs.get("recovery_mask")
        if (marker != variable + "__recovered" or marker not in source
                or source[marker].dims != field.dims or source[marker].dtype.kind not in "biu"
                or field.attrs.get("spatial_semantics") != "point" or field.shape[1:] != (1, 1)
                or semantics != "accumulation" or field.attrs.get("units") != "mm/day"
                or field.attrs.get("physical_variable") != "precipitation_amount"
                or not np.all(stop-start == np.timedelta64(1, "D"))):
            raise ValueError("Raster nearest cannot lose declared exact recovery provenance")
        keep.append(marker)
    values = source[keep].isel(time=positions)
    if not np.isfinite(values[variable]).all():
        from .daily_model_native_missing import checked_whole_missing_day
        if (checked_station_recovery or checked_whole_missing_day(
                source.isel(time=positions),variable,station_target,allow_spatial_holes=False) is None):
            raise ValueError("Raster nearest cannot replace missing cells from another mean/total interval")
    if marker and not np.isin(values[marker].values, [0, 1]).all():
        raise ValueError("Raster nearest needs an actual binary recovery mask for each selected value")
    clock = values.time.assign_attrs(bounds=key)
    clock.encoding = {k: v for k, v in values.time.encoding.items() if k != "bounds"}
    return values.assign_coords(time=clock)


def _checked_quantile_instant_linear_clock(context, targets):
    """A new UTC instant is not an interval formed by interpolating two means."""
    from .raster_reconstruction_task import _utc_declared

    bundle = context.sources[0]
    applied = bundle.dataset.attrs.get("bias_adjustment_applied")
    if (applied not in {"bias.xsdba_eqm", "bias.xsdba_qdm", "bias.xsdba_dqm", "bias.xsdba_scaling"}
            or not bundle.history or bundle.history[-1].method != applied):
        return None
    dataset = bundle.dataset
    field = dataset[context.variable]
    time = field.time
    semantics = field.attrs.get("temporal_semantics", dataset.attrs.get("temporal_semantics"))
    if semantics != "instantaneous" or time.attrs.get("bounds") or time.encoding.get("bounds") or "time_bounds" in dataset:
        raise ValueError("Linear interpolation after fitted bias correction requires actual instantaneous values; interval means/totals cannot be moved to new UTC dates")
    if time.dtype.kind != "M" or not _utc_declared(dataset, field):
        raise ValueError("Linear interpolation after fitted bias correction needs actual verified UTC anchor dates")
    t, request = pd.DatetimeIndex(time.values), pd.DatetimeIndex(targets)
    if (t.hasnans or not t.is_unique or not t.is_monotonic_increasing or t.size < 2
            or request.hasnans or request.tz is not None or not request.is_unique or not request.is_monotonic_increasing
            or request.min() < t[0] or request.max() > t[-1]
            or not bool(np.isfinite(field).all())):
        raise ValueError("Linear interpolation after fitted bias correction needs finite actual UTC anchors bracketing each requested date")
    attrs = {k:v for k,v in time.attrs.items() if k in {"time_basis","timezone","axis","standard_name"}}
    if not any(key in attrs for key in ("timezone","time_basis")):
        attrs["time_basis"]="UTC"
    return attrs

def _checked_eqm_instant_nearest(context, targets):
    """Scoped nearest dates after an executed EQM, DQM or Scaling fit on actual instants."""
    from .raster_reconstruction_task import _utc_declared

    before=context.sources[0]
    ds=before.dataset
    method=ds.attrs.get("bias_adjustment_applied")
    if (method not in {"bias.xsdba_eqm","bias.xsdba_dqm","bias.xsdba_scaling"} or not before.history
            or before.history[-1].method!=method):
        return None
    label={"bias.xsdba_eqm":"EQM","bias.xsdba_dqm":"DQM","bias.xsdba_scaling":"Scaling"}[method]
    field=ds[context.variable]
    semantic=field.attrs.get("temporal_semantics",ds.attrs.get("temporal_semantics"))
    if semantic in {"mean","interval_mean","accumulation","interval_total"}:
        return None  # Its existing declared-window contract is checked separately.
    time=field.time
    if (semantic!="instantaneous" or time.dtype.kind!="M" or not _utc_declared(ds,field)
            or "time_bounds" in ds or time.attrs.get("bounds") or time.encoding.get("bounds")):
        raise ValueError(f"{label} nearest temporal queries need verified UTC instants; unknown or interval support cannot be moved")
    t,wanted=pd.DatetimeIndex(time.values),pd.DatetimeIndex(targets)
    if (t.hasnans or not t.is_unique or not t.is_monotonic_increasing or len(t)<2
            or not len(wanted) or wanted.hasnans or wanted.tz is not None or not wanted.is_unique
            or not wanted.is_monotonic_increasing or wanted[0]<t[0] or wanted[-1]>t[-1]
            or (len(t)+len(wanted))*field.sizes["lat"]*field.sizes["lon"]>2_000_000
            or not np.isfinite(field.values).all()):
        raise ValueError(f"{label} nearest needs finite native UTC anchors that bracket each requested instant; no endpoint substitution")
    return {"time_basis":"UTC","timezone":"UTC"}


def _require_linear_regional_scope(source, field):
    if ((field.sizes["lat"], field.sizes["lon"]) == (1, 1)
            and field.attrs.get("spatial_semantics", source.attrs.get("spatial_semantics")) in {"point", "point_estimate"}):
        raise ValueError("A single located station is not a true regional raster for temporal linear interpolation")
    physical = field.attrs.get("physical_variable", source.attrs.get("physical_variable"))
    support = field.attrs.get("temporal_semantics", source.attrs.get("temporal_semantics"))
    if (physical in {"precipitation_amount", "rainfall_amount"}
            and support in {"accumulation", "interval_total", "total"}):
        raise ValueError("A precipitation accumulation is a UTC interval total, not an instant; use exact bounded nearest selection or an interval-aware resampler")


class RasterTimeInterpolation:
    def __init__(self,method):
        self.method=method
        self.spec=AlgorithmSpec('temporal.raster_'+method,'Raster visible-date '+method,'1','temporal_reconstruction',
            'available',('timed_rectilinear_grid',),('continuous',),input_contract=dict(source_arity=1),
            capabilities=('irregular_time_interpolation','temporal_missing_recovery'),license='BSD-3-Clause',
            backend='pandas time/nearest interpolation; explicit nearest available endpoint outside support')
    def no_operation(self,context):
        if self.method == "nearest":
            from .category_fraction_nearest import scope as category_fraction_scope

            try:
                category=category_fraction_scope(context)
            except (ValueError, TypeError, KeyError, SchemaError):
                category=None
            if category is not None and category[1].equals(category[2]):
                return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                    reason="The actual full category composition already has every requested UTC map",
                    reason_code="CATEGORY_FRACTIONS_ALREADY_AT_EXACT_UTC_LABELS")
            from .residual_raster_linear import checked_residual_linear

            try:
                residual=checked_residual_linear(context,check(context,1),allow_exact=True,route="nearest")
            except (ValueError,TypeError,KeyError):
                return None
            if residual is not None and residual["exact"]:
                return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                    reason="Live residual already holds every exact requested UTC instant",
                    reason_code="VERIFIED_RESIDUAL_ALREADY_AT_REQUESTED_UTC_TIMES")
            if context.parameters.get("_verified_station_raster_nearest") is _VERIFIED_MONTHLY_STATION_RASTER_NEAREST:
                try:
                    requested=check(context,1)
                    ds=context.sources[0].dataset
                    exact=_exact_bounded_nearest(ds,context.variable,requested,checked_station_recovery=True)
                except (ValueError,TypeError,KeyError,IndexError):
                    return None
                if exact is not None and np.array_equal(exact.time.values,ds.time.values):
                    return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                        reason="The actual verified monthly-ratio station daily output already has all explicitly requested UTC intervals",
                        reason_code="MONTHLY_FUSION_ALREADY_AT_REQUESTED_EXACT_DAILY_UTC",
                        retained_days=exact.sizes["time"],recovery_mask_preserved=True)
            from .verified_daily_recovery_output import verified_daily_recovery_output

            try:
                if (verified := verified_daily_recovery_output(context, "reconstruction.daily_month_mean")) is not None:
                    original, _ = verified
                    out = _exact_bounded_nearest(original,context.variable,check(context,1),checked_station_recovery=True)
                    if out is not None and np.array_equal(out.time.values,original.time.values):
                        return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                            reason="The verified calendar-filled daily station already has all requested native UTC intervals",
                            reason_code="CALENDAR_RECOVERY_ALREADY_AT_REQUESTED_EXACT_DAILY_UTC",
                            recovery_mask_preserved=True)
            except (SchemaError, ValueError, TypeError, KeyError, IndexError):
                return None
            from .raster_new_clock_scopes import checked_native_median_nearest, checked_nearest_producer, checked_projected_pm_nearest

            try:
                targets=check(context,1)
                from .native_nearest_linear import verified_native_nearest_linear
                from .selected_raster_linear import instant_selected_scope

                saved=instant_selected_scope(context,targets,allow_exact=True,route="nearest")
                if saved is not None and saved["exact"]:
                    return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                        reason="The actual native selection already has all requested UTC labels",
                        reason_code="VERIFIED_EXACT_SELECTED_RASTER_ALREADY_AT_NEAREST_TIMES")
                native=verified_native_nearest_linear(context,targets,allow_unchanged=True,successor="nearest")
                if native is not None and native.exact:
                    return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                        reason="The actual recovered native grid already has all requested UTC instants",
                        reason_code=f"NATIVE_{native.method.upper()}_GRID_ALREADY_AT_REQUESTED_UTC_TIMES")
                median=checked_native_median_nearest(context,targets)
                if median is not None and median[1].equals(median[2]):
                    return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                        reason="The actual spatial median already has every requested native UTC instant",
                        reason_code="NATIVE_MEDIAN_ALREADY_AT_ALL_REQUESTED_UTC_TIMES")
                projected=checked_projected_pm_nearest(context,targets,allow_exact=True)
                if projected is not None and projected[1].equals(projected[2]):
                    return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                        reason="The actual projected model already contains all requested native UTC maps",
                        reason_code="PROJECTED_PM_ALREADY_AT_ALL_REQUESTED_UTC_LABELS")
                proof=checked_nearest_producer(context,targets,allow_exact=True)
            except (ValueError,TypeError,KeyError):
                return None
            if proof is not None and proof[1].equals(proof[2]):
                return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                    reason="The native instantaneous cube already has the actual requested raster-nearest UTC labels",
                    reason_code="NATIVE_GRID_ALREADY_AT_REQUESTED_RASTER_NEAREST_UTC")
            return None
        from .native_nearest_linear import verified_native_nearest_linear

        try:
            targets=check(context,1)
            from .native_rf_raster_linear import checked as checked_forest

            forest=checked_forest(context,targets)
            if forest is not None and forest[2].equals(forest[3]):
                return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                    reason="The original live native RF already contains every requested UTC raster time",
                    reason_code="NATIVE_RF_ALREADY_AT_REQUESTED_RASTER_LINEAR_UTC",
                    retained_values=int(forest[1].size))
            from .native_gp_raster_linear import verified_gp_raster_linear

            gp=verified_gp_raster_linear(context,targets,allow_exact=True)
            if gp is not None and gp[1][-1]:
                return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                    reason="The actual independently measured GP raster already holds all requested native UTC instants",
                    reason_code="NATIVE_MEASURED_GP_ALREADY_AT_REQUESTED_UTC")
            from .raster_daily_state_xclim import checked_producer

            daily=checked_producer(context,targets,allow_exact=True)
            if daily is not None and daily["exact"]:
                return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                    reason="The actual UTC state raster already has all selected Xclim sample instants",
                    reason_code="RASTER_ALREADY_HAS_ALL_DAILY_STATE_SAMPLE_TIMES",
                    retained_UTC_labels=len(targets))
            from .raster_new_clock_scopes import checked_pm_projection

            projected=checked_pm_projection(context,targets,allow_exact=True)
            if projected is not None and not projected[2]:
                return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                    reason="The actual nonnegative projected raster already holds every requested UTC instant",
                    reason_code="PROJECTED_RASTER_ALREADY_AT_REQUESTED_UTC")
            scope=verified_native_nearest_linear(context,targets,allow_unchanged=True)
            from .selected_raster_linear import instant_selected_scope

            selected=instant_selected_scope(context,targets,allow_exact=True)
            from .residual_raster_linear import checked_residual_linear

            residual=checked_residual_linear(context,targets,allow_exact=True)
            if residual is not None and residual["exact"]:
                return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                    reason="The actual residual raster already has all explicitly requested UTC labels",
                    reason_code="VERIFIED_RESIDUAL_ALREADY_AT_REQUESTED_UTC_TIMES",retained_UTC_labels=len(targets))
            if selected is not None and selected["exact"]:
                return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                    reason="The exact verified native UTC selection already contains all requested labels",
                    reason_code="VERIFIED_EXACT_SELECTED_RASTER_ALREADY_AT_REQUESTED_TIMES",
                    retained_UTC_labels=len(targets))
        except (ValueError,TypeError,KeyError):
            return None
        if scope is not None and scope.exact:
            return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                reason=f"Native {scope.method} output already has every exact requested UTC instant; linear reconstruction adds nothing",
                reason_code=f"NATIVE_{scope.method.upper()}_GRID_ALREADY_AT_ALL_REQUESTED_UTC_TIMES",retained_UTC_labels=len(scope.target))
        return None

    @staticmethod
    def _checked_recovered_station(context):
        proof=context.parameters.get("_verified_station_raster_nearest")
        if proof is _VERIFIED_STATION_RASTER_NEAREST or proof is _VERIFIED_MONTHLY_STATION_RASTER_NEAREST:
            return True
        from .verified_daily_recovery_output import verified_daily_recovery_output
        live = context.sources[0].history
        if live and live[-1].method == "reconstruction.daily_month_mean":
            if verified_daily_recovery_output(context,live[-1].method) is None:
                raise SchemaError("Calendar-climatology exact selection requires a verified same-station target and complete earlier independent measured calendar")
            return True
        return any(verified_daily_recovery_output(context, method) is not None
                   for method in ("reconstruction.daily_ffill", "reconstruction.daily_nearest", "reconstruction.daily_linear"))

    def compatibility(self,context):
        from .metpy_pressure_nearest import native_metpy_pressure_time
        from ecodata.core.exceptions import SchemaError

        try:
            if self.method == "nearest":
                from .category_fraction_nearest import scope as category_fraction_scope

                if category_fraction_scope(context) is not None:
                    return Compatibility(True,())
                context,_=native_metpy_pressure_time(context)
            else:
                from .metpy_pressure_linear import checked_metpy_pressure_linear

                if checked_metpy_pressure_linear(context) is not None:
                    return Compatibility(True,())
            targets=check(context,1);source=context.sources[0].dataset;field=source[context.variable]
            if len(field.time)<2:raise ValueError('Two dates required')
            if self.method == "nearest":
                from .detail_utc_nearest import prepare as checked_detail_nearest
                if checked_detail_nearest(context,targets) is not None:
                    return Compatibility(True,())
                from .native_nearest_edk import plan as nearest_edk_plan
                from .weighted_raster_nearest import native_weighted_nearest

                if nearest_edk_plan(context,targets):
                    return Compatibility(True,())
                native_weighted_nearest(context, targets, _exact_bounded_nearest)
                _exact_bounded_nearest(source, context.variable, targets,
                    checked_station_recovery=self._checked_recovered_station(context),
                    station_target=context.parameters.get("verified_station_target"))
                _checked_eqm_instant_nearest(context,targets)
                from .residual_raster_linear import checked_residual_linear

                checked_residual_linear(context,targets,route="nearest")
                from .raster_new_clock_scopes import checked_native_median_nearest, checked_nearest_producer, checked_projected_pm_nearest

                checked_projected_pm_nearest(context,targets)
                checked_native_median_nearest(context,targets)
                checked_nearest_producer(context,targets)
                from .selected_raster_linear import instant_selected_scope

                instant_selected_scope(context,targets,route="nearest")
                from .native_nearest_linear import verified_native_nearest_linear

                verified_native_nearest_linear(context,targets,successor="nearest")
            else:
                from .detail_utc_nearest import prepare_linear
                from .native_rf_raster_linear import checked as checked_forest

                if checked_forest(context,targets) is not None:
                    return Compatibility(True,())
                if prepare_linear(context,targets) is not None:
                    return Compatibility(True,())
                from .native_gp_raster_linear import verified_gp_raster_linear

                verified_gp_raster_linear(context,targets)
                from .raster_linear_to_coarse import scope as coarse_linear_scope
                coarse_linear_scope(context,targets)
                _require_linear_regional_scope(source, field)
                _checked_quantile_instant_linear_clock(context, targets)
                from .selected_raster_linear import instant_selected_scope

                instant_selected_scope(context, targets)
                from .raster_new_clock_scopes import checked_pm_projection

                checked_pm_projection(context,targets)
                from .raster_daily_state_xclim import checked_producer

                checked_producer(context, targets)
                from .residual_raster_linear import checked_residual_linear

                checked_residual_linear(context, targets)
                from .raster_linear_instant_scope import checked_scope
                checked_scope(context, targets)
                from .native_nearest_linear import verified_native_nearest_linear

                verified_native_nearest_linear(context,targets)
            return Compatibility(True,())
        except (ValueError,KeyError,TypeError,SchemaError) as exc:return Compatibility(False,(str(exc),))
    def run(self,context):
        from time import perf_counter

        from .metpy_pressure_nearest import native_metpy_pressure_time

        started=perf_counter()
        pressure_subset=None
        if self.method == "nearest":
            from .category_fraction_nearest import scope as category_fraction_scope, nearest as category_fraction_nearest

            if category:=category_fraction_scope(context):
                return category_fraction_nearest(context,self.spec,category,started)
        if self.method == "linear":
            from .metpy_pressure_linear import checked_metpy_pressure_linear,metpy_pressure_linear_output

            if pressure_proof:=checked_metpy_pressure_linear(context):
                return metpy_pressure_linear_output(context,pressure_proof,started,self,time_field)
        if self.method == "nearest":
            context,pressure_subset=native_metpy_pressure_time(context)
        targets=check(context,1);source=context.sources[0].dataset
        if self.method == "linear":
            from .detail_utc_nearest import prepare_linear, linear_result
            from .native_rf_raster_linear import checked as checked_forest, interpolate as forest_linear

            if forest:=checked_forest(context,targets):
                return forest_linear(context,forest,self.spec,started)
            if live_detail:=prepare_linear(context,targets):
                return linear_result(context,live_detail,self.spec,started)
        if pressure_subset is not None:
            proven,indices=pressure_subset
            known=_exact_bounded_nearest(source,context.variable,targets)
            if known is None:
                known=source[[context.variable]].isel(time=indices)
            return AlgorithmResult(EcoDataBundle(known),self.spec.id,
                                   dict(reference_used=False,method=self.method,**proven))
        if self.method == "linear":
            from .rf_original_nearest import KEY as RF_NEAREST, recipe as scoped_linear_recipe, values, bracket
            if context.parameters.get(RF_NEAREST) is True:
                from .open_source_spatial import finish

                v=context.variable
                donors,stamp=scoped_linear_recipe(source,source[v],targets,linear=True)
                out=time_field(source[v],targets,self.method).to_dataset()
                if not (np.allclose(out[v].values[0],values(source[v],donors),rtol=0.,atol=1.e-10)
                        and out.time.values[0]==stamp):
                    raise SchemaError("Original bounded linear kernel did not return the verified live RF brackets")
                out.attrs={**source.attrs,"source_role":"model_estimate"}
                out[v].attrs={**out[v].attrs,"source_role":"model_estimate"}
                out.time.attrs.update(time_basis="UTC",timezone="UTC")
                return finish(context,self.spec,out,dict(reference_used=False,method=self.method,
                    verified_native_RF_linear_UTC_bracket=bracket(source[v],donors),temporal_extrapolation=False),started)
        if self.method == "nearest":
            from .rf_original_nearest import KEY as RF_NEAREST, recipe as nearest_rf_recipe
            if context.parameters.get(RF_NEAREST) is True:
                from .open_source_spatial import finish

                v=context.variable
                k,stamp=nearest_rf_recipe(source,source[v],targets)
                out=time_field(source[v],targets,self.method).to_dataset()
                if not (np.array_equal(out[v].values[0],source[v].values[k]) and out.time.values[0]==stamp):
                    raise SchemaError("Original bounded nearest kernel did not return the verified live RF donor")
                out.attrs={**source.attrs,"source_role":"model_estimate"}
                out[v].attrs={**out[v].attrs,"source_role":"model_estimate"}
                out.time.attrs.update(time_basis="UTC",timezone="UTC")
                return finish(context,self.spec,out,dict(reference_used=False,method=self.method,
                    verified_native_RF_original_UTC_donor=str(source.time.values[k]),temporal_extrapolation=False),started)
            from .detail_utc_nearest import prepare as checked_detail_nearest, result as detail_nearest_result
            from .native_nearest_edk import plan as nearest_edk_plan, complete as nearest_edk_complete
            from .open_source_spatial import finish

            if detail_clock := checked_detail_nearest(context,targets):
                actual=detail_nearest_result(context,detail_clock,self.spec,started)
                if edk:=nearest_edk_plan(context,targets):
                    checked=nearest_edk_complete(context,actual.data.dataset,edk)
                    return finish(context,self.spec,actual.data.dataset,{**actual.report,**checked},started)
                return actual
            if edk := nearest_edk_plan(context,targets):
                out=time_field(source[context.variable],targets,"nearest").to_dataset()
                report=nearest_edk_complete(context,out,edk)
                return finish(context,self.spec,out,dict(reference_used=False,method=self.method,**report),started)
            from .weighted_raster_nearest import native_weighted_nearest
            from .raster_new_clock_scopes import checked_nearest_producer, record_nearest_producer, NEAREST_RECEIPT
            from .residual_raster_linear import checked_residual_linear
            from .selected_raster_linear import instant_selected_scope, retain_selected_footprint

            if exact_pick := instant_selected_scope(context,targets,route="nearest"):
                out=source[[context.variable]].isel(time=exact_pick["indices"]).assign_coords(time=pd.DatetimeIndex(targets))
                out.time.attrs.update(exact_pick["clock"])
                out=retain_selected_footprint(source,out,context.variable)
                out["raster_nearest_original_utc_donor"]=("time",exact_pick["original_donor_utc"],{"time_basis":"UTC"})
                return finish(context,self.spec,out,dict(reference_used=False,method=self.method,
                    new_raster_nearest_queries_after_exact_selection=exact_pick["new"],
                    temporal_extrapolation=False),started)

            if residual := checked_residual_linear(context,targets,route="nearest"):
                selected=source[[context.variable]].isel(time=residual["indices"]).assign_coords(time=pd.DatetimeIndex(targets))
                selected.time.attrs.update(residual["clock"])
                selected=retain_selected_footprint(residual["footprint"],selected,context.variable)
                return finish(context,self.spec,selected,dict(reference_used=False,method=self.method,
                    verified_independent_residual_raster_new_UTC=residual["new_queries"],
                    temporal_extrapolation=False,actual_utc_nearest_donors=[str(t) for t in residual["native_donors"]]),started)

            from .raster_new_clock_scopes import checked_native_median_nearest, checked_projected_pm_nearest
            from .native_nearest_linear import retain_native_nearest_linear, verified_native_nearest_linear

            if projection := checked_projected_pm_nearest(context,targets):
                out=time_field(source[context.variable],targets,"nearest").to_dataset()
                out.attrs=dict(source.attrs)
                out=record_nearest_producer(out,projection,context.variable)
                return finish(context,self.spec,out,dict(reference_used=False,method=self.method,
                    verified_native_pm_projection_utc_donors=True,temporal_extrapolation=False),started)

            if native := verified_native_nearest_linear(context,targets,successor="nearest"):
                out=time_field(source[context.variable],targets,"nearest").to_dataset()
                out.attrs=dict(source.attrs)
                detail=retain_native_nearest_linear(context,out,native,successor="nearest")
                result=finish(context,self.spec,out,dict(reference_used=False,method=self.method,**detail),started)
                # The generic finish merges parent attrs, but the previous
                # mask points to the unresampled UTC axis. Never revive it.
                result.data.dataset[context.variable].attrs.pop("recovery_mask",None)
                return result

            if median := checked_native_median_nearest(context,targets):
                out=time_field(source[context.variable],targets,"nearest").to_dataset()
                out.attrs=dict(source.attrs)
                out=record_nearest_producer(out,median,context.variable)
                return finish(context,self.spec,out,dict(reference_used=False,method=self.method,
                    verified_spatial_median_utc_nearest=True,temporal_extrapolation=False),started)

            if verified := checked_nearest_producer(context,targets):
                out=time_field(source[context.variable],targets,"nearest").to_dataset()
                out.attrs=dict(source.attrs)
                out=record_nearest_producer(out,verified,context.variable)
                return finish(context,self.spec,out,dict(reference_used=False,method=self.method,
                    **{NEAREST_RECEIPT:True},temporal_extrapolation=False),started)

            if weighted := native_weighted_nearest(context, targets, _exact_bounded_nearest):
                out, detail = weighted
                return finish(context, self.spec, out, dict(reference_used=False, method=self.method, **detail), started)
            bounded = _exact_bounded_nearest(source, context.variable, targets,
                    checked_station_recovery=self._checked_recovered_station(context),
                    station_target=context.parameters.get("verified_station_target"))
            if bounded is not None:
                live = context.sources[0].history
                if live and live[-1].method == "reconstruction.daily_month_mean":
                    return finish(context,self.spec,bounded,dict(reference_used=False,method=self.method,
                        preserved_original_intervals=True,temporal_interpolation_executed=False,
                        retained_calendar_daily_recovery_mask=True,selected_labels=bounded.sizes["time"]),started)
                from .exact_raster_uncertainty import native_sigma_at_identical_intervals
                from .semantic_raster_footprint import copy_after_live_semantic, copy_after_original_bounded_nearest

                bounded, geometry = copy_after_live_semantic(context, bounded)
                if not geometry:
                    bounded, geometry = copy_after_original_bounded_nearest(context,bounded)

                from .calendar_modeled_points import RASTER,attest_native_interval_selection

                scope=attest_native_interval_selection(context,bounded)
                extra={RASTER:scope} if scope else {}
                if kept := native_sigma_at_identical_intervals(context, bounded):
                    preserved, evidence = kept
                    return finish(context, self.spec, preserved, dict(reference_used=False,method=self.method,
                        preserved_original_intervals=True,temporal_interpolation_executed=False,
                        selected_labels=preserved.sizes['time'],**evidence,**geometry,**extra), started)
                if scope:
                    return finish(context,self.spec,bounded,dict(reference_used=False,method=self.method,
                         preserved_original_intervals=True,temporal_interpolation_executed=False,
                         selected_labels=bounded.sizes["time"],**geometry,**extra),started)
                return AlgorithmResult(EcoDataBundle(bounded),self.spec.id,
                    dict(reference_used=False,method=self.method,preserved_original_intervals=True,
                         temporal_interpolation_executed=False,selected_labels=bounded.sizes["time"], **geometry))
        if self.method == "linear":
            from .native_gp_raster_linear import verified_gp_raster_linear
            from .raster_linear_baseline_successor import evaluate

            if gp := verified_gp_raster_linear(context,targets):
                return evaluate(gp[0],"linear",self.spec,gp[1])
            _require_linear_regional_scope(source, source[context.variable])
        eqm_clock = _checked_eqm_instant_nearest(context,targets) if self.method == "nearest" else None
        verified_clock = eqm_clock
        selected = None
        daily_state = None
        residual = None
        projected = None
        if self.method == "linear":
            from .selected_raster_linear import instant_selected_scope, retain_selected_footprint
            from .raster_daily_state_xclim import checked_producer

            daily_state=checked_producer(context,targets)
            from .residual_raster_linear import checked_residual_linear

            residual=checked_residual_linear(context,targets)

            from .raster_new_clock_scopes import checked_pm_projection

            projected=checked_pm_projection(context,targets)
            selected = instant_selected_scope(context, targets)
            from .raster_linear_instant_scope import checked_scope
            verified_clock = checked_scope(context, targets)
            quantile_clock = _checked_quantile_instant_linear_clock(context, targets)
            if verified_clock is None:
                verified_clock = quantile_clock
            if selected is not None:
                verified_clock = selected["clock"]
            if daily_state is not None:
                verified_clock=daily_state.pop("clock_attrs")
            if residual is not None:
                verified_clock=residual["clock"]
            if projected is not None:
                verified_clock=projected[1]
        out=time_field(source[context.variable],targets,self.method).to_dataset()
        if verified_clock is not None:
            out.time.attrs.update(verified_clock)
        if self.method == "nearest":
            from ecodata.algorithms.raster_reconstruction_task import _utc_declared

            field = source[context.variable]
            if _utc_declared(source, field):
                # The fitted instant axis changes, but inherits a verified
                # UTC convention, never another date's interval endpoints.
                out.time.attrs.update({k: v for k,v in source.time.attrs.items()
                                       if k in {"time_basis", "timezone", "axis", "standard_name"}})
        out.attrs=dict(source.attrs)
        if self.method == "linear":
            from .native_nearest_linear import retain_native_nearest_linear, verified_native_nearest_linear

            scope=verified_native_nearest_linear(context,targets)
            if scope is not None:
                details=retain_native_nearest_linear(context,out,scope)
                return AlgorithmResult(EcoDataBundle(out),self.spec.id,dict(reference_used=False,method=self.method,**details))
        if eqm_clock is not None:
            provenance=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
            out.attrs.update(provenance)
            out[context.variable].attrs.update(provenance)
        report=dict(reference_used=False,method=self.method,
            extrapolation='forbidden; verified UTC brackets' if verified_clock is not None else 'nearest available endpoint',
            all_missing_trace='remains missing')
        if eqm_clock is not None:
            if source.attrs.get("bias_adjustment_applied")=="bias.xsdba_scaling":
                report["true_scaling_instant_scope"]=True
            elif source.attrs.get("bias_adjustment_applied")=="bias.xsdba_dqm":
                report["true_dqm_instant_scope"]=True
            else:
                report["true_quantile_instant_scope"]=True
        if selected is not None:
            out = retain_selected_footprint(source, out, context.variable)
            report["new_raster_linear_queries_after_exact_selection"] = selected["new"]
        if daily_state is not None:
            from .raster_daily_state_xclim import CLOCK

            out = retain_selected_footprint(source, out, context.variable)
            report[CLOCK]=daily_state
        if projected is not None:
            out = retain_selected_footprint(projected[0],out,context.variable)
            report["verified_pm_projected_new_UTC"]=projected[2]
        if residual is not None:
            out = retain_selected_footprint(residual["footprint"], out, context.variable)
            report["verified_independent_residual_raster_new_UTC"]=residual["new_queries"]
        from .raster_linear_baseline_successor import KEY,maintain_footprint

        if self.method == "linear":
            from .raster_linear_to_coarse import CLOCK, DETAIL_KEY, DETAIL_CLOCK, output as coarse_linear_output, scope as coarse_linear_scope

            if coarse := coarse_linear_scope(context,targets):
                from .open_source_spatial import finish

                out=coarse_linear_output(context,out,coarse)
                stamp=DETAIL_CLOCK if context.parameters.get(DETAIL_KEY) is True else CLOCK
                result=finish(context,self.spec,out,dict(report, **{stamp: True},
                    original_native_area_footprints_preserved=True, temporal_extrapolation=False),started)
                for name in ("uncertainty_variable", "uncertainty_scope", "ancillary_variables"):
                    result.data.dataset[context.variable].attrs.pop(name,None)
                return result
        if self.method == "linear" and context.parameters.get(KEY) is True:
            from .open_source_spatial import finish

            out=maintain_footprint(source,out)
            report["verified_bracketed_raster_anchors"]=True
            return finish(context,self.spec,out,report,started)
        return AlgorithmResult(EcoDataBundle(out),self.spec.id,report)


class VisibleAnchorResidual:
    """Coarse observed changes plus residuals from supplied fine anchor dates."""
    def __init__(self):
        self.spec=AlgorithmSpec('fusion.visible_anchor_residual','Visible fine-anchor residual transfer','1','multi_source_fusion',
            'available',('fine_sparse_raster','coarse_dense_raster'),('continuous',),input_contract=dict(source_arity=2,
                requires_parameters=['fine_index','residual_strength']),capabilities=('multi_source_fusion','temporal_detail_transfer'),
            backend='xarray spatial interpolation and pandas visible-anchor residual interpolation; not STARFM',license='BSD-3-Clause')
    def parameter_proposals(self,context,rng):
        if len(context.sources)!=2:return []
        if any(context.variable not in source.dataset or
               source.dataset[context.variable].dims != ('time', 'lat', 'lon') for source in context.sources):
            return []
        sizes=[s.dataset.sizes['lat']*s.dataset.sizes['lon'] for s in context.sources]
        if sizes[0]==sizes[1]:return []
        return [dict(fine_index=int(np.argmax(sizes)),residual_strength=float(a)) for a in [1.,rng.uniform(0,1)]]
    def compatibility(self,context):
        try:
            from .visible_pressure_anchor import checked_visible_pressure

            context,_ = checked_visible_pressure(context)
            targets=check(context,2);p=context.parameters;i=p.get('fine_index')
            if i not in (0,1) or not 0<=p.get('residual_strength',-1)<=1:raise ValueError('Explicit fine branch and bounded residual strength required')
            a=context.sources[i].dataset[context.variable];b=context.sources[1-i].dataset[context.variable]
            if len(a.lat)*len(a.lon)<=len(b.lat)*len(b.lon):raise ValueError('Fine branch must have higher spatial resolution')
            if a.attrs.get('physical_definition')!=b.attrs.get('physical_definition'):raise ValueError('Same physical variable required')
            from .visible_cubic_anchor_scope import check_actual_cubic_fine_clock
            check_actual_cubic_fine_clock(context,i,targets)
            from .station_rf_visible_epochs import before_visible
            before_visible(context,i,targets)
            from .visible_native_hourly_scope import checked_visible_clocks

            checked_visible_clocks(context,i,targets)
            from .visible_weighted_instant_scope import checked_visible_weighted_instants
            checked_visible_weighted_instants(context,i,targets)
            from .visible_bridge_clocks import checked_visible_bridge_clocks

            checked_visible_bridge_clocks(context,i,targets)
            from .station_rf_visible_selected import prepare as prepare_visible_forest

            prepare_visible_forest(context,i,targets)
            from .visible_native_monthly_means import checked_monthly_mean_pair

            checked_monthly_mean_pair(context,i,targets)
            from .anchor_daily_amount_support import daily_plan
            daily_plan(context, targets)
            return Compatibility(True,())
        except (ValueError,KeyError,TypeError,SchemaError) as exc:return Compatibility(False,(str(exc),))
    def run(self,context):
        from time import perf_counter

        started=perf_counter()
        if not self.compatibility(context).eligible:raise ValueError('Incompatible visible-anchor transfer')
        from .visible_pressure_anchor import checked_visible_pressure

        context,pressure=checked_visible_pressure(context)
        from .anchor_daily_amount_support import apply_daily, daily_plan

        if plan := daily_plan(context, context.parameters["raster_target_times"]):
            result, receipt = apply_daily(context, plan, self.spec, time_field)
            return AlgorithmResult(result, self.spec.id, receipt)
        p=context.parameters;i=p['fine_index']
        from .visible_native_monthly_means import checked_monthly_mean_pair,apply_monthly_mean_pair

        if monthly := checked_monthly_mean_pair(context,i,p["raster_target_times"]):
            return apply_monthly_mean_pair(context,i,monthly,self.spec,started)
        fine=context.sources[i].dataset[context.variable]
        coarse=context.sources[1-i].dataset[context.variable]
        from .visible_native_hourly_scope import checked_visible_clocks, record_visible, DETAIL_KEY

        native_scope=checked_visible_clocks(context,i,p["raster_target_times"])
        from .station_rf_visible_epochs import before_visible,visible_output as native_rf_output

        native_rf_scope=before_visible(context,i,p["raster_target_times"])
        from .visible_weighted_instant_scope import checked_visible_weighted_instants
        weighted_scope=checked_visible_weighted_instants(context,i,p["raster_target_times"])
        from .visible_bridge_clocks import checked_visible_bridge_clocks

        bridge_scope=checked_visible_bridge_clocks(context,i,p["raster_target_times"])
        from .station_rf_visible_selected import prepare as prepare_visible_forest, RECEIPT as VISIBLE_FOREST_FIT

        forest_scope=prepare_visible_forest(context,i,p["raster_target_times"])
        dates=pd.DatetimeIndex(p['raster_target_times']);all_dates=dates.union(pd.DatetimeIndex(fine.time.values)).sort_values()
        filled=time_field(coarse,all_dates,'linear')
        up=filled.interp(lat=fine.lat,lon=fine.lon,method='linear')
        residual=fine-up.sel(time=fine.time)
        detail=time_field(residual,dates,'linear')
        unsupported=int((~np.isfinite(detail)).sum())
        # No observed fine residual means zero asserted fine detail: retain the
        # independently observed coarse background, not fabricated subpixels.
        output=up.sel(time=dates)+p['residual_strength']*detail.fillna(0.)
        output=output.interp(lat=list(context.target_lat),lon=list(context.target_lon))
        output.attrs=dict(fine.attrs);ds=output.to_dataset(name=context.variable)
        fine_source=context.sources[i].dataset
        ds.attrs=dict(fine_source.attrs,data_role='cross_sensor_residual_reconstruction')
        from ecodata.algorithms.raster_reconstruction_task import _same_cell_bounds
        target=p.get('target_grid')
        same_centres=all(np.array_equal(fine[axis],ds[axis]) for axis in ('lat','lon'))
        geometry=target if isinstance(target,xr.Dataset) else fine_source
        native_support=same_centres and all(axis in geometry.coords and
            np.array_equal(geometry[axis],ds[axis]) for axis in ('lat','lon')) and _same_cell_bounds(fine_source,geometry)
        for axis in ('lat','lon'):
            # Bounds describe the pixels being predicted, not verification of
            # their estimates. Exact native geometry can retain its true bounds.
            ds[axis].attrs.pop('bounds',None)
            ds[axis].encoding.pop('bounds',None)
            if native_support:
                bounds=fine_source[axis].attrs.get('bounds') or fine_source[axis].encoding.get('bounds')
                if bounds in fine_source:
                    ds[bounds]=fine_source[bounds]
                    ds[axis].attrs['bounds']=bounds
        original_support=fine.attrs.get('spatial_semantics',fine_source.attrs.get('spatial_semantics'))
        for attrs in (ds.attrs,ds[context.variable].attrs):
            attrs.update(areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                         spatial_support_basis='interpolated coarse and residual centre values, without an areal observation operator',
                         source_role='model_estimate',ecodata_resource_provenance='model_estimate')
            if original_support:
                attrs['source_spatial_semantics']=original_support
                if not native_support or p.get(DETAIL_KEY) is not None:
                    attrs['spatial_semantics']='grid_estimate'
        if p.get(DETAIL_KEY) is not None:
            from .detail_utc_nearest import _retain_detail_recovery

            _retain_detail_recovery(fine_source,ds,context.variable)
        pressure_receipt={}
        if pressure is not None:
            ds=ds.assign_coords({pressure.name:pressure})
            ds.time.attrs.update(time_basis="UTC",timezone="UTC")
            pressure_receipt=dict(selected_pressure={"coordinate":pressure.name,"value":float(pressure.item()),
                "unit":pressure.attrs["units"]}, verified_independent_same_pressure_peer=True)
        receipt=dict(reference_used=False,residual_strength=p['residual_strength'],**pressure_receipt,
            coarse_background_fallback_cells=unsupported,destination_area_statistic_verified=False,
            coarse_consistency='UNKNOWN cross-sensor point-spread and observation-date differences',anchor_dates=[str(t) for t in fine.time.values])
        from .visible_finite_gap_noop import RECEIPT as FINITE_GAP, matching_output

        if complete := matching_output(context,ds,native_support):
            ds.time.attrs.update(time_basis="UTC",timezone="UTC")
            receipt[FINITE_GAP]=complete
        if weighted_scope is not None:
            ds.time.attrs.update(time_basis="UTC",timezone="UTC")
            # Fine-model sigma belongs to that fine estimate, not to the
            # final independently produced coarse/residual reconstruction.
            for key in ("uncertainty_variable","ancillary_variables"):
                ds[context.variable].attrs.pop(key,None)
            receipt.update(weighted_scope)
        if bridge_scope is not None:
            from .visible_total_sigma import record_bridged_visible_recipe

            ds.time.attrs.update(time_basis="UTC",timezone="UTC")
            receipt.update(bridge_scope)
            receipt.update(record_bridged_visible_recipe(context,i,bridge_scope,ds))
        if native_rf_scope is not None:
            receipt.update(native_rf_output(context,ds,native_rf_scope))
        if forest_scope is not None:
            if unsupported or not np.isfinite(ds[context.variable].values).all():
                raise SchemaError("Selected Visible forest cannot use coarse-only fallback or unfilled cells")
            ds.time.attrs.update(time_basis="UTC",timezone="UTC")
            receipt[VISIBLE_FOREST_FIT]=forest_scope
        if any(verified is not None for verified in (native_scope,weighted_scope,bridge_scope,native_rf_scope,forest_scope)):
            from ecodata.core.schemas import TransformRecord

            if native_scope is not None:
                receipt.update(record_visible(context,ds,native_scope))
            record=TransformRecord(self.spec.id,receipt,int(fine.size+coarse.size),int(ds[context.variable].size),perf_counter()-started)
            return AlgorithmResult(EcoDataBundle(ds,context.sources[i].history+(record,)),self.spec.id,receipt)
        return AlgorithmResult(EcoDataBundle(ds),self.spec.id,receipt)
