"""Daily station reconstruction adapters for the shared composition service.

Only visible observations and explicitly prior fitted state enter kernels.
Visible-mask probes are accounted separately; no SWAT response is inferred.
"""
from copy import deepcopy
from time import perf_counter

import numpy as np
import pandas as pd

from ecodata.algorithms.contracts import AlgorithmSpec, AlgorithmResult, Compatibility
from ecodata.algorithms.temporal_kernels import reconstruct
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle, TransformRecord


def gap_lengths(values):
    missing=~np.isfinite(values)
    starts=np.flatnonzero(missing & ~np.r_[False,missing[:-1]])
    ends=np.flatnonzero(missing & ~np.r_[missing[1:],False])+1
    result=np.zeros(len(values),int)
    for start,end in zip(starts,ends):result[start:end]=end-start
    return result


def visible_day_mask(values, rng, fraction=.1):
    """Original daily probe mask, reusable by single- and multi-source DAGs."""
    values=np.asarray(values);lengths=gap_lengths(values)
    unique,counts=np.unique(lengths[lengths>0],return_counts=True)
    if not len(unique):unique,counts=np.array([1]),np.array([1])
    wanted=max(12,int(np.isfinite(values).sum()*fraction));mask=np.zeros(len(values),bool)
    for start in rng.permutation(np.arange(1,len(values)-1)):
        size=int(rng.choice(unique,p=counts/counts.sum()));end=start+size
        if end>=len(values) or not np.isfinite(values[start-1:end+1]).all() or mask[max(0,start-1):end+1].any():continue
        mask[start:end]=True
        if mask.sum()>=wanted:break
    return mask,dict(zip(map(str,unique),counts.tolist()))


def _earlier_daily_fit(training_end, ds, field):
    """Compare an explicitly zoned forecast fit against the actual UTC archive, not local time."""
    from .raster_reconstruction_task import _utc_declared

    try:
        fit = pd.Timestamp(training_end)
        start = pd.Timestamp(ds.time.values[0])
        if pd.isna(fit) or pd.isna(start):
            return False
        if (fit.tzinfo is None) != (start.tzinfo is None):
            if not _utc_declared(ds, field):
                return False
            if fit.tzinfo is None:
                fit = fit.tz_localize("UTC")
            if start.tzinfo is None:
                start = start.tz_localize("UTC")
        return bool(fit < start)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        return False


def _already_complete_verified_station(context, plugin):
    """Decline repeat climatology only after actual exact interior station recovery."""
    from .station_series import _daily_units, _regular_times, _station_location
    from ecodata.engines.units import UnitEngine

    if (len(context.sources) != 1 or any(context.parameters.get(k) is not None for k in
        ("max_gap_days","target_grid","raster_target_times","target_time_frequency","timestamps"))):
        return None
    src, = context.sources
    now=src.history[-1] if src.history else None
    nearest=(now is not None and now.method=="baseline.temporal_nearest" and now.parameters.get("native_units_only") is True
             and now.parameters.get("input_spatial_semantics")=="point")
    forward=bool(now and now.method=="baseline.temporal_ffill" and now.parameters.get("native_units_only") is True
                 and now.parameters.get("input_spatial_semantics")=="point" and now.parameters.get("remaining_missing")==0)
    extreme=bool(now and now.method=="bias.xsdba_extreme" and now.parameters.get("backend")=="xsdba"
                 and now.parameters.get("method")=="ExtremeValues" and now.parameters.get("test_used_for_fitting") is False
                 and now.parameters.get("training_application_overlap")==0)
    if not (nearest or extreme or forward):
        return None
    ds=src.dataset; v=context.variable
    if not plugin.compatibility(context).eligible:
        return None
    f=ds[v]
    key=f.attrs.get("recovery_mask")
    mask=ds.get(key) if key else None
    if (f.dims!=("time",) or f.size>4096 or not np.isfinite(f).all() or bool((f<0).any())
            or ((nearest or forward) and (mask is None or mask.dims!=f.dims or mask.dtype.kind not in "bui"
                            or not np.isin(mask.values,[0,1]).all()
                            or int(mask.sum())!=now.parameters.get("filled") or not now.parameters.get("filled")
                            or mask.values[0] or mask.values[-1]))
            or (nearest and np.any(mask.values[:-1] & mask.values[1:]))):
        return None
    if extreme and (key or v+"__recovered" in ds or ds.attrs.get("bias_adjustment_applied")!=now.method
                 or ds.attrs.get("source_role") not in {"forecast","simulation","model_estimate"}
                 or now.parameters.get("application_samples")!=f.size):
        return None
    try:
        at=_station_location(ds,v)
        if forward:
            from .native_modeled_fallback import _declared_model
            from .station_series import _same_station

            target=context.parameters.get("verified_station_target")
            if not target or not _declared_model(ds,f):
                return None
            _same_station(at,target)
        if not at["source_id"] or any(wanted is not None and not np.array_equal(wanted,(at[axis],))
                   for axis,wanted in (("lat",context.target_lat),("lon",context.target_lon))):
            return None
        ticks=_regular_times(ds,f,np.timedelta64(1,"D"))
        _,bounds,_,_=_daily_units(ds,f,f.attrs["units"],ticks)
        if extreme and not pd.Timestamp(now.parameters["training_end"])<pd.Timestamp(bounds.values[0,0]):
            return None
        for k in ("unit","output_unit"):
            if (want:=context.model_constraints.get(k)) and UnitEngine().affine(f.attrs["units"],want)!=(1,0):
                return None
    except (ValueError, TypeError, KeyError, SchemaError):
        return None
    if forward:
        return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
            reason="已核验同站原生日量经向前补缺后全部完整，保留原 UTC 日界和补值掩码，不重复月气候补缺",
            reason_code="VERIFIED_DAILY_FORWARD_FILL_ALREADY_COMPLETE_FOR_MONTHLY",retained_values=f.size,
            retained_original_recovery_days=int(mask.sum()),recovery_executed=False)
    if extreme:
        return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
            reason="真实同站逐日极值校正已得到完整原期记录，没有新的日缺口可供月气候补缺",
            reason_code="VERIFIED_NATIVE_EXTREME_ALREADY_COMPLETE_FOR_MONTHLY",retained_values=f.size,
            fitted_or_executed=False)
    return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
        reason="真实同站隔离内缺日已补齐且保留原 UTC 日区间和上游补缺标记，不额外运行月气候补缺",
        reason_code="VERIFIED_STATION_NEAREST_ALREADY_COMPLETE_FOR_MONTHLY",retained_values=f.size,
        retained_original_recovery_days=int(mask.sum()),fitted_or_executed=False)


class DailyRecovery:
    def __init__(self,method):
        self.method=method
        self.spec=AlgorithmSpec("reconstruction.daily_"+method,"Daily "+method,"1",
            "temporal_reconstruction","available",("regular_daily_station",),("continuous",),
            capabilities=("daily_missing_recovery","retained_observation_protection"),
            input_contract=dict(source_arity=1,deterministic=True,state_complete=True,
                requires_fitted_state=method=='month_mean',
                parameter_domains=dict(max_gap_days=dict(type='integer', minimum=1,
                    source='observed_missing_run_lengths'))),
            backend="Existing reconstruct pandas/SciPy kernels; pandas fitted monthly mean",
            output_contract=dict(fixed_unit="mm/day"),
            notes="Point series only; no spatial downscaling or daily-total inference from subdaily input")

    def compatibility(self,context):
        from ecodata.algorithms.station_series import (
            _as_crs, _intervals, _regular_times, _same_station, _station_location, verified_station_estimate,
        )

        if len(context.sources) != 1:
            return Compatibility(False, ("Daily adapter needs a single upstream station series",))
        bundle = context.sources[0]
        ds=bundle.dataset;reasons=[]
        field = ds.get(context.variable)
        if ds.attrs.get("spatial_regridding_method") == "conservative" and ds.sizes.get("lat", 0) > 1:
            reasons.append("Conservative areal results are separate background, not real station input")
        if field is not None:
            point = field.attrs.get("spatial_semantics") == "point"
            try:
                if self.method == "month_mean":
                    from .calendar_modeled_points import actual_modeled_site

                    estimated = bool(actual_modeled_site(context))
                else:
                    from .scaled_daily_station_recovery import scope as native_scaled_station

                    estimated = (verified_station_estimate(bundle, context.variable, "daily_precipitation")
                                 or (self.method=="linear" and bool(native_scaled_station(context))))
                # Weighted point fusion normalizes a real station to a time axis
                # with scalar location. Admit that representation only after
                # verifying the station and its complete daily UTC support.
                scalar_point = point and field.dims == ("time",)
                if scalar_point:
                    if not all(axis in field.coords and field[axis].ndim == 0 for axis in ("lat", "lon")):
                        raise SchemaError("Time-only daily inputs need scalar station latitude and longitude")
                    actual = _station_location(ds, context.variable)
                    if not _as_crs(actual["crs"]).is_geographic:
                        raise SchemaError("Time-only daily inputs need geographic station latitude and longitude")
                if estimated or scalar_point or (point and context.parameters.get("verified_station_target")):
                    step = np.timedelta64(1, "D")
                    labels = _regular_times(ds, field, step)
                    _intervals(ds, labels, step, required=True)
                    if (target := context.parameters.get("verified_station_target")):
                        _same_station(_station_location(ds, context.variable), target)
            except (SchemaError, ValueError, TypeError, KeyError) as exc:
                estimated = False
                reasons.append(str(exc))
            if not (point or estimated) or any(field.attrs.get(k)!=v for k,v in {
                    "units":"mm/day", "physical_variable":"precipitation_amount", "temporal_semantics":"accumulation",
            }.items()):
                reasons.append("Explicit point daily precipitation or verified modeled point precipitation in mm/day required")
        if field is None or field.dims not in {("time",), ("time","lat","lon")}:
            reasons.append("Daily adapter needs one time axis at an explicitly located station")
        elif field.dims != ("time",) and (ds.sizes['lat']!=1 or ds.sizes['lon']!=1):
            reasons.append("Only one actual station is supported, not a manufactured spatial field")
        elif len(ds.time)<2 or ds.time.dtype.kind!="M" or not np.all(np.diff(ds.time.values)==np.timedelta64(1,'D')):
            reasons.append("Explicit regular daily timestamps required")
        if self.method=='month_mean':
            state=context.parameters.get('fitted_state')
            if state is None or 'month_mean' not in state:
                reasons.append("Prior fitted monthly state required")
            elif not reasons and not _earlier_daily_fit(state.attrs.get("training_end"), ds, field):
                reasons.append("Fitted history must precede reconstruction input")
            elif not reasons and "retained_entity_id" in state.attrs:
                from .resource_preparation import _entity

                if (str(_entity(ds)) != state.attrs["retained_entity_id"]
                        or ({"retained_latitude", "retained_longitude"} <= set(state.attrs)
                            and (float(ds.lat.item()), float(ds.lon.item()))
                            != (state.attrs["retained_latitude"], state.attrs["retained_longitude"]))):
                    reasons.append("Fitted history belongs to a different station or position")
        return Compatibility(not reasons,tuple(reasons))

    def no_operation(self, context):
        if self.method=="nearest" and "_workflow_calendar_window" in context.parameters:
            from .native_preprocessed_ratio import NEAR_PHASE
            if context.parameters.get(NEAR_PHASE) is True:
                return None  # A frozen phase without gaps stays unchanged while the earlier ratio can run.
        cutoff = context.parameters.get("max_gap_days")
        if cutoff is not None and (type(cutoff) != int or cutoff < 1):
            return None
        if self.method == "month_mean":
            from .verified_daily_recovery_output import already_complete_calendar_baseline

            return (_already_complete_verified_station(context, self)
                    or already_complete_calendar_baseline(context, method="month_mean"))
        if not context.parameters.get("verified_station_target") or not self.compatibility(context).eligible:
            return None
        ds = context.sources[0].dataset
        values = np.asarray(ds[context.variable].values)
        if np.isfinite(values).all() and (values >= 0).all():
            return dict(status="SKIPPED_NO_NEW_INFORMATION", reason="已核验的单站日序列没有缺口；保留上游结果，不执行重复补缺",
                        preserved_source_index=0, retained_values=int(values.size), fitted_or_executed=False)
        return None

    def run(self,context):
        check=self.compatibility(context)
        if not check.eligible:raise ValueError(str(check.reasons))
        ds=context.sources[0].dataset;var=context.variable
        values=ds[var].values.reshape(-1).copy();times=pd.DatetimeIndex(ds.time.values)
        finite=np.isfinite(values)
        if np.isinf(values).any() or (values[finite]<0).any():raise ValueError("Illegal visible precipitation")
        cutoff=context.parameters.get('max_gap_days')
        if cutoff is not None and (type(cutoff)!=int or cutoff<1):raise ValueError("Positive integer gap cutoff required")
        if self.method=='month_mean':
            state=context.parameters['fitted_state'];means=np.asarray(state.month_mean)
            if means.shape!=(12,) or not np.isfinite(means).all() or (means<0).any():raise ValueError("Invalid fitted monthly means")
            prediction=means[times.month-1]
        elif finite.all():
            prediction=values
        elif self.method=="ffill":
            if not finite.any():raise ValueError("Forward fill needs at least one actual prior value")
            prediction=pd.Series(values,index=times).ffill().to_numpy()
        else:prediction=reconstruct(pd.Series(values,index=times),self.method).to_numpy()
        selected=~finite
        if cutoff is not None:selected &= gap_lengths(values)<=cutoff
        from .daily_grid_station_statistics import extrema_gap_limit

        if (bounded_extrema:=extrema_gap_limit(context,self.method)) is not None:
            visible=np.flatnonzero(finite)
            if visible.size<2:
                raise ValueError("Extremum-to-daily recovery needs actual visible station-model donors on both sides")
            steps=np.arange(len(values))
            selected &= (gap_lengths(values)<=bounded_extrema)&(steps>visible[0])&(steps<visible[-1])
        values[selected]=prediction[selected]
        output=ds.copy(deep=True)
        output[var].values=values.reshape(ds[var].shape)
        assert np.array_equal(output[var].values.reshape(-1)[finite],ds[var].values.reshape(-1)[finite])
        recovered = (~finite & np.isfinite(values)).reshape(ds[var].shape)
        confidence = {}
        mask_name = ds[var].attrs.get("recovery_mask", var+"__recovered")
        if recovered.any():
            sigma_name = context.parameters.get("uncertainty_variable", "uncertainty")
            sigma = ds.get(sigma_name)
            if (sigma_name != var and sigma is not None and sigma.dims == ds[var].dims
                    and sigma.attrs.get("uncertainty_kind") == "standard_deviation"
                    and sigma.attrs.get("uncertainty_for_variable", var) == var):
                # No previously declared uncertainty describes these new
                # daily estimates, including a copied value from another day.
                output[sigma_name] = sigma.where(~recovered)
                confidence = dict(estimated_recovery_uncertainty=False,
                                  uncertainty_scope="unchanged_original_values_only")
            previous = ds.get(mask_name)
            if (previous is None and "recovery_mask" in ds[var].attrs) or (previous is not None and (
                    previous.dims != ds[var].dims or previous.dtype.kind not in "biu"
                    or not np.isin(previous.values, [0,1]).all())):
                raise ValueError("Original-data recovery mask is missing or invalid")
            if previous is not None:
                recovered |= previous.values.astype(bool)
            output[mask_name] = (ds[var].dims, recovered.astype("uint8"))
            output[var].attrs["recovery_mask"] = mask_name
            if self.method=="nearest":
                from .native_preprocessed_ratio import DAILY_NEAR_MARKER
                output[var].attrs[DAILY_NEAR_MARKER] = "native_daily_nearest_replacement"
        report = dict(method=self.method,max_gap_days=cutoff,filled=int(np.isfinite(values).sum()-finite.sum()),
            input_spatial_semantics=ds[var].attrs.get("spatial_semantics"), retained_values_unchanged=True,
            remaining_missing=int((~np.isfinite(values)).sum()), no_op=bool(finite.all()),
            fitted_on='explicit prior state' if self.method=='month_mean' else 'no fit', **confidence)
        if self.method == 'month_mean' and report['filled']:
            from .daily_calendar_recovery_prior import verified_prior_receipt

            from .calendar_modeled_points import actual_modeled_site

            modeled_site = bool(actual_modeled_site(context))
            if prior := verified_prior_receipt(context, state, matched_modeled_point=modeled_site):
                report['verified_calendar_recovery_prior'] = prior
            if modeled_site:
                report['verified_modeled_precipitation_site_not_measured'] = True
        record = TransformRecord(self.spec.id, report, ds[var].size, output[var].size)
        return AlgorithmResult(EcoDataBundle(output, context.sources[0].history + (record,)), self.spec.id, report)



class DailyPortraitScoring:
    """Same parallel score aggregation, with actual single-series anchor probes."""
    from ecodata.algorithms.composition_scoring import ParallelPortraitScoring as _Shared
    score=_Shared.score
    receipt=_Shared.receipt
    local_key=staticmethod(_Shared.local_key)

    def __init__(self,engine,declaration):
        from ecodata.algorithms.composition_decision import Composition
        started=perf_counter()
        if set(declaration)!={'weights','evidence'} or not declaration['evidence']:
            raise ValueError('Daily parallel scores need explicit weights/evidence')
        weights=declaration['weights']
        if set(weights)!={'data','model','collaboration'} or any(not np.isfinite(v) or v<0 for v in weights.values()) or sum(weights.values())<=0:
            raise ValueError('Invalid daily route weights')
        self.weights={k:float(v)/sum(weights.values()) for k,v in weights.items()}
        if self.weights['collaboration']!=0:
            raise ValueError('Daily collaboration is diagnostic only; no self-relative bonus')
        self.evidence=declaration['evidence'];self.reference=None;self.reference_probes=[]
        self.probes=[];self.responses={};self.executions=0;self.kernel_calls=0
        self.scope='Internal visible-day holdout; three-portrait engineering suitability, not measured SWAT sensitivity'
        self.unsupported=None
        if len(engine.ids)!=1 or len(engine.fields)!=1:raise ValueError('Daily scorer requires a single field/station')
        field=engine.fields[0];req=field['request'];var=field['variable'];key=engine.ids[0]
        state=field['contexts'][key].parameters.get('fitted_state')
        if state is None or 'scale' not in state:raise ValueError('Prior training normalization state required')
        scale=float(state.scale)
        if not np.isfinite(scale) or scale<=0:raise ValueError('Positive training-only scale required')
        local=deepcopy(engine.request);local['composition'].pop('parallel_scoring')
        parsed=[];holds=[]
        rng=np.random.default_rng(704)
        for role,original in [('primary',engine.sources[key]),*engine.resources]:
            ds=original.copy(deep=True)
            if role=='primary':
                values=ds[var].values[:,0,0]
                mask,length_counts=visible_day_mask(values,rng)
                if not mask.any():raise ValueError('No independent visible-day probe cohort')
                truth=values[mask].copy();values[mask]=np.nan
                holds=np.flatnonzero(mask)
                self.probes.append(dict(window='all',withheld_indices=holds.tolist(),truth=truth.tolist(),
                    normalization='prior training precipitation standard deviation',scale=scale,
                    original_gap_lengths=length_counts,
                    hidden_validation_or_test_labels_accessed=False))
            parsed.append((role,ds))
        probe=Composition(parsed,local,engine.registry)
        if probe.count>512:raise ValueError('Narrow explicit daily grammar to <=512 real probes')
        for index in range(probe.count):
            genome=probe.decode(index);plan=probe.plan(genome);self.executions+=1
            try:
                ds,_,trace,checks=probe.execute(genome)
                self.kernel_calls+=sum(t.get('kernel_calls',0) for t in trace)
                predicted=ds[var].values[:,0,0][holds];error=float(np.sqrt(np.mean((predicted-truth)**2)))
                bias=float(abs(np.mean(predicted-truth))/scale)
                state_metrics=engine.states(ds,field['contexts'][key])
                # This registered metric is explicitly an input-volume proxy, not model error.
                state_metrics['expected_error']=bias
                model=engine.score(field,final=state_metrics,cost=probe.steps(genome))
                from ecodata.algorithms.composition_scoring import visible_response
                response=visible_response(error,scale,model['score_interval'],evidence=self.evidence,
                    probe_prediction=predicted.tolist(),normalized_absolute_volume_bias=bias,model_terms=model['terms'],
                    state_transitions=trace,coordination=checks)
            except (ValueError,KeyError,TypeError,IndexError) as exc:response=dict(status='UNKNOWN',reason=str(exc))
            self.responses[('all',self.local_key(plan,'all'))]=response
        self.seconds=perf_counter()-started
