"""Optional xclim daily statistics; no changes to the existing interval resampler."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmSpec, Compatibility
from ecodata.algorithms.open_source_spatial import finish
from ecodata.algorithms.open_source_stations import installed
from ecodata.core.exceptions import SchemaError


_VERIFIED_DAILY_STATION_RATIO_RATE = object()
_DAILY_RAIN_REPAIR_LABELS = {"daily_nearest":"nearest", "daily_ffill":"forward-fill", "daily_linear":"linear"}
_COMPLETE_MONTH_REPAIRS = {"daily_ffill", "daily_linear"}


def _actual_station_ratio_rate(context):
    if context.parameters.get("_verified_daily_station_ratio_rate") is not _VERIFIED_DAILY_STATION_RATIO_RATE:
        return None
    source = context.sources[0].dataset
    a = source[context.variable]
    if (a.attrs.get("units") != "mm/day" or a.attrs.get("spatial_semantics") != "point"
            or a.dims != ("time","lat","lon") or a.sizes["lat"] != 1 or a.sizes["lon"] != 1):
        raise SchemaError("Verified station daily-rate aggregation requires an actual mm/day single-station series")
    return source


def _verified_affine_monthly(context):
    from .xclim_monthly_support import _one_month

    p=context.parameters
    if p.get("_station_affine_native_monthly") is not True:
        return None
    source=_actual_station_ratio_rate(context)
    if source is None:
        return None
    a=source[context.variable]
    if (not _one_month(p.get("target_frequency"))
            or (p.get("statistic"),p.get("temporal_semantics"))!=("mean","interval_mean")
            or a.attrs.get("temporal_semantics") not in {"accumulation","rate","interval_mean"}
            or a.attrs.get("physical_variable")!="precipitation_amount"):
        raise SchemaError("Affine mixed-station calendar needs actual daily mm/day rates averaged over whole UTC months, not sums of rates")
    count=p.get("_station_ratio_executed_fill_count")
    if type(count) is not int or count<1:
        raise SchemaError("Affine station monthly statistics need genuine model-filled original missing days")
    return source


def _actual_prior_station_ratio_rate(context):
    """Recognize a live prior-series product without treating its rate as an amount."""
    from ecodata.engines.units import UnitEngine

    source = context.sources[0]
    if not source.history:
        return None
    method = source.history[-1].method
    if (method not in {"bias.prior_series_ratio", "bias.prior_series_monthly_ratio"}
            or source.dataset.attrs.get("calibration_signature") != method.removeprefix("bias.")):
        return None
    field = source.dataset[context.variable]
    if (field.dims != ("time","lat","lon") or (field.sizes["lat"],field.sizes["lon"]) != (1,1)
            or field.attrs.get("spatial_semantics") not in {"point","point_estimate"}
            or field.attrs.get("physical_variable") not in {"precipitation_amount","rainfall_amount","precipitation_flux","rainfall_flux"}
            or not field.attrs.get("units")):
        return None
    try:
        UnitEngine().affine(field.attrs["units"],"mm/day")
    except (ValueError,TypeError,KeyError,SchemaError):
        return None
    return method


def _verified_rain_monthly_integral(context):
    """Recognize the only additional scoped integral: verified daily UTC mm/day to monthly mm."""
    from pandas.tseries.frequencies import to_offset

    options = context.parameters
    if options.get("statistic") != "accumulation":
        return False
    field = context.sources[0].dataset[context.variable]
    repairs = _actual_daily_repair_station_rate(context)
    fallback = _actual_daily_station_fallback(context)
    prior = _actual_prior_station_ratio_rate(context) == "bias.prior_series_ratio"
    live_fill = repairs is not None and repairs[2] in _COMPLETE_MONTH_REPAIRS
    if not (prior or live_fill or (fallback is not None and fallback[1])):
        return False
    if options.get("temporal_semantics", field.attrs.get("temporal_semantics")) != "rate":
        return False
    source_meanings = {"rate", "interval_mean"} if prior else {"rate", "interval_mean", "accumulation"}
    if (context.model_constraints.get("output_unit") != "mm" or field.attrs.get("units") != "mm/day"
            or field.attrs.get("temporal_semantics") not in source_meanings
            or to_offset(options["target_frequency"]) != pd.offsets.MonthBegin(1)):
        prefix = "Prior ratio" if prior else "Recovered station"
        raise SchemaError(prefix + " rain-rate integration requires actual daily mm/day means, monthly periods, and explicit mm output")
    return True


def _actual_daily_repair_station_rate(context):
    """Identify actually executed daily recovery, not a marked file."""
    source = context.sources[0]
    if (not source.history or not source.history[-1].method.startswith("reconstruction.")
            or source.history[-1].method.removeprefix("reconstruction.") not in _DAILY_RAIN_REPAIR_LABELS):
        return None
    field = source.dataset[context.variable]
    if (field.dims != ("time","lat","lon") or (field.sizes["lat"],field.sizes["lon"]) != (1,1)
            or field.attrs.get("spatial_semantics") not in {"point","point_estimate"}
            or field.attrs.get("physical_variable") != "precipitation_amount"
            or field.attrs.get("units") != "mm/day"):
        return None
    return (source.dataset, source.history[-1].parameters.get("filled"),
            source.history[-1].method.removeprefix("reconstruction."))


_CALENDAR_RECOVERY = "reconstruction.daily_month_mean"


def _verified_calendar_recovery_integral(context):
    """Use only actual verified complete prior-filled daily depths for this new edge."""
    from pandas.tseries.frequencies import to_offset
    from .verified_daily_recovery_output import verified_daily_recovery_output

    source = context.sources[0]
    if not (source.history and source.history[-1].method == _CALENDAR_RECOVERY):
        return None
    options = context.parameters
    if options.get("statistic") not in {"sum", "accumulation"}:
        return None
    if (options.get("statistic") != "accumulation"
            or options.get("temporal_semantics") != "rate"
            or to_offset(options["target_frequency"]) != pd.offsets.MonthBegin(1)
            or context.model_constraints.get("output_unit") != "mm"):
        raise SchemaError("Calendar-climatology xclim rain integration requires true daily mm/day rates, complete UTC calendar months, and explicit mm output")
    verified = verified_daily_recovery_output(context, _CALENDAR_RECOVERY)
    if verified is None:
        raise SchemaError("Calendar-climatology xclim integration requires a separately verified same-station target and complete earlier independent measured calendar")
    return verified


def _actual_daily_station_fallback(context):
    source = context.sources[0]
    if not source.history or source.history[-1].method != "fusion.series_missing_fallback":
        return None
    field = source.dataset[context.variable]
    if not (field.dims == ("time", "lat", "lon") and field.shape[1:] == (1,1)
            and field.attrs.get("spatial_semantics") == "point"
            and field.attrs.get("physical_variable") == "precipitation_amount"
            and field.attrs.get("units") in {"mm", "mm/day"}):
        return None
    return source.dataset, source.history[-1].parameters.get("verified_daily_observation_fallback")


def _carry_independent_fallback_days(output, periods, proof):
    starts, ends, coverage = periods
    dates = np.asarray(proof["replaced_utc_days"], dtype="datetime64[ns]")
    counts = np.array([np.count_nonzero((start <= dates) & (dates < end))
                      for start,end in zip(starts.values,ends.values)],dtype=np.int32)
    if len(np.unique(dates)) != len(dates) or counts.sum() != len(dates) or (counts > coverage).any():
        raise SchemaError("Independent fallback dates do not match the real monthly UTC totals")
    dims = ("time","lat","lon")
    output["independent_fallback_observed_day_count"] = (dims,counts[:,None,None],
        {"units":"1","source_id":proof["fallback_source_id"],"long_name":"days obtained from independent original measurements"})
    output["retained_primary_observed_day_count"] = (dims,(np.asarray(coverage)-counts)[:,None,None],
        {"units":"1","source_id":proof["primary_source_id"],"long_name":"days retained from primary original measurements"})
    output["independent_fallback_observed_utc_day"] = ("fallback_observed_record",dates,
        {"time_basis":"UTC","source_id":proof["fallback_source_id"]})
    return dict(proof, per_period_fallback_observed_day_count=counts.tolist(),
                per_period_primary_observed_day_count=(np.asarray(coverage)-counts).tolist())


def _carry_station_rate_days(source, output, variable, periods, immediate_fill_count, *, prefix="station_grid"):
    """Retain traceable original UTC dates rather than attaching a daily mask to the new monthly axis."""
    from .station_grid_fusion import canonical_daily_bounds, declared_utc_day

    source = canonical_daily_bounds(source)
    declared_utc_day(source, variable)
    field = source[variable]
    name = field.attrs.get("recovery_mask")
    mask = source.get(name) if name else None
    if (mask is None or mask.dims != field.dims or mask.dtype.kind not in "biu"
            or not np.isin(mask.values, (0,1)).all()):
        raise SchemaError("Verified daily station aggregation requires the executed binary recovery-day mask")
    starts, ends, coverage = periods
    days = source.time_bounds.values[:,0]
    flagged = days[np.asarray(mask.values[:,0,0],dtype=bool)]
    if type(immediate_fill_count) is not int or len(flagged) != immediate_fill_count:
        # A derived station path can carry older estimates or independent
        # measured fills. The aggregate mean is still valid, but the
        # combined mask is not a count of this ratio model's own fills.
        return None
    restored = np.array([np.count_nonzero((day <= flagged) & (flagged < stop))
                         for day, stop in zip(starts.values, ends.values)],dtype=np.int32)
    if restored.sum() != len(flagged):
        raise SchemaError("Station recovered days lack their actual calendar-period support")
    count_dims = ("time","lat","lon")
    output[prefix+"_estimated_day_count"] = (count_dims,restored[:,None,None],
        {"units":"1","long_name":"number of actual input days filled by model-based estimation"})
    retained = np.asarray(coverage,dtype=np.int32) - restored
    output[prefix+"_retained_day_count"] = (count_dims,retained[:,None,None],
        {"units":"1","long_name":"number of retained original station days used"})
    output[prefix+"_filled_utc_day"] = (prefix+"_recovered_record",flagged,
        {"time_basis":"UTC","long_name":"start of each actual upstream day with a model-estimated station fill"})
    return dict(filled_utc_days=[str(pd.Timestamp(day).date()) for day in flagged],
                per_period_estimated_day_count=restored.tolist(),
                per_period_retained_station_day_count=retained.tolist(),
                estimates_are_not_observations=True)


class XclimStatisticsPlugin:
    def __init__(self):
        self.spec = AlgorithmSpec(
            "temporal.xclim_statistics", "xclim daily semantic statistics", installed("xclim") or "missing",
            "temporal_statistics", "available" if installed("xclim") else "dependency_missing",
            ("time_series", "time_grid"), ("continuous", "accumulation", "flux"),
            license="Apache-2.0", backend="xclim", source_url="https://github.com/Ouranosinc/xclim",
            capabilities=("temporal_statistical_aggregation", "temporal_event_statistics"),
            preconditions=("explicit_units", "regular_daily", "declared_statistic", "declared_temporal_semantics"),
            temporal_requirements=("daily contiguous; NaNs require explicit handling before this adapter",),
            runtime_requirements=("xclim==0.59.1; isolated subprocess",),
            input_contract={"source_arity": 1, "operations": ["mean", "sum", "min", "max", "duration", "frequency", "accumulation"], "requires_parameters": ["statistic", "target_frequency"], "parameter_domains": {"statistic": ["mean", "sum", "min", "max", "duration", "frequency", "accumulation"], "target_frequency": {"type": "string"}, "temporal_semantics": ["state", "interval_mean", "interval_total", "rate"], "threshold": {"type": "string"}, "comparison": [">", ">=", "<", "<="], "ape_complete_periods": [True, False], "ape_daily_window": {"type": "object"}}},
            output_contract={"kind": "time_statistics", "units": "upstream-derived"},
            verification_evidence=("tests/test_algorithm_library_v2.py",),
            official_entry_point="xclim.indices.generic.select_resample_op/threshold_count/spell_length_statistics",
            verification_status="VERIFIED" if installed("xclim") == "0.59.1" else "UNVERIFIED")

    def compatibility(self, context):
        try:
            local = self.prepare_daily_input(context)
        except (SchemaError, ValueError, TypeError, KeyError) as exc:
            return Compatibility(False, (str(exc),))
        return self._compatibility(local)

    @staticmethod
    def prepare_daily_input(context, *, record_use=False):
        if "ape_daily_window" not in context.parameters:
            return context
        from .daily_resources import resolve_daily_window

        return resolve_daily_window(context, record_use=record_use)

    def _compatibility(self, context):
        reasons = []
        if self.spec.status != "available" or context.semantic_type not in self.spec.semantic_types:
            reasons.append("Unavailable backend or incompatible semantics")
        if not context.sources or context.variable not in context.sources[0].dataset:
            return Compatibility(False, ("INPUT_REQUIREMENT_MISSING: variable",))
        a = context.sources[0].dataset[context.variable]
        p = context.parameters
        if not a.attrs.get("units") or "time" not in a.coords:
            return Compatibility(False, ("INPUT_REQUIREMENT_MISSING: units and time",))
        try:
            times = pd.DatetimeIndex(a.time.values)
            if len(times) < 2 or not np.all(np.diff(times.values.astype("datetime64[ns]")) == np.timedelta64(1, "D")):
                reasons.append("Only contiguous daily input verified; use existing interval resampler first")
            if not p.get("target_frequency"):
                reasons.append("INPUT_REQUIREMENT_MISSING: target_frequency")
            else:
                offset = pd.tseries.frequencies.to_offset(p["target_frequency"])
                if (times[0] + offset) - times[0] < pd.Timedelta(days=1):
                    reasons.append("Statistics cannot refine daily inputs")
        except (ValueError, TypeError):
            reasons.append("Invalid time or target_frequency")
        if not np.isfinite(a.values).all():
            reasons.append("Missing/invalid samples: explicit missing-data decision required; no silent skip")
        operation = p.get("statistic")
        if operation not in self.spec.input_contract["operations"]:
            reasons.append("INPUT_REQUIREMENT_MISSING: supported statistic")
        meaning = p.get("temporal_semantics", a.attrs.get("temporal_semantics"))
        from .raster_daily_state_xclim import checked_consumer

        try:
            checked_consumer(context)
        except (ValueError,TypeError,KeyError) as exc:
            reasons.append(str(exc))
        if meaning not in {"state", "interval_mean", "interval_total", "rate"}:
            reasons.append("INPUT_REQUIREMENT_MISSING: confirmed temporal_semantics")
        if operation == "sum" and meaning != "interval_total":
            reasons.append("sum requires interval totals; do not sum temperature or rates")
        if operation == "sum" and _actual_station_ratio_rate(context) is not None:
            reasons.append("Actual station daily values are rates in mm/day; do not relabel them as interval totals")
        if (operation in {"sum","accumulation"} and meaning == "interval_total"
                and _actual_prior_station_ratio_rate(context) is not None):
            reasons.append("Prior station ratio calibration yields actual daily rates; do not relabel them as interval totals")
        try:
            _verified_rain_monthly_integral(context)
            _verified_calendar_recovery_integral(context)
            _verified_affine_monthly(context)
        except (SchemaError, ValueError, KeyError, TypeError) as exc:
            reasons.append(str(exc))
        repairs = _actual_daily_repair_station_rate(context)
        fallback = _actual_daily_station_fallback(context)
        from .xclim_monthly_support import _one_month

        if operation in {"sum","accumulation"} and meaning == "interval_total":
            if repairs is not None:
                label = _DAILY_RAIN_REPAIR_LABELS[repairs[2]]
                reasons.append(f"Actual daily {label} output contains rates in mm/day; do not relabel them as interval totals")
            if fallback is not None and a.attrs.get("units") == "mm/day":
                reasons.append("Independent daily fallback output contains rates in mm/day; do not relabel them as interval totals")
        if (fallback is not None and _one_month(p.get("target_frequency")) and operation in {"mean","sum","accumulation"}
                and not fallback[1]):
            reasons.append("Monthly station fallback needs actual same-station daily support and two independent original measured sources")
        if meaning in {"interval_total", "rate"} and a.attrs.get("units") in {"K", "degC", "degree_Celsius"}:
            reasons.append("Temperature is a state, not an accumulated total or rate")
        if operation == "accumulation" and meaning not in {"rate", "interval_total"}:
            reasons.append("accumulation requires a rate or interval totals")
        if operation == "mean" and meaning == "interval_total":
            reasons.append("Totals need explicit interval-total aggregation, not mean")
        if operation in {"duration", "frequency"} and not p.get("threshold"):
            reasons.append("INPUT_REQUIREMENT_MISSING: threshold with units")
        derived_unit = {"duration": "d", "frequency": "1"}.get(operation)
        if derived_unit and context.model_constraints.get("output_unit") != derived_unit:
            reasons.append("INPUT_REQUIREMENT_MISSING: explicit derived output_unit=" + derived_unit)
        if operation == "accumulation" and meaning == "rate" and not context.model_constraints.get("output_unit"):
            reasons.append("Rate integration requires an explicit output_unit contract")
        if p.get("comparison", ">=") not in {">", ">=", "<", "<="}:
            reasons.append("Unsupported threshold comparison")
        return Compatibility(not reasons, tuple(reasons), ("Incomplete edge periods are reported, not assumed complete",))

    def run(self, context):
        if "ape_daily_window" in context.parameters:
            context = self.prepare_daily_input(context)
        check = self._compatibility(context)
        if not check.eligible:
            raise SchemaError("; ".join(check.reasons))
        started = perf_counter()
        a = context.sources[0].dataset[context.variable]
        p = context.parameters
        options = {k: p[k] for k in ("statistic", "target_frequency", "threshold", "comparison") if k in p}
        options["temporal_semantics"] = p.get("temporal_semantics", a.attrs.get("temporal_semantics"))
        periods = None
        affine_monthly=_verified_affine_monthly(context)
        calendar = _verified_calendar_recovery_integral(context)
        integrated_rate = _verified_rain_monthly_integral(context) or calendar is not None
        repairs = _actual_daily_repair_station_rate(context)
        fallback = _actual_daily_station_fallback(context)
        from .xclim_monthly_support import _one_month

        scoped_month = (_one_month(options["target_frequency"])
                        and options["statistic"] in {"mean","sum","accumulation"}
                        and ((repairs is not None and repairs[2] in _COMPLETE_MONTH_REPAIRS) or fallback is not None))
        if p.get("ape_complete_periods") or integrated_rate or scoped_month or affine_monthly is not None:
            from .ape_capabilities import complete_daily_periods

            meaning = options["temporal_semantics"]
            observed_depth_total = (scoped_month and fallback is not None
                                    and (options["statistic"], meaning, a.attrs.get("units"))
                                        == ("accumulation", "interval_total", "mm"))
            if (not integrated_rate and not observed_depth_total
                    and (options["statistic"], meaning) not in {("sum", "interval_total"), ("mean", "interval_mean")}):
                raise SchemaError("APE period aggregation requires interval totals or interval means with a matching statistic")
            try:
                source = context.sources[0].dataset
                if integrated_rate or scoped_month or affine_monthly is not None:
                    from .station_grid_fusion import canonical_daily_bounds, declared_utc_day

                    source = canonical_daily_bounds(source)
                    declared_utc_day(source, context.variable)
                    stamps = pd.DatetimeIndex(a.time.values)
                    if not (stamps == stamps.normalize()).all() or (a.values < 0).any():
                        raise SchemaError("Monthly station rain statistics require nonnegative daily UTC input labelled at midnight")
                periods = complete_daily_periods(source, a, options["target_frequency"])
            except (ValueError, TypeError) as exc:
                raise SchemaError(str(exc)) from exc
        with tempfile.TemporaryDirectory(prefix="ecodata_xclim_") as directory:
            folder = Path(directory)
            a.to_netcdf(folder / "input.nc", engine="h5netcdf")
            (folder / "options.json").write_text(json.dumps(options), encoding="utf-8")
            runner = Path(__file__).resolve().parents[3] / "tools/run_xclim_statistics.py"
            proc = subprocess.run([sys.executable, str(runner), str(folder)], capture_output=True, text=True, timeout=120)
            if proc.returncode:
                raise SchemaError("Official xclim statistics failed: " + proc.stderr[-2000:])
            with xr.open_dataset(folder / "output.nc", engine="h5netcdf") as ds:
                output = ds.load()
        output = output.rename({"result": context.variable})
        if not np.isfinite(output[context.variable].values).all():
            raise SchemaError("xclim produced nonfinite statistics")
        field = output[context.variable]
        field.attrs["xclim_target_frequency"] = str(options["target_frequency"])
        if periods is not None:
            starts, ends, counts = periods
            actual = output.contributing_sample_count
            if (not np.array_equal(output.time.values, starts.values)
                    or not bool((actual == xr.DataArray(counts, dims=("time",),
                                                        coords={"time": output.time})).all())
                    or output[context.variable].attrs.get("units") != ("mm" if integrated_rate else a.attrs["units"])):
                raise SchemaError("xclim period labels, coverage or units differ from the declared interval contract")
            output["time_bounds"] = (("time", "bounds"), np.stack([starts.values, ends.values], axis=1))
            output.time.attrs["bounds"] = "time_bounds"
            output[context.variable].attrs["temporal_semantics"] = "interval_total" if integrated_rate else meaning
            if integrated_rate:
                # Each proven interval is exactly one day; integrate the daily
                # rate and independently check the official xclim worker output.
                oracle = a.resample(time=options["target_frequency"]).sum().values
                if not np.allclose(field.values, oracle, rtol=1e-12, atol=0):
                    raise SchemaError("xclim monthly total disagrees with the integral of actual 24-hour rates")
                output[context.variable].attrs.update(
                    physical_definition="precipitation depth integrated over the verified calendar month",
                    source_rate_unit="mm/day", source_temporal_semantics=a.attrs["temporal_semantics"])
            from .xclim_monthly_support import stamp_monthly_support

            original=context.sources[0].dataset
            output = stamp_monthly_support(output, context.variable, original,
                                           options["target_frequency"], starts, ends, counts)
            if (options["statistic"]=="mean" and _one_month(options["target_frequency"])
                    and original.attrs.get("crs")=="EPSG:4326" and a.dims==("time","lat","lon")
                    and a.attrs.get("spatial_semantics")=="cell_mean"):
                from .raster_reconstruction_task import grid_edges

                for axis in ("lat","lon"):
                    name=original[axis].attrs.get("bounds") or original[axis].encoding.get("bounds")
                    if name in original and np.array_equal(output[axis],original[axis]):
                        try:
                            grid_edges(original,axis)
                        except (ValueError,TypeError):
                            continue
                        output[name]=original[name].variable
                        output[axis].attrs["bounds"]=name
        source = _actual_station_ratio_rate(context)
        station_rate_mean = (source is not None and periods is not None
                             and options["statistic"] == "mean" and options["temporal_semantics"] == "interval_mean")
        station_days = (_carry_station_rate_days(source, output, context.variable, periods,
                                                 p.get("_station_ratio_executed_fill_count"))
                        if station_rate_mean else None)
        repair_days = None
        if (repairs is not None and periods is not None
                and ((options["statistic"] == "mean" and options["temporal_semantics"] == "interval_mean") or integrated_rate)
                and type(repairs[1]) is int and repairs[1] > 0):
            repair_days = _carry_station_rate_days(repairs[0],output,context.variable,periods,repairs[1],
                                                   prefix=repairs[2])
        calendar_days = None
        if calendar is not None:
            calendar_days = _carry_station_rate_days(calendar[0],output,context.variable,periods,calendar[1],
                                                     prefix="daily_month_mean")
            if calendar_days is None:
                raise SchemaError("Calendar-climatology xclim integration lost the actual filled UTC dates")
        measured_days = (_carry_independent_fallback_days(output, periods, fallback[1])
                         if scoped_month and fallback is not None else None)
        from .raster_daily_state_xclim import checked_consumer, record_consumer

        daily_evidence={}
        if verification := checked_consumer(context):
            output,daily_evidence=record_consumer(context,output,verification)
        recovery = {role: value for role, value in p.get("resource_preparation", {}).items()
                    if role in {"daily_archive", "daily_time_basis"}}
        report = {"backend": "xclim", **options,
            "input_samples": a.time.size, "accuracy_verified": False,
            "missing_policy": "original daily values only" if recovery else "reject",
            "resource_preparation": recovery,
            "output_units": output[context.variable].attrs["units"], **daily_evidence}
        if integrated_rate:
            report["physical_rate_integration"] = dict(daily_input_unit="mm/day", calendar_output_unit="mm",
                                                       verified_daily_counts=periods[2].tolist(), time_basis="UTC")
        if calendar_days is not None:
            # The xclim worker computes values and sample counts, not source identity.
            from .station_grid_fusion import canonical_daily_bounds

            raw = canonical_daily_bounds(calendar[0])
            output.attrs = {**raw.attrs, **output.attrs}
            field.attrs.update({k:raw[context.variable].attrs[k] for k in ("physical_variable", "spatial_semantics")
                                if k in raw[context.variable].attrs},
                               source_role=raw.attrs["source_role"])
            output.time.attrs["time_basis"] = "UTC"
            report["upstream_daily_month_mean_fills"] = calendar_days
        if station_days is not None:
            report["upstream_daily_station_fills"] = station_days
        if affine_monthly is not None:
            if station_days is None:
                raise SchemaError("Affine mixed-station aggregation lost original estimated-day provenance")
            role="mixed_station_observations_and_model_estimates"
            for meta in (output.attrs,output[context.variable].attrs):
                meta.update(source_role=role,ecodata_resource_provenance=role)
                for key in ("ecodata_resource_role","ecodata_resource_for","ecodata_resource_variable","workflow_resource_role"):
                    meta.pop(key,None)
            report["modeled_affine_days_are_not_original_measurements"]=True
        if repair_days is not None:
            report["upstream_" + repairs[2] + "_fills"] = repair_days
        if measured_days is not None:
            report["upstream_independent_measured_fallback"] = measured_days
        if periods is not None:
            from ecodata.temporal.hour_median_daily_provenance import carry_complete_periods
            from .forest_xclim_lineage import retain_forest_days

            carry_complete_periods(context.sources[0],output,context.variable,periods)
            output, forest_evidence=retain_forest_days(context,output,periods)
            report.update(forest_evidence)
        from .calibrated_native_fusion import monthly_mean as attest_monthly_mean

        report.update(attest_monthly_mean(context,output,report))
        result = finish(context, self.spec, output, report, started)
        if affine_monthly is not None:
            # The common finish restores shared source attrs. Do not let a
            # current original gauge resource role survive onto a mixed mean.
            for meta in (result.data.dataset.attrs,result.data.dataset[context.variable].attrs):
                for key in ("ecodata_resource_role","ecodata_resource_for","ecodata_resource_variable","workflow_resource_role"):
                    meta.pop(key,None)
        if measured_days is not None:
            result.data.dataset[context.variable].attrs["source_fallback_measured_utc_days"] = "independent_fallback_observed_utc_day"
        if station_rate_mean or repairs is not None or calendar_days is not None:
            attrs = result.data.dataset[context.variable].attrs
            attrs.pop("recovery_mask", None)
            if calendar_days is not None:
                attrs["source_station_filled_utc_days"] = "daily_month_mean_filled_utc_day"
            if station_days is not None:
                attrs["source_station_filled_utc_days"] = "station_grid_filled_utc_day"
            if repair_days is not None:
                attrs["source_station_filled_utc_days"] = repairs[2] + "_filled_utc_day"
        return result
