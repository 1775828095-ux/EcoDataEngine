"""Official xsdba train/adjust API with explicit training/application separation."""
from time import perf_counter
import atexit
import json
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmSpec, Compatibility
from ecodata.algorithms.open_source_spatial import finish
from ecodata.algorithms.open_source_stations import installed
from ecodata.core.exceptions import SchemaError


METHODS = {"eqm": "EmpiricalQuantileMapping", "dqm": "DetrendedQuantileMapping", "qdm": "QuantileDeltaMapping", "extreme": "ExtremeValues", "scaling": "Scaling"}

_WORKER_LOCK = threading.Lock()
_WORKER_PROC: subprocess.Popen[str] | None = None


def _shutdown_worker():
    global _WORKER_PROC
    proc = _WORKER_PROC
    _WORKER_PROC = None
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


atexit.register(_shutdown_worker)


def _run_xsdba_isolated(runner: Path, folder: Path) -> None:
    """Execute xsdba in a persistent isolated subprocess so Pint registries stay separate without repeated cold-import overhead."""
    global _WORKER_PROC
    with _WORKER_LOCK:
        for attempt in range(2):
            if _WORKER_PROC is None or _WORKER_PROC.poll() is not None:
                _WORKER_PROC = subprocess.Popen(
                    [sys.executable, str(runner), "--worker"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
            proc = _WORKER_PROC
            try:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(str(folder) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("xsdba worker closed unexpectedly")
                status = line.strip()
                if status == "OK":
                    return
                if status.startswith("ERR:"):
                    raise SchemaError("Official xsdba adjustment failed: " + status[4:])
                raise SchemaError("Official xsdba adjustment failed: " + status)
            except SchemaError:
                raise
            except Exception:
                _shutdown_worker()
                if attempt == 1:
                    process = subprocess.run([sys.executable, str(runner), str(folder)], capture_output=True, text=True, timeout=180)
                    if process.returncode:
                        raise SchemaError("Official xsdba adjustment failed: " + process.stderr[-2500:])
                    return


def _quantile_after_live_pressure_profile(context, ref, hist, sim, *, method):
    """Same indexes do not prove equal pressures (e.g. 850 Pa vs 850 hPa)."""
    bundle=context.sources[0]
    event=bundle.history[-1] if bundle.history else None
    from_metpy = event is not None and event.method == "vertical.metpy"
    axis = (event.parameters.get("vertical_coordinate") if from_metpy
            else context.parameters.get("_verified_quantile_native_pressure_successor"))
    if axis not in sim.coords or sim[axis].attrs.get("standard_name")!="air_pressure":
        return
    coordinate=sim[axis]
    actual_unit=coordinate.attrs.get("units")
    if (axis=="time" or coordinate.dims!=(axis,) or actual_unit not in {"hPa","Pa","mbar"}
            or not bool(np.isfinite(coordinate).all()) or np.any(coordinate.values<=0)
            or (from_metpy and (actual_unit!=event.parameters.get("output_unit")
                or not np.array_equal(coordinate.values,np.asarray(event.parameters.get("target_levels"),dtype=float))))):
        raise ValueError(f"{method} needs the real resolved air pressure coordinate and scale")
    for name,a in (("historical model",hist),("measured reference",ref)):
        if (a.dims!=sim.dims or axis not in a.coords or a[axis].dims!=(axis,)
                or a[axis].attrs.get("standard_name")!="air_pressure"
                or a[axis].attrs.get("units")!=actual_unit
                or not np.array_equal(a[axis].values,coordinate.values)
                or a[axis].attrs.get("positive")!=coordinate.attrs.get("positive")):
            raise ValueError(f"{method} {name} must be independently expressed on exactly the same pressure coordinate and unit for actual MetPy")
        if ("time" not in a.coords or a.time.dtype.kind!="M" or a.time.dims!=("time",)
                or not a.time.size or sim.time.dtype.kind!="M" or sim.time.dims!=("time",) or not sim.time.size
                or sim.time.values[0]<=a.time.values[-1]):
            raise ValueError(f"{method} {name} needs a real dated time axis strictly earlier than the application; pressure is not time")
        if any(d not in a.coords or not a[d].equals(sim[d]) for d in sim.dims if d!="time"):
            raise ValueError(f"{method} {name} must match each actual non-temporal coordinate for MetPy")


def source_derived_from_station(context,sim,operator):
    bundle=context.sources[0]
    return (sim.ndim==3 and bundle.dataset.attrs.get("station_interpolation_origin")==operator) or any(
        event.method==operator and event.parameters.get("verified_native_daily_metpy") for event in bundle.history)


class XsdbaPlugin:
    def __init__(self, method):
        self.method = method
        self.spec = AlgorithmSpec(
            f"bias.xsdba_{method}", METHODS[method], installed("xsdba") or "not installed", "bias_correction",
            "available" if installed("xsdba") else "dependency_missing", ("time_series", "time_grid"),
            ("continuous", "accumulation"), requires_training=True, license="Apache-2.0", backend="xsdba",
            source_url="https://github.com/Ouranosinc/xsdba", capabilities=("extreme_value_correction",) if method == "extreme" else ("bias_correction","mean_bias_correction") if method=='scaling' else ("bias_correction", "distribution_adjustment"),
            preconditions=("training_reference", "historical_simulation", "disjoint_application_times", "explicit_units"),
            input_contract={"source_arity":1,"semantic_types": ["continuous", "accumulation"], "requires_training_pair": True,
                            **({"parameter_domains": {"replay_training_prefix": [True, False]}} if method in {"scaling","dqm","eqm","qdm","extreme"} else {}),
                            **({"min_time_samples": 365} if method == "extreme" else {})},
            output_contract={"kind": "bias_corrected_field", "conservation": False},
            verification_evidence=("tests/test_raster_complements.py",) if method=='scaling' else ("tests/test_algorithm_library_v2.py",) if method == "extreme" else ("tests/test_algorithm_library_expansion.py",),
            verification_status="VERIFIED" if method in {'extreme','scaling'} and installed("xsdba") == "0.5.0" else "UNVERIFIED",
            temporal_requirements=("disjoint training/application periods", "regular samples for ExtremeValues clusters"),
            runtime_requirements=("xsdba subprocess; no main-process Pint import",),
            official_entry_point="xsdba.adjustment." + METHODS[method] + ".train/adjust",
            notes="Prior matched-grid mean adjustment; requires explicit calibration_source_id. Two samples is an interface minimum, not evidence of calibration adequacy." if method=='scaling' else "ExtremeValues is explicitly experimental upstream; tail correction is not proof of real peak accuracy." if method == "extreme" else "")

    def compatibility(self, context):
        reasons = []
        if self.spec.status != "available" or context.semantic_type not in self.spec.semantic_types:
            reasons.append("xsdba unavailable or incompatible semantic type")
        ref = context.parameters.get("training_reference")
        hist = context.parameters.get("historical_simulation")
        if not isinstance(ref, xr.DataArray) or not isinstance(hist, xr.DataArray) or not context.sources:
            return Compatibility(False, tuple(reasons + ["INPUT_REQUIREMENT_MISSING: training_reference and historical_simulation"]))
        sim = context.sources[0].dataset[context.variable]
        if (self.method == "scaling" and "category" in sim.dims
                and sim.attrs.get("spatial_semantics") in {"category_fraction", "category_fraction_estimate"}):
            return Compatibility(False, tuple(reasons + [
                "Univariate Scaling cannot calibrate a closed category composition; individual fractions must stay in [0, 1] and sum to one"]))
        if any("time" in array.coords and array.time.dims == () for array in (ref, hist, sim)):
            return Compatibility(False, tuple(reasons + [
                "xsdba needs a genuine dated time axis; an actual scalar UTC snapshot is not a time series"]))
        from .s2_actual_optical_quantile import scope as optical_scope

        try:
            optical_scope(context,ref,hist,sim,self.method)
        except (ValueError,KeyError,TypeError) as exc:
            reasons.append(str(exc))
        if self.method in {"eqm","qdm","scaling","dqm"}:
            try:
                _quantile_after_live_pressure_profile(context,ref,hist,sim,method=self.method.upper())
            except (ValueError,KeyError,TypeError) as exc:
                reasons.append(str(exc))
        from .prior_graph_replay import DAILY_QUANTILE_RECEIPTS_BY_PREFIX

        for prefix, methods in DAILY_QUANTILE_RECEIPTS_BY_PREFIX.items():
            binding = methods.get(self.spec.id)
            if binding is not None:
                key, token, _ = binding
                if (any(event.method == prefix for event in context.sources[0].history)
                        and context.parameters.get(key) is not token):
                    reasons.append('Quantile correction after daily recovery requires actual same-prefix earlier replay; no pre-bound pair or stale state')
        if self.method in {"dqm","scaling"}:
            from .monthly_extreme_prior import A as MONTHLY, TOKEN, TOKEN_KEY

            if (any(event.method==MONTHLY and event.parameters.get("filled",0)
                    for event in context.sources[0].history)
                    and context.parameters.get(TOKEN_KEY) is not TOKEN):
                reasons.append(f"{self.method.upper()} after actual monthly climatology needs verified native earlier same-operator replay; processed arrays cannot bypass it")
        from .prior_graph_replay import (PROJECTED_QUANTILE_METHODS,_VERIFIED_PROJECTED_DQM_KEY,
                                        _VERIFIED_PROJECTED_DQM_REPLAY,NONNEGATIVE_SERIES_PROJECTION)

        if (self.spec.id in PROJECTED_QUANTILE_METHODS and (sim.attrs.get('series_nonnegative_projected')
                or any(event.method==NONNEGATIVE_SERIES_PROJECTION for event in context.sources[0].history))
                and context.parameters.get(_VERIFIED_PROJECTED_DQM_KEY) is not _VERIFIED_PROJECTED_DQM_REPLAY):
            reasons.append(f'Nonnegative projected {self.method.upper()} needs verified real earlier nonnegative projection rather than a pre-bound or stale pair')
        if self.method=="scaling" and sim.attrs.get("native_baseline_ffill_rainfill"):
            from .prior_graph_replay import _NATIVE_FFILL_SCALING
            role,token,_=_NATIVE_FFILL_SCALING
            if context.parameters.get(role) is not token:
                reasons.append("Scaling of recovered native daily rain needs actual same-prefix earlier replay instead of prefilled arrays")
        from .semantic_quantile_prior import VERIFIED, VERIFIED_KEY, require_aggregate_replay

        try:
            require_aggregate_replay(context, self.spec.id)
        except ValueError as exc:
            reasons.append(str(exc))
        from .grid_gap_quantile_prior import require_replay as require_grid_gap_replay

        try:
            require_grid_gap_replay(context, self.spec.id)
        except ValueError as exc:
            reasons.append(str(exc))
        if self.method in {"qdm","dqm"}:
            from .fallback_quantile_prior import require_replay as require_same_fallback

            try:
                require_same_fallback(context,self.spec.id)
            except ValueError as exc:
                reasons.append(str(exc))
        from . import native_range_eqm
        if self.method=="eqm":
            try:
                native_range_eqm.guard(context,sim)
            except ValueError as exc:
                reasons.append(str(exc))
        from .spatial_quantile_prior import require_replay as require_spatial_quantile_replay

        try:
            require_spatial_quantile_replay(context, self.spec.id)
        except ValueError as exc:
            reasons.append(str(exc))
        from .timed_points_grid_prior import KEY as GRID_KEY, RECEIPT as GRID_RECEIPT, guard as guard_point_grid

        try:
            guard_point_grid(context,self.spec.id)
        except ValueError as exc:
            reasons.append(str(exc))
        from .native_metpy_daily import (LINEAR as DAILY_LINEAR, CRESSMAN as DAILY_CRESSMAN,
            BARNES as DAILY_BARNES, ORDINARY as DAILY_ORDINARY, PRIOR as DAILY_PRIOR, TOKEN as DAILY_TOKEN)

        verified_station_daily=(self.method in {"qdm","extreme","scaling"} and context.parameters.get(DAILY_PRIOR) is DAILY_TOKEN)
        from .native_extreme_bilinear import PRIOR as GRID_EXTREME_PRIOR,TOKEN as GRID_EXTREME_TOKEN

        verified_extreme_grid=(self.method=="extreme" and context.parameters.get(GRID_EXTREME_PRIOR) is GRID_EXTREME_TOKEN)
        daily_op=(DAILY_LINEAR,DAILY_CRESSMAN) if self.method=="qdm" else (DAILY_BARNES,DAILY_CRESSMAN,DAILY_ORDINARY) if self.method=="extreme" else ()
        if (any(source_derived_from_station(context,sim,op) for op in daily_op) and not verified_station_daily):
            reasons.append(f"{self.method.upper()} after actual daily station interpolation needs replayed earlier measured network and independent exact centre observations")
        if (self.method=="scaling" and sim.dims==("time","lat","lon") and sim.sizes["time"]>1
                and source_derived_from_station(context,sim,DAILY_ORDINARY) and not verified_station_daily):
            reasons.append("Repeated Ordinary-to-Scaling needs actual matched earlier station fits and separate measured target centres")
        supports={a.attrs.get('spatial_semantics') for a in (ref,hist,sim)}-{None,'UNKNOWN'}
        verified_centres = ((context.parameters.get(VERIFIED_KEY) is VERIFIED or context.parameters.get(GRID_KEY) is GRID_RECEIPT
                             or verified_station_daily or verified_extreme_grid)
                            and supports == {'point','grid_estimate'})
        if len(supports)>1 and not verified_centres:
            reasons.append('Different point/cell supports require an explicit support-estimation adapter, not same-support distribution adjustment')
        if (hist.attrs.get('distribution_transform') or sim.attrs.get('distribution_transform')) and hist.attrs.get('distribution_transform')!=sim.attrs.get('distribution_transform'):
            reasons.append('Training/application preprocessing transforms differ; refit on the same transformed source')
        source = context.sources[0].dataset
        if source.attrs.get('calibration_signature') or source.attrs.get('bias_adjustment_applied'):
            from .prior_graph_replay import DOUBLE_CORRECTION

            reasons.append(DOUBLE_CORRECTION)
        from .inverse_variance_extreme_prior import (TOKEN_KEY as WT_KEY,TOKEN as WT_TOKEN,
            QUANTILE_TOKEN_KEY as WQ_KEY,QUANTILE_TOKEN as WQ_TOKEN,FIT_METHODS as WT_METHODS)

        verified_weighted_extreme=(self.method=="extreme" and context.parameters.get(WT_KEY) is WT_TOKEN
                                  and source.attrs.get("fusion_method")=="inverse_variance")
        verified_weighted_quantile=(self.spec.id in WT_METHODS
                and context.parameters.get(WQ_KEY) is WQ_TOKEN and source.attrs.get("fusion_method")=="inverse_variance")
        if (self.spec.id in WT_METHODS and source.attrs.get("fusion_method")=="inverse_variance"
                and not verified_weighted_quantile):
            reasons.append("Weighted quantile fitting needs earlier replay of both actual weighted source contributors")
        from . import primary_area_eqm_prior

        checked_primary_eqm=(self.method=="eqm" and
            source.attrs.get("fusion_method")=="declared_primary_weighted_mean" and
            context.parameters.get(primary_area_eqm_prior.KEY) is primary_area_eqm_prior.TOKEN)
        if (self.method=="eqm" and source.attrs.get("fusion_method")=="declared_primary_weighted_mean"
                and not checked_primary_eqm):
            reasons.append("Weighted area EQM needs earlier replay of both actual original model members")
        bound=context.parameters.get('calibration_source_id')
        if self.method=='scaling' and not bound:reasons.append('Explicit calibration_source_id required for prior mean adjustment')
        if bound is not None:
            source=context.sources[0].dataset
            if source.attrs.get('source_id')!=bound or source.attrs.get('calibration_signature') or source.attrs.get('bias_adjustment_applied') or (source.attrs.get('fusion_method') and not (verified_weighted_extreme or verified_weighted_quantile or checked_primary_eqm)):
                reasons.append('Training pair does not describe this source/distribution')
        for array in (ref, hist, sim):
            if "time" not in array.coords or not array.attrs.get("units"):
                reasons.append("INPUT_REQUIREMENT_MISSING: time and units on all three arrays")
            elif array.time.to_index().has_duplicates or not array.time.to_index().is_monotonic_increasing:
                reasons.append("Time coordinate must be unique and increasing")
        if ref.attrs.get("split") != "train" or hist.attrs.get("split") != "train":
            reasons.append("Reference and historical simulation must be explicitly marked split=train")
        if all("time" in a.coords for a in (ref, hist, sim)):
            if not ref.time.equals(hist.time):
                reasons.append("Reference and historical simulation training times differ")
            if len(np.intersect1d(ref.time.values, sim.time.values)):
                reasons.append("Training/application time overlap is forbidden")
            if ref.time.size < (2 if self.method=='scaling' else max(20, int(context.parameters.get("nquantiles", 20)) * 2)):
                reasons.append("Insufficient samples for requested quantiles")
        if self.method in {'scaling', 'qdm', 'dqm', 'eqm'} and all('time' in a.coords for a in (ref,hist,sim)):
            from .xclim_monthly_support import require_matching_monthly_support

            try:
                require_matching_monthly_support(source, sim, hist, ref)
            except (ValueError, KeyError) as exc:
                reasons.append(str(exc))
        if self.method=='scaling' and all('time' in a.coords for a in (ref,hist,sim)):
            try:
                kind=context.parameters.get('adjustment_kind','+')
                if kind not in {'+','*'}:raise ValueError('Scaling kind must be additive or multiplicative')
                xr.align(ref,hist,join='exact')
                if tuple(d for d in hist.dims if d!='time')!=tuple(d for d in sim.dims if d!='time'):raise ValueError('Spatial dimensions differ')
                for axis in hist.dims:
                    if axis!='time' and not hist[axis].equals(sim[axis]):raise ValueError('Training/application spatial support differs')
                if ref.attrs.get('physical_variable')!=sim.attrs.get('physical_variable') or not sim.attrs.get('physical_variable'):
                    raise ValueError('Explicit matching physical variable required')
                if hist.attrs.get('physical_variable')!=sim.attrs.get('physical_variable'):raise ValueError('Historical physical variable differs')
                if ref.time.values.max()>=sim.time.values.min():raise ValueError('Prior training must end before application')
                support=sim.notnull().any('time');counts=(ref.notnull()&hist.notnull()).sum('time')
                if bool(((counts<2)&support).any()):raise ValueError('At least two paired training observations per application cell required')
                if kind=='*' and bool(((hist.mean('time')==0)&support).any()):raise ValueError('Multiplicative scaling has zero historical mean')
            except (ValueError,KeyError) as exc:reasons.append(str(exc))
        unit_set = {a.attrs.get("units") for a in (ref, hist, sim)}
        if None in unit_set or "" in unit_set:
            reasons.append("INPUT_REQUIREMENT_MISSING: units required on reference, historical, and simulation")
        elif len(unit_set) != 1:
            from ecodata.engines.units import UnitEngine

            eng_u = UnitEngine()
            sim_u = str(sim.attrs.get("units"))
            try:
                for arr_u in (ref, hist):
                    eng_u.affine(str(arr_u.attrs.get("units")), sim_u)
            except Exception:
                reasons.append("Units differ; standardize with UnitEngine before fitting")
        if self.method == "extreme" and all("time" in a.coords for a in (ref, hist, sim)):
            from .fixed_rain_extreme_prior import A as RAIN_SUM, KEY as RAIN_KEY, TOKEN as RAIN_TOKEN
            from .selected_native_extreme_prior import A as SELECT,KEY as SELECT_KEY,TOKEN as SELECT_TOKEN

            if (any(event.method==SELECT for event in context.sources[0].history)
                    and context.parameters.get(SELECT_KEY) is not SELECT_TOKEN):
                reasons.append("ExtremeValues after clock selection needs the actual original native station and independently paired earlier measurements")

            if ((source.attrs.get("algorithm_id") == RAIN_SUM
                 or any(event.method == RAIN_SUM for event in context.sources[0].history)
                 or sim.attrs.get("xclim_target_frequency"))
                    and context.parameters.get(RAIN_KEY) is not RAIN_TOKEN):
                reasons.append("ExtremeValues needs actual earlier xclim fixed rain-period replay, not a derived or detached statistic")
            from .prior_graph_replay import EXTREME_NATIVE_FFILL, EXTREME_NATIVE_LINEAR

            for op, recipe in ((EXTREME_NATIVE_LINEAR,"linear"),(EXTREME_NATIVE_FFILL,"ffill")):
                key,token,_=DAILY_QUANTILE_RECEIPTS_BY_PREFIX[op][self.spec.id]
                if sim.attrs.get(f"native_baseline_{recipe}_rainfill") and context.parameters.get(key) is not token:
                    reasons.append(f"ExtremeValues after native {recipe} rainfill needs actual same-prefix earlier replay of unfilled model history")
            from .monthly_extreme_prior import A as MONTHLY, TOKEN, TOKEN_KEY

            if (any(event.method==MONTHLY and event.parameters.get("filled",0)
                    for event in context.sources[0].history)
                    and context.parameters.get(TOKEN_KEY) is not TOKEN):
                reasons.append("ExtremeValues after actual monthly climatology needs the verified native earlier same-operator replay; processed arrays cannot bypass it")
            if any(
                event.method == "fusion.series_missing_fallback" and event.parameters.get("filled", 0)
                for event in context.sources[0].history
            ):
                # A fallback with actual substitutions has two numerical
                # contributors even when its Dataset still carries the primary
                # source_id. A pre-bound one-source pair cannot validate it.
                reasons.append("ExtremeValues needs verified earlier replay of both contributing fallback sources")
            if (source.attrs.get("fusion_method") in {"declared_primary_weighted_mean", "inverse_variance"}
                    and not verified_weighted_extreme):
                reasons.append("ExtremeValues requires verified earlier replay of the actual weighted source contributors")
            if not context.parameters.get("cluster_thresh"):
                reasons.append("INPUT_REQUIREMENT_MISSING: cluster_thresh with explicit units")
            q = context.parameters.get("q_thresh", 0.95)
            if not isinstance(q, (int, float)) or not 0 < q < 1:
                reasons.append("q_thresh must lie strictly between zero and one")
            if any(not np.isfinite(a.values).all() for a in (ref, hist, sim)):
                reasons.append("Extreme fitting requires finite samples; missing-data policy must be explicit")
            if any(a.dims != ("time",) for a in (ref,hist,sim)) and not (verified_station_daily or verified_extreme_grid):
                from .native_median_extreme import verified as verified_median_extreme

                try:
                    verified_median_extreme(context,ref,hist,sim)
                except ValueError as exc:
                    reasons.append(str(exc))
            if any(a.time.size < 365 for a in (ref, hist, sim)):
                reasons.append("Extreme fitting requires at least 365 samples per period; tail adequacy still needs review")
            if all(a.time.size for a in (ref, hist, sim)):
                if max(ref.time.values[-1], hist.time.values[-1]) >= sim.time.values[0]:
                    reasons.append("ExtremeValues training must end strictly before the application period")
            cadences = []
            for array in (ref, hist, sim):
                if "time" in array.coords and array.time.size > 1:
                    gaps = np.diff(array.time.values)
                    if not np.all(gaps == gaps[0]):
                        reasons.append("Cluster extremes require regular sampling; do not bridge missing time gaps")
                    cadences.append(gaps[0])
            if cadences and any(step != cadences[0] for step in cadences[1:]):
                reasons.append("ExtremeValues requires the same sampling cadence in training and application")
            if not 0 < context.parameters.get("frac", 0.25) <= 1 or context.parameters.get("power", 1) <= 0:
                reasons.append("Extreme transition requires 0 < frac <= 1 and power > 0")
        return Compatibility(not reasons, tuple(reasons), ("Distribution correction does not establish spatial accuracy or preserve all extremes",))

    def run(self, context):
        check = self.compatibility(context)
        if not check.eligible:
            raise SchemaError("; ".join(check.reasons))
        started = perf_counter()
        ref = context.parameters["training_reference"]
        hist = context.parameters["historical_simulation"]
        sim = context.sources[0].dataset[context.variable]
        from . import scaled_daily_station_recovery

        scaling_recovery=(scaled_daily_station_recovery.validate(context,ref,hist) if self.method=="scaling" else None)
        from .s2_actual_optical_quantile import TOA_PROFILE, scope as optical_scope, checked_output as checked_optical

        actual_optical=optical_scope(context,ref,hist,sim,self.method)
        sim_u = str(sim.attrs.get("units"))
        if str(ref.attrs.get("units")) != sim_u or str(hist.attrs.get("units")) != sim_u:
            from ecodata.engines.units import UnitEngine

            eng_u = UnitEngine()
            if str(ref.attrs.get("units")) != sim_u:
                ref = eng_u.convert(ref, sim_u)
            if str(hist.attrs.get("units")) != sim_u:
                hist = eng_u.convert(hist, sim_u)
        # xsdba sets Pint's shared application registry force_ndarray_like=False
        # at import. Isolate that upstream process-wide setting from pint-xarray.
        with tempfile.TemporaryDirectory(prefix="ecodata_xsdba_") as directory:
            folder = Path(directory)
            for name, array in (("ref", ref), ("hist", hist), ("sim", sim)):
                array.to_netcdf(folder / (name + ".nc"), engine="h5netcdf")
            options = {"method": METHODS[self.method], "nquantiles": int(context.parameters.get("nquantiles", 20)),
                       "kind": context.parameters.get("adjustment_kind", "+")}
            if self.method == "extreme":
                options.update(cluster_thresh=context.parameters["cluster_thresh"],
                               q_thresh=context.parameters.get("q_thresh", 0.95),
                               frac=context.parameters.get("frac", 0.25), power=context.parameters.get("power", 1))
            (folder / "options.json").write_text(json.dumps(options), encoding="utf-8")
            runner = Path(__file__).resolve().parents[3] / "tools/run_xsdba_adjustment.py"
            _run_xsdba_isolated(runner, folder)
            with xr.open_dataarray(folder / "corrected.nc", engine="h5netcdf") as opened:
                corrected = opened.load()
            xr.align(sim,corrected,join='exact')
            corrected=corrected.transpose(*sim.dims)
            fitted_variables = json.loads((folder / "parameters.json").read_text(encoding="utf-8"))
        from .prior_graph_replay import DAILY_QUANTILE_RECEIPTS_BY_PREFIX

        verified_daily = False
        for methods in DAILY_QUANTILE_RECEIPTS_BY_PREFIX.values():
            binding = methods.get(self.spec.id)
            if binding is not None:
                key, token, _ = binding
                verified_daily |= context.parameters.get(key) is token
        from .grid_gap_quantile_prior import CUBIC_CONSUMERS

        cubic = CUBIC_CONSUMERS.get(self.spec.id)
        verified_cubic_amount = cubic is not None and context.parameters.get(cubic[0]) is cubic[1]
        if self.method=="scaling" and sim.attrs.get("native_baseline_ffill_rainfill"):
            if not np.isfinite(corrected.values).all() or (corrected.values<0).any():
                raise SchemaError("Forward-filled precipitation Scaling must retain finite nonnegative values; no silent clipping")
        from .prior_graph_replay import _VERIFIED_PROJECTED_DQM_KEY,_VERIFIED_PROJECTED_DQM_REPLAY

        verified_projection=context.parameters.get(_VERIFIED_PROJECTED_DQM_KEY) is _VERIFIED_PROJECTED_DQM_REPLAY
        if (verified_daily or verified_cubic_amount or verified_projection) and (
                not np.isfinite(corrected.values).all() or (corrected.values < 0).any()):
            raise SchemaError(f"{self.method.upper()} would invalidate the verified nonnegative precipitation output; no silent re-projection")
        if self.method == "dqm":
            from .timed_points_grid_prior import KEY as POINT_GRID_KEY, RECEIPT as POINT_GRID_RECEIPT

            if (context.parameters.get(POINT_GRID_KEY) is POINT_GRID_RECEIPT
                    and (not np.isfinite(corrected.values).all() or np.any(corrected.values <= 0.0))):
                raise SchemaError("Point-grid temperature DQM would invalidate finite positive kelvin output")
        from .inverse_variance_extreme_prior import QUANTILE_TOKEN_KEY as WQ_KEY,QUANTILE_TOKEN as WQ_TOKEN

        if (context.parameters.get(WQ_KEY) is WQ_TOKEN
                and (not np.isfinite(corrected.values).all() or np.any(corrected.values < 0))):
            raise SchemaError("Weighted quantile fit must retain finite nonnegative rain without projecting or propagating old uncertainty")
        if self.method in {"qdm","dqm"}:
            from .fallback_quantile_prior import _KEY as FALLBACK_KEY, _TOKEN as FALLBACK_TOKEN
            if (context.parameters.get(FALLBACK_KEY) is FALLBACK_TOKEN
                    and (not np.isfinite(corrected.values).all() or np.any(corrected.values < 0))):
                raise SchemaError(f"Two-stream {self.method.upper()} must retain finite nonnegative physical rain")
        if self.method == "qdm":
            from .point_scaling_replay import _VERIFIED_SURVEY_QDM, _VERIFIED_SURVEY_QDM_KEY

            if (context.parameters.get(_VERIFIED_SURVEY_QDM_KEY) is _VERIFIED_SURVEY_QDM
                    and (not np.isfinite(corrected.values).all() or np.any(corrected.values <= 0.0))):
                raise SchemaError("Surveyed temperature QDM would invalidate finite positive kelvin output")
        from .spatial_quantile_prior import _KEY as SPATIAL_KEY, _TOKEN as SPATIAL_TOKEN

        if (context.parameters.get(SPATIAL_KEY) is SPATIAL_TOKEN
                and (not np.isfinite(corrected.values).all() or np.any(corrected.values <= 0))):
            raise SchemaError("Native spatial temperature quantile fit must retain finite positive kelvin values")
        from .monthly_extreme_prior import TOKEN as MONTHLY_TOKEN, TOKEN_KEY as MONTHLY_KEY

        verified_monthly_prior=self.method in {"dqm","scaling"} and context.parameters.get(MONTHLY_KEY) is MONTHLY_TOKEN
        if verified_monthly_prior:
            if not np.isfinite(corrected.values).all() or float(corrected.min())<0.:
                raise SchemaError(f"{self.method.upper()} would invalidate the original nonnegative daily precipitation; no clipping")
            corrected.attrs={**sim.attrs,**{k:corrected.attrs[k] for k in ("bias_adjustment","history")
                                           if k in corrected.attrs}}
        if self.method == "extreme" and not np.isfinite(corrected.values).all():
            raise SchemaError("ExtremeValues produced nonfinite output: insufficient tail support or degenerate fit")
        if self.method == "extreme" and "nonnegative" in context.model_constraints and context.model_constraints["nonnegative"] and (corrected < 0).any():
            raise SchemaError("ExtremeValues violated the requested nonnegative constraint")
        if self.method == "extreme":
            # The upstream fit may attach reference gauge attrs (including
            # source_id/split) or the training threshold's description to scen.
            # Numbers remain estimates on the application support, not training
            # observations or threshold fields.
            corrected.attrs = {**sim.attrs, **{key: corrected.attrs[key]
                for key in ("bias_adjustment", "history") if key in corrected.attrs}}
        from . import native_range_eqm
        verified_native_range=self.method=="eqm" and context.parameters.get(native_range_eqm.KEY) is native_range_eqm.TOKEN
        if verified_native_range:
            corrected.attrs={**sim.attrs,**{k:corrected.attrs[k] for k in ("history","bias_adjustment") if k in corrected.attrs},
                             "source_role":"model_estimate","ecodata_resource_provenance":"model_estimate"}
            native_range_eqm.ensure_range(context,corrected)
        if actual_optical:
            checked_optical(corrected)
            corrected.attrs = {**sim.attrs, **{key: corrected.attrs[key]
                for key in ("bias_adjustment", "history") if key in corrected.attrs},
                "source_role":"model_estimate", "ecodata_resource_provenance":"model_estimate"}
        from . import primary_area_eqm_prior

        checked_primary=(self.method=="eqm"
            and context.parameters.get(primary_area_eqm_prior.KEY) is primary_area_eqm_prior.TOKEN)
        if checked_primary:
            if not np.isfinite(corrected.values).all() or bool((corrected<0).any()):
                raise SchemaError("Verified weighted area EQM output must retain finite nonnegative native rain")
            corrected.attrs={**sim.attrs,"source_role":"model_estimate","ecodata_resource_provenance":"model_estimate"}
        output = context.sources[0].dataset.copy()
        output[context.variable] = corrected
        if actual_optical or verified_native_range or checked_primary:
            output.attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
        output.attrs['bias_adjustment_applied'] = self.spec.id
        # A fitted transform does not propagate sensor error or fitting
        # uncertainty. A native sigma of the unadjusted field is not a valid
        # sigma of the corrected field, even when labels/units did not change.
        names = set()
        for name in {"uncertainty", context.parameters.get("uncertainty_variable", "uncertainty")}:
            if (name and name != context.variable and name in output
                    and output[name].attrs.get("uncertainty_for_variable", context.variable) == context.variable):
                names.add(name)
        if names:
            output = output.drop_vars(sorted(names))
        report = {"backend": "xsdba", "version": self.spec.version, "method": METHODS[self.method],
                  "training_start": str(ref.time.values[0]), "training_end": str(ref.time.values[-1]),
                  "application_start": str(sim.time.values[0]), "application_end": str(sim.time.values[-1]),
                  "training_samples": ref.time.size, "application_samples": sim.time.size,
                  "training_application_overlap": 0, "test_used_for_fitting": False,
                  "adjustment_kind": context.parameters.get("adjustment_kind", "+"),
                  "removed_unadjusted_uncertainty": sorted(names),
                  "output_uncertainty_computed": False,
                  "fitted_parameter_variables": fitted_variables,
                  "profile_scope": "Prior per-cell mean adjustment; not quantile mapping or guaranteed accuracy gain" if self.method=='scaling' else 'distribution adjustment',
                  "execution_isolation": "subprocess; preserves main Pint application registry"}
        if actual_optical:
            report.update(verified_same_band_optical_prior_only=True, optical_output_is_modeled_reflectance=True)
            if actual_optical==TOA_PROFILE:
                report["verified_harmonized_l1c_toa_prior_only"]=True
        from .rf_prior_native_snapshot import KEY as NATIVE_RF_PRIOR, RECEIPT as RF_RECEIPT
        if context.parameters.get(NATIVE_RF_PRIOR) is True:
            report[RF_RECEIPT]=True
        if verified_monthly_prior:
            report["verified_monthly_daily_prior_and_application"]=True
        if self.method == "extreme" and sim.ndim==3:
            from .native_metpy_daily import PRIOR as STATION_PRIOR,TOKEN as STATION_TOKEN

            from .native_extreme_bilinear import PRIOR as GRID_EXTREME_PRIOR,TOKEN as GRID_EXTREME_TOKEN
            if context.parameters.get(STATION_PRIOR) is STATION_TOKEN:
                report.update(verified_earlier_same_station_operator_per_centre_extremes=True)
            elif context.parameters.get(GRID_EXTREME_PRIOR) is GRID_EXTREME_TOKEN:
                report.update(verified_original_earlier_per_centre_extremes=True)
            else:
                from .native_median_extreme import STATS
                spatial_trace=context.parameters.get("resource_preparation",{}).get("prior_graph_replay",{}).get("operations",())
                producer=spatial_trace[0] if spatial_trace else context.sources[0].history[-1].method
                if producer in STATS:
                    statistic=STATS[producer]
                    report.update(verified_per_centre_four_input_sample_tail=statistic,
                                  high_tail_of_named_sample_statistic=True)
                    if statistic=="median":
                        report.update(verified_per_centre_four_input_median_tail=True)
                elif producer=="spatial.regrid.bilinear":
                    report.update(verified_per_centre_bilinear_estimate_tail=True)
                else:
                    report.update(verified_per_centre_nearest_estimate_tail=True)
            report.update(independently_fitted_cells=sim.sizes["lat"]*sim.sizes["lon"],
                          application_tail_fit_uses_unlabeled_model_only=True)
        if self.method == "eqm":
            # IDs are taken from the two actual fit inputs, not estimates'
            # copied attributes or a caller-declared Boolean.
            model_id, measured_id = hist.attrs.get("source_id"), ref.attrs.get("source_id")
            original_id = context.sources[0].dataset.attrs.get("source_id")
            if (isinstance(original_id,str) and original_id.strip() and model_id == original_id
                    and isinstance(measured_id,str) and measured_id.strip()
                    and measured_id.strip().casefold() != original_id.strip().casefold()
                    and hist.attrs.get("source_role") in {"model","model_estimate","forecast","simulation","historical_simulation"}
                    and ref.attrs.get("source_role") in {"measured","observations","observation","station_observations"}):
                report.update(verified_eqm_historical_model_source=model_id,verified_eqm_training_measurement_source=measured_id)
        if scaling_recovery is not None:
            output=scaled_daily_station_recovery.after(context,output,report,scaling_recovery)
        result=finish(context,self.spec,output,report,started)
        if checked_primary:
            result.data.dataset.attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
        if context.parameters.get(WQ_KEY) is WQ_TOKEN:
            # finish carries the old product attrs for lineage. Neither the
            # old covariance assumption nor its sigma describes this result.
            result.data.dataset.attrs.pop("uncertainty_covariance_assumption",None)
            result.data.dataset.attrs["uncertainty_estimated"]=0
        return result


def bias_plugins():
    return tuple(XsdbaPlugin(method) for method in METHODS)
