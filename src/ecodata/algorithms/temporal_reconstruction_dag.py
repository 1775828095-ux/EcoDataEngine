"""Task-local adapters for the existing temporal baseline computations.

These four minimal baselines are not additions to the frozen 34-component pool.
Interpolation is on reported hourly labels, not an invented interval-mean model.
"""
import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmSpec, Compatibility, AlgorithmResult
from ecodata.algorithms.dag import Artifact, DAGError, NodeAdapter, Port
from ecodata.algorithms.golem_generation import TypedGolemFactory
from ecodata.algorithms.registry import AlgorithmRegistry
from ecodata.core.schemas import EcoDataBundle, TransformRecord
from ecodata.evaluation.quality_gates import RawInputQualityGate, ResultQualityGate


METHODS=("linear","nearest","ffill","hour_median")
IDS=tuple("baseline.temporal_"+name for name in METHODS)
META=("entity_id","file_id","unit_status","clock_status")


from ecodata.algorithms.temporal_kernels import reconstruct


class TemporalBaseline:
    def __init__(self,method):
        self.method=method
        # These describe the actual kernel, not preferred winners for gap sizes.
        support={"linear":"both","nearest":"either","ffill":"left",
                 "hour_median":"training","calendar_knn":"training"}[method]
        native_grid=method in {"linear","nearest","ffill"}
        self.spec=AlgorithmSpec("baseline.temporal_"+method,method,"hour-label-v1","temporal_reconstruction",
            "available",("time_series","timed_grid") if native_grid else ("time_series",),("continuous",),backend="pandas/SciPy; existing UCI baseline operations",
            capabilities=("temporal_missing_recovery",),input_contract={"source_arity":1,"targets":"absent from inputs",
                "time":"unique increasing labels; unknown timezone preserved","units":"native, unconfirmed allowed only for restoration",
                "requires_fitted_state":support=="training","requires_resources":["entity_history"] if support=="training" else [],
                **({"parameter_domains":{
                    "raster_successor_target_timestamps":{"type":"array","items":{"type":"string"},"minItems":1},
                    **({"nearest_max_donor_hours":{"type":"integer","minimum":1,"maximum":24}}
                       if method=="nearest" else {})}}
                   if method in {"nearest","linear","ffill"} else {})},
            output_contract={"kind":"time_series","support":support,"observation_evidence":("none" if support=="training" else "both" if support in {"both","either"} else support),
                "uses_future":support in {"both","either"},
                "not_supported":"spatial reconstruction or physical unit conversion"})

    def compatibility(self,context):
        from .bounded_hourly_station_nearest import RADIUS, original as bounded_original

        if self.method=="nearest" and RADIUS in context.parameters:
            from ecodata.core.exceptions import EcoDataError

            try:
                if context.semantic_type!="continuous":
                    raise DAGError("Bounded station nearest only supports continuous physical values")
                bounded_original(context)
            except (DAGError,EcoDataError,ValueError,TypeError,KeyError) as error:
                return Compatibility(False,(str(error),))
            return Compatibility(True,())
        from ecodata.algorithms.raster_linear_baseline_successor import scope

        if context.semantic_type=="continuous":
            try:
                if scope(context,self.method) is not None:
                    return Compatibility(True,())
            except (ValueError,TypeError,KeyError) as exc:
                return Compatibility(False,(str(exc),))
        from ecodata.algorithms.temporal_native_grid import native_hourly_requested, verified_native_hourly

        if context.semantic_type=="continuous" and native_hourly_requested(context,self.method):
            from ecodata.core.exceptions import EcoDataError

            try:
                verified_native_hourly(context,method=self.method)
            except (DAGError,EcoDataError,ValueError,TypeError,KeyError) as error:
                return Compatibility(False,("Continuous per-entity time series or verified native hourly grid required: " + str(error),))
            return Compatibility(True,())
        eligible=bool(context.sources and context.variable in context.sources[0].dataset and context.semantic_type=="continuous"
            and context.sources[0].dataset[context.variable].dims==("time",))
        return Compatibility(eligible,() if eligible else ("Continuous per-entity time series required",))

    def _historical_inputs(self, context):
        source = context.sources[0].dataset
        from .mixed_gap_dag import Batch, SeriesCase, missing_runs
        from .station_series import (_ERRORS, _hourly_definition, _metadata, _regular_times,
                                    _same_station, _station_location, verified_station_estimate)
        from .temporal_search import history_reason

        identity = source.attrs.get("entity_id") or source.attrs.get("station_id") or source.attrs.get("station")
        states = context.parameters.get("entity_history")
        entity = str(identity) if identity is not None else None
        if isinstance(states, dict) and entity not in states and identity in states:
            entity = identity
        state = states.get(entity) if entity and isinstance(states, dict) else None
        field=source[context.variable]
        unit=field.attrs.get("units")
        if not state or state.get("variable")!=context.variable or not unit or state.get("unit")!=unit:
            raise DAGError("Missing historical state matching the actual parent entity, variable and unit")
        try:
            application = _regular_times(source, field, np.timedelta64(1, "h"))
            temporal, bounds, _ = _hourly_definition(source, field, application)
            if field.attrs.get("spatial_semantics") == "point_estimate" and not (
                    state.get("station_series_history") and verified_station_estimate(context.sources[0], context.variable, "hourly")):
                raise ValueError("Modeled station estimates need verified matched history and extraction")
            if state.get("station_series_history"):
                _same_station(_station_location(source, context.variable), dict(
                    entity_id=entity, crs=state["station_crs"], lat=state["station_lat"], lon=state["station_lon"]))
                if (state.get("temporal_semantics") != temporal
                        or state.get("physical_variable") != _metadata(source, field, "physical_variable")
                        or state.get("time_basis") != "UTC"):
                    raise ValueError("History is fitted for a different physical variable, clock or interval meaning")
            elif context.parameters.get("verified_station_target") or _metadata(source, field, "spatial_semantics") != "point":
                raise ValueError("Hourly history requires a matched verified station and prior training state")
            if bounds is not None and not pd.Timestamp(state["training_end"]) < pd.Timestamp(bounds.values[0, 0]):
                raise ValueError("Training extends into the first application interval")
        except _ERRORS as exc:
            raise DAGError(str(exc)) from exc
        values=np.asarray(field.values,dtype=float).copy()
        if np.isinf(values).any():
            raise DAGError("Finite observed values required")
        missing=np.isnan(values)
        case=SeriesCase(entity,source.time.values,values,missing)
        batch=Batch((case,),missing_runs(values)[missing],(0,))
        reason=history_reason(batch,states,self.method)
        if reason:raise DAGError(reason)
        return values, missing, batch, states

    def no_operation(self, context):
        from ecodata.algorithms.raster_linear_baseline_successor import scope
        if context.semantic_type=="continuous":
            try:
                checked=scope(context,self.method,identical_ok=True)
            except (ValueError,TypeError,KeyError):
                checked=None
            if checked is not None:
                if checked[-1]:
                    producer=context.sources[0].history[-1].method
                    code=("SPATIAL_RECOVERY" if producer.startswith("reconstruction.grid_gap_")
                          else "VISIBLE_ANCHOR_RESIDUAL" if producer=="fusion.visible_anchor_residual"
                          else "RASTER_NEAREST" if producer=="temporal.raster_nearest" else "RASTER_LINEAR")
                    return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                                reason="The actual upstream output already has every requested baseline UTC instant",
                                reason_code=f"{code}_ALREADY_AT_ALL_BASELINE_UTC_TIMES")
                return None
        from ecodata.algorithms.temporal_native_grid import native_hourly_requested,complete_live_detail_hours

        if context.semantic_type=="continuous" and (ready:=complete_live_detail_hours(context,self.method)):
            return ready
        if (context.semantic_type=="continuous" and native_hourly_requested(context,self.method)
                and self.compatibility(context).eligible):
            values=context.sources[0].dataset[context.variable].values
            if np.isfinite(values).all():
                return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                    reason="The verified original hourly grid has no temporal gaps",
                    reason_code="EXACT_NATIVE_HOURLY_GRID_COMPLETE",retained_values=int(values.size))
        if (not context.parameters.get("verified_station_target") or not self.compatibility(context).eligible):
            return None
        source = context.sources[0]
        ds = source.dataset
        values = ds[context.variable].values
        if not np.isfinite(values).all():
            return None
        if self.spec.input_contract["requires_fitted_state"]:
            values, _, _, _ = self._historical_inputs(context)
        else:
            from .station_series import _ERRORS, verified_station_estimate

            try:
                if not verified_station_estimate(source, context.variable, "hourly"):
                    return None
            except _ERRORS:
                return None
        return dict(status="SKIPPED_NO_NEW_INFORMATION", reason="已核验的单站逐小时序列没有缺口；保留上游结果，不执行重复补缺",
                    preserved_source_index=0, retained_values=int(values.size), recovery_executed=False)

    def run(self,context):
        from ecodata.algorithms.temporal_native_grid import native_hourly_requested,recover_native_hourly

        check=self.compatibility(context)
        if not check.eligible:raise DAGError("; ".join(check.reasons))
        from ecodata.algorithms.raster_linear_baseline_successor import evaluate,scope

        if (candidate:=scope(context,self.method)) is not None:
            return evaluate(context,self.method,self.spec,candidate)
        if native_hourly_requested(context,self.method):
            return recover_native_hourly(context,self.method,self.spec.id)
        source=context.sources[0].dataset
        result=source.copy()
        bounded={}
        if self.spec.input_contract["requires_fitted_state"]:
            from .mixed_gap_dag import predict

            values, missing, batch, states = self._historical_inputs(context)
            if missing.any():values[missing]=predict(batch,self.method,states)
        else:
            values=reconstruct(source[context.variable].to_series(),self.method).to_numpy()
            from .bounded_hourly_station_nearest import RADIUS, original as bounded_original, restrict

            if self.method=="nearest" and RADIUS in context.parameters:
                original_values,radius=bounded_original(context)
                values,bounded=restrict(original_values,values,radius)
        variable = context.variable
        input_values = np.asarray(source[variable].values)
        result[variable]=("time",values)
        result[variable].attrs=dict(source[variable].attrs)
        recovered = ~np.isfinite(input_values) & np.isfinite(values)
        filled = int(recovered.sum())
        confidence = {}
        if filled:
            if self.method in {"nearest", "ffill"}:
                # The kernel estimates values only. Reported sensor sigma
                # does not become the uncertainty of the recovered estimate.
                sigma_name = context.parameters.get("uncertainty_variable", "uncertainty")
                sigma = source.get(sigma_name) if sigma_name != variable else None
                if (sigma is not None and sigma.dims == ("time",) and sigma.dtype.kind in "fiu"
                        and sigma.attrs.get("uncertainty_kind") == "standard_deviation"
                        and sigma.attrs.get("uncertainty_for_variable", variable) == variable):
                    new_values = xr.DataArray(recovered, dims="time", coords={"time": source.time})
                    confidence = dict(estimated_recovery_uncertainty=False,
                                      recovered_sigma_unknown=filled,
                                      stale_sigma_cleared=int(np.count_nonzero((new_values & sigma.notnull()).values)))
                    result[sigma_name] = sigma.where(~new_values).assign_attrs(sigma.attrs)
            mask_name = source[variable].attrs.get("recovery_mask", variable+"__recovered")
            mask = source.get(mask_name)
            if (mask is None and "recovery_mask" in source[variable].attrs) or (mask is not None and (
                    mask.dims != ("time",) or mask.dtype.kind not in "biu" or not np.isin(mask.values, [0,1]).all())):
                raise DAGError("Original-data recovery mask is missing or invalid")
            if mask is not None:
                recovered |= mask.values.astype(bool)
            result[mask_name] = ("time", recovered.astype("uint8"))
            result[variable].attrs["recovery_mask"] = mask_name
            if (self.method in {"linear","ffill"} and result[variable].attrs.get("units")=="mm/day"
                    and result[variable].attrs.get("physical_variable")=="precipitation_amount"):
                # A detached filled series is not verified earlier replay.
                result[variable].attrs[f"native_baseline_{self.method}_rainfill"]=1
        report = dict(method=self.method, native_units_only=True, filled=filled,
                      remaining_missing=int((~np.isfinite(values)).sum()), no_op=bool(np.isfinite(input_values).all()),
                      input_spatial_semantics=source[variable].attrs.get("spatial_semantics"), **confidence, **bounded)
        record = TransformRecord(self.spec.id, report, source[variable].size, result[variable].size)
        return AlgorithmResult(EcoDataBundle(result, context.sources[0].history + (record,)), self.spec.id, report)


def temporal_setup():
    registry=AlgorithmRegistry()
    plugins={p.spec.id:p for p in [TemporalBaseline(m) for m in METHODS]}
    for plugin in plugins.values():registry.register(plugin)
    def source(inputs,params,external):
        artifact=external["series"]
        series=artifact.value
        targets=pd.DatetimeIndex(external["target_times"])
        if not series.loc[targets].isna().all():raise DAGError("Masked targets leaked into algorithm input")
        ds=xr.Dataset({"value":("time",series.to_numpy())},coords={"time":series.index})
        ds.value.attrs["units"]="1"  # Explicit retained-input scaling; not a claim about original PM units.
        quality=RawInputQualityGate().validate(ds,variable="value",intended_operation="temporal",requires_spatial=False)
        if quality["status"]=="BLOCK":raise DAGError("Raw temporal input blocked")
        return {"series":Artifact("masked_series",series,dict(artifact.metadata,input_quality=quality))}
    def predictor(method,kind):
        def run(inputs,params,external):
            item=inputs["series"]
            return {"prediction":Artifact(kind,reconstruct(item.value,method),dict(item.metadata))}
        return run
    def fallback(method):
        def run(inputs,params,external):
            primary,source=inputs["primary"],inputs["series"]
            if primary.metadata["entity_id"]!=source.metadata["entity_id"] or not primary.value.index.equals(source.value.index):
                raise DAGError("Fallback crossed entity or time axis")
            return {"prediction":Artifact("reconstruction_series",primary.value.fillna(reconstruct(source.value,method)),dict(primary.metadata))}
        return run
    def quality(inputs,params,external):
        item=inputs["prediction"]; target=pd.DatetimeIndex(external["target_times"])
        values=item.value.loc[target]
        ds=xr.Dataset({"value":("time",values.to_numpy())},coords={"time":target})
        ds.value.attrs["units"]="1"
        if not np.isfinite(values).all():raise DAGError("Output target coverage/nonnegative quality BLOCK")
        check=ResultQualityGate().validate(ds,ds,variable="value",semantic_type="continuous",nonnegative=True)
        if check["status"]=="BLOCK":raise DAGError("Output target coverage/nonnegative quality BLOCK")
        check["status"]="WARN";check["unit_status"]="UNCONFIRMED_NATIVE_UNITS_ONLY"
        check["checks"].append(dict(id="source.unit_unconfirmed",status="WARN",
            message="Only dimensionless normalized restoration checked; original physical concentration unit unconfirmed"))
        check["summary"]["WARN"]+=1;check["decision"]="exploratory_native_restoration_only"
        return {"field":Artifact("validated_field",dict(prediction=values.to_numpy(),quality=check),dict(item.metadata))}
    adapters={}
    p=lambda kind:Port(kind,META)
    adapters["source.temporal","run"]=NodeAdapter({}, {"series":p("masked_series")},source)
    for operation,plugin in plugins.items():
        adapters[operation,"direct"]=NodeAdapter({"series":p("masked_series")},{"prediction":p("reconstruction_series")},predictor(plugin.method,"reconstruction_series"))
        if plugin.method in {"linear","ffill"}:
            adapters[operation,"partial"]=NodeAdapter({"series":p("masked_series")},{"prediction":p("partial_series")},predictor(plugin.method,"partial_series"))
        if plugin.method in {"nearest","hour_median"}:
            adapters[operation,"fallback"]=NodeAdapter({"series":p("masked_series"),"primary":p("partial_series")},
                {"prediction":p("reconstruction_series")},fallback(plugin.method))
    adapters["quality.temporal","run"]=NodeAdapter({"prediction":p("reconstruction_series")},{"field":p("validated_field")},quality)
    registry.register_task_adapters("city_pm25_temporal",adapters,algorithm_ids=IDS,boundary_ids=("source.temporal","quality.temporal"))
    return registry,TemporalGraphFactory(adapters,IDS,max_nodes=8,max_depth=6)


class TemporalGraphFactory(TypedGolemFactory):
    SOURCES={"source.temporal":"series"}
    PARAMS={}

    def initial(self):
        from golem.core.optimisers.graph import OptGraph
        _,recipe=self.recipes("validated_field")[0]
        return OptGraph([self.instantiate(recipe,omit_root_ports=("prediction",))])
