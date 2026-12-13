"""User-facing uploaded-raster workflow. No reference field or task-class input."""
from dataclasses import asdict,dataclass,replace
from hashlib import sha256
from time import perf_counter
import numpy as np
import xarray as xr
from scipy.interpolate import PchipInterpolator
from ecodata.algorithms.contracts import AlgorithmContext,AlgorithmSpec,Compatibility
from ecodata.algorithms.registry import create_default_registry
from ecodata.algorithms.router import AlgorithmSelector
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.raster_reconstruction_task import (edges,degradation,compatible,result,
    RasterBaselineAdapter,NonnegativeRaster,CoarseObservationProjection,reconstruction_plans,_interpolated_centre_support,
    _selection_context)
from ecodata.core.schemas import EcoDataBundle,TransformRecord
from ecodata.evaluation.quality_gates import RawInputQualityGate
from ecodata.recognition import recognise_file


@dataclass(frozen=True)
class RasterRequest:
    variable: str="field"
    target_size: int=100
    description: str="Reconstruct a nonnegative continuous field"
    boundary_priority: float=0.
    gradient_priority: float=.3
    peak_priority: float=0.
    consistency_priority: float=.3


class ShapePreservingRaster:
    """Separable official PCHIP: protects observed shape, NOT unknown fine peaks."""
    spec=AlgorithmSpec("raster_task.pchip","Local shape-preserving PCHIP","1","raster_reconstruction","available",
        ("rectilinear_grid",),("continuous",),backend="SciPy PchipInterpolator, latitude then longitude",
        license="BSD-3-Clause",source_url="https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html",
        capabilities=("continuous_spatial_resampling","observed_monotone_shape_preservation"),input_contract=dict(source_arity=1),
        notes="C1 piecewise cubic slopes from observed secants; no invented subcell peak amplitude/location; axis order fixed")
    @staticmethod
    def _source_plane(context):
        from ecodata.algorithms.pressure_plane import horizontal_pressure_profile, selected_metpy_pressure
        from ecodata.algorithms.station_level_plane import selected_kriging_plane

        context, height = selected_kriging_plane(context)
        pressure,selected = None,None
        if height is None and context.sources:
            context,selected = selected_metpy_pressure(context,keep_profile=True)
            if selected is None:
                pressure = horizontal_pressure_profile(context.sources[0].dataset,context.variable,method="PCHIP")
        if context.sources:
            context = _selection_context(context)
            source = context.sources[0]
            ds = source.dataset
            field = ds.get(context.variable)
            if field is not None and "time" in field.coords and field.time.dims == ():
                from ecodata.algorithms.raster_reconstruction_task import _utc_declared
                from ecodata.algorithms.unchanged_time_support import _matches_time_coordinate

                time = field.time
                bounds = time.attrs.get("bounds") or time.encoding.get("bounds") or (
                    "time_bounds" if "time_bounds" in ds else None)
                temporal = field.attrs.get("temporal_semantics", ds.attrs.get("temporal_semantics"))
                if bounds is not None or temporal in {"mean", "interval_mean", "accumulation", "interval_total"}:
                    if (bounds not in ds or not _utc_declared(ds, field)
                            or not _matches_time_coordinate(time, ds[bounds])):
                        raise ValueError("PCHIP interval raster requires actual ordered UTC bounds containing its real time label")
                    if time.attrs.get("bounds") != bounds:
                        clock = time.assign_attrs(bounds=bounds)
                        clock.encoding = {k:v for k,v in time.encoding.items() if k != "bounds"}
                        ds = ds.assign_coords(time=clock)
                        context = replace(context, sources=(replace(source, dataset=ds), *context.sources[1:]))
        return context, height, pressure, selected

    @staticmethod
    def _daily_measured_geometry_scope(context):
        from ecodata.algorithms.raster_nearest_daily_station import daily_station_nearest_plan
        from ecodata.core.exceptions import SchemaError

        plan = daily_station_nearest_plan(context)
        if plan is not None:
            field = context.sources[0].dataset[context.variable]
            y,x = plan[1]
            target_cells = len(y)*len(x)
            if field.size > 131072 or target_cells*field.sizes["time"] > 131072:
                raise SchemaError("Bounded daily PCHIP exceeds the checked source or destination native work budget")
        return plan

    def compatibility(self,context):
        from ecodata.core.exceptions import SchemaError

        from ecodata.algorithms.pchip_visible_native_cube import native_slices

        try:
            if scope:=native_slices(context):
                for local in scope[0]:
                    checked=self.compatibility(local)
                    if not checked.eligible:
                        return checked
                return Compatibility(True,())
            if self._daily_measured_geometry_scope(context) is not None:
                return Compatibility(True, ())
            local, height, pressure, selected = self._source_plane(context)
            review = local
            if pressure is not None:
                source=local.sources[0]
                review=replace(local,sources=(replace(source,dataset=source.dataset.isel({pressure.name:0})),))
        except (ValueError, KeyError, TypeError, SchemaError) as error:
            return Compatibility(False, (str(error),))
        reasons = compatible(review)
        if not reasons:
            raster = review.sources[0].dataset
            for axis in ("lat", "lon"):
                coord = raster.coords.get(axis)
                if (coord is None or coord.dims != (axis,) or coord.size < 2
                        or coord.dtype.kind not in "fiu" or not np.isfinite(coord.values).all()
                        or not np.all(np.diff(coord.values) > 0)):
                    reasons.append("PCHIP needs at least two finite increasing real coordinates on each lat/lon raster axis")
                    break
        if not reasons and any(v is not None for v in (height,pressure,selected)):
            scope = "Selected-height" if height is not None else (
                "Selected-pressure" if selected is not None else "Pressure-profile")
            source = local.sources[0].dataset
            targets = ((source.lat, np.asarray(local.target_lat)), (source.lon, np.asarray(local.target_lon)))
            if any(query.ndim != 1 or not query.size or not np.isfinite(query).all()
                   or len(np.unique(query)) != len(query)
                   or query.min() < axis.min() or query.max() > axis.max()
                   for axis, query in targets):
                reasons.append(scope+" PCHIP needs finite distinct coordinates inside the actual source footprint")
            elif all(np.isin(query, axis).all() for axis, query in targets):
                reasons.append(scope+" PCHIP has no new target coordinates; do not repeat existing samples")
            if (pressure is not None or selected is not None) and any(axis.dims!=(axis.name,) or axis.size<2 or
                    not np.isfinite(axis).all() or not np.all(np.diff(axis)>0) for axis,_ in targets):
                reasons.append("Pressure-profile PCHIP requires two finite increasing horizontal axes")
        return Compatibility(not reasons, tuple(reasons))

    def run(self,context):
        from ecodata.algorithms.pchip_visible_native_cube import native_slices, stacked

        if scope:=native_slices(context):
            return stacked(context,*scope,self.run)
        if (daily := self._daily_measured_geometry_scope(context)) is not None:
            from ecodata.algorithms.raster_nearest_daily_station import run_daily_station_nearest
            return run_daily_station_nearest(context,daily,self.run,self.spec.id,centre_method=self.spec.id)
        check = self.compatibility(context)
        if not check.eligible:
            raise ValueError("; ".join(check.reasons))
        started=perf_counter()
        actual = context.sources[0].dataset[context.variable]
        context, height, pressure, selected = self._source_plane(context)
        source=context.sources[0].dataset
        field=source[context.variable]
        lat=np.clip(context.target_lat,source.lat.min().item(),source.lat.max().item())
        lon=np.clip(context.target_lon,source.lon.min().item(),source.lon.max().item())
        stage=PchipInterpolator(source.lat.values,field.values,axis=-2,extrapolate=False)(lat)
        output=PchipInterpolator(source.lon.values,stage,axis=-1,extrapolate=False)(lon)
        report=dict(backend="SciPy PCHIP",axis_order="lat then lon",observed_shape_only=True,
                    unobserved_peaks_identifiable=False,boundary="constant nearest edge",
                    exact_singleton_snapshot="time" in actual.dims)
        if pressure is not None:
            from ecodata.algorithms.contracts import AlgorithmResult
            from ecodata.algorithms.unchanged_time_support import preserve_unchanged_time_support

            if output.shape != (pressure.size,len(lat),len(lon)) or not np.isfinite(output).all():
                raise ValueError("PCHIP must retain a finite horizontal field for every actual pressure")
            ds=xr.Dataset({context.variable:((pressure.name,"lat","lon"),output,dict(field.attrs))},
                coords={pressure.name:pressure,"lat":lat,"lon":lon,"time":source.time},attrs=dict(source.attrs))
            for axis in ("lat","lon"):
                ds[axis].attrs.update({k:v for k,v in source[axis].attrs.items() if k!="bounds"})
            ds=preserve_unchanged_time_support(source,ds)
            provenance=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
            if origin:=ds.attrs.get("algorithm_id"):
                ds.attrs["source_algorithm_id"]=origin
            ds.attrs.update(provenance,algorithm_id=self.spec.id)
            ds[context.variable].attrs.update(provenance)
            report.update(preserved_pressure_axis=pressure.name,pressure_units=pressure.attrs["units"],
                          preserved_pressure_levels=pressure.values.tolist(),vertical_interpolation=False,
                          boundary="no extrapolation on verified pressure profiles")
            bundle=context.sources[0]
            prediction=AlgorithmResult(replace(bundle,dataset=ds),self.spec.id,report)
            prediction=_interpolated_centre_support(prediction,context,point_kernel=True)
            record=TransformRecord(self.spec.id,prediction.report,int(field.size),int(output.size),perf_counter()-started)
            return replace(prediction,data=replace(prediction.data,history=bundle.history+(record,)))
        prediction=result(context,self.spec.id,output,report)
        if selected is not None:
            ds=prediction.data.dataset.assign_coords({selected.name:selected})
            provenance=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
            ds.attrs.update(provenance)
            ds[context.variable].attrs.update(provenance)
            prediction=replace(prediction,data=replace(prediction.data,dataset=ds),report=dict(prediction.report,
                selected_pressure=dict(coordinate=selected.name,value=float(selected.item()),unit=selected.attrs["units"]),
                boundary="no extrapolation on verified selected pressure"))
            return _interpolated_centre_support(prediction,context,point_kernel=True)
        if height is not None:
            ds = prediction.data.dataset.assign_coords(z=source.z)
            prediction = replace(prediction, data=replace(prediction.data, dataset=ds),
                                 report=dict(prediction.report, selected_height_m=height))
            return _interpolated_centre_support(prediction,context,point_kernel=True)
        return _interpolated_centre_support(prediction,context,compare_cell_bounds=True)


def upload_registry():
    registry=create_default_registry()
    for identifier in ["spatial.nearest","spatial.bilinear","spatial.xarray_cubic"]:
        registry.register(RasterBaselineAdapter(registry.get(identifier)))
    for plugin in [ShapePreservingRaster(),NonnegativeRaster(),CoarseObservationProjection()]:registry.register(plugin)
    from ecodata.algorithms.raster_reconstruction_task import GridCentreStationAdapter
    for identifier in ["fusion.idw","station.metpy_linear","station.pykrige_ordinary"]:
        registry.register(GridCentreStationAdapter(registry.get(identifier)))
    return registry


FEATURE_NAMES=("mean","std","range","gradient_mean","gradient_p95","flat_fraction","edge_concentration",
    "curvature_mean","extrema_fraction","max_median_ratio","unique_fraction","scale")


def input_features(context):
    from ecodata.algorithms.semantic_requirements import SemanticFeatureExtractor
    return SemanticFeatureExtractor.raster_features(context.sources[0].dataset,context.variable,len(context.target_lat))


def objective_weights(request):
    # Metric order: normalized RMSE, gradient, boundary-side RMSE, peak amplitude,
    # peak location, coarse observation error. No generator labels or algorithm IDs.
    return np.array([1.,request.gradient_priority,request.boundary_priority,
        request.peak_priority,.5*request.peak_priority,request.consistency_priority])


def route(features,request,model,plans,registry,*,single_only=False):
    vector=np.array([[features[n] for n in model["features"]]])
    estimated=model["regressor"].predict(model["scaler"].transform(vector)).reshape(len(model["plans"]),6)
    scores=estimated@objective_weights(request)
    available={p.id:p for p in plans};options=[]
    for identifier,score,components in zip(model["plans"],scores,estimated):
        if identifier not in available:continue
        plan=available[identifier];composite=plan.steps[-1].endswith("consistency")
        if single_only and composite:continue
        cost=sum({"low":1,"medium":3,"high":8}.get(registry.get(s).spec.compute,8) for s in plan.steps)
        options.append(dict(plan=identifier,predicted_score=float(score),predicted_components=components.tolist(),
            declared_cost_units=cost,composite=composite))
    if not options:raise ValueError("No compatible learned routing candidates")
    minimum=min(o["predicted_score"] for o in options)
    near=[o for o in options if o["predicted_score"]<=minimum+model["indifference_tolerance"]]
    chosen=min(near,key=lambda o:(o["declared_cost_units"],o["predicted_score"],o["plan"]))
    return chosen["plan"],dict(features=features,weights=objective_weights(request).tolist(),candidates=options,
        selected=chosen["plan"],reason="Development-only predicted task loss; within frozen tolerance choose lower declared cost",
        indifference_tolerance=model["indifference_tolerance"],hidden_truth_access=False,
        filename_or_task_class_used=False,normalization_fit_on="development only")


def process_raster_upload(upload,request,model=None,*,mode="automatic",execute_all=False):
    """Same UploadedFile handler is used by Streamlit and the benchmark client."""
    clock=perf_counter();content=upload.getvalue()
    parsed,info=recognise_file(upload.name,content)
    variable=request.variable
    if variable not in parsed:raise ValueError("Select the actual uploaded variable")
    if parsed[variable].dims!=("lat","lon") or parsed.sizes["lat"]!=parsed.sizes["lon"]:
        raise ValueError("Current raster entry requires a square 2D lat/lon continuous raster")
    if not 4<=parsed.sizes["lat"]<=200 or not 4<=request.target_size<=200:raise ValueError("Raster size outside bounded CPU task")
    # Whitelist physical metadata. Do not send filename, arbitrary attrs or descriptor labels to routing.
    source=parsed[[variable]].copy();source.attrs={"crs":info.crs or parsed.attrs.get("crs")}
    source[variable].attrs={k:v for k,v in parsed[variable].attrs.items() if k in {"units","data_kind","spatial_semantics","physical_variable"}}
    unit=source[variable].attrs.get("units")
    if not unit:raise ValueError("Explicit units required, no guessing")
    quality=RawInputQualityGate().validate(source,variable=variable,intended_operation="reconstruction",expected_unit=unit,requires_spatial=True)
    if quality["status"]=="BLOCK":raise ValueError("Raw input quality gate BLOCK: "+str(quality))
    ye,xe=edges(source.lat),edges(source.lon);n=request.target_size
    target=xr.Dataset(coords={"lat":ye[0]+(np.arange(n)+.5)*(ye[-1]-ye[0])/n,
        "lon":xe[0]+(np.arange(n)+.5)*(xe[-1]-xe[0])/n},attrs=dict(source.attrs))
    target[variable]=(("lat","lon"),np.zeros((n,n)));target[variable].attrs=dict(source[variable].attrs)
    reconstructed_coarse,operator=degradation(target,source.sizes["lat"],variable)
    for axis in ["lat","lon"]:np.testing.assert_allclose(reconstructed_coarse[axis],source[axis],atol=1e-10)
    context=AlgorithmContext((EcoDataBundle(source),),variable,"continuous",tuple(target.lat.values),tuple(target.lon.values),
        model_constraints={"unit":unit,"output_unit":unit,"nonnegative":True},input_quality=quality,
        parameters={"coarse_reference":source,"degradation_operator":operator})
    registry=upload_registry();plans,screen=reconstruction_plans(registry,context)
    shared_decision=AlgorithmSelector(registry).decide(context,dict(operation="spatial_reconstruction",
        spatial_resolution_km=float(abs(float(target.lat[1]-target.lat[0]))*111.)))
    # Constraint tails consume the predicted grid, not the uploaded coarse grid;
    # their compatibility remains checked against that real intermediate.
    plans=tuple(p for p in plans if shared_decision.matches[p.steps[0]]["eligible"])
    features=input_features(context);decision=None;selected=None
    if mode in {"automatic","automatic_single"}:
        if model is None:raise ValueError("Frozen development router required; no validation truth fallback")
        selected,decision=route(features,request,model,plans,registry,single_only=mode=="automatic_single")
    elif mode!="benchmark":raise ValueError("Unknown public raster mode")
    pipeline=UnifiedAlgorithmPipeline(registry);outputs={};reports={};failures=[]
    for plan in plans:
        if not execute_all and plan.id!=selected:continue
        try:
            result_value=pipeline.run(context,plan)
            outputs[plan.id]=result_value.data.dataset
            reports[plan.id]=result_value.report
        except Exception as exc:failures.append(dict(plan=plan.id,error=str(exc)))
    if selected and selected not in outputs:raise ValueError("Selected pipeline failed: "+str(failures))
    trace=dict(entry="Streamlit single-source raster upload",input_sha256=sha256(content).hexdigest(),
        filename_for_audit_only=upload.name,input_descriptor=info.as_dict(),task_requirements=asdict(request),
        available_metadata=dict(variable=variable,units=unit,crs=source.attrs["crs"],source_shape=list(source[variable].shape)),
        input_features=features,quality_input=quality,screening={s:dict(eligible=c.eligible,reasons=c.reasons) for s,c in screen.items()},
        plans=[dict(id=p.id,steps=p.steps) for p in plans],decision=decision,shared_decision=shared_decision.as_dict(),mode=mode,
        failures=failures,runtime_seconds=perf_counter()-clock,reference_field_received=False)
    return dict(outputs=outputs,reports=reports,trace=trace,features=features,selected=selected,operator=operator,
        coarse=source,request=request)
