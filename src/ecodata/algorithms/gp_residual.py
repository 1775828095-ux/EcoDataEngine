"""Background plus regularised GP residuals; no automatic accuracy claims."""
from importlib.metadata import version
from time import perf_counter

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import CRS, Transformer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF

from ecodata.algorithms.contracts import AlgorithmSpec, Compatibility
from ecodata.algorithms.open_source_spatial import finish
from ecodata.algorithms.gp_pressure_parent import RESOURCE as PRESSURE_OBSERVATIONS, checked_edk_pressure_gp
from ecodata.algorithms.gp_universal_parent import RESOURCE as UNIVERSAL_OBSERVATIONS, checked_universal_gp
from ecodata.algorithms.gp_observation_interpolation_parent import RESOURCE as INDEPENDENT_STATIONS, scope as checked_interpolation_gp
from ecodata.algorithms.open_source_stations import station_inputs
from ecodata.core.exceptions import SchemaError


def _verified_repair_snapshot(context):
    """Convert only the already recovered actual singleton instantaneous plane."""
    from dataclasses import replace
    from ecodata.algorithms.open_source_stations import _is_utc_basis, verified_station_epoch
    from ecodata.algorithms.pressure_plane import _pressure_axes

    if len(context.sources) != 1:
        return context
    source, = context.sources
    ds = source.dataset
    field = ds.get(context.variable)
    event = source.history[-1] if source.history else None
    if (field is None or field.dims != ("time", "lat", "lon") or ds.sizes["time"] != 1
            or not event or event.method not in {"reconstruction.grid_gap_cubic", "reconstruction.grid_gap_linear"}):
        return context
    stamp = field.time
    linear = event.method == "reconstruction.grid_gap_linear"
    label = "Linear" if linear else "Cubic"
    if (stamp.dtype.kind != "M" or np.isnat(stamp.values).any()
            or not _is_utc_basis(*(meta.get(key) for meta in (ds.attrs,field.attrs,stamp.attrs)
                                   for key in ("time_basis","timezone")))
            or field.attrs.get("temporal_semantics") not in {"instantaneous","instant","point_in_time"}
            or {"time_bounds","time_bnds"} & set(ds.variables) or stamp.attrs.get("bounds") or stamp.encoding.get("bounds")
            or "z" in field.coords or _pressure_axes(field)):
        raise SchemaError(f"{label} repair GP needs one verified instantaneous UTC raster, not an interval or layer")
    if (not event.parameters.get("visible_values_preserved") or event.parameters.get("analytic_identity")
            or event.parameters.get("boundary_nearest_cells") != 0):
        raise SchemaError(f"{label} repair GP needs actual interior recovery, not boundary extrapolation or a repeated complete field")
    if linear:
        proof = event.parameters.get("verified_single_utc_linear_interior")
        if (not proof or proof.get("epoch") != str(stamp.values[0]) or not proof.get("reconstructed")
                or field.attrs.get("spatial_semantics") != "grid_estimate"):
            raise SchemaError("Linear repair GP needs a live physically supported interior model recovery receipt")
    observations = context.observations
    if not isinstance(observations,pd.DataFrame):
        raise SchemaError(f"{label} repair GP needs a separate measured context")
    origin, observed = ds.attrs.get("source_id"), observations.attrs.get("source_id")
    if (not all(isinstance(identity,str) and identity.strip() for identity in (origin,observed))
            or origin.strip().casefold() == observed.strip().casefold()
            or observations.attrs.get("source_role") not in {"measured","observation","observations","station_observations"}):
        raise SchemaError(f"{label} repair GP needs separately identified measured observations")
    obs_crs, declared_crs = observations.attrs.get("crs"), context.parameters.get("observation_crs")
    if (not obs_crs or not declared_crs or not CRS.from_user_input(obs_crs).equals(
            CRS.from_user_input(declared_crs),ignore_axis_order=True)):
        raise SchemaError(f"{label} repair GP observation CRS conflicts with its declared source")
    if (observations.attrs.get("temporal_semantics") not in {"instantaneous","instant","point_in_time"}
            or verified_station_epoch(observations,context) != stamp.values[0]):
        raise SchemaError(f"{label} repair GP needs the same explicitly verified observation time")
    return replace(context, sources=(replace(source,dataset=ds.isel(time=0)),))


def _checked_background(context):
    if len(context.sources)!=1:
        return context,None,None
    stage, independent = checked_interpolation_gp(_verified_repair_snapshot(context))
    stage, universal = checked_universal_gp(stage)
    stage, pressure = checked_edk_pressure_gp(stage)
    from .gp_scoped_residual_parent import verify_distinct_surface_residual_gp

    verify_distinct_surface_residual_gp(stage)
    return stage,universal or independent,pressure


class GPResidualPlugin:
    spec = AlgorithmSpec(
        id="fusion.gp_residual", name="Background plus Gaussian-process residual correction",
        version=version("scikit-learn"), category="multi_source_fusion", status="available",
        input_kinds=("rectilinear_grid", "station_table"), semantic_types=("continuous",),
        requires_observations=True, compute="medium", license="BSD-3-Clause", backend="scikit-learn",
        source_url="https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/gaussian_process/_gpr.py",
        capabilities=("multi_source_fusion", "observation_constraint"),
        preconditions=("same_time", "same_physical_variable", "training_station_split", "explicit_gp_parameters"),
        input_contract={"source_arity": 1, "requires_observations": True, "semantic_types": ["continuous"],
                        "parameter_domains": {name:{"type":"number","exclusiveMinimum":0}
                            for name in ("gp_length_scale_m","gp_signal_std","gp_noise_std")},
                        "optional_resources": [PRESSURE_OBSERVATIONS, UNIVERSAL_OBSERVATIONS, INDEPENDENT_STATIONS]},
        output_contract={"kind": "grid", "uncertainty": "conditional residual GP only; not total error"},
        verification_evidence=("tests/test_gp_residual.py",),
        notes="Fixed user/development parameters; zero-mean residual prior; no test-label fitting, no nonnegative or conservation guarantee.")

    def inputs(self, context):
        if len(context.sources) != 1 or context.auxiliaries or context.semantic_type != "continuous":
            raise SchemaError("GP residual requires one continuous background and observations; no undeclared auxiliaries")
        source, target, axes, train, points, query, outside, dropped = station_inputs(context, 3)
        if axes != ("lat", "lon") or not CRS.from_user_input(source.attrs["crs"]).equals(CRS.from_epsg(4326)):
            raise SchemaError("GP residual currently requires an EPSG:4326 lat/lon background")
        if source[context.variable].dims != ("lat", "lon") or not np.isfinite(source[context.variable]).all():
            raise SchemaError("A finite single 2D background is required")
        from .native_nearest_edk import _protected, _PROTECTED, _ROLE_LABELS
        raw=context.observations
        if (_protected(raw.attrs,source.attrs,source[context.variable].attrs)
                or any(raw[k].astype(str).str.strip().str.casefold().isin(_PROTECTED).any() for k in _ROLE_LABELS if k in raw)):
            raise SchemaError("Protected or locked scoring values cannot fit GP")
        if dropped or not context.observations.split.eq("train").all():
            raise SchemaError("Only finite train observations may enter GP fitting; no cohort deletion")
        if "time" not in source.coords or source.time.size != 1 or "time" not in train or train.time.isna().any():
            raise SchemaError("Explicit single background/observation time required")
        stamp = pd.to_datetime(np.asarray(source.time).ravel()[0], utc=True)
        if not pd.to_datetime(train.time, utc=True).eq(stamp).all():
            raise SchemaError("Background and observation times differ")
        physical = source[context.variable].attrs.get("physical_variable")
        if not physical or "variable" not in train or not train.variable.eq(physical).all():
            raise SchemaError("Explicit matching physical_variable/observation variable required")
        params = context.parameters
        keys = ("gp_length_scale_m", "gp_signal_std", "gp_noise_std")
        if any(k not in params or isinstance(params[k], bool) or not np.isfinite(params[k]) or params[k] <= 0 for k in keys):
            raise SchemaError("Explicit positive gp_length_scale_m, gp_signal_std, gp_noise_std required")
        if len(train) > 1000:
            raise SchemaError("Dense GP limited to 1000 stations; no silent subsampling")
        tx = Transformer.from_crs(params["observation_crs"], "EPSG:4326", always_xy=True)
        lon, lat = tx.transform(train.longitude.to_numpy(float), train.latitude.to_numpy(float))
        sampled = source[context.variable].interp(lon=xr.DataArray(lon, dims="station"), lat=xr.DataArray(lat, dims="station"))
        background = source[context.variable].interp({a: target[a] for a in axes})
        if not np.isfinite(sampled).all() or not np.isfinite(background).all():
            raise SchemaError("Background must cover every station and output point; no edge extrapolation")
        return source, target, axes, train, points, query, sampled.values, background

    def compatibility(self, context):
        from .native_timed_gp import proven_independent_gp_times

        try:
            if plan:=proven_independent_gp_times(context):
                for instance in plan[1]:
                    self.inputs(instance)
                return Compatibility(True,warnings=("GP standard deviation is conditional on fixed covariance, not calibrated total error",))
            scoped, _, _ = _checked_background(context)
            self.inputs(scoped)
        except (SchemaError, ValueError, KeyError, IndexError, TypeError) as exc:
            return Compatibility(False, (str(exc),))
        return Compatibility(True, warnings=("GP standard deviation is conditional on the fixed covariance, not calibrated total error",))

    def run(self, context):
        from .native_timed_gp import proven_independent_gp_times,run_proven_independent_gp_times

        started = perf_counter()
        if plan:=proven_independent_gp_times(context):
            return run_proven_independent_gp_times(self,context,plan,started)
        context, universal, pressure = _checked_background(context)
        source, target, axes, train, points, query, sampled, background = self.inputs(context)
        p = context.parameters
        kernel = ConstantKernel(p["gp_signal_std"]**2, "fixed") * RBF(p["gp_length_scale_m"], "fixed")
        model = GaussianProcessRegressor(kernel=kernel, alpha=p["gp_noise_std"]**2,
                                         optimizer=None, normalize_y=False)
        model.fit(points, train.value.to_numpy(float) - sampled)
        correction, std = model.predict(query, return_std=True)
        output = target.copy().assign_coords(time=np.asarray(source.time).ravel()[0])
        output[context.variable] = background + correction.reshape(background.shape)
        output[context.variable].attrs = dict(source[context.variable].attrs)
        output["background_value"] = background
        output["residual_correction"] = (axes, correction.reshape(background.shape))
        output["residual_gp_std"] = (axes, std.reshape(background.shape))
        for name in ("residual_correction", "residual_gp_std"):
            output[name].attrs["units"] = source[context.variable].attrs["units"]
        output["residual_gp_std"].attrs["uncertainty_scope"] = "latent residual GP conditional on fixed parameters; excludes background and parameter uncertainty"
        report = dict(training_count=len(train), parameters={k: p[k] for k in ("gp_length_scale_m", "gp_signal_std", "gp_noise_std")},
                      optimizer=None, reference_used=False, accuracy_assessed=False,
                      stages=["sample_background", "observed_minus_background", "GP_fit_predict", "background_plus_residual"])
        native=str(source[context.variable].attrs.get("spatial_semantics") or source.attrs.get("spatial_semantics") or "")
        if native in {"cell_mean","flux","grid_estimate"}:
            from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

            support=dict(spatial_semantics="grid_estimate",source_spatial_semantics=native,
                         areal_support_status=UNVERIFIED_CENTRE_SUPPORT,source_role="model_estimate",
                         spatial_support_basis="GP residual point conditioning at target centres, without an areal observation operator",
                         ecodata_resource_provenance="model_estimate")
            output.attrs.update(support)
            output[context.variable].attrs.update(support)
            if not all(np.array_equal(source[axis].values,output[axis].values) for axis in axes):
                output["background_value"].attrs.update(support)
            report["destination_area_statistic_verified"]=False
        if universal is not None:
            output = output.assign_coords(time=source.time)
            output.attrs["fusion_method"] = "gaussian_process_residual"
            report.update(universal)
        if pressure is not None:
            level = pressure["selected_pressure"]["coordinate"]
            output = output.assign_coords({level:source[level],"time":source.time})
            output.attrs["fusion_method"] = "gaussian_process_residual"
            report.update(pressure)
        from .raster_reconstruction_task import _utc_declared
        from .open_source_stations import verified_station_epoch

        if (source.time.dims == () and source.time.dtype.kind == "M"
                and source[context.variable].attrs.get("temporal_semantics") == "instantaneous"
                and not (source.time.attrs.get("bounds") or source.time.encoding.get("bounds") or "time_bounds" in source)
                and _utc_declared(source,source[context.variable])
                and verified_station_epoch(train,context) == source.time.values):
            output.time.attrs.update(time_basis="UTC",timezone="UTC")
            report["verified_native_utc_gp_epoch"] = str(output.time.values)
        from .residual_scoped_gp_parent import KEY, native_surface_gp_receipt

        independent_fit = native_surface_gp_receipt(context, source, train)
        if independent_fit:
            output.attrs["verified_native_surface_gp_fit"] = "true"
            report[KEY] = independent_fit
        return finish(context, self.spec, output, report, started)
