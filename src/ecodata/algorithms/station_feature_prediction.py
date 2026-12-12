"""Real covariate-to-station-target estimation, not physical-field averaging."""
from time import perf_counter
import numpy as np
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmSpec, Compatibility
from ecodata.algorithms.feature_forest import fit_station_forest
from ecodata.algorithms.open_source_spatial import finish
from ecodata.algorithms.station_calibration import background_stations
from ecodata.core.exceptions import SchemaError


class StationFeatureForest:
    def __init__(self, group):
        self.group = group
        self.spec = AlgorithmSpec(
            id="fusion.station_rf_" + group, name="Station-target feature forest: " + group,
            version="1", category="multi_source_fusion", status="available",
            input_kinds=("rectilinear_grid", "station_table", "covariate_grid"), semantic_types=("continuous",),
            requires_training=True, requires_observations=True, requires_auxiliary=True,
            compute="medium", backend="existing station-group forest / scikit-learn", license="BSD-3-Clause",
            capabilities=("multi_source_fusion", "auxiliary_variable_estimation"),
            input_contract={"source_arity": 1, "requires_observations": True,
                            **({"optional_resources": ["rf_background_independent_station_observations"]} if group=="background" else
                               {"optional_resources": ["rf_joint_independent_station_observations","rf_joint_independent_weather"]} if group=="joint" else {})},
            output_contract={"kind": "rectilinear_grid"},
            notes="Fits available same-hour stations only; independent covariates retain their units/definitions; not a forecast.")

    def inputs(self, context):
        from dataclasses import replace
        source, train, _ = background_stations(replace(context, auxiliaries=()))
        if len(context.auxiliaries) != 1 or not train.split.eq("train").all() or "station_id" not in train:
            raise ValueError("One explicit covariate grid and train-only station IDs required")
        fields = context.parameters.get("feature_groups", {}).get(self.group)
        if not fields or len(set(fields)) != len(fields):
            raise ValueError("Declare independent covariate names for the feature group")
        cov = context.auxiliaries[0]
        if "time" not in cov.coords or not np.array_equal(cov.time, source.time):
            raise ValueError("Covariate and observation windows differ")
        if context.parameters.get("observation_crs") != "EPSG:4326":
            raise ValueError("Feature sampling currently requires explicit EPSG:4326 observations")
        for name in fields:
            if name not in cov or cov[name].dims != ("lat", "lon") or not cov[name].attrs.get("units"):
                raise ValueError("Missing finite 2D covariate with its own unit: " + name)
        table = train.copy()
        for name in fields:
            table[name] = cov[name].interp(lon=xr.DataArray(train.longitude, dims="station"),
                                           lat=xr.DataArray(train.latitude, dims="station")).values
        if len(train) < 4 or not np.isfinite(table[list(fields)].to_numpy(float)).all():
            raise ValueError("Insufficient fitting stations or incomplete source coverage")
        return source, table, cov, fields

    def compatibility(self, context):
        try:
            from .station_rf_visible_epochs import scope

            if self.group == "joint":
                from .station_rf_model_feature import prepare_joint

                context, _ = prepare_joint(context)
            prepared=scope(context,group=self.group)
            if prepared is not None:
                for chunk in prepared[2]:
                    self.inputs(chunk)
            else:
                self.inputs(context)
            return Compatibility(True, ())
        except (SchemaError, ValueError, KeyError, TypeError) as exc:
            return Compatibility(False, (str(exc),))

    def run(self, context):
        from .station_rf_native_roles import ORDINARY_KEY, MODE, NEAREST, WEATHER_MODERN_NEAREST, DISTINCT_JOINT_PREDICT_GRID, native_before_bilinear, annotate

        from .station_rf_visible_epochs import scope, run as multiple_verified_instants

        context,native = native_before_bilinear(context, group=self.group)
        model_role = {}
        if self.group == "joint":
            from .station_rf_model_feature import prepare_joint

            context, model_role = prepare_joint(context)
        started = perf_counter()
        if (prepared := scope(context,group=self.group)) is not None:
            return multiple_verified_instants(self,context,prepared,started)
        source, train, cov, fields = self.inputs(context)
        model, oof, folds = fit_station_forest(train, fields, compute_oof=False)
        lat, lon = list(context.target_lat), list(context.target_lon)
        x = np.column_stack([cov[name].interp(lat=lat, lon=lon).values.ravel() for name in fields])
        if not np.isfinite(x).all():
            raise ValueError("Incomplete query covariates; no cohort deletion")
        ds = xr.Dataset({context.variable: (("lat", "lon"), model.predict(x).reshape(len(lat), len(lon)))},
                        coords=dict(lat=lat, lon=lon, time=source.time), attrs=dict(source.attrs))
        ds[context.variable].attrs = dict(source[context.variable].attrs)
        ds.attrs["data_role"] = "station_target_estimate"
        if role:=model_role.get("model_feature_true_original_nearest_donor_UTC"):
            ds["rf_joint_native_model_donor_utc"]=xr.DataArray(np.datetime64(role))
            ds.rf_joint_native_model_donor_utc.attrs["time_basis"]="UTC"

        if clock:=model_role.get("model_feature_true_original_linear_UTC_bracket"):
            for side in ("left","right"):
                ds["rf_joint_native_linear_"+side+"_donor_utc"]=xr.DataArray(np.datetime64(clock[side]),attrs={"time_basis":"UTC"})
            ds["rf_joint_native_linear_right_weight"]=xr.DataArray(clock["right_weight"],attrs={"units":"1"})
        proof=annotate(context,source,train,cov,ds,fields)
        if proof:
            from .station_rf_edk_epoch import attest

            proof.update(attest(context, train, cov))
        if self.group == "joint" and proof:
            from .joint_rf_total_uncertainty import recipe as joint_rf_recipe

            proof.update(joint_rf_recipe(context,source,train,cov,ds,fields,proof))
        if native and not proof:
            raise SchemaError("Native weather RF-to-new-centres requires verified distinct measured, modeled, and covariate UTC support")
        if self.group=="background":
            from .station_rf_pchip_background import RECEIPT as PCHIP_USED

            model_role.update(context.parameters.get(PCHIP_USED) or {})
            if clock:=model_role.get("actual_background_true_original_linear_UTC_bracket"):
                for side in ("left","right"):
                    ds["rf_background_native_linear_"+side+"_donor_utc"]=xr.DataArray(
                        np.datetime64(clock[side]),attrs={"time_basis":"UTC"})
                ds["rf_background_native_linear_right_weight"]=xr.DataArray(clock["right_weight"],attrs={"units":"1"})
        return finish(context, self.spec, ds, dict(features=list(fields), fit_stations=train.station_id.tolist(),
            folds=folds, station_group_oof_rmse=None,
            kept_RF_native_before_bilinear=native and context.parameters.get(ORDINARY_KEY) is not True
                and context.parameters.get(MODE) not in {NEAREST,WEATHER_MODERN_NEAREST,
                    "raster_task.spatial.xarray_cubic","raster_task.pchip","raster_task.spatial.nearest",*(DISTINCT_JOINT_PREDICT_GRID-{"spatial.bilinear"})},
            kept_RF_native_for_new_centre_operation=context.parameters.get(MODE) if native else None,
            kept_RF_native_before_raster_ordinary=native and context.parameters.get(ORDINARY_KEY) is True,
            kept_RF_native_before_nearest=native and context.parameters.get(MODE) in {NEAREST,WEATHER_MODERN_NEAREST},
            reference_used=False, scope="same-hour retrospective spatial reconstruction",**proof,**model_role), started)
