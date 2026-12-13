"""Matched model background is a real covariate, not a substitute for measured stations."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity

UNIVERSAL="station.pykrige_universal"
REGRESSION="station.pykrige_regression"
NATURAL="station.metpy_natural_neighbor"
BARNES="station.metpy_barnes"
CRESSMAN="station.metpy_cressman"
NEAREST="raster_task.spatial.nearest"
NEAREST_ALIAS="spatial.regrid.nearest"
PCHIP="raster_task.pchip"
CUBIC="raster_task.spatial.xarray_cubic"
RASTER_LINEAR="raster_task.station.metpy_linear"
LINEAR="station.metpy_linear"
SAMPLE_MEAN="spatial.xarray_mean"
NATIVE_CUBIC="spatial.xarray_cubic"
RASTER_BILINEAR="raster_task.spatial.bilinear"
RASTER_IDW="raster_task.fusion.idw"
MEDIAN="spatial.median_filter"
ORDINARY_RASTER="raster_task.station.pykrige_ordinary"
PROJECTION="raster_task.nonnegative"
EXTRA={UNIVERSAL:{NEAREST,MEDIAN,SAMPLE_MEAN},REGRESSION:{PCHIP,SAMPLE_MEAN},BARNES:{ORDINARY_RASTER,CUBIC,RASTER_BILINEAR},
       CRESSMAN:{NEAREST_ALIAS,CUBIC,PROJECTION,RASTER_LINEAR,NATIVE_CUBIC},NATURAL:{UNIVERSAL},
       LINEAR:{SAMPLE_MEAN,CUBIC,RASTER_IDW}}
PRODUCERS=set().union(*EXTRA.values())
MARK="_executor_measured_station_live_drift"
TOKEN=object()
MODE="_verified_station_live_covariate"


def validate_a(context):
    """Only this Universal edge truly needs a claim about A's fitting table."""
    from .live_station_residual_surface import surface
    from .metpy_measured_residual import _checked

    ds=context.sources[0].dataset
    a=surface(ds,ds.get(context.variable),cube=False)
    cohort=_checked(context.observations)
    if (context.auxiliaries or _identity(ds)==_identity(cohort)
            or not np.all(cohort.time.to_numpy(dtype="datetime64[ns]")==a.time.values)
            or set(cohort.unit)!={a.attrs["units"]} or set(cohort.variable)!={a.attrs["physical_variable"]}):
        raise SchemaError("Original Universal must fit only its separately measured same-UTC development cohort")


def _assert_disjoint(context,f,original,rows,report):
    from .gp_pressure_parent import cohort_receipt

    proof=report.get("_universal_measured_cohort") or {}
    a=context.observations
    if (a is None or report.get("verified_observation_epoch")!=str(f.time.values)
            or report.get("dropped_records")!=0 or report.get("training_count")!=len(a)
            or report.get("outside_station_hull_fraction")!=0 or report.get("auxiliary_used")
            or not proof.get("station_keys")):
        raise SchemaError("Live Universal must carry its actual original measured station fit and known UTC")
    if _identity(a) in {_identity(original),_identity(rows)}:
        raise SchemaError("Universal and Natural Neighbor need disjoint independent raw station cohort source identities")
    ctx=replace(context,observations=rows,parameters={**context.parameters,"observation_crs":"EPSG:4326"})
    verified=cohort_receipt(ctx,rows)
    earlier=cohort_receipt(replace(ctx,observations=a),a)
    if (earlier!=proof or verified["source_fingerprint"]==proof["source_fingerprint"]
            or set(verified["station_keys"]) & set(proof["station_keys"])):
        raise SchemaError("Universal fit and later residual stations must be actually disjoint by raw source, ID and WGS84 location")


def expected(context,o,f,original,rows,parent):
    op=parent["algorithm"]
    report=parent.get("report") or {}
    if op not in PRODUCERS:
        raise SchemaError("Unknown station background producer")
    if (not np.isfinite(f).all() or not np.array_equal(o.time,f.time)
            or any(float(f[k].min())<float(o[k].min()) or float(f[k].max())>float(o[k].max()) for k in ("lat","lon"))
            or report.get("boundary_extended_pixels",0)!=0):
        raise SchemaError("Live station background requires finite in-domain actual model centres without extension and exact UTC")
    same=all(np.array_equal(o[k],f[k]) for k in ("lat","lon"))
    if same!=(op in {PROJECTION,MEDIAN}):
        raise SchemaError("Raster constraint must retain its original geometry; other reviewed A stages must change their actual centres")
    live=context.sources[0]
    if op==UNIVERSAL:
        if (not live.history or live.history[-1].method!=op
                or live.history[-1].parameters!=report or f.attrs.get("source_role")!="model_estimate"):
            raise SchemaError("Requires the actual live Universal station fit, not a detached model")
        _assert_disjoint(context,f,original,rows,report)
        return f.values
    if op in {ORDINARY_RASTER,RASTER_LINEAR}:
        native=op.removeprefix("raster_task.")
        if (report.get("upstream")!=native or report.get("support_approximation")!=
                "upstream raster values as centre-value proxies; not true point observations"
                or (op==ORDINARY_RASTER and report.get("destination_area_statistic_verified") is not False)):
            raise SchemaError("Requires actual native raster proxy estimate, not fake measured stations or detached raster")
        return f.values
    if op==PROJECTION:
        count=int((o<0).sum())
        if (count<1 or report.get("negative_projection_count")!=count
                or context.model_constraints.get("nonnegative") is not True
                or o.attrs["physical_variable"] not in {"mass_concentration_of_pm2p5_ambient_aerosol_in_air",
                    "mass_concentration_of_pm2p5_in_air","surface_downwelling_shortwave_flux_in_air"}):
            raise SchemaError("Live nonnegative residual requires actual changed values of a declared nonnegative physical model quantity")
        return np.maximum(o.values,0.)
    if op==PCHIP:
        from scipy.interpolate import PchipInterpolator

        if report.get("backend")!="SciPy PCHIP" or report.get("axis_order")!="lat then lon":
            raise SchemaError("Regression drift must be the actual live PCHIP product")
        return PchipInterpolator(o.lon,PchipInterpolator(o.lat,o.values,axis=0,extrapolate=False)(f.lat),
                                 axis=1,extrapolate=False)(f.lon)
    if op in {SAMPLE_MEAN,MEDIAN,NATIVE_CUBIC,RASTER_BILINEAR,RASTER_IDW}:
        from .station_native_centre_backgrounds import expected_values

        return expected_values(context,o,f,original,parent)
    if op==CUBIC:
        if report.get("upstream")!="spatial.xarray_cubic":
            raise SchemaError("Cressman residual requires the actual cubic producer")
        return o.interp(lat=f.lat,lon=f.lon,method="cubic").values
    if op==NEAREST and report.get("upstream")!="spatial.nearest":
        raise SchemaError("Universal drift must be the actual raster nearest backend")
    if op==NEAREST_ALIAS and (not live.history or live.history[-1].method!="spatial.regrid.nearest"):
        raise SchemaError("Cressman residual must be the actual native nearest alias backend")
    return o.interp(lat=f.lat,lon=f.lon,method="nearest").values


def marker(context):return context.parameters.get(MODE) is TOKEN


def complete(context,output,source,epoch,outside,report):
    if not marker(context):
        return report
    from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

    if epoch is None or outside.any() or not report["auxiliary_used"] or report["dropped_records"] or not np.isfinite(output[context.variable]).all():
        raise SchemaError("Live model drift only executes inside the actual measured hull at the true matched UTC")
    name="live_native_modeled_covariate"
    field=source[context.variable]
    prior=field.interp(lat=output.lat,lon=output.lon)
    output[name]=(("lat","lon"),prior.values,dict(units=field.attrs["units"],source_role="model_diagnostic"))
    support=dict(areal_support_status=UNVERIFIED_CENTRE_SUPPORT,source_role="model_estimate",
         ecodata_resource_provenance="model_estimate",spatial_support_basis="live A model drift fitted against independent original stations")
    output.attrs.update(support)
    output[context.variable].attrs.update(support,ancillary_variables=name)
    if "kriging_variance" in output:
        output["kriging_variance"].attrs["variance_scope"]="conditional drift fit variance, not total model uncertainty"
    return {**report,"parent_numeric_values_used":True,"parent_input_role":"live_modeled_spatial_drift",
            "verified_independent_measured_residual_parent":context.parameters[MARK],
            "independent_measured_covariate_fit":True,"total_uncertainty_estimated":False}
