"""Thin Registry adapters; all numerical kernels belong to the named upstreams."""
from __future__ import annotations

from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

import numpy as np
import xarray as xr
from pyproj import CRS

from ecodata.algorithms.contracts import AlgorithmResult, AlgorithmSpec, Compatibility
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle, TransformRecord
from ecodata.spatial.regridding import normalize_grid_axes


def grid_target(context):
    source = context.sources[0].dataset
    axes = ("lat", "lon") if {"lat", "lon"}.issubset(source.dims) else ("y", "x")
    target = context.parameters.get("target_grid")
    if target is None:
        if context.target_lat is None or context.target_lon is None:
            raise SchemaError("INPUT_REQUIREMENT_MISSING: target_grid or target coordinates")
        target = xr.Dataset(coords={axes[0]: list(context.target_lat), axes[1]: list(context.target_lon)})
    for ds in (source, target):
        for axis in axes:
            if axis not in ds or ds[axis].ndim != 1 or ds[axis].size < 2:
                raise SchemaError("INPUT_REQUIREMENT_MISSING: two-dimensional rectilinear grid")
    source, _ = normalize_grid_axes(source, axes)
    target, _ = normalize_grid_axes(target, axes)
    if context.variable not in source or not set(axes).issubset(source[context.variable].dims):
        raise SchemaError("INPUT_REQUIREMENT_MISSING: gridded target variable")
    if not source.attrs.get("crs"):
        raise SchemaError("INPUT_REQUIREMENT_MISSING: CRS")
    if target.attrs.get("crs") and CRS.from_user_input(target.attrs["crs"]) != CRS.from_user_input(source.attrs["crs"]):
        raise SchemaError("CRS differs; reproject before regridding")
    return source, target, axes


def cubic_geometry_context(context, *, raster=False):
    """Resolve bound geometry, not language-model arrays or raster values."""
    raster_approved = context.parameters.get("raster_cubic_target_grid") if raster else None
    approved = raster_approved if raster_approved is not None else context.parameters.get("cubic_target_grid")
    selected = approved if approved is not None else context.parameters.get("target_grid")
    if selected is None:
        return context
    if approved is not None:
        if (not isinstance(approved, xr.Dataset) or approved.data_vars
                or set(approved.coords) not in ({"lat", "lon"}, {"y", "x"})
                or not approved.attrs.get("crs")):
            raise SchemaError("Explicit cubic target must be a geometry-only rectilinear grid with CRS")
        for axis in approved.coords:
            coord = approved[axis]
            if (coord.dims != (axis,) or coord.size < 2 or coord.dtype.kind not in "iuf"
                    or not np.isfinite(coord).all() or len(np.unique(coord)) != coord.size):
                raise SchemaError("Cubic target requires finite unique coordinates on its own axes")
        bundle=context.sources[0]
        if (bundle.history and bundle.history[-1].method=="spatial.xarray_median"
                and set(approved.coords)=={"lat","lon"}):
            before=bundle.dataset[context.variable]
            if any(axis not in before.coords or float(approved[axis].min())<float(before[axis].min())
                   or float(approved[axis].max())>float(before[axis].max()) for axis in ("lat","lon")):
                raise SchemaError("Cubic interpolation cannot extrapolate outside actual upstream median centers")
        if approved.attrs.get("workflow_staged_cubic_target_checked") is True:
            from .native_nearest_edk import _identity, _protected
            from .raster_reconstruction_task import _utc_declared

            parent = context.sources[0].dataset
            field = parent.get(context.variable)
            clock = field.coords.get("time") if field is not None else None
            registered_support = {"point_estimate","grid_estimate","cell_mean","cell_min","cell_max","cell_median"}
            if (set(approved.coords) != {"lat","lon"} or parent.attrs.get("crs") != "EPSG:4326"
                    or approved.attrs.get("crs") != "EPSG:4326"
                    or _protected(parent.attrs,approved.attrs)
                    or not _identity(parent) or not _identity(approved) or _identity(approved)==_identity(parent)
                    or field is None or _protected(field.attrs)
                    or field.attrs.get("source_role",parent.attrs.get("source_role")) not in {"forecast","simulation","model_estimate"}
                    or field.attrs.get("spatial_semantics") not in registered_support
                    or clock is None or clock.dtype.kind != "M" or clock.size != 1 or np.isnat(clock.values).any()
                    or not _utc_declared(parent,field)):
                raise SchemaError("Scoped cubic requires finite situated modeled raster centres and independent geometry at a valid UTC")
            if (stamp:=approved.attrs.get("workflow_staged_cubic_target_utc")) is not None and (
                    str(np.asarray(clock.values,dtype="datetime64[ns]").reshape(-1)[0]) != stamp):
                raise SchemaError("Scoped cubic geometry UTC differs from the actual upstream UTC")
            for axis in ("lat","lon"):
                before=field.coords.get(axis)
                if (before is None or before.dims!=(axis,) or not np.isfinite(before).all()
                        or approved[axis].min()<before.min() or approved[axis].max()>before.max()):
                    raise SchemaError("Scoped cubic cannot extrapolate outside the actual upstream centre footprint")
            if all(np.array_equal(approved[axis],field[axis]) for axis in ("lat","lon")):
                raise SchemaError("Scoped cubic already has all exact target centres; no new information")
        scope = dict(context.parameters, target_grid=approved)
        if raster_approved is not None:
            # The delegated numerical cubic call must use the exact same
            # target as its raster wrapper, not the upstream cubic stage's.
            scope["cubic_target_grid"] = raster_approved
        context = replace(context, parameters=scope)
    if raster:
        if not isinstance(selected, xr.Dataset) or any(axis not in selected.coords
                or selected[axis].dims != (axis,) for axis in ("lat", "lon")):
            raise SchemaError("Raster cubic target requires explicit lat/lon axes")
        # This adapter builds its output and fallback using target_lat/lon.
        # They must match the grid actually used by cubic, not A's task axes.
        context = replace(context, target_lat=tuple(selected.lat.values),
                           target_lon=tuple(selected.lon.values))
    return context


def finish(context, spec, output, report, started):
    from .unchanged_time_support import preserve_unchanged_time_support

    output = preserve_unchanged_time_support(context.sources[0].dataset, output)
    output.attrs = {**context.sources[0].dataset.attrs, **output.attrs}
    output.attrs.update(algorithm_backend=spec.backend, algorithm_id=spec.id)
    if context.variable in output:
        output[context.variable].attrs = {**context.sources[0].dataset[context.variable].attrs,
                                         **output[context.variable].attrs}
    for name in output.data_vars:
        if hasattr(output[name].data, "todense"):
            output[name].data = output[name].data.todense()
    record = TransformRecord(spec.id, report, context.sources[0].dataset[context.variable].size,
                             output[context.variable].size, perf_counter() - started)
    return AlgorithmResult(EcoDataBundle(output, context.sources[0].history + (record,)), spec.id, report)


def _actual_mean_footprint(context, source, target, output, report):
    """Bind an explicit area footprint for a coarse consistency consumer only.

    An arithmetic aggregate is not generally an areal mean on a geographic
    grid. Keep the declaration only when the registered result is also the
    independent, area-weighted mean over complete, known nested cells.
    """
    from .raster_reconstruction_task import grid_edges, overlap_weights

    variable = context.variable
    field = source[variable]
    from .qp_live_area_mean import KEY as QP_MEAN
    from ecodata.spatial.regridding import uses_unverified_centre_support

    qp_scope=context.parameters.get(QP_MEAN) is True
    if (not (context.parameters.get("coarse_reference") is not None or qp_scope) or field.dims != ("lat", "lon")
            or qp_scope and (uses_unverified_centre_support(source,variable) or context.sources[0].history)
            or source.attrs.get("crs") != "EPSG:4326" or target.attrs.get("crs") != "EPSG:4326"
            or field.attrs.get("spatial_semantics") != "cell_mean" or not np.isfinite(field.values).all()
            or not all(1 < target.sizes[axis] < source.sizes[axis] for axis in ("lat", "lon"))):
        return output
    names = {axis: target[axis].attrs.get("bounds") for axis in ("lat", "lon")}
    if not all(names[a] in target for a in names) or not all(source[a].attrs.get("bounds") in source for a in names):
        return output
    try:
        coarse = {axis:grid_edges(target, axis) for axis in names}
        fine = {axis:grid_edges(source, axis) for axis in names}
        for axis in names:
            requested, native=coarse[axis],fine[axis]
            right=np.clip(np.searchsorted(native,requested),0,len(native)-1)
            left=np.maximum(right-1,0)
            if not np.all(np.minimum(abs(native[left]-requested),abs(native[right]-requested))<=1e-10):
                raise SchemaError("Aggregation target must consist of complete actual source cells")
        lat = overlap_weights(fine["lat"], coarse["lat"], latitude=True)
        lon = overlap_weights(fine["lon"], coarse["lon"])
        predicted = lat @ field.values @ lon.toarray().T
        if (not all(np.array_equal(output[a], target[a]) for a in names)
                or not np.allclose(output[variable].transpose("lat","lon").values, predicted, rtol=0, atol=1e-9)):
            raise SchemaError("Arithmetic aggregation does not match the actual area-weighted cell means")
    except (ValueError, SchemaError) as error:
        report["verified_area_footprint"] = False
        report["area_footprint_reason"] = str(error)
        output[variable].attrs.update(spatial_semantics="grid_estimate",
                                      source_spatial_semantics="cell_mean")
        return output
    for axis, name in names.items():
        output[name] = target[name]
        output[axis].attrs["bounds"] = name
    report["verified_area_footprint"] = True
    if qp_scope:
        report[QP_MEAN]=True
    return output


def _timed_area_mean(context, source, target, output, report):
    from .raster_reconstruction_task import grid_edges, overlap_weights
    from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT, uses_unverified_centre_support

    v=context.variable
    f=source[v]
    if (context.parameters.get("_scoped_mean_before_bounded_detail") is not True
            or f.dims!=("time","lat","lon") or f.attrs.get("spatial_semantics")!="cell_mean"
            or not any(not np.array_equal(source[k],output[k]) for k in ("lat","lon"))):
        return output

    def verified():
        if (source.attrs.get("crs")!="EPSG:4326" or target.attrs.get("crs")!="EPSG:4326"
                or uses_unverified_centre_support(source,v) or f.size>2_000_000 or output[v].size>2_000_000
                or not np.isfinite(f).all() or not np.isfinite(output[v]).all()):
            return None
        operators=[]; labels={}
        for axis in ("lat","lon"):
            a=source[axis].attrs.get("bounds") or source[axis].encoding.get("bounds")
            b=target[axis].attrs.get("bounds") or target[axis].encoding.get("bounds")
            if not a or a not in source or not b or b not in target or not np.array_equal(output[axis],target[axis]):
                return None
            se,te=grid_edges(source,axis),grid_edges(target,axis)
            limit=90. if axis=="lat" else 180.
            if max(abs(se).max(),abs(te).max())>limit:
                return None
            j=np.clip(np.searchsorted(se,te),0,len(se)-1)
            previous=np.maximum(j-1,0)
            j=np.where(abs(se[j]-te)<=abs(se[previous]-te),j,previous)
            if not np.allclose(te,se[j],atol=1e-10,rtol=0) or not np.all(np.diff(j)>0):
                return None
            m=overlap_weights(se,se[j],axis=="lat").tocsr()
            count=np.diff(m.indptr)
            if ((count<1).any() or not np.allclose(np.asarray(m.sum(1)),1.,atol=1e-12,rtol=0)
                    or not np.allclose(m.data,np.repeat(1./count,count),atol=1e-10,rtol=0)):
                return None
            labels[axis]=b
            operators.append(m)
        yy,xx=operators
        if not np.allclose(np.stack([(yy@row)@xx.T for row in f.values]),
                           output[v].transpose("time","lat","lon"),atol=1e-9,rtol=0):
            return None
        return labels

    try:
        names=verified()
    except (ValueError,TypeError,SchemaError,KeyError):
        names=None
    if names is None:
        support=dict(spatial_semantics="grid_estimate",source_spatial_semantics="cell_mean",
            spatial_statistic="sample_mean",source_role="model_estimate",
            areal_support_status=UNVERIFIED_CENTRE_SUPPORT,ecodata_resource_provenance="model_estimate",
            spatial_support_basis="arithmetic source-cell samples; no verified equal-area destination footprint")
        for attrs in (output.attrs,output[v].attrs):
            attrs.update(support)
        report.update(destination_area_statistic_verified=False,timed_equal_area_verified=False)
        return output
    for axis,name in names.items():
        output[name]=target[name].variable
        output[axis].attrs["bounds"]=name
    report.update(destination_area_statistic_verified=True,timed_equal_area_verified=True)
    return output


def _extreme_destination_support(source,target,out,field,report,axes,statistic):
    """Keep a min/max bin's geometry only when exact original cells verify it."""
    if axes!=("lat","lon") or out[field.name].attrs.get("spatial_semantics")!=f"cell_{statistic}":
        return out
    from .raster_reconstruction_task import grid_edges

    if all(np.array_equal(source[a],out[a]) for a in axes):
        reference=source
    else:
        reference=target
    bounds={}
    indices={}
    if (field.attrs.get("spatial_semantics")=="cell_mean" and field.size<=2_000_000
            and field.dims in {("lat","lon"),("time","lat","lon")} and np.isfinite(field).all() and source.attrs.get("crs")=="EPSG:4326"
            and reference.attrs.get("crs")=="EPSG:4326"
            and all(np.array_equal(reference[a],out[a]) for a in axes)):
        try:
            for axis in axes:
                n=reference[axis].attrs.get("bounds") or reference[axis].encoding.get("bounds")
                sn=source[axis].attrs.get("bounds") or source[axis].encoding.get("bounds")
                if not n or n not in reference or not sn or sn not in source:
                    break
                coarse,fine=grid_edges(reference,axis),grid_edges(source,axis)
                right=np.clip(np.searchsorted(fine,coarse),0,len(fine)-1)
                left=np.maximum(right-1,0)
                nearest=np.where(abs(fine[left]-coarse)<abs(fine[right]-coarse),left,right)
                if (not np.allclose(fine[nearest],coarse,rtol=0,atol=1e-10)
                        or not np.all(np.diff(nearest)>0)):
                    break
                indices[axis]=nearest
                bounds[axis]=n
        except (ValueError,TypeError,KeyError):
            bounds={}
    for axis in axes:
        out[axis].attrs.pop("bounds",None)
        out[axis].encoding.pop("bounds",None)
    if set(bounds)==set(axes) and len(set(bounds.values()))==2:
        lat,lon=(indices[a] for a in axes)
        sub=field.values[...,lat[0]:lat[-1],lon[0]:lon[-1]]
        # This independent comparison certifies that the reported bins
        # really used exactly those declared edges, not defaults from
        # equally spaced centres that merely share the same labels.
        if statistic=="median":
            if field.dims!=("lat","lon") or len(lat)*len(lon)>4096:
                return out
            oracle=np.asarray([[np.median(field.values[y0:y1,x0:x1]) for x0,x1 in zip(lon[:-1],lon[1:])]
                               for y0,y1 in zip(lat[:-1],lat[1:])])
        else:
            reducer=np.minimum if statistic=="min" else np.maximum
            oracle=reducer.reduceat(reducer.reduceat(sub,lat[:-1]-lat[0],axis=-2),
                                    lon[:-1]-lon[0],axis=-1)
        if np.array_equal(oracle,out[field.name].transpose(*field.dims).values):
            for axis,n in bounds.items():
                out[n]=reference[n].variable
                out[axis].attrs["bounds"]=n
            extreme=statistic if statistic=="median" else f"{statistic}imum"
            report.update({f"actual_destination_{extreme}_bounds_preserved":True,
                           "area_statistic_basis":f"{extreme} of represented complete original cell values"})
    return out


def _point_pressure_profile_samples(source, variable):
    field=source[variable]
    if (field.attrs.get("spatial_semantics") not in {"point", "point_sample", "point_estimate"}
            or field.ndim != 3
            or not any(c.attrs.get("standard_name") == "air_pressure" for c in field.coords.values())):
        return False
    from ecodata.algorithms.pressure_plane import horizontal_pressure_profile

    return horizontal_pressure_profile(source,variable,method="Sample statistics") is not None


def _median_stat_geometry(source, target, variable):
    """xarray-regrid distinguishes a time dimension from a geometry's scalar label."""
    from .raster_reconstruction_task import _utc_declared

    target_time=target.coords.get("time")
    if target_time is None or target_time.dims:
        return target
    field=source[variable]
    actual=field.coords.get("time")
    if (actual is None or actual.dims or actual.dtype.kind!="M" or target_time.dtype.kind!="M"
            or np.isnat(actual.values) or actual.values!=target_time.values
            or not _utc_declared(source,field) or not _utc_declared(target,target_time)
            or any(t.attrs.get("bounds") or t.encoding.get("bounds") for t in (actual,target_time))
            or "time_bounds" in source or "time_bounds" in target
            or field.attrs.get("temporal_semantics")!="instantaneous"):
        raise SchemaError("Median target's scalar UTC must equal the actual source instant; geometry does not supply a new clock or interval")
    # The spatial algorithm works on the approved lat/lon only. finish()
    # restores the original source clock; never attach the target label.
    return target.drop_vars("time")


class XarrayAggregationPlugin:
    def __init__(self, method):
        self.method = method
        category = method in {"most_common", "fractions"}
        caps = {"most_common": ("categorical_scale_processing", "categorical_aggregation"),
                "fractions": ("fractional_categorical_aggregation", "categorical_aggregation", "categorical_scale_processing"),
                "cubic": ("continuous_spatial_resampling",),
                "mean": ("continuous_spatial_resampling","continuous_spatial_aggregation")}.get(method, ("continuous_spatial_aggregation",))
        self.spec = AlgorithmSpec(
            f"spatial.xarray_{method}", f"xarray-regrid {method}", version("xarray-regrid"),
            "single_source_scale", "available", ("rectilinear_grid",),
            ("categorical",) if category else ("continuous",), license="Apache-2.0",
            backend="xarray-regrid", source_url="https://github.com/xarray-contrib/xarray-regrid",
            capabilities=caps, preconditions=("crs", "target_grid", "coarsening" if method != "cubic" else "grid"),
            input_contract={"source_arity":1,"semantic_types": ["categorical"] if category else ["continuous"],
                            "minimum_axis_samples": 4 if method == "cubic" else 2,
                            "spatial_statistic": method if method!="cubic" else None,
                            "direction": "aggregation" if method != "cubic" else "either",
                            **({"parameter_domains": {"ape_complete_cells": [True, False]}} if method == "mean" else
                               {"parameter_domains": {"cubic_gap_policy": ["linear_interior"]},
                                "optional_resources": ["cubic_target_grid"]} if method == "cubic" else {})},
            output_contract={"kind": "category_fractions" if method == "fractions" else "rectilinear_grid",
                             "semantic_type": "continuous" if method == "fractions" else ("categorical" if category else "continuous")},
            verification_evidence=("tests/test_algorithm_library_expansion.py",))

    def compatibility(self, context):
        from .galileo_projected_feature_lattice import scope as galileo_features

        try:
            if galileo_features(context,self.spec.id) is not None:
                return Compatibility(True,())
        except (ValueError,TypeError,SchemaError) as exc:
            return Compatibility(False,(str(exc),))
        reasons = []
        if context.semantic_type not in self.spec.semantic_types:
            reasons.append("Variable semantics incompatible with this aggregation")
        try:
            if self.method == "fractions":
                from .cross_crs_category_area import scope as cross_crs_area
                if cross_crs_area(context) is not None:
                    return Compatibility(not reasons,tuple(reasons))
            local = cubic_geometry_context(context) if self.method == "cubic" else context
            source, target, axes = grid_target(local)
            if self.method=="median":
                target=_median_stat_geometry(source,target,context.variable)
            source_field=source[context.variable]
            if (self.method=="mean" and context.parameters.get("_executor_mean_before_area_qp") is True
                    and (source_field.dims!=("lat","lon") or source_field.size>2_000_000
                         or target.sizes["lat"]*target.sizes["lon"]>131072)):
                reasons.append("Area-mean QP needs a bounded two-dimensional physical aggregation tile")
            if (self.method=="cubic" and "category" in source_field.dims and
                    source_field.attrs.get("spatial_semantics",source.attrs.get("spatial_semantics"))
                    in {"category_fraction","category_fraction_estimate"}):
                reasons.append("Cubic interpolation cannot guarantee a valid category composition; use in-domain bilinear composition on the typed full vector")
            if (self.method == "min" and "category" in source_field.dims
                    and source_field.attrs.get("spatial_semantics",source.attrs.get("spatial_semantics"))
                    in {"category_fraction","category_fraction_estimate"}):
                reasons.append("Componentwise spatial minimum cannot preserve the full area category composition; use a joint physical estimator")
            if self.method in {"mean","median","min","max"}:
                _point_pressure_profile_samples(source,context.variable)
            if self.method == "cubic" and any(source.sizes[a] < 4 for a in axes):
                reasons.append("Cubic interpolation requires at least four source samples per axis")
            if self.method != "cubic" and any(np.median(np.diff(target[a])) < np.median(np.diff(source[a])) for a in axes):
                reasons.append("Aggregation cannot refine the source grid")
            if self.method == "fractions":
                from ecodata.spatial.regridding import uses_unverified_centre_support

                if (uses_unverified_centre_support(source, context.variable)
                        or context.parameters.get("spatial_semantics", source[context.variable].attrs.get("spatial_semantics"))
                            not in {"category", "cell_category"}):
                    reasons.append("INPUT_REQUIREMENT_MISSING: confirmed cell-category support")
        except (SchemaError, IndexError, ValueError) as exc:
            reasons.append(str(exc))
        return Compatibility(not reasons, tuple(reasons))

    def run(self, context):
        import xarray_regrid  # noqa: F401
        from .galileo_projected_feature_lattice import scope as galileo_features,result as derive_galileo

        if verified := galileo_features(context,self.spec.id):
            return derive_galileo(context,self.spec,verified,perf_counter())
        check = self.compatibility(context)
        if not check.eligible:
            raise SchemaError("; ".join(check.reasons))
        started = perf_counter()
        if self.method == "fractions":
            from .cross_crs_category_area import scope as cross_crs_area, estimate
            if plan:=cross_crs_area(context):
                output,evidence=estimate(context,plan)
                finished=finish(context,self.spec,output,{"method":"fractions","capability":"fractional_categorical_aggregation",**evidence},started)
                finished.data.dataset.attrs["algorithm_backend"]=evidence["backend"]
                for key in ("flag_values","flag_meanings"):
                    finished.data.dataset[context.variable].attrs.pop(key,None)
                return finished
        local = cubic_geometry_context(context) if self.method == "cubic" else context
        source, target, axes = grid_target(local)
        field = source[context.variable]
        report = {"backend": "xarray-regrid", "version": self.spec.version, "method": self.method,
                  "information_scale_increased": False}
        if self.method == "most_common":
            if not np.isfinite(field.values).all() or not np.equal(field.values, np.floor(field.values)).all():
                raise SchemaError("most_common requires finite integer category codes; missing categories need explicit handling")
            field = field.astype(np.int64)
            values = np.unique(field.values[np.isfinite(field.values)])
            output = field.regrid.most_common(target, values=values).to_dataset(name=context.variable)
        elif self.method == "fractions":
            # Official conservative weights applied to one-hot category indicators.
            fractions = []
            categories = np.unique(field.values[np.isfinite(field.values)])
            for category in categories:
                indicator = xr.where(field.notnull(), xr.where(field == category, 1., 0.), np.nan)
                result = indicator.regrid.conservative(target, latitude_coord="lat" if axes[0] == "lat" else None,
                                                       skipna=True, nan_threshold=0.)
                if hasattr(result.data, "todense"):
                    result.data = result.data.todense()
                fractions.append(result)
            composition = xr.concat(fractions, dim=xr.IndexVariable("category", categories))
            output = xr.Dataset({context.variable: composition})
            output[context.variable].attrs.update(units="1", data_kind="continuous", spatial_semantics="category_fraction")
            report.update(capability="fractional_categorical_aggregation", not_equal_to="most_common",
                          fraction_sum_max_error=float(abs(composition.sum("category") - 1).max()))
        elif self.method == "cubic":
            if not np.isfinite(field.values).all():
                raise SchemaError("Cubic interpolation requires finite source cells; recover missing cells or choose a missing-aware method")
            output = field.regrid.cubic(target).to_dataset(name=context.variable)
            previous = field.attrs.get("spatial_semantics", source.attrs.get("spatial_semantics"))
            source_statistic = field.attrs.get("spatial_statistic")
            areal_statistics = {"cell_mean": "mean", "cell_min": "min", "cell_max": "max", "cell_median": "median"}
            changed_centres = any(not np.array_equal(source[axis].values, output[axis].values) for axis in axes)
            if changed_centres and (previous in areal_statistics or source_statistic in {"min", "max", "median"}):
                # The spline interpolates cell-centre proxies. It does not
                # measure or integrate the new destination footprint.
                statistic = areal_statistics.get(previous, source_statistic)
                output.attrs["spatial_semantics"] = "grid_estimate"
                output[context.variable].attrs.update(
                    spatial_semantics="grid_estimate", source_spatial_statistic=statistic,
                    spatial_statistic="interpolated_" + statistic,
                    spatial_support_basis="interpolated source cell-centre proxies; not a destination areal value")
                if previous:
                    output[context.variable].attrs["source_spatial_semantics"] = previous
                report.update(source_spatial_support=previous, target_spatial_support="grid_estimate",
                              destination_area_statistic_verified=False)
                latest=context.sources[0].history
                if latest and latest[-1].method=="spatial.xarray_median":
                    from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

                    attrs=dict(areal_support_status=UNVERIFIED_CENTRE_SUPPORT,source_role="model_estimate",
                               ecodata_resource_provenance="model_estimate")
                    output.attrs.update(attrs)
                    output[context.variable].attrs.update(attrs)
            if context.parameters.get("cubic_target_grid") is not None:
                report["target_geometry_source"] = "explicit_scoped_cubic_target_grid"
        else:
            geometry=_median_stat_geometry(source,target,context.variable) if self.method=="median" else target
            output = field.regrid.stat(geometry, method=self.method, skipna=True).to_dataset(name=context.variable)
            if self.method in {"mean","min","max","median"}:
                from .open_source_stations import METPY_CENTRE_SUPPORT
                from .calibrated_area_support import actual_prior_affine

                pressure_samples = _point_pressure_profile_samples(source,context.variable)
                affine_median = (self.method == "median" and actual_prior_affine(local.sources[0])
                                 and field.attrs.get("spatial_semantics") in {"grid_estimate","cell_mean"})
                qa_sample = (self.method in {"median", "min", "mean"} and local.sources[0].history
                             and local.sources[0].history[-1].method == "fusion.quality_aware"
                             and source.attrs.get("fusion_method") == "fusion.quality_aware"
                             and field.attrs.get("spatial_semantics") == "grid_estimate"
                             and any(not np.array_equal(source[axis].values, output[axis].values) for axis in axes))
                if qa_sample:
                    # The actual QA prediction centres can be binned into a
                    # sample statistic, but not an unmeasured area statistic.
                    output.attrs.update(spatial_semantics="grid_estimate",source_role="model_estimate")
                    output[context.variable].attrs.update(
                        spatial_semantics="grid_estimate",source_role="model_estimate",
                        source_spatial_semantics="grid_estimate",spatial_statistic="sample_"+self.method,
                        spatial_support_basis=f"{self.method} of fitted prediction centres; not a destination area statistic")
                    report.update(destination_area_statistic_verified=False,
                                  **{f"verified_qa_centre_sample_{self.method}":True})
                    if self.method == "mean":
                        from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

                        for attrs in (output.attrs,output[context.variable].attrs):
                            attrs.update(areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                                         ecodata_resource_provenance="model_estimate")
                    if ("fusion_uncertainty" in source and
                            source.fusion_uncertainty.attrs.get("long_name")=="weighted source spread"):
                        report["excluded_uncertainty"]=["fusion_uncertainty"]
                        report["uncertainty_exclusion_reason"]="source spread is not the target-bin sample statistic uncertainty"
                elif (self.method=="mean" and local.sources[0].history
                      and local.sources[0].history[-1].method in {"fusion.station_rf_background","fusion.station_rf_joint","fusion.station_rf_weather"}
                      and field.dims==("lat","lon") and "time" in field.coords and field.time.ndim==0
                      and local.sources[0].history[-1].parameters.get("verified_station_rf_native_epoch")==str(field.time.values)
                      and source.attrs.get("data_role")=="station_target_estimate"
                      and field.attrs.get("spatial_semantics")=="grid_estimate"
                      and field.attrs.get("source_role")=="model_estimate"
                      and field.attrs.get("areal_support_status")=="unverified_centre_estimate"
                      and any(not np.array_equal(source[axis],output[axis]) for axis in axes)):
                    support=dict(spatial_semantics="grid_estimate",spatial_statistic="sample_mean",
                        source_role="model_estimate",areal_support_status="unverified_centre_estimate",
                        spatial_support_basis="mean of fitted RF centre samples; not new destination area means")
                    for attrs in (output.attrs,output[context.variable].attrs):
                        attrs.update(support)
                    report.update(destination_area_statistic_verified=False,verified_rf_background_sample_mean=True)
                elif affine_median:
                    # Unweighted median of retained native samples, not a new area statistic.
                    output.attrs["spatial_semantics"] = "grid_estimate"
                    output[context.variable].attrs.update(
                        spatial_semantics="grid_estimate", source_spatial_semantics=field.attrs["spatial_semantics"],
                        spatial_statistic="sample_median",
                        spatial_support_basis="unweighted median of calibrated native samples; not a destination area median")
                    report.update(destination_area_statistic_verified=False,
                                  verified_calibrated_sample_median=True)
                elif (self.method in {"min","mean","max"} and source.attrs.get("data_role") == "spatiotemporal_reconstruction"
                        and field.attrs.get("spatial_semantics") == "cell_mean"
                        and field.dims == ("time","lat","lon")
                        and any(not np.array_equal(source[axis],output[axis]) for axis in axes)):
                    from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

                    support=dict(spatial_semantics="grid_estimate", source_spatial_semantics="cell_mean",
                        spatial_statistic="sample_"+self.method, source_role="model_estimate",
                        ecodata_resource_provenance="model_estimate", areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                        spatial_support_basis=f"{self.method} of reconstructed source-cell means; not a destination-footprint statistic")
                    output.attrs.update(support)
                    output[context.variable].attrs.update(support)
                    report["destination_area_statistic_verified"]=False
                elif (self.method in {"min","median"} and not local.sources[0].history
                        and field.attrs.get("spatial_semantics")=="grid_estimate"
                        and source.attrs.get("source_role") in {"simulation","forecast","model_estimate"}
                        and _original_model_minimum(source,field,output)):
                    from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

                    description = "minimum" if self.method=="min" else "median"
                    support=dict(spatial_semantics="grid_estimate",source_role="model_estimate",
                        source_spatial_semantics="grid_estimate",spatial_statistic="sample_"+self.method,
                        areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                        spatial_support_basis=f"{description} of actual original model centres; not a destination footprint statistic")
                    output.attrs.update(support)
                    output[context.variable].attrs.update(support)
                    report.update(destination_area_statistic_verified=False,
                                  **{f"verified_native_model_centre_sample_{self.method}":True})
                elif (self.method == "min" and local.sources[0].history
                        and local.sources[0].history[-1].method in {"fusion.station_rf_joint","fusion.station_rf_background","fusion.station_rf_weather"}
                        and field.dims == ("lat","lon") and "time" in field.coords and not field.time.dims
                        and local.sources[0].history[-1].parameters.get("verified_station_rf_native_epoch")==str(field.time.values)
                        and source.attrs.get("data_role") == "station_target_estimate"
                        and field.attrs.get("spatial_semantics") == "grid_estimate"
                        and field.attrs.get("source_role") == "model_estimate"
                        and field.attrs.get("areal_support_status") == "unverified_centre_estimate"
                        and any(not np.array_equal(source[axis],output[axis]) for axis in axes)):
                    support=dict(spatial_semantics="grid_estimate",source_role="model_estimate",
                        spatial_statistic="sample_min",source_spatial_semantics="grid_estimate",
                        ecodata_resource_provenance="model_estimate",areal_support_status="unverified_centre_estimate",
                        spatial_support_basis="minimum of actual station-forecast centres, not a destination areal minimum")
                    output.attrs.update(support)
                    output[context.variable].attrs.update(support)
                    report.update(destination_area_statistic_verified=False,verified_joint_station_RF_sample_min=True)
                elif (pressure_samples
                        or (self.method == "median" and local.sources[0].history
                            and (local.sources[0].history[-1].method in {"fusion.station_rf_background", "fusion.station_rf_joint"}
                                 or (local.sources[0].history[-1].method == "fusion.station_rf_weather"
                                     and "time" in field.coords and field.time.ndim==0
                                     and local.sources[0].history[-1].parameters.get("verified_station_rf_native_epoch")==str(field.time.values)
                                     and local.sources[0].history[-1].parameters.get("estimated_at_grid_centres_not_measured") is True))
                            and source.attrs.get("data_role") == "station_target_estimate"
                            and field.attrs.get("spatial_semantics") == "grid_estimate"
                            and field.attrs.get("areal_support_status") == "unverified_centre_estimate")
                        or (self.method == "max" and field.attrs.get("spatial_semantics") == "grid_estimate")
                        or (field.attrs.get("spatial_semantics") == "point_estimate"
                            and field.attrs.get("spatial_support_basis") == METPY_CENTRE_SUPPORT)):
                    # Summarize the interpolated centre samples that fall in
                    # each bin; do not certify an unobserved footprint statistic.
                    output.attrs["spatial_semantics"] = "grid_estimate"
                    output[context.variable].attrs.update(
                        spatial_semantics="grid_estimate", source_spatial_semantics=field.attrs["spatial_semantics"],
                        spatial_statistic="sample_"+self.method,
                        spatial_support_basis=(f"per-pressure-level {self.method} of actual samples, not an areal statistic"
                            if pressure_samples else "summary of interpolated centres, not an areal statistic"))
                    report["destination_area_statistic_verified"] = False
                    if pressure_samples:
                        # A statistic of measured samples is derived; it is
                        # not itself a new independent station observation.
                        provenance=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
                        output.attrs.update(provenance)
                        output[context.variable].attrs.update(provenance)
                        report["physical_pressure_axes_preserved"] = True
                elif self.method != "mean":
                    output[context.variable].attrs.update(spatial_semantics="cell_"+self.method,
                                                         spatial_statistic=self.method)
            if self.method in {"min","max","median"}:
                output = _extreme_destination_support(source,target,output,source[context.variable],report,axes,self.method)
                latest=context.sources[0].history
                if (self.method=="min" and latest and latest[-1].method=="constraint.series_nonnegative"
                        and field.attrs.get("series_nonnegative_projected")==1
                        and field.attrs.get("spatial_semantics") in {"grid_estimate","point_estimate"}):
                    from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

                    supported=dict(spatial_semantics="grid_estimate",spatial_statistic="sample_min",
                        source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                        areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                        spatial_support_basis="actual minimum of original projected centre samples, not destination area minimum")
                    output.attrs.update(supported)
                    output[context.variable].attrs.update(supported)
                    report.update(destination_area_statistic_verified=False,actual_projected_centre_sample_min=True)
            if self.method == "mean" and axes == ("lat", "lon"):
                from .edk_centre_mean import MEAN as EDK_CENTRE_MEAN
                if local.parameters.get(EDK_CENTRE_MEAN) is True:
                    support=dict(source_role="model_estimate",spatial_semantics="grid_estimate",spatial_statistic="sample_mean",
                        areal_support_status="unverified_centre_estimate",
                        spatial_support_basis="arithmetic mean of actual EDK prediction centres, not a destination area mean")
                    for attrs in (output.attrs,output[context.variable].attrs):
                        attrs.update(support)
                    report.update(actual_EDK_prediction_centre_mean=True,destination_area_statistic_verified=False)
                output = _actual_mean_footprint(context, source, target, output, report)
                output = _timed_area_mean(context, source, target, output, report)
        if context.parameters.get("ape_complete_cells"):
            if report.get("verified_rf_background_sample_mean") or report.get("timed_equal_area_verified") is False:
                raise SchemaError("Arithmetic centre samples cannot certify an unverified destination area")
            if (self.method == "mean" and source.attrs.get("fusion_method") == "fusion.quality_aware"
                    and field.attrs.get("spatial_semantics") == "grid_estimate"):
                raise SchemaError("QA prediction-centre sample means cannot certify complete equal-area cells")
            if (self.method=="mean" and source.attrs.get("data_role")=="spatiotemporal_reconstruction"
                    and output[context.variable].attrs.get("spatial_statistic")=="sample_mean"):
                raise SchemaError("Detail sample mean cannot certify a destination area's physical mean")
            expected = output[context.variable]
            if (self.method != "mean" or not np.isfinite(expected.values).all()
                    or any(not np.array_equal(expected[axis], target[axis]) for axis in axes)):
                raise SchemaError("The cell aggregation did not produce a complete field on the target grid")
            # Check the actual arithmetic cell mean with an independent
            # coarsening of the verified equal-area source lattice.
            indices, windows = {}, {}
            for axis in axes:
                fine, coarse = np.asarray(source[axis]), np.asarray(target[axis])
                step, width = fine[1] - fine[0], coarse[1] - coarse[0]
                windows[axis] = round(width / step)
                first = round((coarse[0] - width / 2 - (fine[0] - step / 2)) / step)
                indices[axis] = slice(first, first + windows[axis] * coarse.size)
            reference = field.isel(indices).coarsen(windows, boundary="exact").mean()
            if not np.allclose(expected.values, reference.transpose(*expected.dims).values, rtol=1e-6, atol=1e-8):
                raise SchemaError("The cell aggregation did not preserve the declared equal-area arithmetic mean")
            report["checked_complete_equal_area_cells"] = True
        if self.method in {"mean","median","min","max"}:
            from .daily_grid_station_statistics import finish as finish_daily_station_statistic

            output=finish_daily_station_statistic(context,output,report,self.method)
        if self.method in {"mean","median","max"}:
            from .hourly_raster_station_successors import finish_statistic

            output=finish_statistic(context,output,report,self.method)
        return finish(context, self.spec, output, report, started)


class XesmfPlugin:
    def __init__(self, method):
        from ecodata.engines.grid import GridEngine
        self.method = method
        available = GridEngine.availability()
        caps = ("continuous_spatial_resampling", "multi_grid_regridding")
        if method == "nearest":
            caps += ("categorical_scale_processing",)
        if method == "conservative":
            caps += ("spatial_conservation",)
        try:
            installed_version = version("xesmf")
        except PackageNotFoundError:
            installed_version = "not installed"
        self.spec = AlgorithmSpec(
            f"spatial.xesmf_{method}", f"xESMF {method}", installed_version, "single_source_scale",
            "available" if available["available"] else "dependency_missing", ("geographic_grid",),
            ("continuous", "categorical") if method == "nearest" else ("continuous",),
            license="MIT", backend="xESMF / ESMF", source_url="https://github.com/pangeo-data/xESMF",
            capabilities=caps, preconditions=("ESMPy", "geographic_crs", "explicit_bounds" if method == "conservative" else "grid"),
            verification_evidence=("tests/test_algorithm_library_expansion.py",))

    def compatibility(self, context):
        from ecodata.engines.grid import GridEngine
        reasons = []
        if not GridEngine.availability()["available"]:
            reasons.append("BLOCKED: ESMF/ESMPy unavailable")
        if context.semantic_type not in self.spec.semantic_types:
            reasons.append("Semantic type incompatible with xESMF method")
        if self.method == "conservative":
            target = context.parameters.get("target_grid")
            for ds in (context.sources[0].dataset if context.sources else None, target):
                if ds is None or not all(a + "_b" in ds or (a in ds and ds[a].attrs.get("bounds") in ds) for a in ("lat", "lon")):
                    reasons.append("INPUT_REQUIREMENT_MISSING: explicit source and target cell bounds")
        return Compatibility(not reasons, tuple(reasons))

    def run(self, context):
        from ecodata.engines.grid import GridEngine
        check = self.compatibility(context)
        if not check.eligible:
            raise SchemaError("; ".join(check.reasons))
        started = perf_counter()
        target = context.parameters.get("target_grid")
        if target is None:
            target = xr.Dataset(coords={"lat": list(context.target_lat), "lon": list(context.target_lon)})
        output, report = GridEngine().regrid(context.sources[0].dataset, target, self.method, backend="xesmf")
        return finish(context, self.spec, output, report, started)


def spatial_plugins():
    return tuple(XesmfPlugin(method) for method in ("bilinear", "nearest", "conservative")) + tuple(
        XarrayAggregationPlugin(method) for method in ("most_common", "fractions", "mean", "median", "min", "max", "cubic")) + (ResultValidationPlugin(),)


class ResultValidationPlugin:
    """Expose the existing result gate as an explicit terminal capability node."""
    spec = AlgorithmSpec(
        "validation.result", "Existing result quality gate", "1", "validation", "available",
        ("grid", "time_series"), ("continuous", "categorical", "accumulation", "integer_count"),
        capabilities=("nonnegative_validation", "physical_range_validation"),
        backend="EcoData existing ResultQualityGate", license="project",
        verification_evidence=("tests/test_two_stage_quality_control.py",))

    def compatibility(self, context):
        return Compatibility(bool(context.sources and context.variable in context.sources[0].dataset))

    def run(self, context):
        from ecodata.evaluation.quality_gates import ResultQualityGate
        ds = context.sources[0].dataset
        report = ResultQualityGate().validate(ds, ds, variable=context.variable,
            semantic_type=context.semantic_type, nonnegative=bool(context.model_constraints.get("nonnegative")))
        if report["status"] == "BLOCK":
            raise SchemaError("Result quality gate blocked graph execution")
        return AlgorithmResult(context.sources[0], self.spec.id, report)


def _original_model_minimum(source,field,out):
    from .station_rf_native_roles import _is_surface
    from .native_nearest_edk import _identity,_protected

    return (source.attrs.get("crs")=="EPSG:4326" and _identity(source) and _is_surface(source,field)
            and field.size<=4096 and field.attrs.get("units") and field.attrs.get("physical_variable")
            and not _protected(source.attrs,field.attrs) and np.isfinite(field.values).all()
            and any(not np.array_equal(source[axis],out[axis]) for axis in ("lat","lon")))
