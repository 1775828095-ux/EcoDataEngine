"""Small, deterministic SciPy filter; smoothing can also worsen reconstruction."""
from dataclasses import replace

import numpy as np
from scipy.ndimage import median_filter
from ecodata.algorithms.contracts import AlgorithmSpec,Compatibility,AlgorithmResult
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle


class SpatialMedian:
    spec=AlgorithmSpec('spatial.median_filter','SciPy 3x3 spatial median','1','spatial_filter','available',
        ('regular_grid',),('continuous',),capabilities=('spatial_noise_suppression',),
        input_contract=dict(source_arity=1, ports={"grid": dict(
            accepted_kinds=("rectilinear_grid", "timed_grid"), required_dims=("lat", "lon"))}),
        backend='scipy.ndimage.median_filter; fixed 3x3 reflect boundary; no temporal mixing')

    @staticmethod
    def _plane_context(context):
        from ecodata.algorithms.raster_reconstruction_task import _selection_context
        from ecodata.algorithms.station_level_plane import selected_kriging_plane

        context,height = selected_kriging_plane(context)
        return (_selection_context(context) if context.sources else context), height

    def compatibility(self,context):
        from .native_daily_median import actual_daily_median
        from .galileo_projected_feature_lattice import smooth_scope

        try:
            if smooth_scope(context) is not None:
                return Compatibility(True, ())
            if actual_daily_median(context) is not None:
                return Compatibility(True,())
            context,_ = self._plane_context(context)
        except (ValueError, TypeError, SchemaError) as exc:
            return Compatibility(False, (str(exc),))
        a = context.sources[0].dataset.get(context.variable) if context.sources else None
        ok=context.semantic_type=='continuous' and a is not None and a.dims==('lat','lon') and min(a.shape)>=3 and np.isfinite(a).all()
        return Compatibility(bool(ok),() if ok else ('Finite continuous 2D spatial grid of at least 3x3 required',))

    def run(self,context):
        from time import perf_counter
        from .native_daily_median import actual_daily_median,daily_median_result
        from .galileo_projected_feature_lattice import smooth_scope,smooth

        started=perf_counter()
        if (field:=smooth_scope(context)) is not None:
            return smooth(context,self.spec,field,started)
        daily=actual_daily_median(context)
        if daily is not None:
            return daily_median_result(context,self.spec,daily,started)
        check = self.compatibility(context)
        if not check.eligible:
            raise ValueError('; '.join(check.reasons))
        context,height = self._plane_context(context)
        source = context.sources[0]
        ds=source.dataset.copy(deep=True)
        ds[context.variable].values=median_filter(ds[context.variable].values,size=3,mode='reflect')
        receipt = dict(size=3,boundary='reflect',training=False)
        if height is None:
            original=source.dataset[context.variable]
            field=ds[context.variable]
            support=original.attrs.get("spatial_semantics",source.dataset.attrs.get("spatial_semantics"))
            if support in {"cell_mean","flux"} and not np.array_equal(original.values,field.values):
                from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

                claim=dict(areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                           spatial_support_basis="changed local 3x3 median of cell samples; not an observed areal statistic")
                ds.attrs.update(claim)
                field.attrs.update(claim)
                receipt["destination_area_statistic_verified"]=False
                h=source.history
                if (len(h)>=2 and h[-1].method=="bridge.select_time"
                        and h[-1].parameters.get("selected_steps")==1
                        and h[-2].method=="fusion.spatiotemporal_detail"
                        and h[-2].parameters.get("reference_used") is False
                        and source.dataset.attrs.get("data_role")=="spatiotemporal_reconstruction"):
                    attrs=dict(spatial_semantics="grid_estimate",source_spatial_semantics="cell_mean",
                               spatial_statistic="local_sample_median",source_role="model_estimate",
                               ecodata_resource_provenance="model_estimate")
                    ds.attrs.update(attrs)
                    field.attrs.update(attrs)
            history=source.history
            if (len(history)>=2 and history[-1].method=="bridge.select_time"
                    and history[-1].parameters.get("selected_steps")==1
                    and history[-2].method=="baseline.temporal_nearest"
                    and history[-2].parameters.get("native_hourly_grid")):
                field=ds[context.variable]
                role=dict(spatial_semantics="grid_estimate",source_role="model_estimate",
                          ecodata_resource_provenance="model_estimate",
                          spatial_support_basis="local 3x3 median of nearby source cell means; not an areal statistic")
                ds.attrs.update(role);field.attrs.update(role)
                receipt["destination_area_statistic_verified"]=False
                if name:=field.attrs.pop("recovery_mask",None):
                    if name not in ds or ds[name].dims!=("lat","lon"):
                        raise SchemaError("Missing original native temporal recovery mask before spatial filtering")
                    field.attrs["native_temporal_recovery_provenance"]=name
                    ds[name].attrs["provenance"]="original native-cell hourly recovery before spatial filtering"
                    receipt["retained_input_cell_recovery_mask"]=name
                sigma=context.parameters.get("uncertainty_variable","uncertainty")
                if (sigma!=context.variable and sigma in ds and ds[sigma].dims==field.dims
                        and ds[sigma].attrs.get("uncertainty_kind")=="standard_deviation"
                        and ds[sigma].attrs.get("uncertainty_for_variable",context.variable)==context.variable):
                    ds=ds.drop_vars(sigma)
                    receipt["excluded_uncertainty"]=[sigma]
                return AlgorithmResult(replace(source,dataset=ds),self.spec.id,receipt)
            return AlgorithmResult(EcoDataBundle(ds),self.spec.id,receipt)
        # This is local smoothing of modeled centre values, never a footprint median.
        basis = "local 3x3 median of source centre estimates; not an areal statistic"
        for attrs in (ds.attrs,ds[context.variable].attrs):
            attrs.update(spatial_semantics="grid_estimate",spatial_support_basis=basis)
        receipt.update(selected_height_m=height,destination_area_statistic_verified=False)
        if "kriging_variance" in ds:
            ds=ds.drop_vars("kriging_variance")
            receipt.update(excluded_uncertainty=["kriging_variance"],
                           uncertainty_exclusion_reason="upstream variance does not describe the filtered estimate")
        return AlgorithmResult(replace(source,dataset=ds),self.spec.id,receipt)
