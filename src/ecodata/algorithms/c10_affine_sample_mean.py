"""A real prior-affine predictor can provide a sample mean, not automatic area truth."""
from dataclasses import replace
import numpy as np

from ecodata.core.exceptions import SchemaError
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from .live_temporal_geometry import _held
from .raster_reconstruction_task import _utc_declared

A="bias.prior_series_affine"
B="spatial.xarray_mean"


def finish(context,result,parent):
    if parent.get("algorithm")!=A or result.report.get("destination_area_statistic_verified") is True:
        return result
    src=context.sources[0]
    raw=src.dataset
    v=context.variable
    f=raw[v]
    ds=result.data.dataset
    out=ds[v]
    if (f.dims!=("time","lat","lon") or raw.attrs.get("calibration_signature")!="prior_series_affine"
            or raw.attrs.get("source_role") not in {"simulation","forecast","model_estimate"}
            or not _utc_declared(raw,f) or _held(raw,f)
            or any(f[a].size<out[a].size for a in ("lat","lon"))
            or all(np.array_equal(out[a],f[a]) for a in ("lat","lon"))):
        return result
    if (context.parameters.get("ape_complete_cells")
            or context.parameters.get("target_spatial_semantics") in {"cell_mean","flux"}
            or context.model_constraints.get("target_spatial_semantics") in {"cell_mean","flux"}):
        raise SchemaError("Prior affine centre-sample means cannot certify unverified areal cell means")
    if out.dims!=f.dims or not np.array_equal(out.time,f.time):
        raise SchemaError("Sample mean must preserve the actual calibrated model's original UTC")
    tags=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
              spatial_semantics="grid_estimate",spatial_statistic="sample_mean",
              areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
              spatial_support_basis="sample mean of actual prior-calibrated grid values; not an independently verified destination area measurement")
    ds.attrs.update(tags);out.attrs.update(tags)
    return replace(result,report={**result.report,"actual_live_earlier_affine_values_aggregated":True,
                     "destination_area_statistic_verified":False})
