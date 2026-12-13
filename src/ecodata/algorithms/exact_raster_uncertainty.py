"""Keep native source errors only when the original raster interval is unchanged."""
import numpy as np


NAME = "uncertainty"
MARK = "native_sigma_on_identical_raw_intervals"
METHOD = "temporal.raster_nearest"


def native_sigma_at_identical_intervals(context, out):
    raw = context.sources[0]
    ds = raw.dataset
    value = ds[context.variable]
    sigma = ds.get(NAME)
    identifier = str(ds.attrs.get("source_id", "")).strip()
    role = str(ds.attrs.get("ecodata_resource_provenance") or ds.attrs.get("source_role") or "").strip().casefold()
    if (raw.history or sigma is None or not identifier or identifier.casefold() in {"unknown", "none", "nan"}
            or role not in {"forecast","simulation","model","model_estimate","measured","observed"}
            or ds.attrs.get("fusion_method") or ds.attrs.get("bias_adjustment_applied")
            or value.attrs.get("spatial_semantics") not in {"cell_mean","grid_estimate","flux"}
            or not value.attrs.get("physical_variable") or not value.attrs.get("units")
            or sigma.attrs.get("uncertainty_kind") != "standard_deviation"
            or sigma.dtype.kind not in "fiu"
            or sigma.attrs.get("uncertainty_for_variable") != context.variable
            or sigma.attrs.get("units") != value.attrs["units"] or sigma.dims != value.dims):
        return None
    from ecodata.fusion.workflow_uncertainty import _reject_protected
    from ecodata.core.exceptions import SchemaError
    from ecodata.fusion.weighted import support_names

    try:
        _reject_protected(ds)
    except SchemaError:
        return None
    actual = sigma.sel(time=out.time)
    if not bool((np.isfinite(actual) & (actual > 0.)).all()):
        return None
    static = {name:ds[name] for name in support_names(value) if name in ds and "time" not in ds[name].dims}
    out = out.assign(static).assign({NAME:actual})
    return out,{MARK:True,"native_sigma_name":NAME,"native_sigma_source_id":identifier}


def live_exact_sigma(bundle, variable, name):
    if not bundle.history or bundle.history[-1].method != METHOD:
        return False
    info=bundle.history[-1].parameters
    ds=bundle.dataset
    return (info.get(MARK) is True and name==info.get("native_sigma_name")
        and ds.attrs.get("source_id")==info.get("native_sigma_source_id")
        and name in ds and variable in ds and ds[name].dims==ds[variable].dims
        and info.get("preserved_original_intervals") is True
        and info.get("temporal_interpolation_executed") is False)
