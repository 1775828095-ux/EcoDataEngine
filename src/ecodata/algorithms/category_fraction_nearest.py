"""Nearest actual UTC donor retains the full measured-support category vector."""
import numpy as np
import pandas as pd

from ecodata.core.exceptions import SchemaError
from .raster_reconstruction_task import _utc_declared

METHOD = "spatial.xarray_fractions"
DIMS = ("category", "time", "lat", "lon")
DONOR = "category_fraction_original_donor_time"


def scope(context):
    if len(context.sources) != 1:
        return None
    actual = context.sources[0]
    if not actual.history or actual.history[-1].method != METHOD:
        return None
    d = actual.dataset
    x = d.get(context.variable)
    proof = actual.history[-1].parameters
    if (x is None or x.dims != DIMS or x.size > 2_000_000 or x.sizes["time"] < 2
            or min(x.sizes[axis] for axis in ("category","lat","lon")) < 2
            or x.attrs.get("spatial_semantics") != "category_fraction"
            or x.attrs.get("units") != "1" or d.attrs.get("crs") != "EPSG:4326"
            or proof.get("method") != "fractions"
            or proof.get("capability") != "fractional_categorical_aggregation"
            or not isinstance(proof.get("fraction_sum_max_error"), (float,int))
            or not 0. <= proof["fraction_sum_max_error"] <= 1e-9
            or x.attrs.get("temporal_semantics") not in {"instantaneous","instant","point_in_time"}
            or any(k in d for k in ("time_bounds","time_bnds",DONOR))
            or "time" not in x.coords or x.time.dims != ("time",) or x.time.dtype.kind != "M"
            or x.time.attrs.get("bounds") or x.time.encoding.get("bounds")
            or not _utc_declared(d,x)
            or x.dtype.kind not in "fiu" or not np.isfinite(x.values).all()
            or np.any((x.values<0.) | (x.values>1.))
            or not np.allclose(x.sum("category"),1.,rtol=0,atol=1e-9)):
        raise SchemaError("Category fractions nearest needs a live complete category composition at actual unbounded UTC instants")
    for axis in ("category","lat","lon"):
        v = x.coords.get(axis)
        if (v is None or v.dims != (axis,) or v.dtype.kind not in "fiu" or not np.isfinite(v.values).all()
                or np.any(np.diff(v.values)<=0)
                or axis=="category" and not np.equal(v.values,np.floor(v.values)).all()):
            raise SchemaError("Category fractions nearest requires unchanged valid spatial coordinates and category codes")
    limits = (context.target_lat, context.target_lon)
    if any(wanted is not None and not np.array_equal(x[axis].values,wanted)
           for axis,wanted in zip(("lat","lon"),limits)):
        raise SchemaError("Category fractions nearest does not change the spatial footprint")
    native = pd.DatetimeIndex(x.time.values)
    declared = context.parameters.get("raster_target_times")
    wanted = pd.DatetimeIndex(declared) if declared else pd.DatetimeIndex([])
    if (native.hasnans or not native.is_unique or not native.is_monotonic_increasing or not len(wanted)
            or wanted.hasnans or wanted.tz is not None or not wanted.is_unique or not wanted.is_monotonic_increasing
            or wanted[0]<native[0] or wanted[-1]>native[-1]
            or (len(wanted)*x.size//len(native))>2_000_000):
        raise SchemaError("Category fractions nearest needs ordered verified UTC queries bracketed by real native category maps")
    index = native.searchsorted(wanted, side="left")
    earlier=np.maximum(0,index-1)
    # One donor for EVERY category and every cell; a midpoint chooses earlier.
    take=np.where(wanted-native[earlier] <= native[index]-wanted,earlier,index)
    return d, wanted, native, take


def nearest(context, spec, proof, started):
    from .open_source_spatial import finish

    original,wanted,native,take = proof
    names = [context.variable]
    field=original[context.variable]
    for axis in ("lat","lon"):
        bound=field[axis].attrs.get("bounds") or field[axis].encoding.get("bounds")
        if bound and bound in original:
            names.append(bound)
    output = original[names].isel(time=take).assign_coords(
        time=wanted, **{DONOR:("time",native[take].values)})
    output.time.attrs.update(time_basis="UTC",timezone="UTC")
    output[DONOR].attrs.update(time_basis="UTC",timezone="UTC",long_name="actual UTC map copied as one complete composition")
    output[context.variable].attrs.update(time_estimation_method="nearest_complete_category_vector",
        source_role="model_estimate",time_estimation_not_new_measured_map="true")
    output.attrs["source_role"]="model_estimate"
    return finish(context,spec,output,dict(reference_used=False,method="nearest",
        exact_native_category_vector_preserved=True,estimated_UTC_labels=int(np.count_nonzero(wanted.values!=native[take].values)),
        temporal_extrapolation=False),started)
