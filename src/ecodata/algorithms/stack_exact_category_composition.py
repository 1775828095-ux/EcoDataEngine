"""Separate an actual live, complete category composition into feature channels."""

import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import _utc_declared
from .unchanged_time_support import _matches_time_coordinate
from .stack_exact_temporal_support import INTERVALS


def _original_utc_snapshot(dataset, field):
    clock = field.coords.get("time")
    if (clock is None or clock.ndim or clock.dtype.kind != "M"
            or np.isnat(clock.values) or not _utc_declared(dataset, field)):
        raise SchemaError("Category composition needs an explicit actual scalar UTC snapshot on every dynamic feature")
    name = clock.attrs.get("bounds") or clock.encoding.get("bounds")
    meaning=field.attrs.get("temporal_semantics",dataset.attrs.get("temporal_semantics"))
    if meaning in INTERVALS:
        bounds = dataset.get(name) if name else None
        if bounds is None or not _matches_time_coordinate(clock, bounds):
            raise SchemaError("Category composition has unverified original UTC interval bounds")
    elif meaning not in {"instantaneous","instant","point_in_time"} or name or "time_bounds" in dataset:
        raise SchemaError("Category composition cannot guess whether the actual UTC label is a point or interval")
    return clock.values


def encode_live_composition(context, datasets):
    """No implicit layer/time choice, no reallocation of fractions to different cells."""
    candidates = []
    for k,bundle in enumerate(context.sources):
        history = bundle.history
        if (history and history[-1].method == "spatial.xarray_fractions"
                and history[-1].parameters.get("method") == "fractions"
                and bundle.dataset.attrs.get("algorithm_id") == "spatial.xarray_fractions"):
            candidates.append(k)
    if not candidates:
        return datasets
    if len(candidates)!=1:
        raise SchemaError("Typed category composition requires exactly one actually executed spatial.xarray_fractions result")
    position = candidates[0]
    origin = datasets[position]
    comps=[v for v in origin.data_vars.values() if "category" in v.dims]
    if len(comps)!=1:
        raise SchemaError("Typed category composition requires a single original class-vector field")
    vector, = comps
    if (vector.dims!=("category","lat","lon") or vector.attrs.get("units")!="1"
            or vector.attrs.get("data_kind")!="continuous"
            or vector.attrs.get("spatial_semantics")!="category_fraction"
            or not _identity(origin) or _protected(origin.attrs,vector.attrs)):
        raise SchemaError("Category composition needs a genuine singleton UTC plane of original fractions, not relabeled codes")
    for axis,wanted in (("lat",context.target_lat),("lon",context.target_lon)):
        coord=vector.coords.get(axis)
        if (coord is None or coord.dims!=(axis,) or coord.size<2 or coord.dtype.kind not in "fiu"
                or not np.isfinite(coord).all() or not np.all(np.diff(coord.values)>0.)
                or not np.array_equal(coord.values,wanted)):
            raise SchemaError("Category composition encoding cannot move the original receiver cell centres")
    cat=vector.coords.get("category")
    if (cat is None or cat.dims!=("category",) or not 1<=cat.size<=64 or cat.dtype.kind not in "fiu"
            or vector.size>2_000_000 or not np.isfinite(cat).all()
            or not np.array_equal(cat.values,np.floor(cat.values))
            or np.max(np.abs(cat.values.astype(float)))>2**31-1 or np.unique(cat).size!=cat.size):
        raise SchemaError("Category composition needs unique finite integral original category labels")
    values=vector.values
    if (values.dtype.kind not in "fiu" or not np.isfinite(values).all() or np.any(values<0.)
            or np.any(values>1.) or not np.allclose(values.sum(axis=0),1.,rtol=0,atol=1e-9)):
        raise SchemaError("Category composition must contain all verified bounded fractions of its complete vector")
    instant=_original_utc_snapshot(origin,vector)
    identities={_identity(origin)}
    for idx,other in enumerate(datasets):
        if idx==position:
            continue
        peers=tuple(field for field in other.data_vars.values() if {"lat","lon"}.issubset(field.dims))
        if not peers:
            continue
        identity=_identity(other)
        if not identity or identity in identities or any(
                _protected(other.attrs,field.attrs) or _original_utc_snapshot(other,field)!=instant for field in peers):
            raise SchemaError("Category composition requires independent, named and unprotected features at the same actual UTC snapshot")
        identities.add(identity)
    result=origin.drop_vars(vector.name).drop_vars("category").copy(deep=False)
    for code in cat.values:
        name=f"{vector.name}__fraction_{int(code)}"
        if name in result:
            raise SchemaError("Named original category-composition feature collision")
        chosen=vector.sel(category=code,drop=True).rename(name)
        # Encoder does not establish a second area operation, and the generic
        # same-CRS fraction producer does not attest all receiver footprints.
        chosen.attrs=dict(units="1",data_kind="continuous",spatial_semantics="category_fraction_estimate",
            source_variable=str(vector.name),category_code=int(code),source_role="model_estimate",
            category_encoding="live_unchanged_composition_channel",
            spatial_support_basis="One component of the unchanged upstream composition; no second area calculation",
            **{k:vector.attrs[k] for k in ("temporal_semantics","time_basis") if k in vector.attrs})
        result[name]=chosen
    for axis in ("lat","lon"):
        result[axis].attrs=dict(result[axis].attrs)
        result[axis].encoding=dict(result[axis].encoding)
        # Do not advertise a misplaced/stale original bounds pointer.
        attrs=result[axis].attrs; enc=result[axis].encoding
        name=attrs.get("bounds") or enc.get("bounds")
        if name and name not in result:
            attrs.pop("bounds",None)
            enc.pop("bounds",None)
    return datasets[:position]+(result,)+datasets[position+1:]
