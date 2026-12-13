"""Fallback for exact categorical raster cells, never arithmetic on class codes."""
import numpy as np

from ecodata.core.exceptions import SchemaError
from .raster_reconstruction_task import _utc_declared, grid_edges

_CONTEXT_ROLES = {"model","simulation","forecast","model_estimate","measured","observation","observations"}
_PROTECTED = {"test","final_test","holdout","heldout","validation","acceptance","evaluation","reference","truth"}


def check_categorical_fallback(context, arrays):
    """Fail closed only for declared categorical fields, not numeric fallback."""
    if (context.semantic_type != "categorical"
            and not any(a.attrs.get("data_kind") == "categorical"
                        or a.attrs.get("spatial_semantics") == "cell_category" for a in arrays)):
        return
    devices = []
    dictionaries = []
    edges = []
    for bundle, a in zip(context.sources,arrays):
        ds = bundle.dataset
        if (a.dims != ("lat","lon") or a.attrs.get("data_kind") != "categorical"
                or a.attrs.get("spatial_semantics") != "cell_category"
                or a.attrs.get("temporal_semantics") not in {"instantaneous","instant","point_in_time"}
                or a.attrs.get("units") != "1" or "time" not in a.coords or a.time.ndim
                or a.time.dtype.kind != "M" or not _utc_declared(ds,a)
                or "time_bounds" in ds or "time_bnds" in ds or a.time.attrs.get("bounds")
                or a.time.encoding.get("bounds") or ds.attrs.get("crs") != "EPSG:4326"
                or a.dtype.kind not in "fiu" or np.isinf(a.values).any()):
            raise SchemaError("Categorical fallback needs actual same-UTC native WGS84 cell categories; not continuous fields or interval guesses")
        identity = ds.attrs.get("source_id")
        if (not isinstance(identity,str) or not identity.strip()
                or ds.attrs.get("source_role") not in _CONTEXT_ROLES
                or any(str(attrs.get(k,"")).strip().casefold() in _PROTECTED
                       for attrs in (ds.attrs,a.attrs) for k in ("split","role","source_role","data_role"))):
            raise SchemaError("Categorical fallback needs distinct declared sources, not protected scoring data")
        for axis in ("lat","lon"):
            label = a[axis].attrs.get("bounds") or a[axis].encoding.get("bounds")
            if label not in ds or ds[label].dims[:1] != (axis,):
                raise SchemaError("Categorical fallback needs actual bounds for every native cell")
        edges.append([grid_edges(ds,axis) for axis in ("lat","lon")])
        flags = np.asarray(a.attrs.get("flag_values"))
        meanings = a.attrs.get("flag_meanings")
        meanings = meanings.split() if isinstance(meanings,str) else []
        if (flags.ndim != 1 or flags.dtype.kind not in "fiu" or not flags.size
                or not np.isfinite(flags).all() or not (flags == np.floor(flags)).all()
                or len(np.unique(flags)) != flags.size or len(meanings) != flags.size
                or len(set(meanings)) != flags.size or not np.isin(a.values[np.isfinite(a)],flags).all()):
            raise SchemaError("Categorical fallback needs real integer values from an explicit CF flag codebook")
        dictionaries.append(tuple(zip(flags.tolist(),meanings)))
        devices.append(identity.strip().casefold())
    if len(set(devices)) != len(devices):
        raise SchemaError("Categorical fallback cannot reuse the same source identity")
    if dictionaries[0] != dictionaries[1]:
        raise SchemaError("Categorical fallback needs identical actual code values and meanings")
    if any(not np.array_equal(left,right) for left,right in zip(*edges)):
        raise SchemaError("Categorical fallback sources need identical actual cell footprints")
    primary = context.parameters["primary_index"]
    if np.any(~np.isfinite(arrays[primary]) & ~np.isfinite(arrays[1-primary])):
        raise SchemaError("Categorical fallback cannot invent a class for a cell missing in both sources")
