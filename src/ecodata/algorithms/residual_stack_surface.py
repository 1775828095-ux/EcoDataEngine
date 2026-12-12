"""Stack a live checked residual field with distinct same-UTC raw channels."""
from dataclasses import replace

import numpy as np

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from .gp_scoped_residual_parent import KEY, METHOD
from .native_nearest_edk import _identity, _protected
from .station_rf_edk_epoch import _fingerprint
from .station_rf_native_roles import _is_surface


def bind(context,metadata):
    positions=[i for i,m in enumerate(metadata) if m.get("algorithm")==METHOD]
    if not positions:
        return context
    if (len(positions)!=1 or context.auxiliaries or len(context.sources)!=2):
        raise SchemaError("Residual stack needs explicit single residual and a separate raw physical channel source")
    i,=positions
    a,peer=(context.sources[n] for n in (i,1-i))
    ds=a.dataset
    f=ds.get(context.variable)
    event=a.history[-1] if a.history else None
    proof=event.parameters if event and event.method==METHOD else {}
    measured=proof.get(KEY) or {}
    z=peer.dataset
    if (f is None or not _is_surface(ds,f) or f.attrs.get("spatial_semantics")!="grid_estimate"
            or not all(f.attrs.get(k) for k in ("units","physical_variable","physical_definition"))
            or f.attrs.get("data_kind")!="continuous" or f.size>4096 or not np.isfinite(f).all()
            or ds.attrs.get("crs")!="EPSG:4326" or _protected(ds.attrs,f.attrs)
            or any(f.attrs.get(k) for k in ("ancillary_variables","recovery_mask","uncertainty_variable"))
            or set(ds.data_vars)!={context.variable,"background_value","residual_correction"}
            or proof.get("background_parent_used") is not True or proof.get("measured_observation_parent_used") is not True
            or not measured.get("source_fingerprint") or measured.get("epoch")!=str(f.time.values)
            or peer.history or not _identity(z) or not _identity(ds) or _identity(z)==_identity(ds)
            or _fingerprint(z)==measured["source_fingerprint"] or z.attrs.get("crs")!="EPSG:4326"
            or _protected(z.attrs) or context.variable in z or not 1<=len(z.data_vars)<=4
            or not all(wanted is not None and np.array_equal(ds[ax],wanted) and np.array_equal(ds[ax],z[ax])
                       for ax,wanted in (("lat",context.target_lat),("lon",context.target_lon)))):
        raise SchemaError("Residual stack needs actual independent same-grid physical predictors and verified original residual cohort")
    for name,w in z.data_vars.items():
        if (not _is_surface(z,w) or w.time.values!=f.time.values or w.attrs.get("data_kind")!="continuous"
                or not all(w.attrs.get(k) for k in ("physical_variable","units"))
                or not np.isfinite(w).all() or _protected(w.attrs)):
            raise SchemaError("Residual stack raw predictors require an actual same UTC instant and separate declared quantities")
    one=ds[[context.variable]].copy(deep=False)
    one.attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    one[context.variable].attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    roles=list(context.sources);roles[i]=EcoDataBundle(one,a.history)
    # The two diagnostics describe A, and are deliberately not independent
    # model channels. The selected actual estimated field is preserved.
    return replace(context,sources=tuple(roles),variable="feature_stack",semantic_type="multidimensional_array")
