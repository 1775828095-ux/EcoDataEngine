"""Joint RF may consume an actual two-model original native gap repair."""
import numpy as np

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity
from .native_modeled_fallback import _declared_model
from .station_rf_native_roles import _is_surface

FALLBACK="fusion.series_missing_fallback"
PROOF="verified_original_native_modeled_fallback"


def original_native_surface_receipt(context, output, replaced, index):
    primary, donor = context.sources[index], context.sources[1-index]
    if primary.history or donor.history or len(context.sources)!=2:
        return None
    a,b=primary.dataset,donor.dataset
    x,y=(ds[context.variable] for ds in (a,b))
    ids=tuple(_identity(ds) for ds in (a,b))
    if (not all(ids) or ids[0]==ids[1]
            or (a.attrs.get("workflow_member_token") and a.attrs["workflow_member_token"]==b.attrs.get("workflow_member_token"))
            or not all(_declared_model(ds,f) and _is_surface(ds,f) and ds.attrs.get("crs")=="EPSG:4326"
                       and f.attrs.get("spatial_semantics")=="grid_estimate"
                       for ds,f in ((a,x),(b,y)))
            or not all(x.attrs.get(k) and x.attrs[k]==y.attrs.get(k)
                       for k in ("units","physical_variable","physical_definition"))
            or not all(np.array_equal(x[k],y[k]) for k in ("lat","lon","time"))
            or not 1<=int(replaced.sum())<x.size or x.size>4096
            or np.isinf(x.values).any() or not np.isfinite(y.values).all()
            or not np.isfinite(output[context.variable].values).all()):
        return None
    return {"source_ids":ids,"actual_epoch":str(x.time.values),
            "filled":int(replaced.sum()),"measured_values_used":False}


def check_joint_fallback_parent(bundle, cov, raw, field):
    history=bundle.history
    event=history[-1] if len(history)==1 else None
    proof=event.parameters.get(PROOF,{}) if event and event.method==FALLBACK else {}
    ids=proof.get("source_ids",())
    if (not isinstance(ids,(tuple,list)) or len(ids)!=2 or not all(ids) or len(set(ids))!=2
            or ids[0]!=_identity(bundle.dataset) or proof.get("actual_epoch")!=str(field.time.values)
            or not 1<=proof.get("filled",0)<field.size or proof.get("measured_values_used") is not False
            or set(ids)&{_identity(cov),_identity(raw)}):
        raise SchemaError("Joint RF after fallback needs verified actual independent native modeled sources and separate current station and weather originals")
