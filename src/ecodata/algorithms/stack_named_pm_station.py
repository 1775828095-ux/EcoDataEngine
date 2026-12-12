"""The live named original PM field of a stack can be a station-forest predictor."""
from dataclasses import replace
import json

import numpy as np

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity,_protected
from .station_rf_native_roles import _is_surface

KEY="_executor_physical_stack_before_unit_to_station_RF"
REPORT="actual_named_pm_from_original_stack_member"
PM={"pm25","pm2p5_mass_concentration","mass_concentration_of_pm2p5_ambient_aerosol_in_air","surface_mass_concentration_pm25"}


def attest(context, actual, variable, report):
    bundles=context.sources
    models=[b.dataset for b in bundles if variable in b.dataset.data_vars]
    if len(bundles)!=2 or len(models)!=1 or context.auxiliaries or any(b.history for b in bundles):
        raise SchemaError("Named stack PM-to-RF requires exactly two original independent same-UTC datasets")
    model,=models
    raw=model[variable]
    fields=tuple(b.dataset for b in bundles)
    model_id=_identity(model)
    ids=[_identity(ds) for ds in fields]
    field=actual.get(variable)
    stages=[row for row in report.get("transformations",()) if row.get("variable")==variable]
    if (not all(ids) or len(set(ids))!=2 or len(stages)!=1
            or stages[0].get("method")!="identity" or stages[0].get("semantic")!="continuous"
            or raw.attrs.get("physical_variable") not in PM or raw.attrs.get("spatial_semantics")!="grid_estimate"
            or raw.attrs.get("source_role",model.attrs.get("source_role")) not in {"simulation","forecast","model_estimate"}
            or not _is_surface(model,raw) or not np.isfinite(raw).all() or (raw<0).any()
            or field is None or not _is_surface(actual,field) or not np.array_equal(field.values,raw.values)
            or not all(np.array_equal(field[k],raw[k]) for k in ("lat","lon","time"))):
        raise SchemaError("Named stack PM-to-RF needs the actual unchanged native physical PM centres and their verified UTC")
    for ds in fields:
        if (ds.attrs.get("crs")!="EPSG:4326" or _protected(ds.attrs,*[q.attrs for q in ds.data_vars.values()])
                or "time" not in ds.coords or ds.time.ndim or ds.time.values!=raw.time.values
                or not all(q.attrs.get("source_role",ds.attrs.get("source_role")) in {"simulation","forecast","model_estimate"}
                           and _is_surface(ds,q) for q in ds.data_vars.values())):
            raise SchemaError("The named PM stack may not borrow held, unlabelled or other-epoch fields")
    return {REPORT:dict(primary_source=model_id,source_roles=ids,actual_UTC=str(raw.time.values))}


def preserve(context, report):
    proof=report.get(REPORT)
    if proof is None:
        return context
    b,=context.sources
    z=b.dataset
    f=z[context.variable]
    ids=proof["source_roles"]
    if (len(ids)!=2 or len(set(ids))!=2 or proof["primary_source"] not in ids
            or str(f.time.values)!=proof["actual_UTC"] or f.attrs.get("physical_variable") not in PM):
        raise SchemaError("The named physical PM member has lost its actual source roles before conversion")
    z=z.assign_attrs(source_id=proof["primary_source"],source_role="model_estimate",
                     verified_named_stack_model_roles=json.dumps(ids),time_basis="UTC")
    return replace(context,sources=(replace(b,dataset=z),))


def checked(context):
    b,=context.sources
    if len(b.history)<2 or b.history[-2].method!="scale.semantic_stack":
        return False
    expected=b.dataset.attrs.get("verified_named_stack_model_roles")
    if expected is None:
        raise SchemaError("Stack-to-forest conversion requires an actual selected verified original named PM channel")
    roles=json.loads(expected)
    if (len(roles)!=2 or len(set(roles))!=2 or _identity(b.dataset) not in roles
            or _identity(context.observations) in roles):
        raise SchemaError("Named PM stack forest needs measured B stations independent of both original modeled members")
    return True
