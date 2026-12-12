"""Choose one explicitly requested physical output of an actual stack, not normalized features."""
from dataclasses import replace
import numpy as np
from ecodata.algorithms.dag import DAGError

FORBIDDEN={"holdout","final_test","validation","independent_validation","evaluation","test","acceptance","truth"}


def _protected(*attrs):
    return any(str(meta.get(key, "")).strip().casefold() in FORBIDDEN
               for meta in attrs for key in ("split", "source_role", "data_role", "validation_role"))


def checked_stack_source_context(context):
    from .cross_scale import SemanticCrossScaleStackPlugin

    datasets = SemanticCrossScaleStackPlugin._datasets(context)
    var = context.variable
    if sum(var in ds.data_vars for ds in datasets) != 1:
        raise DAGError("One unambiguous explicitly named original physical field must exist before stacking",
                       details={"kind":"input_contract"})
    field, = (ds[var] for ds in datasets if var in ds.data_vars)
    if (field.attrs.get("data_kind") != "continuous" or not field.attrs.get("physical_variable")
            or not field.attrs.get("units")):
        raise DAGError("Only a verified explicitly named continuous physical source field can be separated; category fractions are not unit conversions",
                       details={"kind":"input_contract"})
    if any(_protected(ds.attrs, field.attrs) for ds in datasets for field in ds.data_vars.values()):
        raise DAGError("Protected scoring data cannot contribute to the stack or its converted raw field",
                       details={"kind":"input_contract"})
    return replace(context, variable="feature_stack", semantic_type="multidimensional_array")


def selected_physical_channel(context, report):
    s,=context.sources
    ds=s.dataset
    var=context.variable
    field=ds.get(var)
    group=ds.get("feature_stack")
    reason=None
    if (field is None or group is None or var=="feature_stack"
            or "feature" not in group.coords or var not in group.feature.values
            or var not in report.get("features", ())
            or ds.attrs.get("processing_stage")!="semantic_cross_scale_feature_preparation"
            or not s.history or s.history[-1].method!="scale.semantic_stack"):
        reason="Unit harmonization needs one explicitly requested named physical field of the live stack, not its dimensionless feature vector"
    elif (field.dims!=("lat","lon") or field.attrs.get("data_kind")!="continuous"
            or not field.attrs.get("physical_variable") or not field.attrs.get("units")
            or not field.attrs.get("crs") or field.attrs["crs"]!=ds.attrs.get("crs")
            or max(field.shape)>4096 or field.size>2_000_000 or not np.isfinite(field).all()
            or not any(row.get("variable")==var and row.get("semantic")=="continuous"
                       for row in report.get("transformations", ()))):
        reason="Only a verified explicitly named continuous physical source field can be separated; category fractions and other quantities are not converted with it"
    elif _protected(ds.attrs,field.attrs):
        reason="Protected scoring data cannot populate converted physical stack fields"
    if reason:
        raise DAGError(reason, details={"kind":"input_contract"})
    projected=ds[[var]].assign_attrs({key:value for key,value in ds.attrs.items() if key!="normalization"})
    projected.attrs.pop("normalization",None)
    projected.attrs.update(processing_stage="selected_physical_stack_channel",
        physical_stack_channel=var, unused_normalized_feature_stack_excluded="true")
    return replace(context,sources=(replace(s,dataset=projected),),semantic_type="continuous")
