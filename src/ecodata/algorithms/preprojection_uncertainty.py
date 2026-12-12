"""Keep explicitly linked input SD as a diagnostic, never postprojection error."""
import numpy as np

from ecodata.core.exceptions import SchemaError

DIAGNOSTIC = "preprojection_standard_deviation_diagnostic"
ROLE = "ecodata_quantity_role"


def mark_changed_projection(output, variable, original, changed):
    """Only a named, explicitly same-value preprojection standard deviation."""
    name=original.attrs.get("uncertainty_variable")
    sigma=output.get(name) if isinstance(name,str) and name and name!=variable else None
    if sigma is None or sigma.attrs.get("uncertainty_kind")!="standard_deviation":
        return {}
    count=int(changed.sum())
    if not count:
        return {}
    unit=original.attrs.get("units")
    if (sigma.attrs.get("uncertainty_for_variable")!=variable or sigma.dims!=original.dims
            or sigma.dtype.kind not in "fiu" or not unit or sigma.attrs.get("units")!=unit
            or np.isinf(sigma.values).any() or bool((sigma<0).any())):
        raise SchemaError("Declared range projection needs its explicitly linked, same-variable standard deviation on the original axes and units")
    known_changed=int((changed & sigma.notnull()).sum())
    attrs={**sigma.attrs,ROLE:DIAGNOSTIC,"original_uncertainty_kind":"standard_deviation",
           "uncertainty_kind":DIAGNOSTIC,
           "uncertainty_scope":"preprojection diagnostic only; unknown at changed values and not calibrated postprojection uncertainty"}
    output[name]=sigma.where(~changed).assign_attrs(attrs)
    return dict(preprojection_sigma_diagnostic=name,
                projection_changed_values=count,
                preprojection_sigma_observed_values_masked=known_changed,
                projected_uncertainty_available=False)


def excluded_diagnostics(dataset):
    # This marker can only disallow a feature, including on re-opened products.
    return tuple(name for name, value in dataset.data_vars.items()
                 if value.attrs.get(ROLE)==DIAGNOSTIC)


def strip_diagnostic_links(dataset, names):
    """Remove positive uncertainty/CF links only for the exact excluded audit channel."""
    for value in dataset.data_vars.values():
        attrs=value.attrs
        direct=attrs.get("uncertainty_variable")
        ancillary=attrs.get("ancillary_variables")
        linked=isinstance(direct,str) and direct in names
        if not linked and (not isinstance(ancillary,str) or not set(ancillary.split())&set(names)):
            continue
        attrs=dict(attrs)
        if linked:
            attrs.pop("uncertainty_variable")
        if isinstance(ancillary,str):
            remainder=" ".join(token for token in ancillary.split() if token not in names)
            if remainder:
                attrs["ancillary_variables"]=remainder
            else:
                attrs.pop("ancillary_variables",None)
        value.attrs=attrs
    return dataset


def exclude_from_features(dataset):
    names=excluded_diagnostics(dataset)
    return strip_diagnostic_links(dataset.drop_vars(names).copy(deep=False),names) if names else dataset
