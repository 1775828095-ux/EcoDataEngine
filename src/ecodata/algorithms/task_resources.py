"""Resolve typed task resources with the existing scientific derivation kernels."""
from dataclasses import replace

from ecodata.algorithms.resource_preparation import prepare


DERIVABLE = {"fitted_state", "entity_history", "coarse_reference", "degradation_operator", "reconstruction"}
_REQUESTS = {
    "observations": "Provide retained measured observations with coordinates, units and split",
    "fitted_state": "Provide a matching earlier fitted state or authorise fitting from dated prior observations",
    "entity_history": "Provide retained history for the same station and physical variable",
    "training_reference": "Provide dated measured training observations with a train split",
    "historical_simulation": "Provide the earlier matching simulation for paired calibration",
    "auxiliaries": "Provide a matching auxiliary field with declared geometry, time support and units",
    "coarse_reference": "Provide genuine coarse observations with matching time and physical support",
    "degradation_operator": "Provide the coarse reference and target geometry to calculate the observation operator",
    "reconstruction": "Declare complementary coarse/fine observations and the target geometry",
}


def present(context, role):
    if role == "observations":
        return context.observations is not None and not context.observations.empty
    if role == "auxiliaries":
        return bool(context.auxiliaries)
    return context.parameters.get(role) is not None


def required_resources(spec):
    declared = set(spec.input_contract.get("requires_resources", ()))
    if spec.input_contract.get("requires_fitted_state") and "entity_history" not in declared:
        declared.add("fitted_state")
    return declared


def embedded_covariates(context):
    """Recover explicitly tagged covariates carried by an actual parent artifact."""
    found = []
    for parent in context.sources:
        dataset = parent.dataset
        target = dataset.get(context.variable)
        if target is None or not dataset.attrs.get("crs"):
            continue
        names = [
            name for name, field in dataset.data_vars.items()
            if name != context.variable and field.attrs.get("feature_role") == "covariate"
            and field.attrs.get("units") not in (None, "", "UNKNOWN")
            and not {field.attrs.get("split"),dataset.attrs.get("split")} &
                {"test","final_test","holdout","validation","independent_validation"}
            and {"lat","lon"}.issubset(field.dims) and set(field.dims) <= set(target.dims)
            and (("time" not in field.dims and field.attrs.get("temporal_semantics") == "static")
                 or "time" in field.dims)
        ]
        if names:
            found.append(dataset[names].assign_attrs(
                resource_origin="actual_parent_covariates", resource_provenance="input_or_derived_covariates"))
    return tuple(found)


def resolve_context_resources(context, roles=DERIVABLE):
    if "auxiliaries" in roles and not context.auxiliaries:
        found = embedded_covariates(context)
        if found:
            receipt = dict(context.parameters.get("resource_preparation",{}))
            receipt["auxiliaries"] = dict(status="BOUND_FROM_PARENT",datasets=len(found),
                fields=[list(ds.data_vars) for ds in found], source_ids=[ds.attrs.get("source_id") for ds in found])
            context = replace(context,auxiliaries=found,parameters=dict(context.parameters,resource_preparation=receipt))
    missing = {role for role in roles if not present(context, role)}
    if not missing.intersection(DERIVABLE) or not context.sources:
        return context
    params = context.parameters
    prior = dict(params.get("prior_resources") or {})
    for name in ("training_reference", "historical_simulation"):
        if name in params:
            prior.setdefault(name, params[name])
    derive_prior = bool(missing & {"fitted_state", "entity_history"}) and bool(
        params.get("allow_training") and prior.get("training_reference") is not None)
    # A scoped coarse solve has its own audited fine geometry, distinct from the
    # final remap's target. Do not derive its weights from the outer graph target.
    derive_coarse = bool(missing & {"coarse_reference", "degradation_operator"}) and (
        params.get("coarse_reference") is not None and "measured_area_prior_fine_grid" not in params)
    derive_detail = "reconstruction" in missing and bool(params.get("complementary_observation_operator"))
    if not (derive_prior or derive_coarse or derive_detail):
        return context
    request = dict(task="spatial" if derive_coarse else "multisource",
                   complementary_observation_operator=params.get("complementary_observation_operator") if derive_detail else None)
    only_prior = {role: prior[role] for role in ("training_reference", "historical_simulation")
                  if role in prior} if derive_prior else {}
    try:
        resolved = prepare(context, only_prior, params.get("coarse_reference") if derive_coarse else None,
                           request, input_variable=context.variable)
    except (ValueError, TypeError, KeyError) as exc:
        receipt = dict(params.get("resource_preparation", {}))
        receipt.update({role:dict(status="BLOCKED",reason=str(exc)) for role in missing & DERIVABLE})
        return replace(context, parameters=dict(params,resource_preparation=receipt))
    receipt = dict(params.get("resource_preparation", {}))
    for role, evidence in resolved.parameters.get("resource_preparation", {}).items():
        if role not in receipt or evidence.get("status") != "BOUND":
            receipt[role] = evidence
    return replace(resolved,parameters=dict(resolved.parameters,resource_preparation=receipt))


def acquire_context_resources(context, policy):
    """Try earlier declared inputs and derivations before any configured download."""
    if not policy or not context.parameters.get("allow_training"):
        return context
    if not isinstance(policy, dict):
        raise ValueError("resource_acquisition must be an object")
    from .resource_sources import acquire_training_reference

    resolved = resolve_context_resources(context, {"fitted_state"})
    params = dict(resolved.parameters)
    prior = dict(params.get("prior_resources") or {})
    if present(resolved, "fitted_state") or prior.get("training_reference") is not None:
        return resolved
    receipt = dict(params.get("resource_preparation", {}))
    try:
        dataset, evidence = acquire_training_reference(resolved, policy)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        receipt["training_reference"] = dict(status="UNAVAILABLE", reason=str(exc), provider=policy.get("provider"))
        return replace(resolved, parameters=dict(params, resource_preparation=receipt))
    prior["training_reference"] = dataset
    receipt["training_reference"] = evidence
    enriched = replace(resolved, parameters=dict(params, prior_resources=prior, resource_preparation=receipt))
    return resolve_context_resources(enriched, {"fitted_state"})


def _find_local_history(context, policy, cutoff):
    """Try scoped measured archives before consulting a remote provider."""
    import xarray as xr

    from .resource_preparation import _clock, _prior_series
    from .uploaded_resources import configured_directories, directory_resources

    source = context.sources[0].dataset
    source_id = source.attrs.get("source_id")
    if not source_id:
        return context
    params = context.parameters
    prior = dict(params.get("prior_resources") or {})
    if prior.get("training_reference") is not None:
        return context
    lookup = []
    for directory, method in configured_directories({**params, **policy}):
        if method == "previous_product_catalogue":
            continue
        try:
            candidates = [candidate for candidate in directory_resources(directory, source_id, context.variable)
                          if candidate.role == "training_reference"]
            if not candidates:
                lookup.append(dict(method=method, status="UNMATCHED"))
                continue
            if len(candidates) != 1:
                raise ValueError("Multiple retained observations match the same source and variable")
            candidate, = candidates
            with xr.open_dataset(candidate.upload.path) as dataset:
                variable = context.variable
                if "time" not in dataset[variable].dims or any(
                        dataset[variable].sizes[dim] != 1 for dim in dataset[variable].dims if dim != "time"):
                    raise ValueError("Retained history must describe one station")
                if _clock(dataset[variable])[-1] >= cutoff:
                    raise ValueError("Retained observations overlap the original application clock")
                dataset = dataset[[variable] + (["time_bounds"] if "time_bounds" in dataset else [])].load()
            _prior_series(dataset, source, variable)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            lookup.append(dict(method=method, status="REJECTED", reason=str(exc)))
            continue
        evidence = dict(candidate.receipt, status="ACQUIRED", method=method, records=dataset.sizes["time"])
        receipts = dict(params.get("resource_preparation", {}), training_reference=evidence)
        enriched = replace(context,parameters=dict(params, prior_resources=dict(prior, training_reference=dataset),
                                                     resource_preparation=receipts))
        resolved = resolve_context_resources(enriched, {"fitted_state"})
        if present(resolved, "fitted_state"):
            return resolved
        reason = resolved.parameters["resource_preparation"].get("fitted_state", {}).get("reason")
        lookup.append(dict(method=method, status="REJECTED", reason=reason or "Resource did not produce usable state"))
    if not lookup:
        return context
    return replace(context, parameters=dict(params, resource_preparation=dict(
        params.get("resource_preparation", {}), training_lookup=lookup)))


def acquire_edge_training(executor, context):
    """Acquire a prior for an actual edge while excluding all original application dates."""
    if not context.parameters.get("allow_training") or len(context.sources) != 1:
        return context
    from .resource_preparation import _entity, _clock

    parent = context.sources[0].dataset
    entity = _entity(parent)
    roots = [root.dataset for root in executor.context.sources if entity and _entity(root.dataset) == entity]
    try:
        if not roots:
            raise ValueError("Actual parent has no matching original application station")
        cutoff = min(_clock(root[context.variable])[0] for root in roots)
        if executor.resource_acquisition_attempts >= 2:
            raise ValueError("Resource acquisition budget exhausted at two edge attempts")
    except (ValueError, KeyError, TypeError) as exc:
        params = dict(context.parameters)
        receipt = dict(params.get("resource_preparation", {}))
        receipt["training_reference"] = dict(status="UNAVAILABLE", reason=str(exc))
        return replace(context, parameters=dict(params, resource_preparation=receipt))
    executor.resource_acquisition_attempts += 1
    policy = executor.resource_acquisition or {}
    scoped = _find_local_history(context, policy, cutoff)
    if present(scoped, "fitted_state") or not policy.get("provider"):
        return scoped
    return acquire_context_resources(scoped, dict(policy, application_cutoff=cutoff))


def bind_edge_target(context, policy):
    """Bind a declared target after APE chose point-to-grid interpolation."""
    import numpy as np
    import xarray as xr
    from pyproj import CRS
    from pyproj.exceptions import CRSError

    from .dag import DAGError
    from .uploaded_resources import configured_directories, directory_resources
    from ecodata.core.schemas import EcoDataBundle

    source = context.sources[0].dataset
    source_id = source.attrs.get("source_id")
    reasons = []
    if policy is not None:
        for directory, method in configured_directories({**context.parameters, **policy}) if source_id else ():
            try:
                matches = [candidate for candidate in directory_resources(directory, source_id, context.variable)
                           if candidate.role == "target"]
                if not matches:
                    continue
                if len(matches) != 1:
                    raise ValueError("Several files declare the same target grid")
                candidate, = matches
                with xr.open_dataset(candidate.upload.path) as data:
                    if not data.attrs.get("crs"):
                        raise ValueError("Target grid requires explicit CRS")
                    CRS.from_user_input(data.attrs["crs"])
                    valid_axes = all(axis in data.coords and data[axis].dims == (axis,)
                                     and data[axis].size > 0 and np.isfinite(data[axis]).all()
                                     and data[axis].to_index().is_unique for axis in ("lat", "lon"))
                    if not valid_axes:
                        raise ValueError("Target grid requires finite, unique labelled lat/lon axes")
                    target = xr.Dataset(coords={axis: data[axis].load() for axis in ("lat", "lon")},
                                        attrs={"crs": data.attrs["crs"]})
            except (OSError, ValueError, KeyError, TypeError, CRSError) as exc:
                reasons.append(dict(method=method, reason=str(exc)))
                continue
            receipts = dict(context.parameters.get("resource_preparation", {}),
                            target_grid=dict(candidate.receipt, status="ACQUIRED", method=method,
                                             crs=target.attrs["crs"], axes=dict(target.sizes)))
            return replace(context, sources=(*context.sources, EcoDataBundle(target)),
                           parameters=dict(context.parameters, resource_preparation=receipts))
    requirement = "target_grid: provide an explicit target grid, dimensions and CRS"
    raise DAGError("Missing required resource edges: " + requirement,
                   details={"kind": "missing_resource", "requirements": [requirement], "lookup": reasons})


def missing_resource_reasons(context, roles):
    receipt = context.parameters.get("resource_preparation", {})
    return [role + ": " + (receipt.get(role, {}).get("reason") or
            (receipt.get("training_reference", {}).get("reason") if role in {"fitted_state", "entity_history"} else None) or
            (next((item["reason"] for item in receipt.get("training_lookup", ()) if item.get("reason")), None)
             if role == "fitted_state" else None) or
            _REQUESTS.get(role, "Provide the declared task resource"))
            for role in sorted(roles) if not present(context, role)]
