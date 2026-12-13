"""Offer additional approved training resources for the exact application product."""

from .holdout_plan import field_key
from .workflow_resources import WORKFLOW_RESOURCE_ROLES, protected_metadata


def include_training_resources(scan, protocol, approved_fields):
    """Keep original source IDs stable; a resource cannot replace the application target."""
    from .recommendations import make_field_workflow_protocol

    if protocol["binding_status"] != "bound" or not approved_fields:
        return
    sources = protocol["sources"]
    existing = {item["field_id"] for item in sources}
    products = set()
    for source in sources:
        index = int(source["field_id"].split(".")[0][1:]) - 1
        product = scan["rows"][index].get("metadata", {}).get("source_id")
        if product:
            products.add((product, source["variable"]))
    if not products:
        return

    additional = []
    for index, row in enumerate(scan["rows"]):
        meta = row.get("metadata", {})
        role = meta.get("ecodata_resource_role")
        role = "fitted_state" if role == "state" else role
        training_model_roles={"historical_simulation","historical_secondary_station_simulation"}
        measured_current_backup=(role=="observations" and meta.get("split","").casefold()=="application"
            and meta.get("ecodata_resource_provenance") in {"measured","observation","observations","station_observations"})
        modeled_current_backup=(role=="native_affine_fallback_donor" and str(meta.get("split","")).casefold()=="application"
            and meta.get("ecodata_resource_provenance") in {"forecast","simulation","model","model_estimate"})
        provenance_verified = bool(meta.get("ecodata_resource_provenance")) or (
            role in training_model_roles and meta.get("source_id")
            and meta.get("source_id") == meta.get("ecodata_resource_for"))
        if ((meta.get("ecodata_resource_for"), meta.get("ecodata_resource_variable")) not in products
                or role not in WORKFLOW_RESOURCE_ROLES or not provenance_verified
                or (role not in {"output_uncertainty", "station_series_target"} and not (measured_current_backup or modeled_current_backup)
                    and str(meta.get("split", "")).lower() not in {"train", "training", "development"})
                or protected_metadata(row) or protected_metadata(meta)):
            continue
        fields = [(f"D{index + 1}.F{offset}", field) for offset, field in enumerate(row["fields"], 1)
                  if not field.get("axis")]
        # Match the field conventions enforced by the resource reader. A multi-field
        # resource without an identifiable value stays outside automatic discovery.
        preferred = {"observations": "value", "calibration_observations": "value", "output_uncertainty": "uncertainty",
                     "edk_independent_station_observations": "value",
                     "rf_background_independent_station_observations": "value"}.get(role, meta["ecodata_resource_variable"])
        matches = [(fid, field) for fid, field in fields if field["name"] == preferred]
        if not matches and len(fields) == 1:
            matches = fields
        for fid, field in matches:
            if (fid in approved_fields and fid not in existing and not protected_metadata(approved_fields[fid])
                    and not protected_metadata(field) and field_key(index, field) not in scan.get("station_reserved_fields", ())):
                additional.append(fid)
    if additional:
        extra = make_field_workflow_protocol(scan, {"fields": additional}, {}, approved_fields)
        for source in extra["sources"]:
            source.update(id=f"source:{len(sources)}", binding_use="supporting_resource_only")
            sources.append(source)
        protocol["source_count"] = len(sources)


def replace_protected_resources(scan, row):
    """Rebind only a unique declared training resource, before user selection."""
    sources = {item["field_id"]: item for item in row["field_bindings"]}
    used = {parent for node in row["graph"]["nodes"] for parent in node["parents"]}
    products = set()
    for source in sources.values():
        if source["id"] in used:
            index = int(source["field_id"].split(".")[0][1:]) - 1
            source_id = scan["rows"][index].get("metadata", {}).get("source_id")
            if source_id:
                products.add((source_id, source["variable"]))
    updated = dict(row.get("resource_bindings", {}))
    replacements = []
    for role, original in updated.items():
        original_source = sources.get(original, {})
        if not original_source.get("protected") or original_source.get("training_view"):
            continue
        eligible = [source["field_id"] for source in sources.values()
                    if source.get("binding_use") == "supporting_resource_only"
                    and source.get("resource_role") == role and not source.get("protected")
                    and (source.get("ecodata_resource_for"), source.get("ecodata_resource_variable")) in products]
        if len(eligible) == 1:
            updated[role] = eligible[0]
            replacements.append(dict(role=role, original_field=original, training_field=eligible[0]))
    if replacements:
        row["resource_bindings"] = updated
        row["resource_substitutions"] = replacements
    return replacements
