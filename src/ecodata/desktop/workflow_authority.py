"""Local, scan-scoped opt-in for model-only emissions operators."""
from dataclasses import dataclass
from datetime import date
import hashlib
import json
import math

from .scan import assert_current, member_identity

SPATIAL = "v5.emiproc_spatial"
TEMPORAL = "v5.emiproc_temporal"
OPERATIONS = {SPATIAL, TEMPORAL}


@dataclass(frozen=True)
class ModelPermission:
    model: str
    variable: str
    field_id: str
    members: tuple
    operations: tuple
    day: str = ""
    ratios: tuple = ()

    def public(self):
        digest = hashlib.sha256(json.dumps(vars(self), sort_keys=True).encode()).hexdigest()
        return dict(approval_id=digest, model=self.model, source_field_id=self.field_id,
                    operations=list(self.operations), task="manual:native")


def confirm_model_preprocessing(scan, selection, profile, cfg, ds, variable):
    """Called only by the native preparation form after opening its chosen source."""
    options = cfg.get("field_workflow")
    if options is None:
        return
    if not isinstance(options, dict) or options.get("model_preprocessing") is not True:
        raise ValueError("Explicit local field_workflow.model_preprocessing opt-in required")
    ops = options.get("operations")
    if (profile.get("id") not in {"cmaq", "camx"} or cfg.get("mode") != "gridded_emissions"
            or not isinstance(ops, list) or not ops or any(op not in OPERATIONS for op in ops)):
        raise ValueError("A checked CMAQ/CAMx gridded emissions task and explicit supported operations are required")
    name = options.get("variable")
    if (not isinstance(name, str) or not name or variable and name != variable or name not in ds.data_vars):
        raise ValueError("Confirmed emission field differs from the actual input")
    field = ds[name]
    if (field.dims != ("y", "x") or field.attrs.get("units") != "kg"
            or field.attrs.get("variable_role") != "emissions" or field.attrs.get("spatial_semantics") != "cell_total"):
        raise ValueError("Model preprocessing requires a declared y/x emissions grid of cell totals in kg")
    roots = [index for index, role in selection if role == "primary"]
    if (len(roots) != 1 or len({index for index, _ in selection}) != len(selection)
            or any(role not in {"primary", "target"} for _, role in selection)):
        raise ValueError("Select one primary emission source and its identified target(s)")
    index, = roots
    ids = [f"D{index + 1}.F{offset}" for offset, item in enumerate(scan["rows"][index]["fields"], 1)
           if item["name"] == name and not item.get("axis")]
    if len(ids) != 1:
        raise ValueError("Cannot bind the confirmed emission field to a unique scanned ID")
    day, ratios = "", ()
    if TEMPORAL in ops:
        day = options.get("daily_total_date")
        if not isinstance(day, str) or date.fromisoformat(day).isoformat() != day or options.get("time_basis") != "UTC":
            raise ValueError("An explicit UTC daily total date is required")
        declared_day = field.attrs.get("daily_total_date", ds.attrs.get("daily_total_date"))
        clock = ds.coords.get("time")
        bounds = None
        if clock is not None:
            key = clock.attrs.get("bounds") or clock.encoding.get("bounds")
            if key and (not isinstance(key, str) or key not in ds):
                raise ValueError("Referenced daily accumulation time bounds are absent")
            bounds = ds.get(key) if key else None
        if bounds is None:
            bounds = ds.get("time_bounds")
        if bounds is not None:
            import numpy as np
            values = bounds.values.reshape(-1)
            start = np.datetime64(day)
            if (values.dtype.kind != "M" or values.size != 2 or np.isnat(values).any()
                    or values[0] != start or values[1] != start + np.timedelta64(1, "D")):
                raise ValueError("Source accumulation period conflicts with the confirmed UTC day")
        if (field.attrs.get("temporal_semantics") != "accumulation"
                or (declared_day != day if declared_day is not None else bounds is None)
                or field.attrs.get("time_basis", ds.attrs.get("time_basis")) != "UTC"):
            raise ValueError("Source accumulation period must match the confirmed UTC daily_total_date")
        fractions = options.get("ratios")
        if (not isinstance(fractions, list) or len(fractions) != 24 or
                any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in fractions)
                or abs(math.fsum(fractions) - 1) > 1e-8):
            raise ValueError("Provide 24 finite nonnegative confirmed hourly fractions summing to one")
        ratios = tuple(fractions)
    revisions = {path: stamp for path, *stamp in scan["signature"]}
    members = tuple((idx, role, member_identity(scan["rows"][idx], revisions)) for idx, role in selection)
    if any(token is None for _, _, token in members):
        raise ValueError("Task files must be bound to the current scan before authorizing preprocessing")
    assert_current(scan)
    scan["_model_preprocessing_permission"] = ModelPermission(
        profile["id"], name, ids[0], members, tuple(sorted(set(ops))), day, ratios)


def public_permission(scan, task, sources):
    permission = scan.get("_model_preprocessing_permission")
    if task != "manual:native" or not isinstance(permission, ModelPermission):
        return None
    if permission.field_id not in {s["field_id"] for s in sources}:
        return None
    tokens = {idx: token for idx, _, token in permission.members}
    for source in sources:
        index = int(source["field_id"].split(".")[0][1:]) - 1
        if index not in tokens or source.get("member_token") != tokens[index]:
            return None
    return permission.public()


def check_model_nodes(graph, sources, approval, task):
    used = {node["algorithm"] for node in graph["nodes"]} & OPERATIONS
    if not used:
        return used
    if (not approval or task != "manual:native" or approval.get("task") != task
            or not used <= set(approval["operations"])):
        raise ValueError("These emission operations require a locally confirmed model preprocessing task")
    roots = {source["id"]: {source["field_id"]} for source in sources}
    for node in graph["nodes"]:
        roots[node["id"]] = set().union(*(roots[parent] for parent in node["parents"]))
        if node["algorithm"] in used and roots[node["id"]] != {approval["source_field_id"]}:
            raise ValueError("Emission operation must consume the confirmed emission source")
    return used


def resolve_model_preprocessing(scan, row):
    """Recompute execution authority from the active local scan, never the reply."""
    if not any(node["algorithm"] in OPERATIONS for node in row["graph"]["nodes"]):
        return {}
    assert_current(scan)
    approval = public_permission(scan, row.get("task"), row["field_bindings"])
    used = check_model_nodes(row["graph"], row["field_bindings"], approval, row.get("task"))
    if approval["approval_id"] != row.get("model_preprocessing_approval"):
        raise ValueError("The previous model preprocessing approval has changed")
    permission = scan["_model_preprocessing_permission"]
    if row.get("scope", {}).get("variable") != permission.variable:
        raise ValueError("Cannot change the approved emission variable")
    bindings = row.get("resource_bindings", {})
    for op, role in ((SPATIAL, "target_grid"), (TEMPORAL, "target_time")):
        if op in used:
            fid = bindings.get(role)
            fields = {src["field_id"] for src in row["field_bindings"] if not src.get("protected")}
            if fid not in fields:
                raise ValueError(f"Bind an approved non-protected {role} field for the emission operation")
            if any(r == "target" for _, r, _ in permission.members) and not any(
                    r == "target" and fid.split(".")[0] == f"D{idx + 1}" for idx, r, _ in permission.members):
                raise ValueError(f"{role} must be a field of a selected target")
    params = {"model_preprocessing": True}
    if TEMPORAL in used:
        params.update(daily_total_date=permission.day, time_basis="UTC", ratios=list(permission.ratios))
    return params
