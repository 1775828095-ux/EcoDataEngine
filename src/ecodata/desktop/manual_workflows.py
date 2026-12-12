"""Expose field graphs on the manual planning and checked-alignment screens."""
from .holdout_plan import station_probe_deferred
from .recommendations import attach_samples, field_workflow_option, make_field_workflow_protocol, shared_algorithm_catalogue
from .release_gate import resolve_field, task_fields
from .sampling_plan import IDENTIFIERS, TIME, normalized


def extend_plan(brief, scan, selection=(), *, checked=(), variable=None):
    fields = {}
    scopes = {}
    if brief["stage"] == "algorithm":
        for (candidate, operation), bound in checked:
            scope = []
            for index, name, field_id in task_fields(bound):
                row = scan["rows"][index]
                field = resolve_field(row, index, name, field_id)
                if field is None:
                    continue
                offset = next(i for i, item in enumerate(row["fields"], 1) if item is field)
                fid = f"D{index + 1}.F{offset}"
                fields[fid] = field
                scope.append(fid)
            scopes[f"{candidate}:{operation}"] = (list(dict.fromkeys(scope)), bound)
    else:
        from .service import field_type
        for position, (index, role) in enumerate(selection):
            row = scan["rows"][index]
            # Manual summaries used to renumber only selected files, which
            # disagreed with the IDs minted by the scanner for a partial selection.
            brief["sources"][position]["source"] = f"D{index + 1}"
            for offset, field in enumerate(row["fields"], 1):
                if (field.get("axis") or field_type(field.get("type", "")) not in {"integer", "number"}
                        or normalized(field["name"]) in IDENTIFIERS | TIME
                        or variable and variable != field["name"] and not (brief["mode"] == "native" and role == "target")):
                    continue
                fid = f"D{index + 1}.F{offset}"
                fields[fid] = dict(field, role=role)
        scopes[f"manual:{brief['mode']}"] = (list(fields), {})

    tasks = []
    for task_id, (ids, bound) in scopes.items():
        protocol = make_field_workflow_protocol(scan, {"fields": ids}, bound, fields, task_id=task_id)
        for source in protocol["sources"]:
            field = fields[source["field_id"]]
            for key in ("unit", "dimensions", "temporal_semantics", "standard_name"):
                if field.get(key):
                    source[key] = field[key]
        development = []
        for source in protocol["sources"]:
            fid = source["field_id"]
            source_id = fid.split(".", 1)[0]
            index = int(source_id[1:]) - 1
            if source.get("protected") or station_probe_deferred(scan, index, fields[fid]):
                continue
            development.append({**source, "id": fid})
        pair = dict(fields=ids, pair_details=development)
        attach_samples(scan, [pair])
        samples = {item["id"]: item for item in development}
        for source in protocol["sources"]:
            if evidence := samples.get(source["field_id"]):
                source.update(perturbed_samples=evidence["perturbed_samples"],
                              recommendation_sample_basis=evidence["recommendation_sample_basis"])
        tasks.append(dict(id=task_id, field_workflow_protocol=protocol))
    if tasks:
        brief["field_workflow_tasks"] = tasks
        if any(t["field_workflow_protocol"]["sources"] for t in tasks):
            brief["shared_algorithm_catalogue"] = shared_algorithm_catalogue()
    return brief


def explicit_entry(text, task):
    """A plain list is unambiguous only for a single numerical source."""
    import json
    import re
    if text.lstrip().startswith("{"):
        obj = json.loads(text)
        if not isinstance(obj, dict):
            raise ValueError("Expected a workflow graph")
        entry = obj if "graph" in obj else {"graph": obj}
    else:
        sources = task["field_workflow_protocol"]["sources"]
        if len(sources) != 1:
            raise ValueError("多输入任务请用 JSON 指定各节点的 parents 和具体输入字段 ID")
        parent = sources[0]["id"]
        nodes = []
        for algorithm in re.split(r"\s*(?:->|→|,|，)\s*", text.strip()):
            node = dict(id=f"step{len(nodes) + 1}", algorithm=algorithm, parents=[parent], parameters={})
            nodes.append(node)
            parent = node["id"]
        entry = dict(graph=dict(nodes=nodes, output=parent))
    return field_workflow_option(entry, task)


def decode(entries, tasks):
    if not isinstance(entries, list):
        raise ValueError("field_workflows must be an array")
    known = {task["id"]: task for task in tasks}
    rows, rejected = [], []
    for entry in entries:
        try:
            if not isinstance(entry, dict) or not isinstance(entry.get("task"), str) or entry["task"] not in known:
                raise ValueError("Unknown field workflow task")
            row = field_workflow_option(entry, known[entry["task"]])
            row["id"] = f"field_workflow_{len(rows) + 1}"
            rows.append(row)
        except (ValueError, KeyError, TypeError) as error:
            rejected.append(str(error))
    return dict(field_workflows=rows, field_workflow_rejections=rejected)
