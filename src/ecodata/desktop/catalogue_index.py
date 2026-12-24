"""Public catalogue index and one bounded lookup against the same snapshot."""
import hashlib
import json


def encode(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=str)


def indexed(payload):
    catalogue = payload.get("shared_algorithm_catalogue")
    if not catalogue or not all(isinstance(v, dict) and "input_ports" in v for v in catalogue.values()):
        return payload, ""
    snapshot = encode(catalogue)
    # Deduplicate exact contracts, not algorithms. Keep task gates and port order visible.
    definitions, refs, entries = {}, {}, {}

    def ref(value):
        key = encode(value)
        if key not in refs:
            name = "p" + str(len(refs))
            refs[key] = name
            definitions[name] = value
        return refs[key]

    for identifier, row in catalogue.items():
        item = {k: row[k] for k in ("name", "version", "executable", "candidate_role",
                "capabilities", "task_prerequisites", "physical_constraints", "preconditions",
                "requires_training", "requires_observations", "requires_weights", "requires_auxiliary")
                if k in row and (k == "executable" or row[k])}
        for key in ("input_ports", "output_port", "parent_bindings", "sample_requirements",
                    "input_contract", "output_contract"):
            if key in row and (row[key] or key == "input_ports"):
                item[key] = ref(row[key])
        entries[identifier] = item
    result = dict(payload, shared_algorithm_catalogue=entries, contract_definitions=definitions,
                  catalogue_sha256=hashlib.sha256(snapshot.encode()).hexdigest())
    if payload["stage"] == "bayesian_revision":
        # Stateless calls still need the current graph and evidence. Reference identical
        # history fields instead of sending the last graph and formal report twice.
        history = []
        for trial in payload.get("previous_development_trials", ()):
            delta = dict(trial)
            for field, current in (("configuration", "previous_configuration"), ("formal_review", "bias_evidence")):
                if field in delta and delta[field] == payload.get(current):
                    delta[field] = {"same_as": current}
            history.append(delta)
        if history:
            result["previous_development_trials"] = history
    return result, snapshot


def compact_evidence(task):
    """Group identical port checks and reference repeated evidence within one task."""
    changed = False
    protocol = task.get("graph_protocol") or {}
    audit = protocol.get("registry_port_audit")
    if audit and all(isinstance(row, dict) and "id" in row and "ids" not in row for row in audit):
        groups = []
        previous = None
        for row in audit:
            check = {k: v for k, v in row.items() if k != "id"}
            text = encode(check)
            if text != previous:
                groups.append(dict(check, ids=[]))
                previous = text
            groups[-1]["ids"].append(row["id"])
        if len(groups) < len(audit):
            protocol["registry_port_audit"] = groups
            changed = True
    seen = {}
    for index, trial in enumerate(task.get("development_trials") or ()):
        if isinstance(trial, dict) and trial.get("blocked_comparison"):
            key = encode(trial["blocked_comparison"])
            first = seen.setdefault(key, index)
            if index != first and len(key) > 256:
                trial["blocked_comparison"] = {"same_as": f"development_trials[{first}].blocked_comparison"}
                changed = True
    return changed


def compact_request(body):
    """Only compress the already bounded public request. Never change the local plan."""
    envelope = json.loads(body)
    system, user = envelope["messages"]
    payload = json.loads(user["content"])
    field = "algorithms" if payload["stage"] == "registered_graph" else "shared_algorithm_catalogue"
    catalogue = payload.get(field)
    if not isinstance(catalogue, dict) or not catalogue or not all(isinstance(r, dict) for r in catalogue.values()):
        return body

    if "contract_definitions" not in payload:
        # Full-catalogue stages must retain every field and never require an extra call.
        occurrences, definitions = {}, {}
        for row in catalogue.values():
            for key in ("input_ports", "output_port", "parent_bindings", "sample_requirements",
                        "input_contract", "output_contract", "parameter_json_schema"):
                value = row.get(key)
                if not isinstance(value, (list, dict)):
                    continue
                text = encode(value)
                if len(text) > 64:
                    occurrences.setdefault(text, []).append((row, key))
        for fields in occurrences.values():
            if len(fields) < 2:
                continue
            name = "p" + str(len(definitions))
            row, key = fields[0]
            definitions[name] = row[key]
            for row, key in fields:
                row[key] = {"$ref": name}
        if definitions:
            payload["contract_definitions"] = definitions
            system["content"] += " 目录中含 $ref 的字段完整值见 contract_definitions 同名项，使用前请还原。"

    if payload["stage"] in {"station_proposal", "recommendation", "bayesian_revision"}:
        changed = compact_evidence(payload)
        for task in payload.get("tasks", ()):
            changed |= compact_evidence(task)
        if changed:
            system["content"] += " registry_port_audit 中同一项检查适用于其 ids 中每个算法。development_trials 的引用下标在本任务内从 0 开始。"

    # A task change need not invalidate the common catalogue prefix.
    prefix = {key: payload.pop(key) for key in (field, "contract_definitions", "catalogue_sha256") if key in payload}
    user["content"] = encode({**prefix, **payload})
    compact = encode(envelope).encode()
    return compact if len(compact) <= len(body) else body


def expand(body, snapshot, ids):
    envelope = json.loads(body)
    system, user = envelope["messages"]
    payload = json.loads(user["content"])
    if not snapshot or hashlib.sha256(snapshot.encode()).hexdigest() != payload.get("catalogue_sha256"):
        raise ValueError("算法目录快照不一致或已完成补查")
    catalogue = json.loads(snapshot)
    if not isinstance(ids, list) or not ids or any(not isinstance(k, str) or k not in catalogue for k in ids):
        raise ValueError("算法补查只能使用当前目录中的算法 ID")
    for key in set(ids):
        payload["shared_algorithm_catalogue"][key] = catalogue[key]
    user["content"] = encode(payload)
    system["content"] += " 已将所查 ID 的条目展开为完整契约。保留全部候选范围，本轮按原任务格式作答，不再请求算法详情。"
    return encode(envelope).encode()
