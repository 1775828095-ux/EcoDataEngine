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
