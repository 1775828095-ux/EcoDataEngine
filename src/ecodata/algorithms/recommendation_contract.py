"""Transport-independent admission of registry parameters and first-round evidence."""
from math import ceil, isfinite


def parameter_value(name, value, domain):
    """Use the published domain, not membership in the *keys* of a JSON schema."""
    def accepts(v, schema):
        if isinstance(schema, (list, tuple)):
            return any(isinstance(v, bool) == isinstance(option, bool) and v == option for option in schema)
        if not isinstance(schema, dict):
            return False
        if 'enum' in schema and not accepts(v, schema['enum']):
            return False
        if 'anyOf' in schema:
            return any(accepts(v, option) for option in schema['anyOf'])
        if 'oneOf' in schema:
            return sum(accepts(v, option) for option in schema['oneOf']) == 1
        kind = schema.get('type')
        if kind in ('number', 'integer'):
            if type(v) not in ((int, float) if kind == 'number' else (int,)) or not isfinite(v):
                return False
            return (('minimum' not in schema or v >= schema['minimum'])
                    and ('maximum' not in schema or v <= schema['maximum'])
                    and ('exclusiveMinimum' not in schema or v > schema['exclusiveMinimum'])
                    and ('exclusiveMaximum' not in schema or v < schema['exclusiveMaximum']))
        if kind in ('string', 'unit', 'crs'):
            return isinstance(v, str) and len(v.strip()) >= schema.get('minLength', 1)
        if kind == 'boolean':
            return type(v) is bool
        if kind == 'array':
            return (isinstance(v, list) and len(v) >= schema.get('minItems', 0)
                    and len(v) <= schema.get('maxItems', len(v))
                    and ('items' not in schema or all(accepts(item, schema['items']) for item in v)))
        if kind == 'object':
            if not isinstance(v, dict) or not set(schema.get('required', ())) <= set(v):
                return False
            properties = schema.get('properties', {})
            if schema.get('additionalProperties') is False and set(v) - set(properties):
                return False
            return all(accepts(item, properties[key]) for key, item in v.items() if key in properties)
        if kind == 'any':
            return True
        return False

    if not accepts(value, domain):
        raise ValueError('Invalid parameter value: graph parameter outside registered domain: '+name)
    if name == 'target_time_frequency':
        from ecodata.temporal.semantic import normalize_frequency
        return normalize_frequency(value)
    return value


def review_manifest(ids, scope):
    algorithms = sorted(set(ids))
    return dict(algorithm_ids=algorithms, count=len(algorithms), scope=scope,
                minimum_review_count=ceil(.60 * len(algorithms)),
                required_fraction=.60,
                instruction='Review the listed IDs before the first proposal. Return algorithm_review groups '
                '{decision: shortlist|defer, ids: [IDs], reason: task-specific evidence}. '
                'Defer is not unavailability. A review is not a numerical trial.')


def review_receipt(manifest, groups):
    eligible = set(manifest['algorithm_ids'])
    recorded = {}
    valid_groups = []
    if isinstance(groups, list):
        for group in groups:
            if not isinstance(group, dict) or group.get('decision') not in ('shortlist','defer'):
                continue
            reason, ids = group.get('reason'), group.get('ids')
            if not isinstance(reason, str) or not reason.strip() or not isinstance(ids, list):
                continue
            known = sorted({i for i in ids if isinstance(i,str) and i in eligible and i not in recorded})
            if known:
                valid_groups.append(dict(ids=known, decision=group['decision'], reason=reason.strip()[:400]))
                recorded.update(dict.fromkeys(known,group['decision']))
    return dict(denominator=len(eligible), exposed=len(eligible), declared_reviewed=len(recorded),
                declared_ids=sorted(recorded), groups=valid_groups, minimum=manifest['minimum_review_count'],
                fraction=len(recorded)/len(eligible) if eligible else None,
                met=bool(eligible) and len(recorded) >= manifest['minimum_review_count'])
