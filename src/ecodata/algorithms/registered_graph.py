"""Shared Registry discovery and admission of externally proposed field DAGs.

Discovery is exhaustive; compatibility on roots is evidence, not a claim that an
algorithm will remain incompatible after a legal upstream transformation.
"""
from dataclasses import replace
from itertools import islice, permutations
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
from pathlib import Path
import hashlib
import json
from .recommendation_contract import parameter_value, review_manifest, review_receipt

VERSION = 'registered_graph_v1'
_recommendation_session=ContextVar('ecodata_prepared_recommendation',default=None)


@contextmanager
def recommendation_session(provider,*,variables=None):
    """Request-local transport, inherited by legacy adapters calling public search."""
    token=_recommendation_session.set(dict(provider=provider,cache={},variables=set(variables) if variables else None))
    try:yield
    finally:_recommendation_session.reset(token)


def group_provider(variable):
    """Reuse only a transport explicitly authorized for this quantity and phase."""
    session = _recommendation_session.get()
    if not session or (session["variables"] is not None and variable not in session["variables"]):
        return None
    provider = session["provider"]
    return provider if getattr(provider,"supports_group_graphs",False) is True else None


def has_recommender():
    return _recommendation_session.get() is not None


def _review_space(payload, components=None):
    if components is not None:
        ids = [k for k,v in components.items() if v.get('first_round_eligible',True)]
        scope = ('Task-native operations with required resources and plugins whose retained parent '
                 'compatibility passed when the adapter provides this check. Actual numerical '
                 'coverage and accuracy are not proven. Conditional ports are still shown for composition. '
                 'Named ports take precedence '
                 'over generic root discovery, which tests unadapted Registry roots only.')
    else:
        ids = [identifier for identifier, row in payload['algorithms'].items()
               if row['executable'] and row['candidate_role'] == 'processing']
        scope = ('Executable processing registrations available for review. Compatibility depends on the '
                 'actual task inputs and each operation in the proposed graph.')
    manifest = review_manifest(ids,scope)
    if components is not None:
        manifest['conditional_port_ids'] = sorted(set(components)-set(ids))
        manifest['exposed_port_count'] = len(components)
    return manifest


def apply_prepared_recommendation(registry,context,request,folder,*,components=None,resources=(),trial=None,on_wait=None,initial_failure=None):
    """The single late-binding consumer, after preparation and label isolation.

    Adapters declare ports. They do not choose algorithms, weights or search
    loops. Failure to obtain a valid proposal retains the lawful open search.
    """
    session=_recommendation_session.get()
    if session is None or (request.get('recommendations_frozen') is True and request.get('recommended_graphs')):
        return request,0.
    if session['variables'] is not None and context.variable not in session['variables']:return request,0.
    from ecodata.algorithms.numerical_search import save
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    started=perf_counter();payload=proposal_request(registry,context,request,include_root_probe=False)
    if components is not None:
        for identifier, contract in components.items():
            payload["algorithms"].setdefault(identifier, dict(contract, id=identifier))
        payload['resources']['named_ports']=list(resources)
        payload['graph_schema']['parents']='source:N, declared named resource, or preceding node'
        payload['binding_scope']='Native task ports are execution hints. Other Registry algorithms may be proposed and checked locally.'
    if request.get("wrf_gap_protocol"):
        payload["wrf_gap_protocol"] = request["wrf_gap_protocol"]
    manifest = payload['first_round_catalogue'] = _review_space(payload, components)
    save(folder/'prepared_recommendation_request.json',payload)
    key=hashlib.sha256(json.dumps(payload,sort_keys=True,default=str).encode()).hexdigest()
    result=dict(request,initial_algorithms=[],recommended_recipes=[],recommended_graphs=[])
    receipt=dict(protocol='prepared-registry-recommendation-v2',request_sha256=key,attempts=[],
                 cache_hit=not initial_failure and key in session['cache'])
    if trial is not None:
        attempts = receipt["attempts"]
        seen = set()
        if initial_failure:
            try:
                seen.add(graph_signature(initial_failure["graph"]))
            except (KeyError, TypeError):
                pass  # A malformed first proposal can still be repaired.
            message = dict(payload, previous_feedback=initial_failure, remaining_proposals=4)
        else:
            message = payload
        for index in range(1, 5):
            try:
                if index == 1 and receipt["cache_hit"]:
                    proposed = session["cache"][key]
                else:
                    sent = perf_counter()
                    try:
                        proposed = session["provider"](message)
                    finally:
                        if on_wait is not None:
                            on_wait(perf_counter() - sent)
                save(folder/f"prepared_recommendation_response_{index}.json", proposed)
            except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
                attempts.append(dict(status="PROVIDER_FAILED", reason=str(exc)))
                break
            if isinstance(proposed, dict) and proposed.get("action") == "stop":
                attempts.append(dict(status="MODEL_STOPPED", reason=str(proposed.get("reason", ""))[:800]))
                break
            proposal = dict(id=f"prepared-ds-graph-{index}", scope=dict(variable=context.variable))
            try:
                if not isinstance(proposed, dict):
                    raise ValueError("Recommendation must be a JSON object")
                graph = validate(proposed.get("graph"), registry, len(context.sources),
                                 components=components, resources=resources, for_recommendation=True)
                proposal.update(graph=graph, reason=str(proposed.get("reason", ""))[:1200])
                signature = graph_signature(graph)
                if signature in seen:
                    raise ValueError("Graph was already tried; change the algorithm, binding or parameters")
                seen.add(signature)
                receipt["status"] = "SEARCH_PROPOSAL"  # Structural admission only; trial status is tracked separately.
                outcome = trial(proposal)
            except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
                outcome = dict(status="REJECTED", error=str(exc), failure=failure_feedback(exc))
            attempt = dict(outcome, graph=proposal.get("graph"))
            if index == 1 and isinstance(proposed, dict):
                attempt['catalogue_review'] = review_receipt(manifest, proposed.get('algorithm_review'))
            attempts.append(attempt)
            if outcome["status"] == "PASS":
                session["cache"][key] = proposed
                result["recommended_graphs"] = [proposal]
                receipt.update(status="SEARCH_PROPOSAL", numerically_verified=True)
                break
            if outcome["status"] == "BUDGET_STOP":
                break
            message = dict(payload, previous_feedback=attempt, previous_trials=list(attempts),
                           remaining_proposals=4-index)
        receipt.setdefault("status", "RECOMMENDATION_FAILED_OPEN_SEARCH_CONTINUES")
        receipt.setdefault("numerically_verified", False)
        receipt["trial_status"] = "PASS" if receipt["numerically_verified"] else "NO_VERIFIED_PATH"
        seconds = perf_counter() - started
        receipt["seconds"] = seconds
        save(folder/"prepared_recommendation.json", receipt)
        return result, seconds

    try:
        if receipt['cache_hit']:
            proposed=session['cache'][key]
            graph=validate(proposed.get('graph'),registry,len(context.sources),components=components,resources=resources, for_recommendation=True)
        else:
            for attempt in range(2):
                proposed=session['provider'](payload)
                save(folder/f'prepared_recommendation_response_{attempt+1}.json',proposed)
                try:
                    graph=validate(proposed.get('graph'),registry,len(context.sources),components=components,resources=resources, for_recommendation=True)
                    review = review_receipt(manifest, proposed.get('algorithm_review'))
                    if (not attempt and manifest['count'] and getattr(session['provider'],'requires_catalogue_review',False)
                            and not review['met']):
                        # The format repair cannot erase a useful structure or change the evaluation budget.
                        receipt['first_response_review'] = review
                        try:
                            correction = session['provider'](dict(payload, accepted_graph=graph,
                                catalogue_review_reminder=manifest['instruction']))
                            save(folder/'prepared_recommendation_review_response.json',correction)
                            repaired = review_receipt(manifest, correction.get('algorithm_review') if isinstance(correction,dict) else None)
                            if repaired['declared_reviewed'] > review['declared_reviewed']:
                                proposed = dict(proposed,algorithm_review=correction['algorithm_review'])
                                review = repaired
                        except (ValueError,KeyError,TypeError,OSError,RuntimeError) as exc:
                            receipt['review_repair_error'] = str(exc)[:400]
                    receipt['attempts'].append(dict(status='STRUCTURE_ADMITTED', catalogue_review=review))
                    session['cache'][key]=proposed
                    break
                except (ValueError,KeyError,TypeError) as exc:
                    receipt['attempts'].append(dict(status='REJECTED',reason=str(exc)))
                    if attempt:raise
                    payload=dict(payload,previous_proposal=proposed,contract_failure=str(exc))
        receipt['catalogue_review'] = review_receipt(manifest, proposed.get('algorithm_review'))
        result['recommended_graphs']=[dict(id='prepared-ds-graph',graph=graph,scope=dict(variable=context.variable),reason=str(proposed.get('reason','')))]
        receipt.update(status='SEARCH_PROPOSAL',numerically_verified=False)
    except (ValueError,KeyError,TypeError,OSError,TimeoutError,RuntimeError) as exc:
        receipt.update(status='RECOMMENDATION_FAILED_OPEN_SEARCH_CONTINUES',reason=str(exc))
    seconds=perf_counter()-started
    receipt['seconds']=seconds
    save(folder/'prepared_recommendation.json',receipt)
    return result,seconds


def failure_feedback(error):
    """Send bounded diagnostics without artifacts, sample values or full traces."""
    details = getattr(error, "details", None) or {}
    report = getattr(error, "report", None) or {}
    attempts = details.get("connection_attempts") or report.get("connection_attempts") or []
    last = attempts[-1] if attempts else {}
    trace = getattr(error, "trace", ())
    failed = next((row for row in reversed(trace) if row.get("status") == "FAIL"), {})
    result = dict(reason=str(error)[:800], category=last.get("failure_kind", details.get("kind", "execution")),
                  step=last.get("node") or details.get("step") or failed.get("node"),
                  algorithm=last.get("algorithm") or details.get("algorithm") or failed.get("operation"))
    if last.get("planning_status"):
        result["planning_status"] = last["planning_status"]
    for name in ("requirements", "actual_inputs", "expected_inputs", "skip_reason", "retained_input", "no_operation"):
        if name in details:
            result[name] = details[name]
    return result


def named_products(graph, registry):
    """Published product names for operators that create a different physical field."""
    return {node["id"]: name for node in graph["nodes"]
            if isinstance(name := registry.get(node["algorithm"]).spec.output_contract.get("variable"), str)}


def graph_signature(graph):
    """Ignore model-chosen node IDs and equivalent explicit defaults."""
    identities = {}
    defaults = {'spatial.idw': {'power': 2}, 'spatial.residual_idw': {'power': 2},
                'spatial.blend': {'weight': .5}}
    for node in graph['nodes']:
        operation = node['algorithm']
        params = {**defaults.get(operation, {}), **node['parameters']}
        parents = [identities.get(parent, parent) for parent in node['parents']]
        payload = (operation, parents, {name: float(value) if type(value) in (int,float) else value
                                        for name, value in params.items()})
        identities[node['id']] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    output = graph['output']
    return identities.get(output, output)


def run_evidence_agent(registry, context, request, folder, *, evidence, trial, baseline, components, resources, on_wait,
                       public_operations=None):
    """Run only while development data are available. The caller owns final assessment."""
    from ecodata.algorithms.numerical_search import save
    from ecodata.algorithms.fusion_agent_evidence import CHECK_LIMIT

    session = _recommendation_session.get()
    if session is None or (session['variables'] is not None and context.variable not in session['variables']):
        return None
    started = perf_counter()
    payload = proposal_request(registry, context, request, include_root_probe=False)
    if public_operations is None:
        for identifier, contract in (components or {}).items():
            payload["algorithms"].setdefault(identifier, dict(contract, id=identifier))
    else:
        payload["algorithms"].update(public_operations)
    budget = dict(model_calls=5, checks=CHECK_LIMIT, trials=4)
    payload.update(agent_mode='development_evidence_v1',
                   evidence_tools=evidence.spec(), retained_samples=evidence.sample(), development_baseline=baseline,
                   development_input_summary=evidence.inventory(), budget=budget)
    payload['target'].pop('paired_positions', None)
    payload['resources']['named_ports'] = list(resources)
    manifest = payload['first_round_catalogue'] = _review_space(payload, components)
    first_review = accepted_review = None
    review_reminder = None
    checks, trials, events = [], [], []
    previous_feedback = None
    seen = {}
    provider_seconds = 0.
    stop_reason = 'CALL_BUDGET_EXHAUSTED'
    for turn in range(1, budget['model_calls'] + 1):
        message = dict(payload, turn=turn, **({'catalogue_review_reminder':review_reminder} if review_reminder else {}), evidence_results=list(checks), development_trials=list(trials),
                       previous_feedback=previous_feedback,
                       remaining_budget=dict(model_calls_after_this=budget['model_calls']-turn,
                                             checks=budget['checks']-len(checks), trials=budget['trials']-len(trials)))
        digest = hashlib.sha256(json.dumps(message, sort_keys=True, default=str).encode()).hexdigest()
        record = dict(turn=turn, request_sha256=digest)
        events.append(record)
        try:
            sent = perf_counter()
            try:
                response = session['provider'](message)
            finally:
                elapsed = perf_counter() - sent
                provider_seconds += elapsed
                on_wait(elapsed)
            if not isinstance(response, dict):
                raise ValueError('Recommendation must be a JSON object')
            action = response.get('action') or ('propose' if 'graph' in response else None)
            record.update(action=action, reason=str(response.get('reason', ''))[:1200],
                          api_receipts=response.get('api_receipts', []))
            if accepted_review is None:
                review = review_receipt(manifest, response.get('algorithm_review'))
                if first_review is None:
                    first_review = review
                record['catalogue_review'] = review
                if review['met']:
                    accepted_review = review
                    review_reminder = None
                elif (manifest['count'] and getattr(session['provider'], 'requires_catalogue_review', False)
                      and review_reminder is None):
                    review_reminder = dict(status='CATALOGUE_REVIEW_INCOMPLETE', reviewed=review['declared_reviewed'],
                                           minimum=review['minimum'], instruction=manifest['instruction'])
                    record['review_feedback'] = review_reminder
                    # Preserve and score valid proposals. If the provider stopped immediately,
                    # ask for the missing evidence once within the existing call budget.
                    if action == 'stop' and turn < budget['model_calls']:
                        continue
            if action == 'stop':
                stop_reason = 'MODEL_STOPPED'
                break
            if action == 'inspect':
                requests = response.get('checks')
                if not isinstance(requests, list) or not requests:
                    raise ValueError('inspect requires a nonempty checks list')
                inspected = evidence.inspect(requests)
                checks = inspected['results']
                previous_feedback = dict(status='CHECKS_PROCESSED', checks=inspected['feedback'],
                                         remaining_checks=inspected['remaining_checks'])
                record['feedback'] = previous_feedback
                continue
            if action != 'propose':
                raise ValueError('Unknown recommendation action')
            if len(trials) >= budget['trials']:
                stop_reason = 'TRIAL_BUDGET_EXHAUSTED'
                break
            proposal = dict(id=f'prepared-ds-graph-{turn}', graph=response.get('graph'),
                            scope=dict(variable=context.variable), reason=record['reason'])
            record['proposed_graph'] = proposal['graph']
            try:
                graph = validate(proposal['graph'], registry, len(context.sources),
                                 components=components, resources=resources, for_recommendation=True)
                proposal['graph'] = graph
                signature = graph_signature(graph)
                if signature in seen:
                    previous_feedback = dict(status='DUPLICATE_GRAPH', original_trial=seen[signature],
                        instruction='Use the existing score; propose a materially different graph or stop.')
                    record['feedback'] = previous_feedback
                    if 'action' not in response:
                        stop_reason = 'LEGACY_SINGLE_GRAPH'
                        break
                    continue
                outcome = trial(proposal)
                seen[signature] = proposal['id']
            except (ValueError, KeyError, TypeError) as exc:
                outcome = dict(status='REJECTED', error=str(exc), failure=failure_feedback(exc))
            trials.append(dict(id=proposal['id'], graph=proposal['graph'], **outcome))
            record['trial'] = trials[-1]
            previous_feedback = dict(status=outcome['status'], trial_id=proposal['id'])
            if outcome.get('bound_algorithms'):
                previous_feedback['bound_algorithms'] = outcome['bound_algorithms']
            if outcome.get('error'):
                previous_feedback['reason'] = str(outcome['error'])[:800]
            if outcome.get('failure'):
                previous_feedback['failure'] = outcome['failure']
            if outcome['status'] == 'BUDGET_STOP':
                stop_reason = 'TRIAL_BUDGET_EXHAUSTED'
                break
            if 'action' not in response and outcome['status'] == 'PASS':
                stop_reason = 'LEGACY_SINGLE_GRAPH'
                break
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
            record['error'] = str(exc)
            previous_feedback = dict(status='REQUEST_FAILED', reason=str(exc)[:400])
            if isinstance(exc, OSError):
                stop_reason = 'PROVIDER_UNAVAILABLE'
                break
    receipt = dict(protocol='development-evidence-v1', status='SEARCH_PROPOSAL' if any(
        row['status'] == 'PASS' for row in trials) else 'RECOMMENDATION_FAILED_OPEN_SEARCH_CONTINUES',
        task=payload['task'], variable=context.variable, sample_count=len(payload['retained_samples']),
        baseline=baseline, available_tools=evidence.spec(), evidence_results=checks, attempts=events,
        catalogue_coverage=dict(denominator_scope=manifest['scope'], exposed_ids=manifest['algorithm_ids'],
                                first_response=first_review, admitted_review=accepted_review,
                                proposed_ids=sorted({n['algorithm'] for t in trials if isinstance(t.get('graph'), dict)
                                                     and isinstance(t['graph'].get('nodes'), list)
                                                     for n in t['graph']['nodes'] if isinstance(n, dict) and isinstance(n.get('algorithm'), str)}),
                                passing_trial_ids=[t['id'] for t in trials if t['status']=='PASS']),
        development_trials=trials, stop_reason=stop_reason, final_holdout_sent=False, provider_seconds=provider_seconds,
        seconds=perf_counter()-started)
    save(Path(folder)/'prepared_recommendation_request.json', payload)
    save(Path(folder)/'prepared_recommendation.json', receipt)
    return receipt


def binding_contract(input_contract, ports):
    """Describe the same parent count the runner accepts, even for variadic operators."""
    arity = input_contract.get('source_arity')
    minimum = arity if arity is not None else input_contract.get('min_sources', 1)
    maximum = arity if arity is not None else input_contract.get('max_sources')
    names = list(ports)
    return dict(minimum=minimum, maximum=maximum, port_order=names,
                named_bindings=minimum == maximum == len(names))


def catalogue(registry):
    from .port_contracts import contract_for_spec
    from .station_partition import sample_requirements

    entries = {}
    for s in registry.specs():
        plugin = registry.get(s.id)
        contract = contract_for_spec(s, plugin)
        row = s.as_dict()
        ic = dict(row.get('input_contract') or {})
        if contract.parameter_domains:
            ic['parameter_domains'] = dict(contract.parameter_domains)
        row['input_contract'] = ic
        row.update(
            executable=contract.executable,
            readiness=dict(
                registered=True, implementation=getattr(plugin, "implements_execution", True),
                declared_status=s.status, admission="CHECK_TASK_INPUTS" if contract.executable else "BLOCKED",
                requires_weights=s.requires_weights, requires_training=s.requires_training,
                evidence=s.notes or None, execution_verified=False),
            input_ports={k: v.model_dump() for k, v in contract.input_ports.items()},
            parent_bindings=binding_contract(ic, contract.input_ports),
            sample_requirements=sample_requirements(s),
            output_port=contract.output_port.model_dump(),
            parameter_json_schema=contract.parameter_json_schema,
            execution='compatibility_then_actual_parent_execution',
            candidate_role=('automatic_quality_gate' if s.category=='validation' else
                            'feature_product' if s.output_contract.get('kind') in {'feature_stack','embedding'} else 'processing'),
        )
        entries[s.id] = row
    return entries


def _context_obs_unit(context) -> str | None:
    obs = getattr(context, "observations", None)
    if obs is not None and "unit" in obs and not obs["unit"].dropna().empty:
        units = obs["unit"].dropna().astype(str).unique()
        if len(units) == 1:
            return str(units[0])
    return None


def discover(registry, context, *, max_bindings=None):
    """Inspect every registration without executing kernels or seeing labels.

    Parent trials are bounded per algorithm, not by a global first-N cutoff.
    UNKNOWN means unproven applicability, never an executable acceptance.
    """
    from .port_contracts import PortState, _grids_misaligned, _units_convertible, contract_for_spec, port_compatible, suggest_bridge_sequence
    import numpy as np

    # Keep the declared role for compatibility checks; withhold reference values.
    from .task_resources import DERIVABLE, present, resolve_context_resources

    context = resolve_context_resources(replace(context, validation_reference=None), DERIVABLE | {"auxiliaries"})
    src_states = PortState.from_context(context) if context.sources else []
    binding_limit = max_bindings if max_bindings is not None else min(2048, max(32, len(src_states) * 12))
    if type(binding_limit) is not int or binding_limit < 1:
        raise ValueError('Input binding budget must be a positive integer')
    source_order = tuple(sorted(range(len(src_states)), key=lambda i:
                                context.variable not in context.sources[i].dataset))
    any_truncated = False
    obs_unit = _context_obs_unit(context)
    target_unit = context.model_constraints.get('unit') or obs_unit or (src_states[0].unit if src_states else None)
    target_crs = src_states[0].crs if src_states else None
    rng = np.random.default_rng(0)
    rows = []
    for spec in registry.specs():
        plugin = registry.get(spec.id)
        contract = contract_for_spec(spec, plugin)
        row = dict(id=spec.id, status=spec.status, executable=contract.executable, trials=[], truncated=False,
                   root_eligible=False, candidate_status='CONDITIONAL',
                   reference_used=False)
        if not contract.executable or spec.category == 'validation':
            row.update(candidate_status='EXCLUDED', reason=spec.notes or spec.status)
            rows.append(row)
            continue
        missing = [name for name in spec.input_contract.get('requires_resources', ()) if not present(context,name)]
        if missing:
            details = context.parameters.get('resource_preparation', {})
            blocked = [details[name]['reason'] for name in missing if details.get(name,{}).get('status')=='BLOCKED']
            reason = 'Missing required resource edges: '+', '.join(missing)
            if blocked:reason += '. ' + '; '.join(blocked)
            row.update(reason=reason, missing_resources=missing)
            rows.append(row)
            continue
        arity = spec.input_contract.get('source_arity')
        maximum = min(len(context.sources), spec.input_contract.get('max_sources') or len(context.sources))
        counts = [arity] if arity is not None else range(spec.input_contract.get('min_sources',1), maximum + 1)
        for count in counts:
            if not isinstance(count, int) or count < 1 or count > len(context.sources):
                continue
            for parents in permutations(source_order, count):
                if len(row['trials']) >= binding_limit:
                    row['truncated'] = any_truncated = True
                    break
                local = replace(context, sources=tuple(context.sources[i] for i in parents))
                try:
                    check = plugin.compatibility(local)
                    trial = dict(parents=list(parents))
                    missing_parameters = set(contract.requires_parameters) - local.parameters.keys()
                    if not check.eligible and missing_parameters and hasattr(plugin, 'parameter_proposals'):
                        for proposal in islice(plugin.parameter_proposals(local, rng), min(32, binding_limit)):
                            if not missing_parameters <= proposal.keys():
                                continue
                            inferred = {name: proposal[name] for name in missing_parameters}
                            candidate = replace(local, parameters={**local.parameters, **inferred})
                            proposed_check = plugin.compatibility(candidate)
                            if proposed_check.eligible:
                                check = proposed_check
                                trial['parameters'] = inferred
                                break
                    row['trials'].append(dict(trial, eligible=check.eligible,
                                              reasons=list(check.reasons), warnings=list(check.warnings)))
                    row['root_eligible'] |= check.eligible
                except (ValueError, LookupError, TypeError, AttributeError, ArithmeticError, ImportError, OSError, RuntimeError) as exc:
                    row['trials'].append(dict(parents=list(parents), eligible=None, reason=str(exc),
                                              failure_type=type(exc).__name__, stage='compatibility'))
            if row['truncated']:
                break

        bridges = []
        if src_states:
            ports = list(contract.input_ports.values())
            ref_st = src_states[0]
            for idx, st in enumerate(src_states):
                p_spec = ports[min(idx, len(ports) - 1)]
                ok, _ = port_compatible(st, p_spec)
                need_unit = bool(
                    target_unit and st.unit and st.unit != target_unit
                    and _units_convertible(st.unit, target_unit)
                    and spec.id not in {"units.harmonize", "scale.semantic_stack"}
                )
                need_align = bool(
                    idx > 0 and len(ports) >= 2
                    and _grids_misaligned(st, ref_st)
                    and spec.id not in {"bridge.reproject_crs", "scale.semantic_stack"}
                )
                if not ok or need_unit or need_align or (not row['root_eligible'] and idx > 0 and st.crs and target_crs and st.crs != target_crs):
                    bridges.extend(suggest_bridge_sequence(
                        st, p_spec,
                        target_unit=target_unit,
                        target_crs=target_crs,
                        ref_state=ref_st if idx > 0 else None,
                        ref_parent="source:0" if idx > 0 else None,
                        obs_unit=obs_unit,
                    ))
        dedup = []
        seen_b = set()
        for b in bridges:
            key = (b['algorithm'], str(sorted((b.get('parameters') or {}).items())))
            if key not in seen_b:
                seen_b.add(key)
                dedup.append(b)
        if row['root_eligible']:
            row['candidate_status'] = 'ROOT_APPLICABLE'
            row['reason'] = 'Actual root compatibility passed; numerical and final gates still required'
        elif dedup:
            row['candidate_status'] = 'COMPOSABLE_VIA_BRIDGE'
            row['bridge_verified'] = False
            row['suggested_bridges'] = dedup
            row['reason'] = 'Possible bridges require actual parent and output validation: ' + ', '.join(b['algorithm'] for b in dedup)
        else:
            row['candidate_status'] = 'CONDITIONAL'
            row['reason'] = 'No proved root binding; upstream products/parameters/resources may be needed'
        if row['truncated'] and not row['root_eligible']:
            row['reason'] += '; input binding budget exhausted'
        rows.append(row)
    return dict(version=VERSION, algorithms=rows, inspected=len(rows),
                complete_registry_scan=True, complete_parent_space=not any_truncated,
                binding_limit_per_algorithm=binding_limit, reference_used=False,
                extension_failures=list(registry.extension_failures))


def suggest_bridges(graph, registry, context, *, components=None, resources=()):
    """Inspect a candidate DAG and return PortState propagation diagnostics and suggested bridges."""
    from .port_contracts import PortState, propagate_graph_states

    validated = validate(graph, registry, len(context.sources), components=components, resources=resources)
    _, diagnostics = propagate_graph_states(
        validated, registry, source_states=PortState.from_context(context), resources=tuple(resources), components=components,
        target_unit=context.model_constraints.get("unit"), obs_unit=_context_obs_unit(context),
    )
    return diagnostics


def resolve_bridges(graph, registry, context, *, components=None, resources=()):
    """Automatically insert required morphology/unit/CRS/grid-alignment bridge nodes into a DAG when needed."""
    from .port_contracts import PortState, propagate_graph_states

    validated = validate(graph, registry, len(context.sources), components=components, resources=resources)
    states, diagnostics = propagate_graph_states(
        validated, registry, source_states=PortState.from_context(context), resources=tuple(resources), components=components,
        target_unit=context.model_constraints.get("unit"), obs_unit=_context_obs_unit(context),
    )
    if not diagnostics:
        return validated
    by_pair = {}
    literal_sources = {f'source:{i}' for i in range(len(context.sources))}
    for diagnostic in diagnostics:
        parent = diagnostic['parent']
        if parent not in literal_sources:
            continue  # Derived fields are adapted by the runtime from their actual output.
        state = states.get(parent)
        steps = []
        for step in diagnostic.get('suggested_bridges', ()):
            bridge = step['algorithm']
            if bridge in {'bridge.reproject_crs', 'bridge.points_to_grid'} and state is not None and (
                    state.spatial_semantics == 'cell_total' or state.semantic_type in {'cell_total', 'integer_count'}):
                continue
            if bridge == 'bridge.points_to_grid' and not (
                    (context.target_lat is not None and context.target_lon is not None) or step.get('parents_extra')):
                continue
            if bridge == 'bridge.grid_to_points' and not (
                    (context.observations is not None and context.parameters.get('observation_crs')) or
                    all(context.parameters.get(key) is not None for key in ('points_lat','points_lon')) or
                    step.get('parents_extra')):
                continue
            steps.append(step)
        if steps:
            by_pair[(diagnostic['node'], parent)] = steps
    preview = plan_port_adapters(validated, by_pair)
    return validate(preview, registry, len(context.sources), components=components, resources=resources, max_nodes=16)


def plan_port_adapters(graph, by_pair):
    """Compile port diagnostics for APE and retain the references on each input."""
    from .ape_planner import plan_operations
    from .graph_bridges import materialize_parent_bridges

    if not by_pair:
        return graph
    used = {n["id"] for n in graph["nodes"]}
    nodes = []
    for node in graph["nodes"]:
        ports = node["parents"]
        options = {}
        for position, parent in enumerate(ports):
            for step in by_pair.get((node["id"], parent), ()):
                # The execution materializer accepts references relative to this consumer.
                references = [f"source:{ports.index(ref)}" for ref in step.get("parents_extra", ())]
                atom = dict(step, parents_extra=references) if references else step
                options.setdefault(position, []).append(atom)
        routes = plan_operations(options, {}) if options else ()
        nodes.extend(materialize_parent_bridges(node, routes[0], used) if routes else [node])
    return dict(nodes=nodes, output=graph["output"])


def validate(graph, registry, source_count, *, components=None, resources=(), source_states=None, strict_ports=False, max_nodes=8, for_recommendation=False):
    """Validate a small explicit DAG, including every node's real source parents.

    Sources use source:0, source:1, ... within the prepared public request. No
    file names, Python expressions, arbitrary resources or evaluation handles.
    """
    from .port_contracts import contract_for_spec, is_executable_plugin, propagate_graph_states

    if not isinstance(graph, dict) or set(graph) != {'nodes', 'output'}:
        raise ValueError('Graph requires nodes and output only')
    nodes = graph['nodes']
    if not isinstance(nodes, list) or not 0 <= len(nodes) <= max_nodes:
        raise ValueError('Recommended graph requires 0..8 algorithm nodes')
    known = {f'source:{i}' for i in range(source_count)} | set(resources)
    normalized = []
    for node in nodes:
        if not isinstance(node, dict) or set(node) - {'id', 'algorithm', 'parents', 'parameters'}:
            raise ValueError('Unknown graph node fields')
        identifier = node.get('id')
        if not isinstance(identifier, str) or not identifier or identifier in known:
            raise ValueError('Duplicate, absent or reserved node identity')
        from types import SimpleNamespace
        from .contracts import accepts_source_count

        algorithm = node.get('algorithm')
        if not isinstance(algorithm, str) or not algorithm:
            raise ValueError(f'Node {identifier} requires a registered algorithm ID')
        address = f'{identifier} ({algorithm})'
        parents = node.get('parents')
        if not isinstance(parents, (dict, list)):
            raise ValueError(f'Node {address}: use a parent list or named port bindings')
        native = (components or {}).get(algorithm)
        plugin = None
        native_ports = (native or {}).get('input_ports') or (native or {}).get('ports') or {}
        if for_recommendation and native is not None and (
                not accepts_source_count(native, len(parents))
                or isinstance(parents, dict) and set(parents) != set(native_ports)):
            try:
                plugin = registry.get(algorithm)
            except KeyError:
                pass
            else:
                native = None  # The registered operator can support more bindings than its native task shortcut.
        if native is not None:
            spec = SimpleNamespace(id=algorithm, status='available', category='task_component', input_contract=native)
            contract_domains = dict(native.get("parameter_domains", {}))
            ports = native_ports
        else:
            plugin = plugin or registry.get(algorithm)
            spec = plugin.spec
            if spec.category == 'validation' or (not for_recommendation and not is_executable_plugin(spec, plugin)):
                raise ValueError('Algorithm unavailable for processing: '+spec.id)
            contract = contract_for_spec(spec, plugin)
            contract_domains = dict(contract.parameter_domains)
            ports = contract.input_ports
        binding = binding_contract(spec.input_contract, ports)
        minimum, maximum = binding['minimum'], binding['maximum']
        ordered_ports = binding['port_order']
        if isinstance(parents, dict):
            if not binding['named_bindings']:
                raise ValueError(f'Node {address}: use an ordered parent list for this input contract')
            missing = [port for port in ordered_ports if port not in parents]
            extra = [str(port) for port in parents if port not in ports]
            if missing or extra:
                raise ValueError(f'Node {address}: missing input ports {missing}; unexpected input ports {extra}; '
                                 f'expected ports in order {ordered_ports}')
            parents = [parents[port] for port in ordered_ports]
        for index, parent in enumerate(parents):
            port = ordered_ports[index] if index < len(ordered_ports) else str(index + 1)
            if not isinstance(parent, str) or parent not in known:
                raise ValueError(f'Explicit topological parent binding required at node {address}, input {port}: '
                                 f'unknown or forward parent {parent!r}; '
                                 f'available parent IDs: {sorted(known)}')
        if len(set(parents)) != len(parents):
            raise ValueError(f'Duplicate input edges at node {address}: {parents!r}')
        # A retained-observation edge is separate from field arguments in
        # paired tasks. The runtime still verifies its role and availability.
        count = len(parents)
        if (plugin is not None and components is not None and spec.requires_observations
                and parents and parents[-1] == "observations" and "observations" in resources
                and not accepts_source_count(spec.input_contract, count)):
            count -= 1
        if not accepts_source_count(spec.input_contract,count):
            expected = (str(minimum) if minimum == maximum else
                        f'{minimum}..{maximum}' if maximum is not None else f'at least {minimum}')
            order = f'; ports in order {ordered_ports}' if ordered_ports else ''
            raise ValueError(f'Parent arity conflict: node {address} requires {expected} input(s){order}; '
                             f'received {count}: {parents!r}; available parent IDs: {sorted(known)}')
        parameters = node.get('parameters', {})
        if not isinstance(parameters, dict):
            raise ValueError('Node parameters must be an object')
        # State, targets, training and references belong to the public request,
        # never to a language model's parameter dictionary.
        allowed = (set(spec.input_contract.get('parameter_domains', {}))
                   | set(spec.input_contract.get('requires_parameters', []))
                   | set(contract_domains))
        if set(parameters) - allowed or set(parameters) & set(spec.input_contract.get('requires_resources',())):
            raise ValueError('Undeclared recommended parameters: ' + spec.id)
        parameters = {name: parameter_value(name, value, contract_domains[name]) if name in contract_domains else value
                      for name, value in parameters.items()}
        if plugin is not None:
            from .port_contracts import validate_parameter_values
            validate_parameter_values(spec, parameters)
        else:
            for name, domain in spec.input_contract.get('parameter_domains', {}).items():
                if name in parameters and isinstance(domain, (list, tuple)) and parameters[name] not in domain:
                    raise ValueError('Parameter outside registered domain: ' + name)
        normalized.append(dict(id=identifier, algorithm=spec.id, parents=list(parents), parameters=parameters))
        known.add(identifier)
    by_id = {n['id']: n for n in normalized}
    if graph['output'] not in by_id and graph['output'] not in {f'source:{i}' for i in range(source_count)}:
        raise ValueError('Graph output must be an algorithm node or unchanged field source')
    ancestors = set()
    def visit(key):
        if key in by_id and key not in ancestors:
            ancestors.add(key)
            for parent in by_id[key]['parents']:
                visit(parent)
    visit(graph['output'])
    if ancestors != set(by_id):
        raise ValueError('Unused branches cannot lend capabilities to output')
    result = dict(nodes=normalized, output=graph['output'])
    if strict_ports and source_states is not None:
        _, diagnostics = propagate_graph_states(
            result, registry, source_states=source_states, resources=tuple(resources), components=components
        )
        if diagnostics:
            first = diagnostics[0]
            raise ValueError(f"Port contract mismatch at {first['node']}.{first['port']}<-{first['parent']}: "
                             f"{'; '.join(first['reasons'])}")
    return result


def method_replacement(registry, context, algorithm, parameters, reason):
    """Offer a different method for the same explicitly supported daily task."""
    if (context.parameters.get("allow_method_replanning") is not True
            or algorithm != "reconstruction.daily_month_mean"
            or "fitted_state:" not in reason or len(context.sources) != 1):
        return None
    import numpy as np

    from .daily_reconstruction import gap_lengths
    from .task_resources import present

    if present(context, "fitted_state"):
        return None
    alternative = "reconstruction.daily_linear"
    try:
        if not registry.get(alternative).compatibility(context).eligible:
            return None
    except KeyError:
        return None
    values = context.sources[0].dataset[context.variable].values[:, 0, 0]
    gaps = gap_lengths(values)
    # Only short interior gaps can be repaired by this non-equivalent method.
    cutoff = parameters.get("max_gap_days", 2)
    if type(cutoff) is not int or cutoff < 1:
        return None
    maximum = min(cutoff, 2)
    if (not np.isfinite(values[[0, -1]]).all() or not gaps.any()
            or np.count_nonzero(np.isfinite(values)) < 8 or gaps.max() > maximum):
        return None
    return dict(algorithm=alternative, parameters={"max_gap_days": maximum},
                previous_algorithm=algorithm, scientific_method_changed=True,
                method_change="Monthly climate statistics replaced by interpolation between nearby retained days",
                cause=reason)


def _output_unit_step(registry, context, output, target):
    """Ask APE for a delivery conversion only when the real output admits it."""
    from .ape_planner import plan_operations
    from ecodata.core.schemas import EcoDataBundle

    field = output.get(context.variable)
    current = field.attrs.get('units') if field is not None else None
    if not current or not target or current == target:
        return None
    try:
        bridge = registry.get('units.harmonize')
    except KeyError:
        return None
    params = {'target_unit': target}
    local = replace(context, sources=(EcoDataBundle(output),), validation_reference=None,
                    parameters={**context.parameters, **params})
    if bridge.spec.status != 'available' or not bridge.compatibility(local).eligible:
        return None
    atom = dict(algorithm=bridge.spec.id, parameters=params)
    return next((atom for route in plan_operations({0: [atom]}, {}) if route.get(0) == [atom]), None)


def execute_recommendation(search, recommendation, *, counters=None):
    """Consume explicit edges using the existing compatibility, executor and ledger."""
    from .ape_capabilities import plan_connection
    from .ape_planner import ApePlanningError
    from ecodata.core.schemas import EcoDataBundle

    graph = validate(recommendation['graph'], search.registry, len(search.roots))

    def trial_node(spec, parents, options, terminal=False):
        reason = 'No legal parameter binding for ' + spec.id if not options else 'Actual parent compatibility/redundancy rejected'
        produced = False
        for parameters in options:
            if search.exhausted():
                raise ValueError('Recommendation stopped by shared search budget')
            key = search.intern(spec.id, parents, parameters, preserve_parents=True)
            assessed = search.evaluated.get(key)
            if assessed is None:
                trial = search.candidate(None, None, spec, parents, parameters, 'registered_graph_recommendation')
                if not trial:
                    continue
                assessed = search.execute(trial['child'], 'registered_graph_recommendation')
            elif counters is not None:
                counters['cache_hits'] = counters.get('cache_hits', 0) + 1
            if key in search.states:
                produced = True
                if not terminal or (assessed or {}).get('status') == 'ELIGIBLE_OUTPUT':
                    return key, None, produced
                converted = adapt_output_unit(key)
                if converted is not None:
                    return converted, None, produced
            assessed = assessed or {}
            reason = assessed.get('terminal_reason') or assessed.get('error') or 'No usable field'
        return None, reason, produced

    def adapt_output_unit(key):
        """Plan on the actual terminal field, keeping threshold/scaling operations in their declared units."""
        if search.evaluated.get(key, {}).get('status') != 'INTERMEDIATE_ONLY' or search.exhausted():
            return None
        output = search.states[key]
        target = search.context.model_constraints.get('unit') or search.request.get('unit')
        try:
            step = _output_unit_step(search.registry, search.context, output, target)
        except ApePlanningError as exc:
            recommendation.setdefault('adaptation', []).append(dict(node=graph['output'], edge='task_output',
                planner='APE', target_unit=target, status='PLANNING_FAILED', reason=str(exc)))
            return None
        if step is None:
            return None
        receipt = dict(node=graph['output'], edge='task_output', planner='APE',
                       from_unit=output[search.context.variable].attrs['units'], target_unit=target)
        recommendation.setdefault('adaptation', []).append(receipt)
        if search.exhausted():
            receipt.update(status='BUDGET_STOP', reason='Shared search budget exhausted before applying output conversion')
            return None
        converted, reason, _ = trial_node(search.registry.get(step['algorithm']).spec, [key], [step['parameters']])
        result = search.evaluated.get(converted, {})
        if result.get('status') == 'ELIGIBLE_OUTPUT':
            receipt.update(status='EXECUTED', algorithm=step['algorithm'], output_key=converted)
            return converted
        receipt.update(status='REJECTED', reason=reason or result.get('terminal_reason') or result.get('status'))
        return None

    bindings = {f'source:{i}': root for i, root in enumerate(search.roots)}
    for node in graph['nodes']:
        if search.exhausted():
            raise ValueError('Recommendation stopped by shared search budget')
        parents = [bindings[p] for p in node['parents']]
        spec = search.registry.get(node['algorithm']).spec
        option_error = None
        try:
            options = [node['parameters']] if node['parameters'] else list(search.options(spec, parents))
        except (KeyError, TypeError, ValueError) as exc:
            # A parameter domain may only be defined on the adapted parent.
            options, option_error = [], str(exc)
        terminal = node['id'] == graph['output']
        key, reason, produced = trial_node(spec, parents, options, terminal)
        if option_error:
            reason += ': ' + option_error
        if key is None and not produced:
            local = replace(search.context, sources=tuple(EcoDataBundle(search.states[p]) for p in parents),
                            validation_reference=None)
            rejected = []
            try:
                paths = plan_connection(search.registry, local, spec.id, node['parameters'], rejected=rejected)
            except ApePlanningError as error:
                paths = ()
                reason += f"; APE planning incomplete: {error}"
            if paths:
                recommendation.setdefault("adaptation", []).append(dict(
                    node=node["id"], planner="APE", planned_candidates=len(paths)))
            if rejected:
                reason += '; bridge constraints: ' + ', '.join(
                    f"{item['parent']} {item['bridge']}: {item['reason']}" for item in rejected)
            for steps in paths:
                bridged = list(parents)
                blocked = False
                for position, plan in sorted(steps.items()):
                    for step in plan:
                        bridge = search.registry.get(step['algorithm']).spec
                        extra = [parents[int(ref.split(':')[1])] for ref in step.get('parents_extra', ())]
                        bridge_key, bridge_reason, _ = trial_node(bridge, [bridged[position], *extra], [step['parameters']])
                        if bridge_key is None:
                            reason = f"Automatic bridge {bridge.id} failed: {bridge_reason}"
                            blocked = True
                            break
                        bridged[position] = bridge_key
                    if blocked:
                        break
                if blocked:
                    continue
                try:
                    options = [node['parameters']] if node['parameters'] else list(search.options(spec, bridged))
                except (KeyError, TypeError, ValueError) as exc:
                    reason = f"No parameter binding after adaptation for {spec.id}: {exc}"
                    continue
                key, reason, _ = trial_node(spec, bridged, options, terminal)
                if key is not None:
                    parents = bridged
                    break
        if key is None and node['parameters'] and not search.exhausted():
            try:
                alternatives = [option for option in islice(search.options(spec, parents), 8)
                                if option != node['parameters']]
            except (KeyError, TypeError, ValueError) as exc:
                reason = f"{reason}; alternative parameter binding failed: {exc}"
                alternatives = []
            if alternatives:
                key, reason, _ = trial_node(spec, parents, alternatives, terminal)
        missing = []
        if key is None and not search.exhausted():
            from .task_resources import missing_resource_reasons, required_resources, resolve_context_resources

            local = replace(search.context, sources=tuple(EcoDataBundle(search.states[p]) for p in parents),
                            validation_reference=None)
            roles = required_resources(spec)
            local = resolve_context_resources(local, roles)
            missing = missing_resource_reasons(local, roles)
            replacement = method_replacement(search.registry, local, spec.id, node["parameters"], "; ".join(missing))
            if replacement:
                alternate = search.registry.get(replacement["algorithm"]).spec
                key, reason, _ = trial_node(alternate, parents, [replacement["parameters"]], terminal)
                recommendation.setdefault("replanning", []).append(dict(replacement, node=node["id"],
                    status="EXECUTED" if key is not None else "FAILED", failure=None if key is not None else reason))
        if key is None:
            from .dag import DAGError
            from .port_contracts import PortState, contract_for_spec
            expected = contract_for_spec(spec, search.registry.get(spec.id))
            raise DAGError(f'Recommended node {node["id"]} ({spec.id}), '
                           f'parents {node["parents"]}, cannot be used: {reason}',
                           details=dict(kind="missing_resource" if missing else
                                        "output_quality" if produced else "incompatible_or_execution_failed",
                                        step=node["id"], algorithm=spec.id, requirements=missing,
                                        actual_inputs=[PortState.from_dataset(search.states[p], search.context.variable,
                                            semantic_type=search.context.semantic_type).model_dump() for p in parents],
                                        expected_inputs={name: port.model_dump() for name, port in expected.input_ports.items()}))
        bindings[node['id']] = key
    sink = bindings[graph['output']]
    if not graph['nodes']:
        if sink not in search.evaluated and not search.exhausted():
            search.execute(sink, 'recommended_source')
        converted = adapt_output_unit(sink)
        if converted is not None:
            sink = converted
    assessed=search.evaluated.get(sink,{})
    if assessed.get('status') != 'ELIGIBLE_OUTPUT':
        reason=assessed.get('terminal_reason') or assessed.get('error') or assessed.get('status','not evaluated')
        from .dag import DAGError
        from .port_contracts import PortState
        terminal = next((node for node in graph["nodes"] if node["id"] == graph["output"]), {})
        raise DAGError('Recommended output failed final requirements or numerical evaluation: '+str(reason),
                       details=dict(kind="output_quality", step=graph["output"],
                                    algorithm=terminal.get("algorithm"),
                                    actual_inputs=[PortState.from_dataset(search.states[sink], search.context.variable,
                                        semantic_type=search.context.semantic_type).model_dump()],
                                    expected_inputs=dict(unit=search.context.model_constraints.get("unit"),
                                                         scope="task output and validation coordinates")))
    return sink


def execute_field_graph(graph, registry, context, *, auto_bridge=False, prebridged=False,
                        resource_acquisition=None, output_check=None, measure_coverage=False,
                        account=None, phase='search', delivery_unit=None):
    """Execute direct first, then replan failing edges from their actual values."""
    from heapq import heappop, heappush
    from itertools import count

    from .ape_capabilities import plan_connection
    from .ape_planner import ApePlanningError
    from .autonomous_decision import Executor
    from .dag import DAGError
    from .graph_bridges import bridge_cost, materialize_parent_bridges
    from ecodata.core.exceptions import ValidationError
    from ecodata.core.schemas import EcoDataBundle

    graph = validate(graph, registry, len(context.sources), max_nodes=16 if prebridged else 8)
    from .projected_timed_area_mean import check_requested_raw_pair
    from ecodata.core.exceptions import SchemaError

    try:
        check_requested_raw_pair(context,graph)
    except SchemaError as exc:
        raise DAGError(str(exc),details={"kind":"input_contract"}) from exc
    executor = Executor(context, registry, account=account, phase=phase, resource_acquisition=resource_acquisition,
                        defer_resource_preparation=auto_bridge)
    budget = 16
    tie = count()
    alternatives = [((0, 0, 0), next(tie), graph, [])]
    seen = {(graph_signature(graph), frozenset())}
    trials = []
    last_error = None
    last_quality_error = None

    def enqueue(candidate, route, approved):
        signature = graph_signature(candidate), frozenset(approved)
        if signature in seen:
            return
        if len(seen) >= budget:
            trials[-1]["budget_exhausted"] = f"{budget} distinct graph routes"
            return
        seen.add(signature)
        distortion, work = bridge_cost(step["algorithm"] for item in route for step in item["steps"])
        method_changes = sum("replacement" in item for item in route)
        heappush(alternatives, ((method_changes, distortion, work), next(tie), candidate, route))

    while alternatives:
        _, _, graph, path = heappop(alternatives)
        bindings = {f"source:{i}": f"s{i}" for i in range(len(context.sources))}
        records = {key: dict(operation="source", parents=[], parameters={"source": f"source{i}"})
                   for i, key in enumerate(bindings.values())}
        approved = {identifier for item in path if item.get("planner") == "APE"
                    for identifier in (item["node"], *(step["id"] for step in item["steps"]))}
        by_key = {}
        for i, node in enumerate(graph["nodes"]):
            key = f"n{i}"
            parameters = dict(node["parameters"])
            if node["id"] in approved:
                parameters["_ape_resources"] = True
            records[key] = dict(operation=node["algorithm"], parents=[bindings[parent] for parent in node["parents"]],
                                parameters=parameters)
            bindings[node["id"]] = key
            by_key[key] = node
        sink = bindings[graph["output"]]
        kind = "output_quality"
        try:
            result, trace = (executor.execute(records, sink, measure_variable=context.variable) if measure_coverage
                             else executor.execute(records, sink))
            if measure_coverage:
                for step in trace:
                    if step['node'] in by_key:
                        step['graph_node'] = by_key[step['node']]['id']
            quality = output_check(result, graph) if output_check is not None else None
        except ValidationError as exc:
            last_quality_error = exc
            node = by_key.get(sink)
            trials.append(dict(node=graph["output"], algorithm=node["algorithm"] if node else None,
                               reason=str(exc), failure_kind="output_quality", path=path,
                               quality=exc.report))
            # A convertible output-unit mismatch can be addressed on the
            # selected consumer inputs. Other quality failures only try already
            # admitted alternatives; they cannot downgrade the acceptance gate.
            if not auto_bridge or not any(
                    check["id"] == "output.unit" and check["status"] == "BLOCK"
                    for check in (exc.report or {}).get("checks", ())):
                continue
            if delivery_unit:
                if any(item.get('edge') == 'task_output' for item in path):
                    continue
                try:
                    step = _output_unit_step(registry, context, result, delivery_unit)
                    if not step:
                        continue
                    identifier = 'delivery_unit'
                    while identifier in bindings:
                        identifier += '_'
                    adapter = dict(step, id=identifier, parents=[graph['output']])
                    candidate = validate(dict(nodes=[*graph['nodes'], adapter], output=identifier),
                                         registry, len(context.sources), max_nodes=16)
                except ValueError as error:
                    trials[-1]['planning_issue'] = str(error)
                    continue
                entry = dict(node=identifier, edge='task_output', planner='APE', steps=[adapter])
                enqueue(candidate, [*path, entry], approved | {identifier})
                continue
            if node is None:
                continue
            reason = str(exc)
        except DAGError as exc:
            if exc.details.get('budget_exhausted'):
                raise
            key = exc.trace[-1].get("node") if exc.trace else None
            node = by_key.get(key)
            if exc.details.get("kind") in {"no_new_information", "no_op"}:
                # A protected pass-through is not a failed connector. Never
                # replan into another algorithm or claim that the sink ran.
                if node:
                    exc.details["step"] = node["id"]
                raise
            if node is None or not (auto_bridge or context.parameters.get("allow_method_replanning") is True):
                raise
            last_error = exc
            reason = str(exc)
            kind = exc.details.get("kind")
            if kind is None:
                if reason.startswith("Actual parent contract"):
                    kind = "input_contract"
                elif reason.startswith("Actual output contract"):
                    kind = "output_contract"
                elif any(step["id"] == node["id"] for item in path for step in item["steps"]):
                    kind = "conversion"
                else:
                    kind = "execution"
            trials.append(dict(node=node["id"], algorithm=node["algorithm"], reason=reason,
                               failure_kind=kind, path=path, details=dict(exc.details)))
        else:
            if path:
                trace[-1]["resolved_graph"] = graph
                trace[-1]["adaptation"] = {"selected_path": path, "failed_trials": trials}
            trace[-1]["connection"] = dict(status="QUALITY_ACCEPTED" if quality is not None else "NUMERICAL_EXECUTION_ONLY",
                                           route="adapted" if path else "direct", quality=quality,
                                           planner="APE" if approved else None,
                                           route_budget=budget, attempted_routes=len(trials) + 1)
            return result, trace

        previous = [entry for entry in path if entry["node"] == node["id"] and entry["steps"]]
        if len(previous) >= 2:
            trials[-1]["edge_budget_exhausted"] = "2 adaptation rounds on one consumer"
            continue
        actual = []
        for parent in node["parents"]:
            if records[bindings[parent]]["operation"] == "source":
                actual.append(context.sources[int(parent.split(":")[1])])
            else:
                from .station_series import DAILY_RECOVERY, SAMPLED_HOURLY_BASELINES, scoped_hourly_station_grid_edge

                # Only these exact edges need the in-process producer receipt;
                # a copied dataset attribute cannot authorize the adaptation.
                producer = records[bindings[parent]]["operation"]
                keep_receipt = ((node["algorithm"] in (SAMPLED_HOURLY_BASELINES | DAILY_RECOVERY)
                                 and producer == "bridge.grid_to_points")
                                or scoped_hourly_station_grid_edge(producer, node["algorithm"]))
                if keep_receipt:
                    bundle, _ = executor.execute(records, bindings[parent], keep_bundle=True)
                    actual.append(bundle)
                else:
                    output, _ = executor.execute(records, bindings[parent])
                    actual.append(EcoDataBundle(output))
        local = replace(executor.context, sources=tuple(actual), validation_reference=None)
        rejected = []
        planner_details = {}
        paths = ()
        if auto_bridge:
            resource_only = kind == "missing_resource" and node["id"] not in approved
            try:
                paths = plan_connection(registry, local, node["algorithm"], node["parameters"],
                                        rejected=rejected, resource_only=resource_only)
            except ApePlanningError as error:
                trials[-1]["planning_status"] = "APE_FAILED"
                trials[-1]["planner_error"] = str(error)
                if rejected:
                    trials[-1]["rejected_bridges"] = rejected
                continue
            planner_details = {"planner": "APE"}
            if paths:
                trials[-1]["planned_by"] = "APE"
                trials[-1]["planned_candidates"] = len(paths)
                deferred = sorted({step["requires_resource"] for plan in paths for actions in plan.values()
                                   for step in actions if step.get("requires_resource")})
                if deferred:
                    trials[-1]["planned_resources"] = deferred
            if resource_only and paths == ({},):
                planner_details["resource_only"] = True
        if rejected:
            trials[-1]["rejected_bridges"] = rejected
        index = graph["nodes"].index(node)
        plans = [(materialize_parent_bridges(node, steps, set(bindings)), planner_details)
                 for steps in paths]
        replacement = method_replacement(registry, local, node["algorithm"], node["parameters"], reason)
        if replacement:
            plans.append(([dict(node, algorithm=replacement["algorithm"], parameters=replacement["parameters"])],
                          {"replacement": replacement}))
        if not plans:
            trials[-1]["planning_status"] = "NO_REGISTERED_CANDIDATE_ON_THIS_INPUT"
        for inserted, details in plans:
            try:
                candidate = validate({**graph, "nodes": [*graph["nodes"][:index], *inserted, *graph["nodes"][index + 1:]]},
                                     registry, len(context.sources), max_nodes=16)
            except (ValueError, KeyError) as invalid:
                trials[-1].setdefault("invalid_paths", []).append(str(invalid))
                continue
            candidate_approved = frozenset(approved)
            if details.get("planner") == "APE":
                candidate_approved = candidate_approved.union([node["id"], *(step["id"] for step in inserted[:-1])])
            route = [*path, dict(node=node["id"], steps=inserted[:-1], **details)]
            enqueue(candidate, route, candidate_approved)
    if last_quality_error is not None:
        raise ValidationError(str(last_quality_error),
                              dict(last_quality_error.report or {}, connection_attempts=trials)) from last_quality_error
    if last_error is not None:
        last_error.details["connection_attempts"] = trials
        if last_error.trace:
            last_error.trace[-1]["adaptation_attempts"] = trials
        raise last_error
    raise ValueError("No registered graph was executed")


def profile_sample(dataset, *, limit=4096):
    """Take a bounded, deterministic subset before any numeric field inspection."""
    from math import prod

    sizes = dict(dataset.sizes)
    counts = dict(sizes)
    while prod(max(size, 1) for size in counts.values()) > limit:
        axis = max(counts, key=counts.get)
        counts[axis] = (counts[axis] + 1) // 2
    # Contiguous hyperslabs stay bounded at disk level, including on backends
    # that implement multi-axis fancy indexing by reading a large bounding box.
    indexers = {}
    for axis, size in sizes.items():
        if counts[axis] < size:
            start = (size - counts[axis]) // 2
            indexers[axis] = slice(start, start + counts[axis])
    return dataset.isel(indexers) if indexers else dataset


def proposal_request(registry, context, request, *, include_root_probe=True):
    """Reference-free public decision payload for any recommendation transport."""
    from ecodata.algorithms.semantic_requirements import DataSemantics, EvidenceValue, RequirementMapper, SemanticFeatureExtractor, UNKNOWN
    from ecodata.algorithms.router import AlgorithmSelector
    from ecodata.algorithms.contracts import Compatibility
    context=replace(context,validation_reference=None,
        parameters=dict(context.parameters,**({'raster_target_times':request['target_times']} if request.get('target_times') else {})))
    extractor=SemanticFeatureExtractor()
    confirmed = dict(nonnegative=bool(context.model_constraints.get('nonnegative')))
    from ecodata.core.schemas import EcoDataBundle
    samples = [profile_sample(source.dataset) for source in context.sources]
    sampled = [sample is not source.dataset for sample, source in zip(samples, context.sources)]
    def field_semantics(dataset):
        return extractor.extract(dataset, context.variable, confirmed=confirmed)

    def coordinates(dataset):
        result = {}
        for axis in ("time", "lat", "lon", "x", "y"):
            coord = dataset.coords.get(axis)
            if coord is not None and coord.ndim == 1 and coord.size:
                endpoints = coord.isel({coord.dims[0]: [0, -1]}).values
                result[axis] = dict(count=coord.size, first=str(endpoints[0]), last=str(endpoints[-1]),
                                    basis="axis_endpoints", coverage_continuity="unverified")
        return result

    def describe_source(dataset):
        if context.variable in dataset:
            return field_semantics(dataset).as_dict()
        return dict(requested_variable_present=False, dimensions=dict(dataset.sizes),
                    variables={name: dict(dimensions=list(field.dims), unit=field.attrs.get('units'))
                               for name, field in dataset.data_vars.items()})

    features = [describe_source(sample) for sample in samples]
    target=extractor.task_target(context,request)
    semantic_input = next((sample for sample in samples if context.variable in sample), None)
    if semantic_input is None and not context.sources and context.observations is not None and not context.observations.empty:
        import xarray as xr
        semantic_input=xr.Dataset({context.variable:('record',context.observations.value.to_numpy())})
        semantic_input[context.variable].attrs=dict(units=request['unit'],data_kind=context.semantic_type,
            spatial_semantics='point',temporal_semantics=request.get('temporal_semantics','UNKNOWN'))
    if semantic_input is not None:
        semantics = field_semantics(semantic_input)
    elif context.sources:
        evidence = ('Requested output variable is absent from input channels',)
        unknown = EvidenceValue(UNKNOWN, evidence, UNKNOWN)
        unknown_axes = EvidenceValue({}, evidence, UNKNOWN)
        semantics = DataSemantics(unknown_axes, unknown, unknown_axes, unknown_axes, unknown,
                                  EvidenceValue(confirmed, evidence, UNKNOWN), unknown_axes, context.variable)
    else:
        raise ValueError('No actual data for a recommendation context')
    if include_root_probe:
        discovery_context = replace(context, sources=tuple(EcoDataBundle(sample) for sample in samples)) if any(sampled) else context
        discovery = discover(registry, discovery_context)
        if any(sampled):
            discovery["evidence_scope"] = "sampled_root_probe; full execution decides compatibility and coverage"
        root_matches = {}
        if not context.input_quality or context.input_quality.get('status') != 'BLOCK':
            for row in discovery['algorithms']:
                if row['root_eligible']:
                    root_matches[row['id']] = Compatibility(True)
                elif row.get('missing_resources'):
                    root_matches[row['id']] = Compatibility(False, (row['reason'],))
        decision = AlgorithmSelector(registry).decide(context, target, adapter_compatibility=root_matches,
                                                      semantics=semantics).as_dict()
        decision.pop('seconds', None)
    else:
        decision = dict(semantics=semantics.as_dict(), requirements=RequirementMapper().map(semantics, target).as_dict())
    for value, sample_only in zip(features, sampled):
        if sample_only:
            value["evidence_scope"] = "bounded_sample; counts, quality and inferred resolution describe the sample"
    observation_summary=None
    if context.observations is not None:
        table=context.observations
        observation_summary=dict(records=len(table),
            positions=len(table[['longitude','latitude']].drop_duplicates()) if {'longitude','latitude'}<=set(table) else None,
            splits=sorted(table['split'].astype(str).unique().tolist()) if 'split' in table else [],
            scope='Actual allowed conditioning/training resource only')
    from .port_contracts import PortState
    target_purpose = {}
    declared = request.get('delivery_target') or {}
    if declared.get('kind') == 'wrf_2m_temperature_station_gap' and type(declared.get('gap_count')) is int and declared['gap_count'] >= 0:
        target_purpose['delivery_target'] = dict(purpose='Fill WRF same-time 2 m air temperature gaps',
                geometry='paired station locations', gap_count=declared['gap_count'],
                conditioning='retained training observations only; development and final labels excluded')
    return dict(stage='registered_graph',protocol=VERSION,task=request['task'],
        variable=context.variable,semantic_type=context.semantic_type,
        sources=[dict(id=f'source:{i}',features=value,
            data_profile=dict(dimensions=dict(source.dataset.sizes), sampled_dimensions=dict(samples[i].sizes),
                              sample_only=sampled[i], coordinates=coordinates(source.dataset),
                              continuity_inferred_from_samples=False),
            port_state=PortState.from_dataset(source.dataset,context.variable,semantic_type=context.semantic_type).model_dump(),
            provenance=source.dataset.attrs.get('feature_scope','Actual parsed/isolated input'))
            for i,(source,value) in enumerate(zip(context.sources, features))],
        requirements=decision, **({"discovery": discovery} if include_root_probe else {}), algorithms=catalogue(registry),
        recommendation_scope=dict(selection='full_registry',
                                  **({"components_are": "native execution hints"} if include_root_probe else {}),
                                  conditional_candidates='Allowed to propose; local execution verifies prerequisites'),
        target=dict(**target_purpose,latitude=list(context.target_lat) if context.target_lat is not None else None,
            longitude=list(context.target_lon) if context.target_lon is not None else None,
            times=request.get('target_times'),unit=context.model_constraints.get('unit'),
            temporal_semantics=request.get('temporal_semantics'),nonnegative=context.model_constraints.get('nonnegative'),
            complete_coverage=target.get('require_complete_coverage'),grid_change=target.get('grid_change'),
            time_frequency=context.parameters.get('target_time_frequency'),
            paired_positions=context.parameters.get('paired_target_positions')),
        graph_schema=dict(nodes='0..8 topological nodes: id,algorithm,parents,parameters',
            parents='source:N or preceding node id',output='algorithm node id or unchanged source:N'),
        resources=dict(observations=context.observations is not None,auxiliary_count=len(context.auxiliaries),
            observations_summary=observation_summary,
            retained_pair_evidence=context.parameters.get('retained_pair_evidence'),
            preparation=context.parameters.get('resource_preparation', {}),
            coarse_reference=context.parameters.get('coarse_reference') is not None,
            degradation_operator=context.parameters.get('degradation_operator') is not None,
            entity_history=context.parameters.get('entity_history') is not None,
            reconstruction=context.parameters.get('reconstruction') is not None,
            fitted_state='fitted_state' in context.parameters,allow_training=context.parameters.get('allow_training',False)),
        reference_used=False)
