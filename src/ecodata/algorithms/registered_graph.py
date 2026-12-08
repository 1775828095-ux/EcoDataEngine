"""Shared Registry discovery and admission of externally proposed field DAGs.

Discovery is exhaustive; compatibility on roots is evidence, not a claim that an
algorithm will remain incompatible after a legal upstream transformation.
"""
from dataclasses import replace
from itertools import permutations
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
from pathlib import Path
import hashlib
import json

VERSION = 'registered_graph_v1'
_recommendation_session=ContextVar('ecodata_prepared_recommendation',default=None)


@contextmanager
def recommendation_session(provider,*,variables=None):
    """Request-local transport, inherited by legacy adapters calling public search."""
    token=_recommendation_session.set(dict(provider=provider,cache={},variables=set(variables) if variables else None))
    try:yield
    finally:_recommendation_session.reset(token)


def has_recommender():
    return _recommendation_session.get() is not None


def apply_prepared_recommendation(registry,context,request,folder,*,components=None,resources=()):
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
    started=perf_counter();payload=proposal_request(registry,context,request)
    if components is not None:
        payload['components']=components
        payload['resources']['named_ports']=list(resources)
        payload['graph_schema']['parents']='source:N, declared named resource, or preceding node'
        payload['binding_scope']='Paired spatial estimates; only declared component ports can execute here'
    save(folder/'prepared_recommendation_request.json',payload)
    key=hashlib.sha256(json.dumps(payload,sort_keys=True,default=str).encode()).hexdigest()
    result=dict(request,initial_algorithms=[],recommended_recipes=[],recommended_graphs=[])
    receipt=dict(protocol='prepared-registry-recommendation-v2',request_sha256=key,attempts=[],cache_hit=key in session['cache'])
    try:
        if receipt['cache_hit']:
            proposed=session['cache'][key]
            graph=validate(proposed.get('graph'),registry,len(context.sources),components=components,resources=resources)
        else:
            for attempt in range(2):
                proposed=session['provider'](payload)
                save(folder/f'prepared_recommendation_response_{attempt+1}.json',proposed)
                try:
                    graph=validate(proposed.get('graph'),registry,len(context.sources),components=components,resources=resources)
                    receipt['attempts'].append(dict(status='STRUCTURE_ADMITTED'))
                    session['cache'][key]=proposed
                    break
                except (ValueError,KeyError,TypeError) as exc:
                    receipt['attempts'].append(dict(status='REJECTED',reason=str(exc)))
                    if attempt:raise
                    payload=dict(payload,previous_proposal=proposed,contract_failure=str(exc))
        result['recommended_graphs']=[dict(id='prepared-ds-graph',graph=graph,scope=dict(variable=context.variable),reason=str(proposed.get('reason','')))]
        receipt.update(status='SEARCH_PROPOSAL',numerically_verified=False)
    except (ValueError,KeyError,TypeError,OSError,TimeoutError,RuntimeError) as exc:
        receipt.update(status='RECOMMENDATION_FAILED_OPEN_SEARCH_CONTINUES',reason=str(exc))
    seconds=perf_counter()-started
    receipt['seconds']=seconds
    save(folder/'prepared_recommendation.json',receipt)
    return result,seconds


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


def run_evidence_agent(registry, context, request, folder, *, evidence, trial, baseline, components, resources, on_wait):
    """Run only while development data are available. The caller owns final assessment."""
    from ecodata.algorithms.numerical_search import save
    from ecodata.algorithms.fusion_agent_evidence import CHECK_LIMIT

    session = _recommendation_session.get()
    if session is None or (session['variables'] is not None and context.variable not in session['variables']):
        return None
    started = perf_counter()
    payload = proposal_request(registry, context, request)
    budget = dict(model_calls=5, checks=CHECK_LIMIT, trials=4)
    payload.update(agent_mode='development_evidence_v1', components=components,
                   evidence_tools=evidence.spec(), retained_samples=evidence.sample(), development_baseline=baseline,
                   development_input_summary=evidence.inventory(), budget=budget)
    payload['target'].pop('paired_positions', None)
    payload['resources']['named_ports'] = list(resources)
    checks, trials, events = [], [], []
    previous_feedback = None
    seen = {}
    provider_seconds = 0.
    stop_reason = 'CALL_BUDGET_EXHAUSTED'
    for turn in range(1, budget['model_calls'] + 1):
        message = dict(payload, turn=turn, evidence_results=list(checks), development_trials=list(trials),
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
                                 components=components, resources=resources)
                for node in graph['nodes']:
                    if node['algorithm'] not in components:
                        raise ValueError('Algorithm has no bound execution port: '+node['algorithm'])
                    for name, value in node['parameters'].items():
                        domain = components[node['algorithm']]['parameter_domains'].get(name)
                        if not isinstance(value, (float, int)) or isinstance(value, bool) or domain is None or value not in domain:
                            raise ValueError('Parameter outside registered domain: '+name)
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
                outcome = dict(status='REJECTED', error=str(exc))
            trials.append(dict(id=proposal['id'], graph=proposal['graph'], **outcome))
            record['trial'] = trials[-1]
            previous_feedback = dict(status=outcome['status'], trial_id=proposal['id'])
            if 'action' not in response:  # Compatibility with the original single-graph transport.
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
        development_trials=trials, stop_reason=stop_reason, final_holdout_sent=False, provider_seconds=provider_seconds,
        seconds=perf_counter()-started)
    save(Path(folder)/'prepared_recommendation_request.json', payload)
    save(Path(folder)/'prepared_recommendation.json', receipt)
    return receipt


def catalogue(registry):
    from .port_contracts import contract_for_spec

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
            input_ports={k: v.model_dump() for k, v in contract.input_ports.items()},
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


def discover(registry, context, *, max_bindings=16):
    """Inspect every registration without executing kernels or seeing labels.

    Parent trials are bounded per algorithm, not by a global first-N cutoff.
    UNKNOWN means unproven applicability, never an executable acceptance.
    """
    from .port_contracts import PortState, _grids_misaligned, _units_convertible, contract_for_spec, port_compatible, suggest_bridge_sequence

    context = replace(context, validation_reference=None, validation_role=None)
    src_states = PortState.from_context(context) if context.sources else []
    obs_unit = _context_obs_unit(context)
    target_unit = context.model_constraints.get('unit') or obs_unit or (src_states[0].unit if src_states else None)
    target_crs = src_states[0].crs if src_states else None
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
        missing = [name for name in spec.input_contract.get('requires_resources', ())
                   if (context.observations if name=='observations' else context.parameters.get(name)) is None]
        if missing:
            row['reason'] = 'Missing required resource edges: '+', '.join(missing)
            rows.append(row)
            continue
        arity = spec.input_contract.get('source_arity')
        counts = [arity] if arity is not None else range(spec.input_contract.get('min_sources',1), len(context.sources) + 1)
        for count in counts:
            if not isinstance(count, int) or count < 1 or count > len(context.sources):
                continue
            for parents in permutations(range(len(context.sources)), count):
                if len(row['trials']) >= max_bindings:
                    row['truncated'] = True
                    break
                local = replace(context, sources=tuple(context.sources[i] for i in parents))
                try:
                    check = plugin.compatibility(local)
                    row['trials'].append(dict(parents=list(parents), eligible=check.eligible,
                                              reasons=list(check.reasons), warnings=list(check.warnings)))
                    row['root_eligible'] |= check.eligible
                except (ValueError, KeyError, TypeError, ImportError, RuntimeError) as exc:
                    row['trials'].append(dict(parents=list(parents), eligible=None, reason=str(exc)))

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
        if row['root_eligible'] and not dedup:
            row['candidate_status'] = 'ROOT_APPLICABLE'
            row['reason'] = 'Actual root compatibility passed; numerical and final gates still required'
        elif dedup:
            row['candidate_status'] = 'COMPOSABLE_VIA_BRIDGE'
            row['suggested_bridges'] = dedup
            row['reason'] = 'Composable after morphology/unit/CRS/grid bridge: ' + ', '.join(b['algorithm'] for b in dedup)
        else:
            row['candidate_status'] = 'CONDITIONAL'
            row['reason'] = 'No proved root binding; upstream products/parameters/resources may be needed'
        rows.append(row)
    return dict(version=VERSION, algorithms=rows, inspected=len(rows),
                complete_registry_scan=True, complete_parent_space=False,
                binding_limit_per_algorithm=max_bindings, reference_used=False)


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
    _, diagnostics = propagate_graph_states(
        validated, registry, source_states=PortState.from_context(context), resources=tuple(resources), components=components,
        target_unit=context.model_constraints.get("unit"), obs_unit=_context_obs_unit(context),
    )
    if not diagnostics:
        return validated
    by_pair = {(d['node'], d['parent']): d.get('suggested_bridges', ()) for d in diagnostics if d.get('suggested_bridges')}
    if not by_pair:
        return validated
    new_nodes = []
    used_ids = {f'source:{i}' for i in range(len(context.sources))} | set(resources) | {n['id'] for n in validated['nodes']}
    rewire: dict[tuple[str, str], str] = {}
    for idx, node in enumerate(validated['nodes']):
        updated_parents = []
        for p in node['parents']:
            steps = by_pair.get((node['id'], p))
            cur = p
            if steps and (node['id'], p) not in rewire:
                for b_idx, step in enumerate(steps):
                    bid = f"bridge_{node['id']}_{b_idx}"
                    while bid in used_ids:
                        bid = bid + '_'
                    used_ids.add(bid)
                    step_parents = [cur]
                    for ep in step.get('parents_extra', ()):
                        mapped = rewire.get((node['id'], ep), ep)
                        if mapped not in step_parents:
                            step_parents.append(mapped)
                    new_nodes.append(dict(id=bid, algorithm=step['algorithm'], parents=step_parents, parameters=dict(step.get('parameters') or {})))
                    cur = bid
                rewire[(node['id'], p)] = cur
            elif (node['id'], p) in rewire:
                cur = rewire[(node['id'], p)]
            updated_parents.append(cur)
        new_nodes.append(dict(id=node['id'], algorithm=node['algorithm'], parents=updated_parents, parameters=dict(node['parameters'])))
    if len(new_nodes) > 16:
        raise ValueError('Auto-bridged graph exceeds 16-node limit')
    return validate(dict(nodes=new_nodes, output=validated['output']), registry, len(context.sources), components=components, resources=resources, max_nodes=16)


def validate(graph, registry, source_count, *, components=None, resources=(), source_states=None, strict_ports=False, max_nodes=8):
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
        algorithm=node.get('algorithm')
        if components and algorithm in components:
            plugin = None
            spec = SimpleNamespace(id=algorithm,status='available',category='task_component',input_contract=components[algorithm])
            contract_domains = set()
        else:
            plugin = registry.get(algorithm)
            spec = plugin.spec
            if not is_executable_plugin(spec, plugin) or spec.category == 'validation':
                raise ValueError('Algorithm unavailable for processing: ' + spec.id)
            contract_domains = set(contract_for_spec(spec, plugin).parameter_domains)
        if spec.status != 'available' or spec.category == 'validation':
            raise ValueError('Algorithm unavailable for processing: ' + spec.id)
        parents = node.get('parents')
        if not isinstance(parents, list) or not parents or any(p not in known for p in parents):
            raise ValueError('Explicit topological source/parent bindings required')
        from .contracts import accepts_source_count
        if len(set(parents)) != len(parents):
            raise ValueError('Duplicate input edges to '+spec.id)
        if not accepts_source_count(spec.input_contract,len(parents)):
            raise ValueError('Parent arity conflict: ' + spec.id)
        parameters = node.get('parameters', {})
        if not isinstance(parameters, dict):
            raise ValueError('Node parameters must be an object')
        # State, targets, training and references belong to the public request,
        # never to a language model's parameter dictionary.
        allowed = (set(spec.input_contract.get('parameter_domains', {}))
                   | set(spec.input_contract.get('requires_parameters', []))
                   | contract_domains)
        if set(parameters) - allowed or set(parameters) & set(spec.input_contract.get('requires_resources',())):
            raise ValueError('Undeclared recommended parameters: ' + spec.id)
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
            raise ValueError(f"Port contract mismatch at {first['node']}<-{first['parent']}: {'; '.join(first['reasons'])}")
    return result


def execute_recommendation(search, recommendation):
    """Consume explicit edges using the existing compatibility, executor and ledger."""
    graph = validate(recommendation['graph'], search.registry, len(search.roots))
    bindings = {f'source:{i}': root for i, root in enumerate(search.roots)}
    for node in graph['nodes']:
        if search.exhausted():
            raise ValueError('Recommendation stopped by shared search budget')
        parents = [bindings[p] for p in node['parents']]
        spec = search.registry.get(node['algorithm']).spec
        options = [node['parameters']] if node['parameters'] else list(search.options(spec, parents))
        if not options:
            raise ValueError('No legal parameter binding for ' + spec.id)
        key = search.intern(spec.id, parents, options[0])
        cached = search.evaluated.get(key)
        if not cached:
            trial = search.candidate(None, None, spec, parents, options[0], 'registered_graph_recommendation')
            if not trial:
                raise ValueError('Actual parent compatibility/redundancy rejected: ' + spec.id)
            cached = search.execute(trial['child'], 'registered_graph_recommendation')
        if key not in search.states:
            raise ValueError('Recommended upstream produced no usable field: ' + spec.id)
        bindings[node['id']] = key
    sink = bindings[graph['output']]
    assessed=search.evaluated.get(sink,{})
    if assessed.get('status') != 'ELIGIBLE_OUTPUT':
        reason=assessed.get('terminal_reason') or assessed.get('error') or assessed.get('status','not evaluated')
        raise ValueError('Recommended output failed final requirements or numerical evaluation: '+str(reason))
    return sink


def execute_field_graph(graph, registry, context):
    """Run a validated field DAG on an isolated cohort using the public numerical executor."""
    from .autonomous_decision import Executor
    graph=validate(graph,registry,len(context.sources))
    bindings={f'source:{i}':f's{i}' for i in range(len(context.sources))}
    records={key:dict(operation='source',parents=[],parameters={'source':f'source{i}'})
             for i,key in enumerate(bindings.values())}
    for i,node in enumerate(graph['nodes']):
        key=f'n{i}'
        records[key]=dict(operation=node['algorithm'],parents=[bindings[parent] for parent in node['parents']],
                          parameters=node['parameters'])
        bindings[node['id']]=key
    return Executor(context,registry).execute(records,bindings[graph['output']])


def proposal_request(registry, context, request):
    """Reference-free public decision payload for any recommendation transport."""
    from ecodata.algorithms.semantic_requirements import SemanticFeatureExtractor
    from ecodata.algorithms.router import AlgorithmSelector
    context=replace(context,validation_reference=None,validation_role=None,
        parameters=dict(context.parameters,**({'raster_target_times':request['target_times']} if request.get('target_times') else {})))
    extractor=SemanticFeatureExtractor()
    features=[extractor.extract(source.dataset,context.variable,
        confirmed=dict(nonnegative=bool(context.model_constraints.get('nonnegative')))).as_dict() for source in context.sources]
    target=extractor.task_target(context,request)
    if context.sources:
        semantic_input=context.sources[0].dataset
    elif context.observations is not None and not context.observations.empty:
        import xarray as xr
        semantic_input=xr.Dataset({context.variable:('record',context.observations.value.to_numpy())})
        semantic_input[context.variable].attrs=dict(units=request['unit'],data_kind=context.semantic_type,
            spatial_semantics='point',temporal_semantics=request.get('temporal_semantics','UNKNOWN'))
    else:raise ValueError('No actual data for a recommendation context')
    decision=AlgorithmSelector(registry).decide(context,target,
        semantics=extractor.extract(semantic_input,context.variable,
            confirmed=dict(nonnegative=bool(context.model_constraints.get('nonnegative'))))).as_dict()
    decision.pop('seconds',None)
    observation_summary=None
    if context.observations is not None:
        table=context.observations
        observation_summary=dict(records=len(table),
            positions=len(table[['longitude','latitude']].drop_duplicates()) if {'longitude','latitude'}<=set(table) else None,
            splits=sorted(table['split'].astype(str).unique().tolist()) if 'split' in table else [],
            scope='Actual allowed conditioning/training resource only')
    from .port_contracts import PortState
    return dict(stage='registered_graph',protocol=VERSION,task=request['task'],
        variable=context.variable,semantic_type=context.semantic_type,
        sources=[dict(id=f'source:{i}',features=value,
            port_state=PortState.from_dataset(context.sources[i].dataset,context.variable,semantic_type=context.semantic_type).model_dump(),
            provenance=context.sources[i].dataset.attrs.get('feature_scope','Actual parsed/isolated input')) for i,value in enumerate(features)],
        requirements=decision,discovery=discover(registry,context),algorithms=catalogue(registry),
        target=dict(latitude=list(context.target_lat) if context.target_lat is not None else None,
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
            fitted_state='fitted_state' in context.parameters,allow_training=context.parameters.get('allow_training',False)),
        reference_used=False)
