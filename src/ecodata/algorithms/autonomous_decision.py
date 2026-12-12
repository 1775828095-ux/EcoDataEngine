"""Registry-driven DAG exploration with one measured reconstruction objective.

No hand-authored plan pool or maximum depth. Resource exhaustion is not a
global-optimality certificate. Existing plugins and the numerical DAG executor
own all scientific computation.
"""
from dataclasses import replace
from collections import deque
from itertools import product
from pathlib import Path
from time import perf_counter
import hashlib,json

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms.dag import Artifact,Port,NodeAdapter,Node,NumericalDAGExecutor
from ecodata.algorithms.daily_reconstruction import gap_lengths
from ecodata.algorithms.port_contracts import PortState, PortSpec, port_compatible
from ecodata.algorithms.numerical_search import save
from ecodata.core.schemas import EcoDataBundle

CONTRACT='autonomous_registry_reconstruction_v2_explicit_resources'


def round_robin(streams):
    active=deque(iter(s) for s in streams)
    while active:
        stream=active.popleft()
        try:value=next(stream)
        except StopIteration:continue
        active.append(stream)
        yield value


def algorithm_nodes(records,sink):
    visited=set()
    def visit(key):
        if key in visited:return
        visited.add(key)
        for parent in records[key]['parents']:visit(parent)
    visit(sink)
    return sum(records[key]['operation']!='source' for key in visited)


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,default=str).encode()).hexdigest()


def candidate_record_routes(registry, local, algorithm, parameters, parents, records, diagnostics, exhausted):
    """Yield a direct binding, then APE alternatives if the caller resumes after failure."""
    from .ape_planner import ApePlanningError
    from .graph_bridges import planned_record_bindings

    primary = parents[0]
    while records[primary]['operation'] != 'source':
        producer = registry.get(records[primary]['operation'])
        semantic = producer.spec.output_contract.get('semantic_type')
        if semantic:
            local = replace(local, semantic_type=semantic)
            break
        primary = records[primary]['parents'][0]
    if parameters is not None:
        check = registry.get(algorithm).compatibility(local)
        if check.eligible:
            yield list(parents), []
        else:
            diagnostics['reasons'] = list(check.reasons)
    if exhausted():
        return

    def intern(operation, inputs, params):
        registry.get(operation)
        row = dict(operation=operation, parents=list(inputs), parameters=dict(params))
        key = 'b' + canonical(row)
        records.setdefault(key, row)
        return key

    rejected = []
    try:
        yield from planned_record_bindings(registry, local, algorithm, parameters or {}, parents, intern, rejected)
    except (ApePlanningError, KeyError) as exc:
        diagnostics.update(planning_status='APE_FAILED', planner_error=str(exc))
    if rejected:
        diagnostics['rejected_bridges'] = rejected


def positive_compositions(total,count):
    if count==1:
        if total>=1:yield (total,)
    else:
        for head in range(1,total-count+2):
            for rest in positive_compositions(total-head,count-1):yield (head,*rest)


def clean(dataset):
    ds=dataset.copy(deep=True)
    for obj in [ds,*ds.variables.values()]:
        obj.attrs={k:(str(v) if isinstance(v,(dict,bool,np.bool_)) else v) for k,v in obj.attrs.items() if v is not None}
    return ds


class RecoveryAssessment:
    """Self-supervision over genuinely visible observations, not unknown truth."""
    def __init__(self,context):
        ds=context.sources[0].dataset;var=context.variable
        if set(ds[var].dims)!={'time','lat','lon'} or ds.sizes['lat']!=1 or ds.sizes['lon']!=1:
            raise ValueError('Automatic measured assessment currently requires a single timed station; no substitute score for other tasks')
        ds=ds.assign({var:ds[var].transpose('time','lat','lon')})
        time=pd.DatetimeIndex(ds.time.values)
        if len(time)<4 or not np.all(np.diff(time.values)==np.timedelta64(1,'D')):
            raise ValueError('Automatic daily assessment needs regular daily observations')
        periods=time.to_period('Y')
        if len(periods.unique())<2:periods=time.to_period('M')
        groups=list(periods.unique())
        if len(groups)<2:
            raise ValueError('Need at least two independent calendar windows; accuracy remains unassessed')
        self.variable=var;self.search=[];self.confirm=[]
        for group in groups:
            part=ds.isel(time=np.flatnonzero(periods==group)).copy(deep=True)
            values=part[var].values[:,0,0];visible=np.isfinite(values)
            if visible.sum()<4:continue
            lengths=gap_lengths(values);observed=lengths[lengths>0]
            choices,counts=np.unique(observed if len(observed) else [1],return_counts=True)
            for seed in (1701,2701,3701):
                rng=np.random.default_rng(seed);mask=np.zeros(len(values),bool)
                for begin in rng.permutation(np.arange(1,len(values)-1)):
                    size=int(rng.choice(choices,p=counts/counts.sum()));end=begin+size
                    if end>=len(values) or not visible[begin-1:end+1].all() or mask[max(0,begin-1):end+1].any():continue
                    mask[begin:end]=True
                    if mask.sum()>=max(1,int(visible.sum()*.1)):break
                if not mask.any():continue
                truth=values[mask].copy();part_masked=part.copy(deep=True)
                part_masked[var].values[mask]=np.nan
                local=replace(context,sources=(EcoDataBundle(part_masked),),validation_reference=None,validation_role=None)
                panel=dict(group=str(group),seed=seed,context=local,mask=mask,truth=truth)
                (self.confirm if group==groups[-1] else self.search).append(panel)
        if not self.search or not self.confirm:
            raise ValueError('No finite search/confirmation references; do not invent accuracy')
        self.protocol=dict(kind='visible_reconstruction',objective='mean_calendar_window_RMSE',
            search_groups=sorted({p['group'] for p in self.search}),
            confirmation_groups=sorted({p['group'] for p in self.confirm}),
            seeds=[1701,2701,3701],cohort='All candidates share frozen masks; only originally finite values are references',
            confirmation_rule='Each confirmation panel no worse and mean strictly better than search-frozen best single algorithm; otherwise retain baseline',
            model_sensitivity='UNKNOWN',unknown_true_error='NOT_ASSESSED')

    def terminal(self,dataset,panel):
        var=self.variable;root=panel['context'].sources[0].dataset
        if var not in dataset:raise ValueError('Output variable absent')
        from ecodata.evaluation.metrics import align_score_fields
        actual,original=align_score_fields(dataset[var],root[var])
        if actual.attrs.get('units')!=original.attrs.get('units'):
            raise ValueError('Output unit is unknown or changed without conversion')
        if actual.attrs.get('temporal_semantics')!=original.attrs.get('temporal_semantics'):
            raise ValueError('Daily interval meaning changed')
        output=dataset.reindex({dim:original[dim] for dim in original.dims}).copy(deep=True)
        output[var]=actual.copy(deep=True);a=output[var].values
        known=np.isfinite(original.values);a[known]=original.values[known]
        if not np.isfinite(a).all():raise ValueError('Incomplete output; no successful-subset scoring')
        if panel['context'].model_constraints.get('nonnegative') and (a<0).any():
            raise ValueError('Negative output violates explicit task contract')
        return output

    def metrics(self,outputs,panels=None):
        panels=self.search if panels is None else panels;rows=[]
        for ds,panel in zip(outputs,panels):
            product=self.terminal(ds,panel);pred=product[self.variable].values[:,0,0][panel['mask']]
            error=pred-panel['truth'];rows.append(dict(group=panel['group'],seed=panel['seed'],
                RMSE=float(np.sqrt(np.mean(error*error))),MAE=float(abs(error).mean()),Bias=float(error.mean()),
                n=len(error),prediction=pred.tolist()))
        windows=pd.DataFrame(rows).groupby('group').RMSE.mean()
        return dict(objective=float(windows.mean()),RMSE=float(windows.mean()),
            window_RMSE=windows.to_dict(),window_std=float(windows.std(ddof=0)),panels=rows,
            score_basis='Measured equal calendar-window mean RMSE; no portrait weights')


def protect_observed(output,source,variable):
    """Preserve finite visible anchors even when target dates include gaps."""
    for axis in ('lat','lon'):
        if not np.array_equal(source[axis],output[axis]):raise ValueError('Observed protection needs the identical spatial grid')
    if not pd.DatetimeIndex(source.time.values).isin(output.time.values).all():raise ValueError('Visible dates absent from deployment targets')
    visible=source[variable].reindex(time=output.time)
    result=output.copy()
    result[variable]=xr.where(np.isfinite(visible),visible,output[variable])
    result[variable].attrs=dict(source[variable].attrs)
    result.attrs.update(protected_observed_source=source.attrs.get('source_id'),fusion_method='observations_preserved_reconstruction')
    return result


class Executor:
    """One cache per immutable cohort; adapters never receive reference values."""
    def __init__(self,context,registry,*,account=None,phase='search',resource_acquisition=None,
                 defer_resource_preparation=False):
        from ecodata.algorithms.task_resources import resolve_context_resources

        self.context = context if defer_resource_preparation else resolve_context_resources(context)
        self.registry=registry;self.adapters={};self.calls=0
        self.defer_resource_preparation = defer_resource_preparation
        self.resource_acquisition = resource_acquisition
        self.resource_acquisition_attempts = 0
        context=self.context
        self.account=account;self.phase=phase
        self.context_resources={}
        if context.observations is not None:self.context_resources['observations']=context.observations
        if context.auxiliaries:self.context_resources['auxiliaries']=context.auxiliaries
        for name in ('training_reference','historical_simulation','prior_resources','degradation_operator','coarse_reference','target_grid','entity_history','reconstruction'):
            if name in context.parameters:self.context_resources[name]=context.parameters[name]
        self.adapters['resource.context','run']=NodeAdapter({}, {'resource':Port('task_resource',('role',))},
            lambda inputs,params,external:{'resource':external['resource:'+params['resource']]})
        def source(_inputs,params,external):return {'field':external[params['source']]}
        self.adapters['source','run']=NodeAdapter({}, {'field':Port('working_field',('contract',))},source)
        self.adapters['resource.state','run']=NodeAdapter({}, {'state':Port('fitted_state',('source_id','training_end'))},
            lambda inputs,params,external:{'state':external['fitted_state']})
        self.adapters['resource.conditioning_observations','run']=NodeAdapter({},
            {'observations':Port('conditioning_observations',('units',))},
            lambda inputs,params,external:{'observations':external['conditioning_observations']})
        def update(inputs,parameters,external):
            from ecodata.fusion.observation_state import update_state
            token=self.account.before('resource.observation_state_update',self.phase,parameters,
                graph=self.current_sink,requires_training=True) if self.account is not None else None
            self.calls+=1
            try:
                state,report=update_state(inputs['prior'].value,inputs['background'].value.dataset,
                    inputs['observations'].value,self.context.variable,parameters['policy'])
            except Exception as exc:
                if self.account is not None:self.account.after(token,error=exc)
                raise
            else:
                if self.account is not None:self.account.after(token)
            return {'state':Artifact('fitted_state',state,dict(source_id=state.attrs['calibration_source_id'],
                training_end=state.attrs['training_end'],producer='resource.observation_state_update',report=report))}
        self.adapters['resource.observation_state_update','run']=NodeAdapter(
            {'prior':Port('fitted_state',('source_id','training_end')),'background':Port('working_field',('contract',)),
             'observations':Port('conditioning_observations',('units',))},
            {'state':Port('fitted_state',('source_id','training_end'))},update)
        self.engine=NumericalDAGExecutor(self.adapters,version=CONTRACT)

    def execute(self,records,sink, *, measure_variable=None):
        # Search records contain sibling proposals, including failed branches.
        # Only the requested subgraph may supply adapters and named channels.
        reachable=set()
        pending=[sink]
        while pending:
            key=pending.pop()
            if key not in reachable:
                reachable.add(key)
                pending.extend(records[key]['parents'])
        records={key:row for key,row in records.items() if key in reachable}
        self.current_sink=sink
        self.named_targets = {self.registry.get(row["operation"]).spec.output_contract.get("variable")
                              for row in records.values() if row["operation"] != "source"} - {None}
        for row in records.values():
            if row['operation']=='source':continue
            identifier=row['operation'];arity=len(row['parents']);mode='arity_'+str(arity)
            from ecodata.algorithms.series_fusion import PriorSeriesCalibration

            plugin = self.registry.get(identifier)
            contract=plugin.spec.input_contract
            resource_names=[name for name in self.context_resources
                            if name not in {'entity_history','reconstruction'} or name in contract.get('requires_resources',())]
            needs_state=(isinstance(plugin,PriorSeriesCalibration)
                or bool(contract.get('requires_fitted_state') and 'entity_history' not in contract.get('requires_resources',())))
            state_required=needs_state and self.context.parameters.get('fitted_state') is not None
            if (identifier,mode) in self.adapters:continue
            def compute(inputs,parameters,external,identifier=identifier,arity=arity,state_required=state_required,resource_names=resource_names):
                resources={name:inputs['resource_'+name].value for name in resource_names}
                for name in self.registry.get(identifier).spec.input_contract.get('task_bound_parameters', ()):
                    declared = self.context.parameters.get(name, self.context.model_constraints.get(name))
                    if declared is None or (name in parameters and canonical(parameters[name]) != canonical(declared)):
                        raise ValueError('Task-bound parameter missing or changed by candidate: '+name)
                scientific={k:v for k,v in self.context.parameters.items() if k not in self.context_resources and k!='fitted_state'}
                for name in self.registry.get(identifier).spec.input_contract.get('task_bound_parameters', ()):
                    scientific[name] = self.context.parameters.get(name, self.context.model_constraints.get(name))
                scientific.update({k:v for k,v in resources.items() if k not in {'observations','auxiliaries'}})
                context=replace(self.context,sources=tuple(inputs['p'+str(i)].value for i in range(arity)),
                    semantic_type=inputs['p0'].metadata.get('output_semantic_type', self.context.semantic_type),
                    observations=resources.get('observations'),auxiliaries=resources.get('auxiliaries',()),
                    parameters=dict(scientific,**{k:v for k,v in parameters.items()
                                                   if k not in {"mode", "_ape_resources"}}),
                    validation_reference=None)
                if state_required:
                    context=replace(context,parameters=dict(context.parameters,fitted_state=inputs['state'].value,
                        _observation_state_bound=inputs['state'].metadata.get('producer')=='resource.observation_state_update'))
                plugin=self.registry.get(identifier)
                named_output = plugin.spec.output_contract.get("variable")
                if named_output and self.context.variable in self.named_targets:
                    context = replace(context, variable=named_output)
                elif context.variable in self.named_targets and all(context.variable not in s.dataset for s in context.sources):
                    # Preprocessing the inputs of a feature-producing node uses
                    # the actual bound channel. Mixed channels require explicit ports.
                    channels = {s.dataset.attrs.get("workflow_field_name") for s in context.sources}
                    if len(channels) == 1:
                        channel = channels.pop()
                        if channel and all(channel in s.dataset for s in context.sources):
                            context = replace(context, variable=channel)
                from .dag import DAGError
                from ecodata.algorithms.task_resources import missing_resource_reasons, required_resources, resolve_context_resources
                roles = required_resources(plugin.spec)
                prepare_edge = not self.defer_resource_preparation or parameters.get("_ape_resources") is True
                if (identifier == "bridge.points_to_grid"
                        and len(context.sources) == 1
                        and (context.target_lat is None or context.target_lon is None)):
                    from ecodata.algorithms.task_resources import bind_edge_target

                    context = bind_edge_target(context, self.resource_acquisition if prepare_edge else None)
                if prepare_edge:
                    context = resolve_context_resources(context, roles)
                if (prepare_edge and self.resource_acquisition is not None and "fitted_state" in roles
                        and context.parameters.get("fitted_state") is None):
                    from .task_resources import acquire_edge_training

                    context = acquire_edge_training(self, context)
                missing = missing_resource_reasons(context, roles)
                if missing:
                    raise DAGError('Missing required resource edges: ' + '; '.join(missing),
                                   details={"kind": "missing_resource", "requirements": missing,
                                            "resource_preparation": context.parameters.get("resource_preparation", {})})
                declared = plugin.spec.input_contract.get('ports')
                rebound = None
                roles_declared = plugin.spec.input_contract.get("source_roles", ())
                if declared or (arity == 2 and len(roles_declared) == 2):
                    from .port_contracts import contract_for_spec

                    ports = list(contract_for_spec(plugin.spec, plugin).input_ports.values())
                    states = PortState.from_context(context)
                    # Use only already authorized parents with distinct declared roles.
                    # A positional parameter would make automatic reordering ambiguous.
                    if (len(ports) == len(states) == 2 and all(port.role != "input" for port in ports)
                            and ports[0].role != ports[1].role and "primary_index" not in parameters
                            and not any(port_compatible(state, port)[0] for state, port in zip(states, ports))
                            and all(port_compatible(state, port)[0] for state, port in zip(reversed(states), ports))):
                        context = replace(context, sources=tuple(reversed(context.sources)),
                            semantic_type=inputs['p1'].metadata.get('output_semantic_type', self.context.semantic_type))
                        states = list(reversed(states))
                        rebound = [dict(port=port.name, role=port.role, previous_parent=1-index,
                                       source=state.source_id) for index,(port,state) in enumerate(zip(ports,states))]
                    for position, state in enumerate(states if declared else ()):
                        _, failures = port_compatible(state, ports[min(position, len(ports)-1)])
                        if failures:
                            expected = ports[min(position, len(ports)-1)]
                            raise DAGError('Actual parent contract at parent ' + str(position) + ': ' + ', '.join(failures),
                                           details=dict(kind="input_contract", actual_inputs={expected.name: state.model_dump()},
                                                        expected_inputs={expected.name: expected.model_dump()}))
                if identifier == "temporal.xclim_statistics" and "ape_daily_window" in context.parameters:
                    from ecodata.core.exceptions import SchemaError

                    policy = self.resource_acquisition or {}
                    paths = {name: policy[name] for name in
                             ("resource_catalog_directory", "historical_resource_directory", "previous_product_directory")
                             if policy.get(name)}
                    context = replace(context, parameters={**context.parameters, **paths})
                    try:
                        context = plugin.prepare_daily_input(context, record_use=True)
                    except (SchemaError, KeyError, TypeError, ValueError) as exc:
                        raise DAGError(str(exc), details={"kind": "missing_resource", "requirements": [str(exc)]}) from exc
                    context = replace(context, parameters={key: value for key, value in context.parameters.items()
                                                           if key != "ape_daily_window"})
                check=plugin.compatibility(context)
                if not check.eligible:
                    raise DAGError('Actual parent contract: '+str(check.reasons),
                                   details=dict(kind="input_contract",
                                                expected_inputs=dict(ports=plugin.spec.input_contract.get("ports", {}),
                                                    parameters={key: parameters[key] for key in
                                                                ("target_unit", "target_time_frequency", "target_crs")
                                                                if key in parameters})))
                token=self.account.before(identifier,self.phase,parameters,graph=self.current_sink,requires_training=plugin.spec.requires_training) if self.account is not None else None
                self.calls+=1
                try:
                    result=plugin.run(context)
                except Exception as exc:
                    if self.account is not None:self.account.after(token,error=exc)
                    if isinstance(exc, AttributeError) and getattr(exc, "name", None) == "time":
                        fields = [dict(dimensions=dict(s.dataset.sizes), coordinates=list(s.dataset.coords),
                                       fields=list(s.dataset.data_vars)) for s in context.sources]
                        raise DAGError("Algorithm expected time on its input or intermediate result",
                                       details=dict(kind="time_coordinate_missing",
                                                    bound_fields=fields, bound_resource_roles=sorted(resources))) from exc
                    raise
                else:
                    if self.account is not None:self.account.after(token)
                if rebound:
                    result = replace(result, report=dict(result.report, verified_port_rebinding=rebound))
                dataset=result.data.dataset
                root=context.sources[0].dataset
                if arity == 1 and identifier.startswith(("format.", "quality.", "constraint.")):
                    from ecodata.core.recovery import restore_unchanged_field

                    dataset, recovered = restore_unchanged_field(root, dataset, context.variable)
                    if recovered:
                        provenance = root.attrs.get("source_provenance") or root.attrs.get("source_id")
                        recovery = dict(status="VERIFIED", restored=recovered, field=context.variable,
                                        source=provenance, basis="unchanged values and matching retained coordinates")
                        history = list(result.report.get("metadata_recovery", ()))
                        result = replace(result, data=EcoDataBundle(dataset, result.data.history),
                                         report=dict(result.report, metadata_recovery=[*history, recovery]))
                if ('time_bounds' in root and 'time' in root.coords and 'time_bounds' in dataset and
                        'time' in dataset.coords and dataset.time_bounds.shape==(dataset.sizes['time'],2)):
                    for anchor in (0,1):
                        if np.array_equal(root.time.values,root.time_bounds.values[:,anchor]):
                            labels=dataset.time_bounds.values[:,anchor]
                            if not np.array_equal(dataset.time.values,labels):
                                dataset=dataset.assign_coords(time=labels)
                                result=replace(result,data=EcoDataBundle(dataset,result.data.history),
                                    report=dict(result.report,interval_label_anchor=anchor))
                            break
                if context.variable in dataset:
                    field=dataset[context.variable]
                    if set(field.dims)=={'time','lat','lon'} and field.dims!=('time','lat','lon'):
                        dataset=dataset.copy();dataset[context.variable]=field.transpose('time','lat','lon')
                        result=replace(result,data=EcoDataBundle(dataset,result.data.history),
                            report=dict(result.report,axis_order_normalized='time,lat,lon; values unchanged'))
                output_semantic = plugin.spec.output_contract.get('semantic_type', context.semantic_type)
                state = PortState.from_dataset(dataset, context.variable, semantic_type=output_semantic)
                declaration = plugin.spec.output_contract.get('port')
                if declaration:
                    _, failures = port_compatible(state, PortSpec(name='output', **declaration))
                    if failures:
                        raise DAGError('Actual output contract: ' + ', '.join(failures),
                                       details=dict(kind="output_contract", actual_inputs={"output": state.model_dump()},
                                                    expected_inputs={"output": declaration}))
                return {'field':Artifact('working_field',result.data,dict(contract=CONTRACT,algorithm=identifier,
                    report=result.report, field_state=state.model_dump(), output_semantic_type=output_semantic,
                    task_resources=context.parameters.get('resource_preparation',{})))}
            self.adapters[identifier,mode]=NodeAdapter(
                dict({'p'+str(i):Port('working_field',('contract',)) for i in range(arity)},
                    **{'resource_'+name:Port('task_resource',('role',)) for name in resource_names},
                    **({'state':Port('fitted_state',('source_id','training_end'))} if state_required else {})),
                {'field':Port('working_field',('contract',))},compute)
            self.engine.adapters[identifier,mode]=self.adapters[identifier,mode]
        nodes=[];visited=set()
        def visit(key):
            if key in visited:return
            row=records[key]
            for parent in row['parents']:visit(parent)
            params=dict(row['parameters'])
            if row['operation']!='source':params['mode']='arity_'+str(len(row['parents']))
            bindings={'p'+str(i):(p,'field') for i,p in enumerate(row['parents'])}
            if row['operation']!='source':
                from .contracts import accepts_source_count
                contract=self.registry.get(row['operation']).spec.input_contract
                if len(set(row['parents']))!=len(row['parents']):raise ValueError('Duplicate source parent edge: '+row['operation'])
                if not accepts_source_count(contract,len(row['parents'])):
                    raise ValueError('Parent arity conflict: '+row['operation'])
                for name in self.context_resources:
                    if 'resource_'+name not in self.adapters[row['operation'],params['mode']].inputs:continue
                    resource='__resource_'+name
                    if resource not in visited:
                        nodes.append(Node(resource,'resource.context',parameters={'resource':name}));visited.add(resource)
                    bindings['resource_'+name]=(resource,'resource')
            if row['operation']!='source' and 'state' in self.adapters[row['operation'],params['mode']].inputs:
                if '__fitted_state' not in visited:
                    nodes.append(Node('__fitted_state','resource.state',parameters={'source':'fitted_state'}))
                    visited.add('__fitted_state')
                bindings['state']=('__fitted_state','state')
                policy=self.context.parameters.get('observation_state_update')
                if policy:
                    if '__observation_state' not in visited:
                        state=self.context.parameters['fitted_state']
                        index=next((i for i,b in enumerate(self.context.sources)
                            if b.dataset.attrs.get('source_id')==state.attrs.get('calibration_source_id')),None)
                        if index is None:raise ValueError('Observation-state background binding missing')
                        root='s'+str(index);visit(root)
                        nodes.append(Node('__conditioning','resource.conditioning_observations',parameters={'source':'conditioning_observations'}))
                        nodes.append(Node('__observation_state','resource.observation_state_update',
                            inputs=dict(prior=('__fitted_state','state'),background=(root,'field'),
                                observations=('__conditioning','observations')),parameters=dict(policy=policy)))
                        visited.update({'__conditioning','__observation_state'})
                    bindings['state']=('__observation_state','state')
            nodes.append(Node(key,row['operation'],inputs=bindings,parameters=params))
            visited.add(key)
        visit(sink)
        external={'source'+str(i):Artifact('working_field',source,dict(contract=CONTRACT,
                    field_state=PortState.from_dataset(source.dataset,self.context.variable,
                                                       semantic_type=self.context.semantic_type).model_dump()))
                  for i,source in enumerate(self.context.sources)}
        external.update({'resource:'+name:Artifact('task_resource',value,dict(role=name))
                         for name,value in self.context_resources.items()})
        if '__fitted_state' in visited:
            state=self.context.parameters.get('fitted_state')
            if state is None:raise ValueError('Missing actual fitted-state parent')
            external['fitted_state']=Artifact('fitted_state',state,
                dict(source_id=state.attrs.get('calibration_source_id'),training_end=state.attrs.get('training_end')))
        if '__conditioning' in visited:
            if self.context.observations is None:raise ValueError('Actual conditioning observations missing')
            external['conditioning_observations']=Artifact('conditioning_observations',self.context.observations,
                dict(units=self.context.sources[0].dataset[self.context.variable].attrs.get('units')))
        result=self.engine.run(nodes,sink,external=external)
        if measure_variable is not None:
            for step in result['trace']:
                field = result['intermediates'][step['node']].get('field')
                if field is not None and measure_variable in field.value.dataset:
                    values = field.value.dataset[measure_variable].values
                    finite = int(np.count_nonzero(np.isfinite(values)))
                    step['output_coverage'] = dict(values=int(values.size), nonfinite=int(values.size) - finite)
        return result['outputs']['field'].value.dataset,result['trace']


def parameter_variants(spec,parents,variable):
    domains=spec.input_contract.get('parameter_domains',{});choices={}
    for key,value in domains.items():
        if isinstance(value,list):choices[key]=value
        elif isinstance(value,dict) and value.get('source')=='observed_missing_run_lengths':
            lengths=set()
            for ds in parents:
                if variable in ds and ds[variable].dims==('time','lat','lon'):
                    lengths.update(int(x) for x in gap_lengths(ds[variable].values[:,0,0]) if x>0)
            choices[key]=[None,*sorted(lengths)]
        else:raise ValueError('Parameter domain not executable: '+key)
    for values in product(*(choices[k] for k in choices)):
        yield {k:v for k,v in zip(choices,values) if v is not None}


def submit(inputs,request,evaluation,folder,*,budget,seed=11,progress=None):
    from ecodata.algorithms.platform_search import parse_inputs,platform_registry,make_context
    from ecodata.algorithms.profile_matching import prepare_model_request,validate_model_context
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);started=perf_counter()
    if any((folder/n).exists() for n in ('request.json','summary.json')):raise ValueError('Immutable autonomous request already exists')
    if 'composition' in request:raise ValueError('Autonomous mode forbids hand-authored composition pools')
    parsed,audit=parse_inputs(inputs);registry=platform_registry()
    req=dict(request)
    if 'model_profile' in request:req,model=prepare_model_request(request)
    else:model=None
    context,quality,_=make_context(parsed,req)
    if model is not None:validate_model_context(context,model)
    if len(context.sources)!=1:
        raise ValueError('Automatic recovery assessment needs one observed source; no fabricated multisource reference')
    assessment=RecoveryAssessment(context)
    specs=registry.specs();catalog=[dict(spec=s.as_dict(),used_for_screening='actual compatibility only',
        parameter_coverage='DECLARED' if 'parameter_domains' in s.input_contract else 'DEFAULT_ONLY_UNDOCUMENTED_DOMAIN',
        source_arity=s.input_contract.get('source_arity','UNDECLARED_EXPLORED_WITH_RESOURCE_BUDGET')) for s in specs]
    save(folder/'catalog.json',catalog)
    for i,p in enumerate(assessment.search+assessment.confirm):
        p['context'].sources[0].dataset.to_netcdf(folder/('cohort_'+str(i)+'.nc'),engine='h5netcdf')
    save(folder/'request.json',dict(version=CONTRACT,request=request,inputs=audit,quality=quality,model=model,
        protocol=assessment.protocol,budget=budget,algorithm_count=len(specs),handwritten_pool=False,
        max_depth=None,max_algorithms=None,confirmation_not_visible_to_search=True,soft_portrait_score_used=False))
    source_record=dict(operation='source',parents=[],parameters=dict(source='source0'))
    records={'s0':source_record};levels={1:['s0']}
    contexts=[p['context'] for p in assessment.search];executors=[Executor(c,registry) for c in contexts]
    states={'s0':[c.sources[0].dataset for c in contexts]};rows=[];aliases=[];seen={}
    attempts=0;candidate_count=0;depth=2;stop=None;best=None;baseline=None;unresolved_contract=False
    limits=dict(wall_seconds=float(budget.get('wall_seconds',180)),proposals=int(budget.get('proposal_limit',3000)),
        executions=int(budget.get('objective_limit',80)))
    if any(v<=0 for v in limits.values()):raise ValueError('Positive resource budgets required')
    ledger=(folder/'attempts.jsonl').open('x',encoding='utf-8')
    def exhausted():
        return perf_counter()-started>=limits['wall_seconds'] or attempts>=limits['proposals'] or candidate_count>=limits['executions']
    def execution_budget_used():
        return perf_counter()-started>=limits['wall_seconds'] or candidate_count>=limits['executions']
    def log(row):ledger.write(json.dumps(row,ensure_ascii=False,default=str)+'\n');ledger.flush()
    available=[s for s in specs if s.status=='available' and s.category!='validation']
    declared=bool(available) and all(isinstance(s.input_contract.get('source_arity'),int) and s.input_contract['source_arity']>=1
        and 'parameter_domains' in s.input_contract and s.input_contract.get('deterministic') is True
        and s.input_contract.get('state_complete') is True for s in available)
    def actions(arity,size):
        def producer(spec):
            from .contracts import accepts_source_count
            if not accepts_source_count(spec.input_contract,arity):return
            for sizes in positive_compositions(size-1,arity):
                if any(s not in levels for s in sizes):continue
                for parents in product(*(list(levels[s]) for s in sizes)):
                    if len(set(parents))!=len(parents):continue
                    parent_data=[states[key][panel] for key in parents for panel in range(len(contexts))]
                    try:
                        for parameters in parameter_variants(spec,parent_data,context.variable):
                            yield spec,parents,parameters,None
                    except Exception as exc:yield spec,parents,{},str(exc)
        yield from round_robin([producer(spec) for spec in available])
    def evaluate(spec, requested, parents, parameters, bridges, tree_size):
        nonlocal candidate_count, best, baseline
        candidate_count+=1;key='g'+str(candidate_count)
        records[key]=dict(operation=spec.id,parents=list(parents),parameters=parameters)
        row=dict(key=key,algorithm=spec.id,parents=list(parents),parameters=parameters,tree_nodes=tree_size,algorithm_nodes=algorithm_nodes(records,key))
        if bridges:
            row.update(planner='APE', requested_parents=list(requested), bridge_steps=bridges)
        outputs=[];traces=[];begin=perf_counter()
        try:
            for engine in executors:
                ds,trace=engine.execute(records,key);outputs.append(ds);traces.append(trace)
            row['execution_status']='PASS'
            try:row['metrics']=assessment.metrics(outputs);row['status']='ELIGIBLE_OUTPUT'
            except Exception as exc:row.update(status='INTERMEDIATE_ONLY',terminal_reason=str(exc))
            fingerprint=canonical([Artifact('state',EcoDataBundle(ds)).fingerprint() for ds in outputs])
            equivalent=seen.get(fingerprint)
            if equivalent is None:
                seen[fingerprint]=key;states[key]=outputs;levels.setdefault(tree_size,[]).append(key)
            else:row['equivalent_state']=equivalent;aliases.append(dict(alias=key,representative=equivalent))
            if row['status']=='ELIGIBLE_OUTPUT':
                ranking=(row['metrics']['objective'],row['algorithm_nodes'],key)
                if best is None or ranking<(best['metrics']['objective'],best['algorithm_nodes'],best['key']):best=row
                if row['algorithm_nodes']==1 and (baseline is None or ranking<(baseline['metrics']['objective'],baseline['algorithm_nodes'],baseline['key'])):baseline=row
        except Exception as exc:row.update(status='EXECUTION_FAILED',error=str(exc),trace=getattr(exc,'trace',[]))
        row.update(seconds=perf_counter()-begin,panel_traces=traces);rows.append(row);log(row)
        save(folder/'candidates'/(key+'.json'),row)
        if progress:progress(dict(candidate=key,status=row['status'],attempts=attempts))
        return row['status'] != 'EXECUTION_FAILED'

    def tree_size(key):
        return 1 + sum(tree_size(parent) for parent in records[key]['parents'])
    try:
        while not exhausted():
            if not available:stop='NO_AVAILABLE_ALGORITHMS';break
            for spec,parents,parameters,error in round_robin([actions(arity,depth) for arity in range(1,depth)]):
                if exhausted():break
                if error is not None:
                    unresolved_contract=True
                    attempts+=1;log(dict(algorithm=spec.id,parents=parents,status='DOMAIN_UNKNOWN',error=error));continue
                local_context=replace(contexts[0],sources=tuple(EcoDataBundle(states[p][0]) for p in parents),
                    parameters=dict(contexts[0].parameters,**parameters),validation_reference=None,validation_role=None)
                diagnostics={}
                try:
                    routes=candidate_record_routes(registry,local_context,spec.id,parameters,parents,records,diagnostics,execution_budget_used)
                    attempts+=1
                    attempted=False
                    for bound,bridges in routes:
                        if execution_budget_used():
                            break
                        if attempted:
                            if exhausted():break
                            attempts+=1
                        attempted=True
                        size=1+sum(tree_size(parent) for parent in bound) if bridges else depth
                        if evaluate(spec,parents,bound,parameters,bridges,size):
                            break
                    if not attempted:
                        status=('SEARCH_BUDGET_EXHAUSTED' if execution_budget_used() else
                                'PLANNING_FAILED' if diagnostics.get('planning_status')=='APE_FAILED' else 'INCOMPATIBLE')
                        log(dict(algorithm=spec.id,parents=parents,parameters=parameters,status=status,**diagnostics))
                    if diagnostics.get('planning_status')=='APE_FAILED':
                        unresolved_contract=True
                except Exception as exc:
                    unresolved_contract=True
                    log(dict(algorithm=spec.id,parents=parents,parameters=parameters,status='CONTRACT_ERROR',error=str(exc)))
            if exhausted():stop='RESOURCE_BUDGET_EXHAUSTED';break
            maximum=max(levels)
            if declared and depth>=max(s.input_contract['source_arity'] for s in available)*maximum+1:
                stop='FINITE_STATE_SPACE_CLOSED';break
            depth+=1
    finally:ledger.close()
    global_certificate=bool(stop=='FINITE_STATE_SPACE_CLOSED' and declared and not unresolved_contract)
    chosen=best;confirmation=[];confirmation_calls=0;deployment_calls=0
    if best is not None:
        for label,row in [('empirical_best',best),('best_single',baseline)]:
            if row is None:continue
            outputs=[]
            try:
                for panel in assessment.confirm:
                    engine=Executor(panel['context'],registry)
                    outputs.append(engine.execute(records,row['key'])[0]);confirmation_calls+=engine.calls
                confirmation.append(dict(label=label,key=row['key'],status='PASS',metrics=assessment.metrics(outputs,assessment.confirm)))
            except Exception as exc:confirmation.append(dict(label=label,key=row['key'],status='FAIL',error=str(exc)))
        a=next((r for r in confirmation if r['label']=='empirical_best' and r['status']=='PASS'),None)
        b=next((r for r in confirmation if r['label']=='best_single' and r['status']=='PASS'),None)
        if baseline is not None and b is not None:
            supported=a is not None and all(x['RMSE']<=y['RMSE']+1e-12 for x,y in zip(a['metrics']['panels'],b['metrics']['panels'])) and a['metrics']['objective']<b['metrics']['objective']-1e-12
            if not supported:chosen=baseline
        elif a is None:chosen=None
    output_path=None
    if chosen is not None:
        deployment_engine=Executor(context,registry)
        deployment=deployment_engine.execute(records,chosen['key'])[0];deployment_calls=deployment_engine.calls
        deployment=assessment.terminal(deployment,dict(context=context))
        output_path=folder/'product.nc';clean(deployment).to_netcdf(output_path,engine='h5netcdf')
        with xr.open_dataset(output_path) as read:xr.testing.assert_allclose(clean(deployment),read.load())
        if evaluation is not None:independent=evaluation(deployment)
        else:independent=None
    else:independent=None
    save(folder/'graphs.json',records);save(folder/'aliases.json',aliases)
    selected_graph=[]
    if chosen:
        reached=set()
        def collect(key):
            if key in reached:return
            reached.add(key)
            for parent in records[key]['parents']:collect(parent)
            selected_graph.append(dict(id=key,**records[key]))
        collect(chosen['key'])
    result=dict(service='PlatformSearch/Autonomous',version=CONTRACT,status='PASS' if chosen else 'NO_ELIGIBLE_RESULT',
        registry_algorithms=len(specs),available_registry_algorithms=len(available),attempts=attempts,
        executed_candidates=candidate_count,unique_working_states=len(states),completed_tree_size=depth,
        kernel_calls=sum(e.calls for e in executors)+confirmation_calls+deployment_calls,state_aliases=len(aliases),
        search_kernel_calls=sum(e.calls for e in executors),confirmation_kernel_calls=confirmation_calls,
        deployment_kernel_calls=deployment_calls,scheduler='Complexity-layered round-robin across arities and registered producers',
        failed_candidates=sum(r['status']=='EXECUTION_FAILED' for r in rows),
        unbounded_or_undocumented_contracts=not declared,handwritten_pool=False,max_depth=None,
        stop_reason=stop or 'RESOURCE_BUDGET_EXHAUSTED',complete_space=global_certificate,
        certification='MEASURED_FINITE_STATE_OBJECTIVE_OPTIMUM' if global_certificate else 'NOT_CERTIFIED_CURRENT_BEST_ONLY',
        empirical_best=best,best_single=baseline,selected_key=chosen['key'] if chosen else None,
        confirmation=confirmation,confirmation_used_for_selection=True,independent_test_used_for_selection=False,
        product=str(output_path) if output_path else None,independent_evaluation=independent,
        best=dict(chosen,product=str(output_path),file_readback='PASS',graph=selected_graph) if chosen else None,
        counts=dict(real_executions=candidate_count,unique_states=len(states),proposals=attempts),
        evaluation_protocol=assessment.protocol,
        protocol=assessment.protocol,objective_definition='Same mean-window RMSE for every candidate and empirical-best ranking',
        soft_portrait_score_used=False,true_unknown_error_global_optimum='NOT_PROVEN',
        scope='Open registry/DAG exploration for timed single-source recovery; other assessment tasks require explicit empirical protocol',
        resource_boundary='Budgets checked between kernels; third-party kernel hard isolation not implemented',
        total_seconds=perf_counter()-started)
    save(folder/'summary.json',result)
    return result
