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
        for name in ('training_reference','historical_simulation','prior_resources','degradation_operator','coarse_reference','target_grid','cubic_target_grid','raster_cubic_target_grid','station_interpolation_target_grid','gp_pressure_observations','gp_universal_observations','gp_independent_station_observations','edk_independent_station_observations','qa_independent_station_observations','rf_background_independent_station_observations','rf_joint_independent_station_observations','rf_joint_independent_weather','entity_history','reconstruction'):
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

    def execute(self,records,sink, *, measure_variable=None, keep_bundle=False):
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
                            if (name not in {'entity_history','reconstruction'} or name in contract.get('requires_resources',()))
                            and (name != 'cubic_target_grid' or identifier in
                                 {'spatial.xarray_cubic','raster_task.spatial.xarray_cubic'})
                            and (name != 'raster_cubic_target_grid' or identifier == 'raster_task.spatial.xarray_cubic')
                            and (name not in {'station_interpolation_target_grid','gp_pressure_observations','gp_universal_observations','gp_independent_station_observations','edk_independent_station_observations','qa_independent_station_observations','rf_background_independent_station_observations','rf_joint_independent_station_observations','rf_joint_independent_weather'}
                                 or name in contract.get('optional_resources', ()))]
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
                                                   if k not in {"mode", "_ape_resources", "_training_replay_prefix", "_station_grid_prefix"}}),
                    validation_reference=None)
                if state_required:
                    context=replace(context,parameters=dict(context.parameters,fitted_state=inputs['state'].value,
                        _observation_state_bound=inputs['state'].metadata.get('producer')=='resource.observation_state_update'))
                if identifier == "raster_task.coarse_consistency":
                    from .qp_affine_coarse_anchor import ANCHOR, INDEX, OPTION

                    scoped = dict(context.parameters)
                    scoped.pop(ANCHOR, None)
                    if parameters.get(OPTION) is True and isinstance(parameters.get(INDEX), int):
                        scoped[ANCHOR] = self.context.sources[parameters[INDEX]].dataset
                    context = replace(context, parameters=scoped)
                plugin=self.registry.get(identifier)
                from .monthly_extreme_prior import KEY as MONTHLY_EXTREME, CONSUMERS as MONTHLY_PRIORS, bind as bind_monthly_extreme

                if identifier in MONTHLY_PRIORS or identifier=="reconstruction.daily_month_mean":
                    from .dag import DAGError
                    from ecodata.core.exceptions import SchemaError

                    if scope := parameters.get(MONTHLY_EXTREME):
                        try:
                            context=bind_monthly_extreme(context,self.context,scope,
                                     self.registry.get("reconstruction.daily_month_mean"))
                        except (ValueError,TypeError,IndexError,KeyError,SchemaError) as exc:
                            raise DAGError(str(exc),details={"kind":"input_contract"}) from exc
                if identifier in {"fusion.spatiotemporal_detail","fusion.station_grid_ratio"}:
                    from .detail_station_ratio_replay import KEY as DETAIL_GAUGE, native_target, bind as bind_detail_gauge

                    from .dag import DAGError
                    from ecodata.core.exceptions import SchemaError

                    scope=parameters.get(DETAIL_GAUGE)
                    try:
                        if scope is True and identifier=="fusion.spatiotemporal_detail":
                            context=native_target(context)
                        elif isinstance(scope,dict) and identifier=="fusion.station_grid_ratio":
                            context=bind_detail_gauge(context,self.context,scope,self.registry.get("fusion.spatiotemporal_detail"))
                    except (ValueError,TypeError,IndexError,KeyError,SchemaError) as exc:
                        raise DAGError(str(exc),details={"kind":"input_contract"}) from exc
                if identifier=="downscale.qp":
                    from .qp_forest_prior import KEY as QP_FOREST_PRIOR, PARENTS as QP_FORESTS

                    parent=inputs["p0"].metadata.get("algorithm") if arity==1 else None
                    context=replace(context,parameters={**context.parameters,
                                    QP_FOREST_PRIOR:parent if parent in QP_FORESTS else None})
                if identifier in {"fusion.spatiotemporal_detail", "downscale.qp"}:
                    from .detail_qp_area import KEY as DETAIL_QP, RAW as RAW_QP, native_detail_context, verified_area
                    from .native_nearest_edk import _identity

                    spec=parameters.get(DETAIL_QP)
                    raw=parameters.get(RAW_QP)
                    forwarded={k:v for k,v in context.parameters.items() if k not in (DETAIL_QP,RAW_QP)}
                    context=replace(context, parameters=forwarded)
                    if spec is True and identifier=="fusion.spatiotemporal_detail":
                        context=native_detail_context(context)
                    elif identifier=="downscale.qp" and (isinstance(spec,tuple) or isinstance(raw,tuple)):
                        try:
                            originals=[self.context.sources[i].dataset for i in raw if isinstance(i,int)] if raw is not None else [
                                self.context.sources[i].dataset for i in spec]
                            if raw is not None:
                                from .spatiotemporal_detail import Reconstruction
                                r=self.context.parameters.get("reconstruction")
                                if not isinstance(r,Reconstruction):
                                    raise ValueError("QP followed by Detail needs independently approved native area sources")
                                originals.extend((r.fine,r.coarse))
                            origins={_identity(d) for d in originals}
                            if not all(origins) or len(origins)!=(4 if raw is not None else 2):
                                raise ValueError("QP requires distinct original refinement and Detail inputs")
                            proof=verified_area(context,origins,raw=raw is not None)
                            context=replace(context,parameters={**context.parameters,DETAIL_QP:proof,
                                                                RAW_QP:tuple(sorted(origins)) if raw is not None else None})
                        except (ValueError, KeyError, TypeError, IndexError) as exc:
                            from .dag import DAGError
                            raise DAGError(str(exc),details={"kind":"input_contract"}) from exc
                visible_metpy_scope = None
                if identifier == "fusion.visible_anchor_residual":
                    from .visible_metpy_native_scope import native_visible_context
                    from .visible_native_hourly_scope import DETAIL_KEY

                    proof=None
                    index=context.parameters.get("fine_index")
                    if arity==2 and type(index) is int and index in (0,1):
                        named=inputs["p"+str(index)].metadata
                        if named.get("algorithm")=="fusion.spatiotemporal_detail":
                            recipe=self.context.parameters.get("reconstruction")
                            proof=dict(receipt=named.get("report") or {},
                                       original_recipe=recipe)
                    context=replace(context,parameters={**context.parameters,DETAIL_KEY:proof})
                    try:
                        context, visible_metpy_scope = native_visible_context(context)
                    except (ValueError, TypeError, KeyError, IndexError) as exc:
                        from .dag import DAGError

                        raise DAGError(str(exc), details={"kind":"input_contract"}) from exc
                gp_ordinary_scope = None
                if identifier == "fusion.gp_residual":
                    from .gp_native_ordinary_scope import scope as native_gp_before_ordinary

                    try:
                        context, gp_ordinary_scope = native_gp_before_ordinary(context)
                    except (ValueError, TypeError, KeyError, IndexError) as exc:
                        from .dag import DAGError

                        raise DAGError(str(exc), details={"kind":"input_contract"}) from exc
                if identifier=="fusion.station_rf_background":
                    from .station_rf_pchip_background import bind as bind_live_pchip_background
                    from .rf_original_nearest import LINEAR as LINEAR_BG_INPUT, ROOT as SCOPED_LINEAR_BG_ROOT

                    actual=inputs["p0"].metadata if arity==1 else {}
                    opts={**context.parameters,SCOPED_LINEAR_BG_ROOT:None}
                    if actual.get("algorithm")==LINEAR_BG_INPUT and type(index:=parameters.get(SCOPED_LINEAR_BG_ROOT)) is int:
                        opts[SCOPED_LINEAR_BG_ROOT]=self.context.sources[index].dataset
                    context=bind_live_pchip_background(replace(context,parameters=opts),actual)
                if identifier=="scale.semantic_stack":
                    from .detail_stack_actual_epoch import KEY as DETAIL_STACK, actual_snapshot_pair

                    if parameters.get(DETAIL_STACK) is True:
                        try:
                            context=actual_snapshot_pair(context,[inputs["p"+str(i)].metadata for i in range(arity)])
                        except (ValueError,TypeError,KeyError) as exc:
                            from .dag import DAGError

                            raise DAGError(str(exc),details={"kind":"input_contract"}) from exc
                if identifier=="scale.semantic_stack" and arity==2:
                    from .residual_stack_surface import bind as bind_live_residual_feature

                    actual=[inputs["p"+str(i)].metadata for i in range(arity)]
                    context=bind_live_residual_feature(context,actual)
                if identifier == "scale.semantic_stack" and parameters.get("_scoped_stack_raw_unit_successor") is True:
                    from .stack_physical_unit import checked_stack_source_context

                    context = checked_stack_source_context(context)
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
                if identifier=="bias.xsdba_scaling" and arity==1:
                    from .detail_balanced_prior import KEY as DETAIL_BALANCE, bind as bind_detail_replay
                    from ecodata.core.exceptions import SchemaError

                    spec=parameters.get(DETAIL_BALANCE)
                    if inputs["p0"].metadata.get("algorithm")=="fusion.spatiotemporal_detail":
                        if not isinstance(spec,dict):
                            raise DAGError("Balanced Detail Scaling needs two actual original live source parents",
                                           details={"kind":"input_contract"})
                        try:
                            context=bind_detail_replay(context,self.context,spec)
                        except (ValueError,TypeError,KeyError,IndexError,SchemaError) as exc:
                            raise DAGError(str(exc),details={"kind":"input_contract"}) from exc
                roles = required_resources(plugin.spec)
                prepare_edge = not self.defer_resource_preparation or parameters.get("_ape_resources") is True
                if (identifier == "bridge.points_to_grid"
                        and len(context.sources) == 1
                        and (context.target_lat is None or context.target_lon is None)):
                    from ecodata.algorithms.task_resources import bind_edge_target

                    context = bind_edge_target(context, self.resource_acquisition if prepare_edge else None)
                if prepare_edge:
                    from .station_series import HOURLY_BASELINES, prepare_station_history

                    if identifier in HOURLY_BASELINES:
                        context = prepare_station_history(context)
                    else:
                        context = resolve_context_resources(context, roles)
                if identifier=="reconstruction.daily_month_mean" and arity==1:
                    from .calendar_modeled_points import bind as bind_modeled_site_calendar
                    from ecodata.core.exceptions import SchemaError

                    try:
                        context=bind_modeled_site_calendar(context,phase=self.phase)
                    except (ValueError,KeyError,TypeError,SchemaError) as exc:
                        raise DAGError(str(exc),details={"kind":"input_contract"}) from exc
                if (prepare_edge and self.resource_acquisition is not None and "fitted_state" in roles
                        and context.parameters.get("fitted_state") is None):
                    from .task_resources import acquire_edge_training

                    context = acquire_edge_training(self, context)
                missing = missing_resource_reasons(context, roles)
                if missing:
                    raise DAGError('Missing required resource edges: ' + '; '.join(missing),
                                   details={"kind": "missing_resource", "requirements": missing,
                                            "resource_preparation": context.parameters.get("resource_preparation", {})})
                if (prior_prefix := parameters.get("_training_replay_prefix")) is not None:
                    from .prior_graph_replay import bind_replayed_prior

                    try:
                        context = bind_replayed_prior(context, self, prior_prefix)
                    except (ValueError, TypeError, KeyError) as exc:
                        raise DAGError(f"Prior history replay blocked: {exc}",
                                       details={"kind": "input_contract"}) from exc
                if (station_grid_prefix := parameters.get("_station_grid_prefix")) is not None:
                    from .station_grid_workflow import bind_station_grid_parent

                    try:
                        context = bind_station_grid_parent(context, self, station_grid_prefix)
                    except (ValueError, TypeError, KeyError, IndexError) as exc:
                        raise DAGError(f"Daily station-grid history/pair binding blocked: {exc}",
                                       details={"kind": "input_contract"}) from exc
                from .rf_ordinary_model_parent import KEY as ORDINARY_RF_KEY, A as ORDINARY_RF_A, raw_scope as verify_native_ordinary
                if identifier==ORDINARY_RF_A and parameters.get(ORDINARY_RF_KEY) is True:
                    from ecodata.core.exceptions import SchemaError

                    try:
                        epoch=verify_native_ordinary(context)
                        context=replace(context,parameters={**context.parameters,ORDINARY_RF_KEY:epoch})
                    except (SchemaError,ValueError,TypeError,KeyError) as exc:
                        raise DAGError(str(exc),details={"kind":"input_contract"}) from exc
                from .rf_original_nearest import PRODUCERS as NEAR_RF_PRODUCERS, LINEAR as LINEAR_RF_A, KEY as NEAR_RF_KEY, recipe as check_rf_nearest
                if identifier in NEAR_RF_PRODUCERS and parameters.get(NEAR_RF_KEY) is True:
                    from ecodata.core.exceptions import SchemaError

                    native=context.sources[0].dataset
                    try:
                        check_rf_nearest(native,native[context.variable],context.parameters.get("raster_target_times"),linear=identifier==LINEAR_RF_A)
                    except (SchemaError,ValueError,TypeError,KeyError) as exc:
                        raise DAGError(str(exc),details={"kind":"input_contract"}) from exc
                from .rf_prior_native_snapshot import KEY as NATIVE_RF_PRIOR, before_fit as verify_native_rf_prior
                if parameters.get(NATIVE_RF_PRIOR) is True:
                    from ecodata.core.exceptions import SchemaError

                    try:
                        verify_native_rf_prior(context,identifier)
                    except (SchemaError,ValueError,TypeError,KeyError) as exc:
                        raise DAGError(str(exc),details={"kind":"input_contract"}) from exc
                declared = plugin.spec.input_contract.get('ports')
                if (identifier=="spatial.median_filter" and arity==1
                        and inputs["p0"].metadata.get("algorithm")=="features.galileo_nano"):
                    from .galileo_projected_feature_lattice import smooth_scope
                    from ecodata.core.exceptions import SchemaError

                    try:
                        scoped_feature_parent=smooth_scope(context)
                    except (SchemaError,ValueError,TypeError) as error:
                        raise DAGError(str(error),details={"kind":"input_contract"}) from error
                    if scoped_feature_parent is not None:
                        declared={"learned_feature_lattice":dict(accepted_kinds=("grid",),
                            required_dims=("feature_y","feature_x","embedding"),semantic_types=("continuous",),
                            requires_crs=True,requires_unit=True)}
                rebound = None
                roles_declared = plugin.spec.input_contract.get("source_roles", ())
                if declared or (arity == 2 and len(roles_declared) == 2):
                    from .port_contracts import contract_for_spec

                    ports = ([PortSpec(name=name, **definition) for name, definition in declared.items()]
                             if declared else list(contract_for_spec(plugin.spec, plugin).input_ports.values()))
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
                    if arity == 1 and inputs["p0"].metadata.get("algorithm") == "temporal.raster_linear":
                        raise DAGError("A verified raster-linear state sample axis cannot be replaced with archived daily values",
                                       details={"kind":"input_contract"})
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
                strict_uncertainty_sources = {"reconstruction.daily_linear", "raster_task.spatial.xarray_cubic",
                                              "bias.prior_series_ratio", "bias.xsdba_scaling", "bias.xsdba_dqm",
                                              "bias.xsdba_eqm", "bias.xsdba_qdm", "bias.xsdba_extreme"}
                parent_metadata = [inputs["p"+str(i)].metadata for i in range(arity)]
                if identifier=="fusion.gp_residual":
                    from .gp_observation_interpolation_parent import (BACKGROUND_RF, DIRECT_BACKGROUND,
                                                                      DIRECT_BACKGROUND_KEY)

                    actual=arity==1 and parent_metadata[0].get("algorithm")==BACKGROUND_RF
                    context=replace(context,parameters={**context.parameters,
                                    DIRECT_BACKGROUND_KEY:DIRECT_BACKGROUND if actual else None})
                from .detail_point_calibration import (CALIBRATORS as DETAIL_POINT_CONSUMERS, DETAIL as DETAIL_MODEL,
                                                       bind as bind_detail_points, output as detail_point_output)

                detail_point_scope=None
                if identifier in DETAIL_POINT_CONSUMERS and arity==1:
                    actual=parent_metadata[0]
                    live=(actual.get("algorithm")=="bridge.select_time"
                        and actual.get("uncertainty_value_producer")==DETAIL_MODEL)
                    from ecodata.core.exceptions import SchemaError

                    try:
                        context,detail_point_scope=bind_detail_points(context,identifier,is_live=live)
                    except (ValueError,TypeError,KeyError,SchemaError) as exc:
                        raise DAGError(str(exc),details={"kind":"input_contract"}) from exc
                weather_fitter_receipt=None
                if identifier in {"downscale.qp","bias.dynamic_regime"}:
                    from .station_rf_scoped_weather_upstream import COMPILE,prepare_fitter
                    from ecodata.core.exceptions import SchemaError

                    if parameters.get(COMPILE) is True:
                        try:
                            context,weather_fitter_receipt=prepare_fitter(context,identifier)
                        except (ValueError,TypeError,KeyError,SchemaError) as exc:
                            raise DAGError(str(exc),details={"kind":"input_contract"}) from exc
                live_modeled_weather=None
                if identifier=="fusion.station_rf_weather" and arity==1:
                    from .station_rf_weather_model_feature import bind as bind_modeled_weather
                    from ecodata.core.exceptions import SchemaError

                    try:
                        actual_parent=parent_metadata[0]
                        context,live_modeled_weather=bind_modeled_weather(context,actual_parent.get("algorithm"),actual_parent.get("report") or {},self.context.sources)
                    except (ValueError,TypeError,KeyError,SchemaError) as exc:
                        raise DAGError(str(exc),details={"kind":"input_contract"}) from exc
                live_detail_weather=False
                if (identifier=="fusion.station_rf_weather" and arity==1
                        and parent_metadata[0].get("algorithm")=="bridge.select_time"):
                    from .detail_weather_forest import bind as bind_detail_weather
                    from ecodata.core.exceptions import SchemaError

                    try:
                        context,live_detail_weather=bind_detail_weather(context)
                    except (ValueError,TypeError,KeyError,SchemaError) as exc:
                        raise DAGError(str(exc),details={"kind":"input_contract"}) from exc
                live_native_weather=None
                if (identifier=="fusion.station_rf_weather" and arity==1 and not live_detail_weather
                        and live_modeled_weather is None):
                    from .native_weather_feature import bind as bind_native_weather

                    context,live_native_weather=bind_native_weather(context,parent_metadata[0])
                if identifier=="fusion.idw":
                    from .plugins import LIVE_DETAIL_IDW_GEOMETRY

                    opts={k:v for k,v in context.parameters.items() if k!="_live_detail_measured_idw_target"}
                    if arity==1 and parent_metadata[0].get("algorithm")=="bridge.select_time":
                        history=context.sources[0].history
                        if len(history)>=2 and history[-2].method=="fusion.spatiotemporal_detail":
                            opts["_live_detail_measured_idw_target"]=LIVE_DETAIL_IDW_GEOMETRY
                    context=replace(context,parameters=opts)
                if (identifier == "bias.dynamic_regime" and arity == 1
                        and parent_metadata[0].get("algorithm") in {"fusion.station_rf_background","fusion.station_rf_joint","fusion.station_rf_weather"}):
                    from .station_rf_edk_epoch import DIRECT, RESOURCE, scope as verified_forest_cohorts
                    from ecodata.core.exceptions import SchemaError

                    # The separate calibration resource is not the measured
                    # cohort that already fitted A. Bind it only after the same
                    # verified native-UTC two-cohort check used for live RF.
                    scoped = dict(context.parameters, **{
                        DIRECT: True, RESOURCE: context.parameters.get("calibration_observations")})
                    try:
                        checked, _ = verified_forest_cohorts(replace(context, parameters=scoped),
                                                             label="Live station RF→dynamic calibration",
                                                             producer=parent_metadata[0]["algorithm"])
                        context = replace(checked, parameters=context.parameters)
                    except (ValueError, TypeError, KeyError, SchemaError) as exc:
                        raise DAGError(str(exc), details={"kind": "input_contract"}) from exc
                if identifier == "bias.station_affine" and arity==1:
                    from .station_calibration import RF_AFFINE_KEY, RF_AFFINE_TOKEN, RF_AFFINE_PARENTS
                    from .station_rf_edk_epoch import DIRECT, RESOURCE, scope as verified_forest_cohorts
                    from ecodata.core.exceptions import SchemaError

                    opts={k:v for k,v in context.parameters.items() if k!=RF_AFFINE_KEY}
                    if parent_metadata[0].get("algorithm") in RF_AFFINE_PARENTS:
                        # Check the live A fitter cohort/covariate identities before
                        # passing only the distinct same-UTC B stations to affine.
                        try:
                            checked,_=verified_forest_cohorts(
                                replace(context,parameters={**opts,DIRECT:True,RESOURCE:opts.get("calibration_observations")}),
                                label="Live RF→station affine",producer=parent_metadata[0]["algorithm"])
                            context=replace(checked,parameters={**opts,RF_AFFINE_KEY:RF_AFFINE_TOKEN})
                        except (ValueError,TypeError,KeyError,SchemaError) as exc:
                            raise DAGError(str(exc),details={"kind":"input_contract"}) from exc
                    else:
                        context=replace(context,parameters=opts)
                if identifier == "temporal.raster_nearest" and parameters.get("_detail_nearest_edk_original_axes"):
                    from .native_nearest_edk import _grid, _identity, _protected
                    from ecodata.core.exceptions import SchemaError

                    try:
                        labels=parent_metadata[0]
                        if (labels.get("algorithm")!="fusion.spatiotemporal_detail"
                                or labels.get("report",{}).get("reference_used") is not False):
                            raise SchemaError("Detail→nearest→EDK requires actual independent live detail output")
                        with_role=self.context.parameters.get("reconstruction")
                        model,other=(self.context.sources[i].dataset for i in parameters["_detail_nearest_edk_original_axes"])
                        sources=(model,other)
                        actual=_grid(context.sources[0].dataset,context.variable,label="Actual Detail drift")
                        if (not all(_identity(d) for d in sources) or _identity(model)==_identity(other)
                                or with_role is None or _protected(with_role.coarse.attrs,with_role.coarse[context.variable].attrs)):
                            raise SchemaError("Detail→nearest→EDK needs independently identified original native inputs, not scoring")
                        observations=self.context.observations
                        if (observations is not None and hasattr(observations,"attrs")
                                and _identity(observations) in {_identity(model),_identity(other),_identity(with_role.coarse)}):
                            raise SchemaError("Detail→nearest→EDK needs a distinct measured source not reused as the Detail area anchor")
                        for source in sources:
                            f=_grid(source,context.variable,label="Original Detail drift input")
                            if (f.attrs.get("spatial_semantics")!="cell_mean"
                                    or any(f.attrs.get(k)!=actual.attrs.get(k) for k in ("physical_variable","units"))
                                    or any(not np.array_equal(f[k],actual[k]) for k in ("time","lat","lon"))):
                                raise SchemaError("Detail→nearest→EDK requires unchanged native UTC original labels and matched actual area input")
                    except (ValueError,TypeError,KeyError,AttributeError,SchemaError) as exc:
                        raise DAGError(str(exc),details={"kind":"input_contract"}) from exc
                if identifier=="temporal.xclim_statistics" and arity==1:
                    from .raster_daily_state_xclim import EDGE, CLOCK, native_gp_receipt

                    verified_parameters=dict(context.parameters)
                    verified_parameters.pop(EDGE,None)
                    if parent_metadata[0].get("algorithm")=="temporal.raster_linear":
                        verified_parameters[EDGE]=(parent_metadata[0].get("report") or {}).get(CLOCK)
                    if parent_metadata[0].get("algorithm")=="fusion.gp_residual":
                        try:
                            receipt = native_gp_receipt(context)
                        except (ValueError,TypeError,KeyError,SchemaError) as exc:
                            raise DAGError(str(exc),details={"kind":"input_contract"}) from exc
                        if receipt is not None:
                            verified_parameters[EDGE]=receipt
                    context=replace(context,parameters=verified_parameters)
                raster_bias_producer = parent_metadata[0].get("algorithm") if arity == 1 else None
                raster_bias_report = (parent_metadata[0].get("report") or {}) if raster_bias_producer else {}
                if ((raster_bias_producer == "temporal.raster_linear" and identifier in
                     {"bias.xsdba_qdm","bias.xsdba_scaling","bias.xsdba_eqm","bias.xsdba_dqm"})
                    or (raster_bias_producer == "temporal.raster_nearest" and identifier == "bias.xsdba_dqm"
                        and not (raster_bias_report.get("preserved_original_intervals") is True
                                 and raster_bias_report.get("temporal_interpolation_executed") is False))):
                    from .raster_linear_instant_scope import check_quantile_fit_clock

                    try:
                        check_quantile_fit_clock(context,raster_bias_report,method=identifier.rsplit("_",1)[-1].upper(),
                                                 nearest=raster_bias_producer == "temporal.raster_nearest")
                    except (ValueError,KeyError,TypeError) as exc:
                        raise DAGError(str(exc),details={"kind":"input_contract"}) from exc

                if (identifier == "units.harmonize" and arity == 1
                        and parent_metadata[0].get("algorithm") == "scale.semantic_stack"):
                    from .stack_physical_unit import selected_physical_channel

                    context = selected_physical_channel(context, parent_metadata[0].get("report", {}))
                    from .stack_named_pm_station import preserve as preserve_stack_pm

                    context=preserve_stack_pm(context,parent_metadata[0].get("report",{}))
                if (identifier == "temporal.raster_linear" and arity == 1
                        and parent_metadata[0].get("algorithm") == "temporal.xclim_statistics"):
                    subset = context.sources[0].dataset
                    field = subset.get(context.variable)
                    semantics = field.attrs.get("temporal_semantics", subset.attrs.get("temporal_semantics")) if field is not None else None
                    if semantics in {"mean", "interval_mean", "accumulation", "interval_total", "total"}:
                        raise DAGError("Raster linear cannot move actual Xclim period statistics to a new instant; select exact existing periods with their UTC bounds",
                                       details={"kind": "input_contract"})
                if (identifier == "temporal.raster_linear" and arity == 1
                        and parent_metadata[0].get("algorithm") in {"temporal.semantic", "temporal.semantic_resample"}):
                    dataset = context.sources[0].dataset
                    variable = dataset.get(context.variable)
                    semantic = variable.attrs.get("temporal_semantics", dataset.attrs.get("temporal_semantics")) if variable is not None else None
                    if semantic in {"mean", "interval_mean", "accumulation", "interval_total", "total", "total_accumulated"}:
                        raise DAGError("Raster linear cannot interpolate an actual UTC mean or total as a point-in-time sample; select exact labels or use interval-aware resampling",
                                       details={"kind": "input_contract"})
                    if semantic=="instantaneous":
                        from .raster_linear_instant_scope import KEY

                        # Runtime-proven actual semantic parent, not file attrs:
                        # B must be bracketed by A's native UTC result dates.
                        context=replace(context,parameters={**context.parameters,KEY:True})
                # Only these single-field, unit-preserving raster operators
                # use the actual immediate conversion's verified edge unit.
                # The file's own attributes cannot supply this evidence and
                # the overall graph's original-input unit stays unchanged.
                if arity == 1 and identifier in {"raster_task.spatial.nearest",
                        "raster_task.spatial.xarray_cubic", "raster_task.nonnegative",
                        "raster_task.coarse_consistency"}:
                    converted = parent_metadata[0].get("verified_unit_conversion")
                    if parent_metadata[0].get("algorithm") == "units.harmonize" and converted:
                        context = replace(context, model_constraints=dict(context.model_constraints, unit=converted))
                if (identifier=="temporal.raster_linear" and arity==1
                        and parent_metadata[0].get("algorithm")=="spatial.median_filter"
                        and (parent_metadata[0].get("report") or {}).get("original_verified_native_utc_instants") is True):
                    from .raster_linear_instant_scope import KEY

                    context=replace(context,parameters={**context.parameters,KEY:True})
                from .station_rf_separate_model_fit import FOREST_FIT_SCOPE, surface_fit_inputs

                if context.parameters.get(FOREST_FIT_SCOPE) is True:
                    surface_fit_inputs(context)
                if identifier=="fusion.station_rf_joint":
                    from .station_rf_model_feature import (PARENTS as JOINT_MODEL_PARENTS, PRODUCER as JOINT_MODEL_PARENT,
                                                           AREA_INDEX, AREA_ROOT, QDM as JOINT_MODEL_QDM)

                    actual = parent_metadata[0] if arity==1 else {}
                    producer = actual.get("algorithm")
                    proof = actual.get("report") or {}
                    if producer=="bridge.select_time":
                        history=context.sources[0].history
                        if (len(history)>=2 and history[-1].method=="bridge.select_time"
                                and history[-1].parameters.get("selected_steps")==1
                                and history[-2].method==JOINT_MODEL_QDM):
                            producer=JOINT_MODEL_QDM
                    if producer=="spatial.median_filter" and not (proof.get("size")==3
                            and proof.get("boundary")=="reflect" and proof.get("training") is False):
                        producer=None
                    if producer in {"raster_task.station.pykrige_ordinary","raster_task.fusion.idw","raster_task.station.metpy_linear"} and not (
                            proof.get("upstream")==producer.removeprefix("raster_task.")
                            and proof.get("selected_pressure") is None and proof.get("selected_height_m") is None
                            and proof.get("boundary_extended_pixels")==0
                            and "not true point observations" in proof.get("support_approximation","")):
                        producer=None
                    if detail_point_scope is not None:
                        producer=DETAIL_MODEL
                    if producer not in JOINT_MODEL_PARENTS:
                        producer=None
                    from .rf_original_nearest import ROOT as NEAR_RF_ROOT
                    current={**context.parameters,JOINT_MODEL_PARENT:producer,AREA_ROOT:None,NEAR_RF_ROOT:None}
                    if producer in NEAR_RF_PRODUCERS and type(k:=parameters.get(NEAR_RF_ROOT)) is int:
                        current[NEAR_RF_ROOT]=self.context.sources[k].dataset
                    from .station_rf_model_feature import (AREA_OPERATIONS, COARSE_PROJECTION, COARSE_REPORT,
                                                           VERIFIED_RUNTIME_REPORT, QA as JOINT_QA, CLIP as JOINT_CLIP,
                                                           PCHIP as JOINT_PCHIP)
                    current[VERIFIED_RUNTIME_REPORT] = proof if producer in {JOINT_QA,JOINT_CLIP,JOINT_PCHIP} else None
                    from .rf_native_spatial_predictors import JOINT as NATIVE_JOINT, BOUND as SCOPED_NATIVE_JOINT
                    current[SCOPED_NATIVE_JOINT]=proof if producer in NATIVE_JOINT else None
                    current[COARSE_REPORT]=proof if producer==COARSE_PROJECTION else None
                    from .station_rf_model_feature import CENTRES_REPORT, RESAMPLED_JOINT
                    from .station_rf_pchip_background import SPATIAL_PREDICTOR

                    current[CENTRES_REPORT]=(producer in RESAMPLED_JOINT and proof.get(SPATIAL_PREDICTOR)=="grid_estimate")
                    if producer in AREA_OPERATIONS and type(index:=parameters.get(AREA_INDEX)) is int:
                        current[AREA_ROOT]=self.context.sources[index].dataset
                    from .station_rf_scoped_weather_upstream import SPIKE,SPIKE_ORIGINALS
                    current[SPIKE_ORIGINALS]=self.context.sources if producer==SPIKE else None
                    context=replace(context,parameters=current)
                inherits_uncertainty_guard = any(item.get("requires_exact_output_uncertainty")
                                                  or item.get("algorithm") in strict_uncertainty_sources
                                                  for item in parent_metadata)
                if identifier == "fusion.uncertainty_weighted" and (
                        context.parameters.get("workflow_uncertainty_candidates") or inherits_uncertainty_guard):
                    producers = tuple(item.get("uncertainty_value_producer") or item.get("algorithm") or "raw"
                                      for item in parent_metadata)
                    context = replace(context, parameters=dict(context.parameters,
                        _workflow_weighted_parent_algorithms=producers))
                if identifier == "fusion.series_missing_fallback" and "_station_grid_workflow" in self.context.parameters:
                    from .station_fallback import SCOPE
                    from .station_grid_fusion import STATION_GRID_ALGORITHMS

                    upstreams = [i for i, item in enumerate(parent_metadata)
                                 if item.get("algorithm") in STATION_GRID_ALGORITHMS
                                 and item.get("report", {}).get("historical_replay")]
                    if len(upstreams) == 1 and arity == 2:
                        primary, = upstreams
                        support = parent_metadata[1-primary]
                        context = replace(context, parameters=dict(context.parameters, **{SCOPE: dict(
                            primary_index=primary, support_is_raw=not support.get("algorithm"))}))
                if (identifier in {"temporal.semantic", "temporal.semantic_resample"} and arity == 1
                        and parent_metadata[0].get("algorithm") in {
                            "fusion.station_grid_monthly_ratio", "fusion.station_grid_affine", "fusion.station_grid_ratio"}):
                    from .plugins import _VERIFIED_STATION_MONTHLY_RATIO_RESAMPLE

                    context = replace(context, parameters=dict(context.parameters,
                        _station_monthly_ratio_resample=_VERIFIED_STATION_MONTHLY_RATIO_RESAMPLE,
                        _station_monthly_resample_parent_algorithm=parent_metadata[0]["algorithm"],
                        _station_monthly_resample_parent_report=parent_metadata[0].get("report") or {}))
                if identifier == "temporal.raster_nearest" and arity == 1:
                    from .semantic_raster_footprint import KEY as FOOTPRINT, TOKEN as VERIFIED_FOOTPRINT

                    preceding = parent_metadata[0]
                    retain = preceding.get("algorithm") in {"temporal.semantic", "temporal.semantic_resample"} and (
                        preceding.get("report") or {}).get("unchanged_verified_native_cell_bounds") is True
                    context = replace(context, parameters=dict(context.parameters,
                        **{FOOTPRINT: VERIFIED_FOOTPRINT if retain else None}))
                if (identifier == "temporal.raster_nearest" and arity == 1
                        and "_station_grid_workflow" in self.context.parameters
                        and parent_metadata[0].get("algorithm") in {"fusion.station_grid_ratio", "fusion.station_grid_affine",
                                                                  "fusion.station_grid_monthly_ratio"}):
                    from .raster_temporal import _VERIFIED_STATION_RASTER_NEAREST, _VERIFIED_MONTHLY_STATION_RASTER_NEAREST

                    parent=parent_metadata[0]
                    preceding = parent.get("report", {})
                    token=(_VERIFIED_MONTHLY_STATION_RASTER_NEAREST if parent["algorithm"]=="fusion.station_grid_monthly_ratio"
                           else _VERIFIED_STATION_RASTER_NEAREST)
                    if preceding.get("historical_replay") and preceding.get("filled", 0) > 0:
                        context = replace(context, parameters=dict(context.parameters,
                            _verified_station_raster_nearest=token))
                if (identifier == "temporal.xclim_statistics" and arity == 1
                        and "_station_grid_workflow" in self.context.parameters
                        and parent_metadata[0].get("algorithm") == "fusion.station_grid_ratio"
                        and parent_metadata[0].get("report", {}).get("historical_replay")):
                    from .open_source_time import _VERIFIED_DAILY_STATION_RATIO_RATE

                    context = replace(context, parameters=dict(context.parameters,
                        _verified_daily_station_ratio_rate=_VERIFIED_DAILY_STATION_RATIO_RATE,
                        _station_ratio_executed_fill_count=parent_metadata[0]["report"].get("filled")))
                if (identifier == "raster_task.pchip" and arity == 1
                        and parent_metadata[0].get("algorithm") == "bias.prior_series_monthly_ratio"):
                    field = context.sources[0].dataset.get(context.variable)
                    if (field is not None and field.attrs.get("physical_variable") == "precipitation_amount"
                            and field.attrs.get("temporal_semantics") == "accumulation"
                            and field.attrs.get("units") == "mm/day"):
                        from .monthly_prior_cubic_gap import checked_monthly_bias

                        checked_monthly_bias(context, context.sources[0].dataset)
                if (identifier == "constraint.series_nonnegative" and arity == 1
                        and parent_metadata[0].get("algorithm") in {
                            "raster_task.spatial.xarray_cubic", "raster_task.pchip"}):
                    from .series_fusion import singleton_raster_projection

                    context = singleton_raster_projection(context)
                if identifier == "reconstruction.grid_gap_cubic" and arity == 1:
                    from .semantic_native_spatial_gap import KEY as SEMANTIC_GAP

                    preceding=parent_metadata[0]
                    windows=None
                    if preceding.get("algorithm") in {"temporal.semantic","temporal.semantic_resample"}:
                        windows=(preceding.get("report") or {}).get("verified_original_native_hourly_aggregate_gaps")
                    from .hourly_nearest_spatial_cubic_scope import KEY as NEAREST_GAP

                    timed_parent=preceding.get("algorithm")
                    hourly=({**(preceding.get("report") or {}), "executed_hourly_parent":timed_parent}
                            if timed_parent in {"baseline.temporal_nearest","baseline.temporal_linear"} else None)
                    scope={SEMANTIC_GAP:windows,NEAREST_GAP:hourly}
                    if (timed_parent=="baseline.temporal_linear" and hourly
                            and hourly.get("native_hourly_grid") is True
                            and type(hourly.get("remaining_missing")) is int and hourly["remaining_missing"]>0
                            and context.parameters.get("grid_gap_recovery") is True):
                        # This live parent can only donate to a bounded original
                        # spatial gap. Never fall back to boundary nearest.
                        scope["grid_gap_interior_only"]=True
                    context=replace(context,parameters=dict(context.parameters,**scope))
                no_operation = getattr(plugin, "no_operation", None)
                if identifier in {"temporal.raster_nearest","temporal.raster_linear"} and arity == 1:
                    from .detail_utc_nearest import DETAIL, KEY as DETAIL_NEAREST, LINEAR_KEY
                    detail_parent=parent_metadata[0]
                    detail_receipt=(detail_parent.get("report") or {}) if detail_parent.get("algorithm")==DETAIL else None
                    slot=DETAIL_NEAREST if identifier=="temporal.raster_nearest" else LINEAR_KEY
                    context=replace(context,parameters=dict(context.parameters,**{slot:detail_receipt}))
                if identifier == "temporal.raster_nearest" and arity == 1 and parent_metadata[0].get("algorithm") in {
                        "raster_task.spatial.nearest", "fusion.gp_residual", "station.pykrige_ordinary",
                        "fusion.idw", "raster_task.nonnegative", "station.pykrige_universal", "raster_task.spatial.bilinear",
                        "station.metpy_natural_neighbor", "raster_task.coarse_consistency", "raster_task.station.pykrige_ordinary",
                        "raster_task.station.metpy_linear", "station.pykrige_ordinary3d", "station.metpy_barnes", "station.metpy_cressman", "fusion.quality_aware",
                        "station.pykrige_regression", "fusion.kriging_edk", "fusion.station_rf_background", "fusion.station_rf_weather", "fusion.station_rf_joint"}:
                    from .raster_nearest_snapshot import already_exact

                    no_operation = lambda ctx: already_exact(ctx, parent_metadata[0]["algorithm"],
                                                              parent_metadata[0].get("report") or {})
                if identifier == "temporal.raster_linear" and arity == 1 and parent_metadata[0].get("algorithm") in {
                        "raster_task.spatial.nearest", "station.pykrige_regression", "raster_task.spatial.xarray_cubic",
                        "raster_task.coarse_consistency", "bias.station_affine", "station.pykrige_ordinary", "raster_task.fusion.idw",
                        "raster_task.station.metpy_linear", "station.metpy_barnes", "fusion.quality_aware",
                        "station.pykrige_ordinary3d", "station.pykrige_universal", "fusion.station_rf_weather", "fusion.station_rf_joint","fusion.station_rf_background"}:
                    from .raster_nearest_snapshot import already_exact

                    no_operation = lambda ctx: already_exact(ctx, parent_metadata[0]["algorithm"],
                        parent_metadata[0].get("report") or {}, method="linear") or plugin.no_operation(ctx)
                if (identifier == "baseline.temporal_linear" and arity==1
                        and parent_metadata[0].get("algorithm")=="fusion.station_rf_joint"):
                    from .station_rf_visible_epochs import complete_native_baseline

                    no_operation = lambda ctx: complete_native_baseline(ctx,parent_metadata[0].get("report") or {})
                if (identifier=="raster_task.nonnegative" and arity==1
                        and parent_metadata[0].get("algorithm")=="fusion.station_rf_background"):
                    from .station_rf_native_roles import already_nonnegative
                    from .raster_nearest_snapshot import same_rf_snapshot_geometry

                    def scoped_background_sign(ctx):
                        ds=ctx.sources[0].dataset
                        field=ds.get(ctx.variable)
                        if field is None or "time" not in field.coords or field.time.ndim:
                            return None
                        if not same_rf_snapshot_geometry(ctx,ds,field.time):
                            raise DAGError("Background RF clipping cannot replace the requested output geometry",
                                           details={"kind":"input_contract"})
                        if (times:=ctx.parameters.get("raster_target_times")) is not None:
                            try:
                                dates=pd.DatetimeIndex(times)
                                same=(len(dates)==1 and not dates.hasnans and dates.tz is None
                                      and dates.values[0]==field.time.values)
                            except (TypeError,ValueError,OverflowError):
                                same=False
                            if not same:
                                raise DAGError("Background RF clipping cannot replace a distinct requested UTC time",
                                               details={"kind":"input_contract"})
                        return already_nonnegative(ctx,background_series=True)

                    no_operation=scoped_background_sign
                if identifier == "bridge.select_time" and arity == 1:
                    # Read only executor-proven direct parent identity. File labels
                    # and graph parameters cannot opt into an unchanged-time skip.
                    parent_algorithm = parent_metadata[0].get("algorithm")
                    no_operation = lambda ctx: plugin.already_selected_snapshot(ctx, parent=parent_algorithm)
                if (identifier in {"reconstruction.grid_gap_nearest","reconstruction.grid_gap_linear"} and arity == 1
                        and parent_metadata[0].get("algorithm") == "raster_task.pchip"):
                    no_operation = plugin.already_complete_pchip
                if arity == 1 and identifier in {"reconstruction.grid_gap_cubic", "reconstruction.grid_gap_linear", "reconstruction.prior_grid_forest", "reconstruction.grid_gap_nearest"}:
                    from .exact_gap_snapshot import SCOPES, complete_gap_snapshot_noop

                    parent_algorithm = parent_metadata[0].get("algorithm")
                    if (parent_algorithm, identifier) in SCOPES:
                        no_operation = lambda ctx: complete_gap_snapshot_noop(
                            ctx, parent_algorithm, parent_metadata[0].get("report"), identifier)
                if (identifier == "constraint.series_nonnegative" and arity == 1
                        and parent_metadata[0].get("algorithm") == "downscale.qp"):
                    no_operation = plugin.already_nonnegative_qp
                if (identifier == "constraint.series_nonnegative" and arity == 1
                        and parent_metadata[0].get("algorithm") == "fusion.station_rf_background"):
                    from .station_rf_native_roles import already_nonnegative as station_rf_nonnegative

                    no_operation = lambda ctx: station_rf_nonnegative(ctx,background_series=True)
                if (identifier == "constraint.series_nonnegative" and arity == 1
                        and parent_metadata[0].get("algorithm") == "fusion.station_rf_weather"):
                    from .station_rf_native_roles import already_nonnegative as station_rf_nonnegative

                    no_operation = lambda ctx: station_rf_nonnegative(ctx,weather_series=True)
                if (identifier in {"constraint.series_nonnegative","raster_task.nonnegative"} and arity == 1
                        and parent_metadata[0].get("algorithm") == "fusion.station_rf_joint"):
                    from .station_rf_native_roles import already_nonnegative as station_rf_nonnegative

                    no_operation = lambda ctx: station_rf_nonnegative(ctx,joint_series=True)
                if (identifier in {"baseline.temporal_ffill","baseline.temporal_nearest"} and arity == 1
                        and parent_metadata[0].get("algorithm") == "reconstruction.daily_month_mean"):
                    from .verified_daily_recovery_output import already_complete_calendar_baseline

                    no_operation = lambda ctx: already_complete_calendar_baseline(
                        ctx,method=identifier.removeprefix("baseline.temporal_"))
                if (identifier == "raster_task.nonnegative" and arity == 1
                        and parent_metadata[0].get("algorithm") == "reconstruction.daily_month_mean"):
                    from .verified_daily_recovery_output import already_complete_calendar_baseline

                    no_operation = lambda ctx: already_complete_calendar_baseline(ctx, method="nonnegative")
                if (identifier == "raster_task.nonnegative" and arity == 1
                        and parent_metadata[0].get("algorithm") == "spatial.xarray_fractions"):
                    no_operation = lambda ctx: plugin.already_nonnegative_fractions(ctx, parent_metadata[0].get("report"))
                if callable(no_operation) and (receipt := no_operation(context)):
                    explanation = receipt.get("reason") or "输入已经完整；此步骤不会提供新信息"
                    raise DAGError(explanation, details={"kind": "no_new_information", "skip_reason": explanation,
                                    "retained_input": receipt.get("preserved_source_index", 0),
                                    "no_operation": receipt})
                scoped_ordinary=None
                from .raster_ordinary_live_centres import (before, after, DETAIL_SOURCE as DETAIL_ORDINARY,
                    JOINT_AFFINE_SOURCE, original_detail, original_joint_before_affine)

                if identifier=="fusion.spatiotemporal_detail" and parameters.get(DETAIL_ORDINARY) is True:
                    original_detail(context)
                if identifier=="fusion.station_rf_joint" and parameters.get(JOINT_AFFINE_SOURCE) is True:
                    original_joint_before_affine(context)
                if identifier=="raster_task.station.pykrige_ordinary" and arity==1:
                    scoped_ordinary=before(context,parent_metadata[0],
                        selected_detail=parameters.get("_verified_detail_distinct_centre_successor") is True)
                if (identifier=="raster_task.fusion.idw"
                        and parameters.get("_verified_detail_distinct_centre_successor") is True):
                    # The installed SciPy IDW kernel builds dense distances and
                    # weights. Fail before that allocation on an oversized tile.
                    field=context.sources[0].dataset.get(context.variable)
                    power=context.parameters.get("power",2.)
                    targets=len(context.target_lat)*len(context.target_lon)
                    if (field is None or field.size*targets>2_000_000
                            or type(power) not in (int,float) or not np.isfinite(power) or power<=0):
                        raise DAGError("Scoped Detail-to-IDW needs positive distance power and a bounded work tile",
                                       details={"kind":"input_contract"})
                if (identifier in {"raster_task.pchip","raster_task.spatial.bilinear","raster_task.spatial.nearest","spatial.xarray_cubic"} and
                        parameters.get("_verified_detail_distinct_centre_successor") is True):
                    from .raster_reconstruction_task import _utc_declared

                    native=context.sources[0].dataset
                    field=native.get(context.variable)
                    if (field is None or field.dims!=("time","lat","lon")
                            or (identifier!="spatial.xarray_cubic" and field.sizes["time"]!=1)
                            or not field.sizes["time"] or field.time.dtype.kind!="M" or np.isnat(field.time.values).any()
                            or not _utc_declared(native,field) or field.size>131072
                            or field.sizes["time"]*len(context.target_lat)*len(context.target_lon)>131072):
                        raise DAGError("Scoped Detail centre resampling needs actual UTC epochs and a bounded work tile",
                                       details={"kind":"input_contract"})
                if identifier=="features.galileo_nano":
                    from .galileo_terrain_native_time import verify_encoder_time

                    try:
                        verify_encoder_time(context,parent_metadata,self.context.sources)
                    except (ValueError,KeyError,TypeError) as exc:
                        raise DAGError(str(exc),details={"kind":"input_contract"}) from exc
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
                    if identifier=="scale.semantic_stack":
                        from .stack_named_pm_station import KEY as STACK_PM_SOURCE, attest as attest_stack_pm

                        if parameters.get(STACK_PM_SOURCE) is True:
                            proof=attest_stack_pm(context,result.data.dataset,self.context.variable,result.report)
                            result=replace(result,report={**result.report,**proof})
                    if scoped_ordinary is not None:
                        result=after(context,result,scoped_ordinary)
                    if identifier=="bridge.points_to_grid" and arity==1:
                        from .native_weather_feature import attest_points
                        from ecodata.core.exceptions import SchemaError as WeatherPointError

                        try:
                            proved=attest_points(context,result.data.dataset,result.report)
                        except (WeatherPointError,ValueError,TypeError,KeyError):
                            proved={}
                        if proved:
                            result=replace(result,report={**result.report,**proved})
                    if live_native_weather is not None:
                        from .native_weather_feature import ACTUAL as ACTUAL_NATIVE

                        result.report[ACTUAL_NATIVE]=live_native_weather
                    if weather_fitter_receipt is not None:
                        from .station_rf_scoped_weather_upstream import finish_fitter

                        finish_fitter(result,identifier,weather_fitter_receipt)
                    if live_modeled_weather:
                        from .station_rf_weather_model_feature import ACTUAL

                        result.report.update({ACTUAL:live_modeled_weather, "parent_numeric_values_used":True})
                    if live_detail_weather:
                        from .detail_weather_forest import ACTUAL

                        result.report[ACTUAL]=True
                    if arity == 1 and identifier=="raster_task.pchip":
                        from .station_rf_pchip_background import attest_nearest_grid

                        proof=attest_nearest_grid(context,result.data.dataset)
                        if proof:
                            result.report["bounded_actual_same_utc_pchip_centres"]=True
                    if arity == 1 and identifier in {"raster_task.spatial.xarray_cubic","spatial.regrid.bilinear",
                            "raster_task.spatial.bilinear","raster_task.spatial.nearest","spatial.regrid.conservative",
                            "spatial.bilinear","spatial.xarray_cubic","spatial.nearest"}:
                        from .station_rf_pchip_background import attest_spatial_model
                        from ecodata.core.exceptions import SchemaError as RFSpatialError

                        try:
                            proved=attest_spatial_model(context,result.data.dataset,identifier,result.report)
                        except (RFSpatialError,ValueError,TypeError,KeyError,IndexError):
                            proved={}
                        if proved:
                            result=replace(result,report={**result.report,**proved})
                    if arity==1:
                        from .rf_native_spatial_predictors import METHODS as NATIVE_RF, attest_native
                        from ecodata.core.exceptions import SchemaError as NativeRFSchema

                        if identifier in NATIVE_RF:
                            try:
                                review=attest_native(context,result.data.dataset,identifier,result.report)
                            except (NativeRFSchema,ValueError,TypeError,KeyError,IndexError):
                                review={}
                            if review:
                                result=replace(result,report={**result.report,**review})
                    if identifier=="features.galileo_nano" and context.model_constraints.get("nonnegative") is True:
                        from .galileo_terrain_projection import scoped_result

                        result=scoped_result(context,parent_metadata,self.context.sources,result)
                    if (identifier in {"spatial.nearest","spatial.bilinear","spatial.regrid.nearest","spatial.regrid.bilinear","raster_task.fusion.idw",
                            "raster_task.pchip","raster_task.spatial.bilinear","raster_task.spatial.nearest","spatial.xarray_cubic"} and
                            parameters.get("_verified_detail_distinct_centre_successor") is True):
                        actual=result.data.dataset
                        field=actual.get(context.variable)
                        if (identifier=="raster_task.fusion.idw" and result.report.get("boundary_extended_pixels")!=0
                                or identifier in {"raster_task.pchip","raster_task.spatial.bilinear","raster_task.spatial.nearest"} and (
                                    identifier=="raster_task.pchip" and result.report.get("exact_singleton_snapshot") is not True
                                    or identifier!="raster_task.pchip" and result.report.get("boundary_extended_pixels")!=0
                                    or "time" not in actual.coords or actual.time.ndim
                                    or actual.time.values!=context.sources[0].dataset.time.values[0])
                                or identifier=="spatial.xarray_cubic" and ("time" not in actual.coords
                                    or not np.array_equal(actual.time,context.sources[0].dataset.time))
                                or field is None or not np.isfinite(field.values).all()
                                or field.attrs.get("spatial_semantics")!="grid_estimate"
                                or not all(np.array_equal(actual[k],expected) for k,expected in
                                           (("lat",context.target_lat),("lon",context.target_lon)))):
                            raise DAGError("Scoped Detail centre resampling requires complete actual target estimates, without boundary extension",
                                           details={"kind":"output_contract"})
                        from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
                        attrs=dict(areal_support_status=UNVERIFIED_CENTRE_SUPPORT, source_role="model_estimate",
                                   ecodata_resource_provenance="model_estimate")
                        actual.attrs.update(attrs)
                        field.attrs.update(attrs)
                        result=replace(result,report={**result.report,"verified_detail_native_centres_used":True})
                    result=detail_point_output(result,context,detail_point_scope)
                    if gp_ordinary_scope is not None:
                        result = replace(result, report={**result.report, **gp_ordinary_scope})
                    if visible_metpy_scope is not None:
                        result = replace(result, report={**result.report, **visible_metpy_scope})
                    if (identifier == "raster_task.station.metpy_linear" and arity == 1
                            and parent_metadata[0].get("algorithm") == "fusion.visible_anchor_residual"
                            and parent_metadata[0].get("report", {}).get("A_kept_original_fine_centres") is True):
                        if result.report.get("boundary_extended_pixels") != 0:
                            raise DAGError("Scoped visible-to-MetPy requires numerical centre support without boundary extension",
                                           details={"kind":"output_contract"})
                        result = replace(result, report={**result.report,
                            "distinct_actual_visible_native_grid_used":True})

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
                if ('time_bounds' in root and 'time_bounds' in dataset and
                        'time' in root.sizes and 'time' in dataset.sizes and 'time' in dataset.coords and dataset.time_bounds.shape==(dataset.sizes['time'],2)):
                    for anchor in (0,1):
                        if np.array_equal(root.time.values,root.time_bounds.values[:,anchor]):
                            labels=dataset.time_bounds.values[:,anchor]
                            if not np.array_equal(dataset.time.values,labels):
                                # Re-anchor the produced intervals without erasing
                                # their own clock and CF bounds metadata.
                                produced_time = dataset.time
                                anchored = xr.DataArray(labels, dims=produced_time.dims,
                                                        attrs=dict(produced_time.attrs))
                                anchored.encoding = dict(produced_time.encoding)
                                dataset=dataset.assign_coords(time=anchored)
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
                producer = identifier
                qc_replaced = (identifier == "quality.robust_spike_mask"
                               and result.report.get("clip_mode") == "median"
                               and result.report.get("quarantined", 0) > 0)
                value_clipped = (identifier == "constraint.series_nonnegative"
                                 and result.report.get("clipped_values", 0) > 0)
                fallback = identifier == "fusion.series_missing_fallback"
                fallback_filled = fallback and result.report.get("filled", 0) > 0
                if identifier in {"bridge.select_time", "units.harmonize"} or (fallback and not fallback_filled):
                    primary = parent_metadata[result.report["primary_index"] if fallback else 0]
                    producer = primary.get("uncertainty_value_producer") or primary.get("algorithm") or "raw"
                unit_evidence = None
                if identifier == "units.harmonize":
                    from .bridges import _resolve_target_unit
                    from ecodata.engines.units import UnitEngine

                    approved = _resolve_target_unit(context)
                    actual = dataset[context.variable].attrs.get("units")
                    if not approved or not actual or not UnitEngine().equivalent(approved, actual):
                        raise DAGError("Actual unit conversion did not obtain the declared target unit",
                                       details={"kind": "output_contract"})
                    unit_evidence = actual
                return {'field':Artifact('working_field',result.data,dict(contract=CONTRACT,algorithm=identifier,
                    report=result.report, field_state=state.model_dump(), output_semantic_type=output_semantic,
                    verified_unit_conversion=unit_evidence,
                    uncertainty_value_producer=producer,
                    requires_exact_output_uncertainty=(inherits_uncertainty_guard or qc_replaced or value_clipped or fallback_filled
                                                       or identifier in strict_uncertainty_sources),
                    task_resources={**context.parameters.get('resource_preparation',{}),
                                    **result.report.get('resource_preparation',{})}))}
            self.adapters[identifier,mode]=NodeAdapter(
                dict({'p'+str(i):Port('working_field',('contract',)) for i in range(arity)},
                    **{'resource_'+name:Port('task_resource',('role',)) for name in resource_names},
                    **({'state':Port('fitted_state',('source_id','training_end'))} if state_required else {})),
                {'field':Port('working_field',('contract',))},compute)
            self.engine.adapters[identifier,mode]=self.adapters[identifier,mode]
        nodes=[];visited=set()
        from .raster_linear_instant_scope import CONSUMERS, KEY
        from .raster_linear_to_coarse import KEY as COARSE_LINEAR, DETAIL_KEY as DETAIL_LINEAR
        detail_native_linears=set()
        for parent in records.values():
            if parent["operation"]=="fusion.spatiotemporal_detail" and len(parent["parents"])==2:
                j=parent["parameters"].get("fine_index")
                if type(j) is not int or j not in (0,1):
                    continue
                i=parent["parents"][j]; raw=records[i]
                if (raw["operation"]=="temporal.raster_linear" and len(raw["parents"])==1
                        and records[raw["parents"][0]]["operation"]=="source"
                        and sum(i in row["parents"] for row in records.values())==1):
                    detail_native_linears.add(i)
        raster_linear_coarse = {row["parents"][0] for row in records.values()
                                if row["operation"] == "raster_task.coarse_consistency" and len(row["parents"]) == 1}
        from .raster_daily_state_xclim import PRODUCER as DAILY_STATE_SUCCESSOR
        daily_state_producers={row["parents"][0] for row in records.values()
                              if row["operation"]=="temporal.xclim_statistics" and len(row["parents"])==1}
        from .raster_linear_baseline_successor import BASELINES, KEY as BASELINE_KEY, TARGETS as SUCCESSOR_TARGETS
        from .raster_new_clock_scopes import NEAREST_SWITCH, DQM_NEAREST_SWITCH
        nearest_clock_producers={row["parents"][0] for row in records.values()
                                 if row["operation"] in {"baseline.temporal_nearest","baseline.temporal_ffill"} and len(row["parents"])==1
                                 and row["parameters"].get(SUCCESSOR_TARGETS)}
        nearest_dqm_producers = {row["parents"][0] for row in records.values()
                                 if row["operation"] == "bias.xsdba_dqm" and len(row["parents"]) == 1}
        quantile_native_pressure = {}
        for row in records.values():
            if row["operation"] == "vertical.metpy" and len(row["parents"]) == 1:
                axis = row["parameters"].get("vertical_coordinate")
                if isinstance(axis, str) and axis:
                    quantile_native_pressure.setdefault(row["parents"][0], set()).add(axis)
        from .visible_native_hourly_scope import KEY as VISIBLE_SUCCESSOR, UNIT_KEY as VISIBLE_UNIT_SUCCESSOR
        visible_native_producers = {
            row["parents"][0] for row in records.values()
            if row["operation"] == "baseline.temporal_linear" and len(row["parents"]) == 1
            and row["parameters"].get(SUCCESSOR_TARGETS)}
        from .nonnegative_native_gap import KEY as NATIVE_PARTICULATE_PROJECTION
        native_gap_projectors = {
            row["parents"][0] for row in records.values()
            if row["operation"] in {"reconstruction.grid_gap_linear","reconstruction.grid_gap_nearest","reconstruction.grid_gap_cubic"}
            and len(row["parents"]) == 1 and row["parameters"].get("grid_gap_recovery") is True
            and (row["operation"]=="reconstruction.grid_gap_nearest" or row["parameters"].get("grid_gap_interior_only") is True)}
        from .visible_metpy_native_scope import (A as VISIBLE_METPY_A, B as VISIBLE_METPY_B, KEY as VISIBLE_METPY_KEY,
                                                BILINEAR as VISIBLE_BILINEAR, BILINEAR_KEY as VISIBLE_BILINEAR_KEY)

        def native_visible_producers_for(consumer):
            return {row["parents"][0] for row in records.values()
                    if row["operation"] == consumer and len(row["parents"]) == 1
                    and records[row["parents"][0]]["operation"] == VISIBLE_METPY_A
                    and sum(row["parents"][0] in item["parents"] for item in records.values()) == 1
                    and isinstance(self.context.parameters.get("target_grid"), xr.Dataset)}

        native_visible_metpy_producers = native_visible_producers_for(VISIBLE_METPY_B)
        native_visible_bilinear_producers = native_visible_producers_for(VISIBLE_BILINEAR)
        from .native_nearest_edk import A as NATIVE_NEAREST_A, B as NATIVE_NEAREST_B, KEY as NATIVE_NEAREST_EDK
        native_nearest_edk=set()
        detail_nearest_edk_inputs={}
        for row in records.values():
            if row["operation"]!=NATIVE_NEAREST_B or len(row["parents"])!=1:
                continue
            nearest,=row["parents"]
            operator=records[nearest]
            if operator["operation"]!=NATIVE_NEAREST_A or len(operator["parents"])!=1:
                continue
            parent,=operator["parents"]
            origin=records[parent]
            if origin["operation"]=="source":
                native_nearest_edk.add(nearest)
            elif (origin["operation"]=="fusion.spatiotemporal_detail"
                    and len(origin["parents"])==2 and sum(parent in row["parents"] for row in records.values())==1
                    and sum(nearest in row["parents"] for row in records.values())==1
                    and all(records[key]["operation"]=="source" for key in origin["parents"])):
                detail_nearest_edk_inputs[nearest]=tuple(
                    int(records[key]["parameters"]["source"][6:]) for key in origin["parents"])
                native_nearest_edk.add(nearest)
        from .gp_native_ordinary_scope import A as NATIVE_GP, B as RASTER_ORDINARY, KEY as GP_ORDINARY
        native_gp_ordinary_producers = {
            row["parents"][0] for row in records.values()
            if row["operation"] == RASTER_ORDINARY and len(row["parents"]) == 1
            and records[row["parents"][0]]["operation"] == NATIVE_GP
            and len(records[row["parents"][0]]["parents"]) == 1
            and records[records[row["parents"][0]]["parents"][0]]["operation"] == "source"
            and sum(row["parents"][0] in item["parents"] for item in records.values()) == 1
            and isinstance(self.context.parameters.get("target_grid"), xr.Dataset)
        }
        from .native_recovered_edk import METHODS as EDK_SURFACE_REPAIR, KEY as EDK_NATIVE_INTERIOR
        edk_live_raw_repair_nodes = {
            name for name,row in records.items()
            if row["operation"]==NATIVE_NEAREST_B and len(row["parents"])==1
            and records[row["parents"][0]]["operation"] in EDK_SURFACE_REPAIR
            and len(records[row["parents"][0]]["parents"])==1
            and records[records[row["parents"][0]]["parents"][0]]["operation"]=="source"
        }
        from .station_rf_native_roles import (A as WEATHER_RF, B as RF_RESAMPLE, NEAREST as RF_NEAREST,
            JOINT_BILINEAR as RF_MODERN_BILINEAR, KEY as WEATHER_RF_NATIVE, MODE as WEATHER_RF_CONSUMER,
            ORDINARY as RF_ORDINARY, ORDINARY_KEY as WEATHER_RF_ORDINARY)
        from .station_rf_visible_epochs import A as JOINT_RF, B as JOINT_RF_VISIBLE, KEY as JOINT_RF_CLOCK, WEATHER, SEMANTIC
        from .station_rf_native_roles import BACKGROUND as BACKGROUND_RF, DISTINCT_JOINT_PREDICT_GRID, WEATHER_MODERN_NEAREST, DISTINCT_WEATHER_RASTER_CENTRES, DISTINCT_BACKGROUND_RASTER_CENTRES
        multi_utc_rf_producers = set()
        for consumer in records.values():
            parents=consumer["parents"]
            if consumer["operation"]==JOINT_RF_VISIBLE and len(parents)==2:
                index=consumer["parameters"].get("fine_index")
                if type(index) is not int or index not in (0,1) or records[parents[index]]["operation"] not in {JOINT_RF,WEATHER}:
                    continue
            elif (consumer["operation"] in {*SEMANTIC,"baseline.temporal_linear"} and len(parents)==1
                    and records[parents[0]]["operation"]==JOINT_RF):
                index=0
            elif (consumer["operation"] in {*SEMANTIC,"temporal.raster_linear"} and len(parents)==1
                    and records[parents[0]]["operation"] in {JOINT_RF,BACKGROUND_RF}
                    and len(records[parents[0]]["parents"])==1
                    and records[records[parents[0]]["parents"][0]]["operation"]=="source"):
                index=0
            else:
                continue
            parent=parents[index]
            if sum(parent in item["parents"] for item in records.values())==1:
                multi_utc_rf_producers.add(parent)
        from .station_rf_selected_model import SEMANTIC_KEY as RF_SEMANTIC_CLOCK

        from .station_rf_prior_affine import A as RF_PRIOR_AFFINE, KEY as RF_PRIOR_KEY
        from .station_rf_separate_model_fit import AFFINE as LIVE_STATION_AFF, AFFINE_INPUT_KEY as DISTINCT_RF_STATION_AFFINE

        exact_rf_station_affine={
            row["parents"][0] for row in records.values()
            if row["operation"] in {JOINT_RF,BACKGROUND_RF} and len(row["parents"])==1
            and records[row["parents"][0]]["operation"]==LIVE_STATION_AFF}

        exact_bg_prior_affine={
            row["parents"][0] for row in records.values()
            if row["operation"]==BACKGROUND_RF and len(row["parents"])==1
            and records[row["parents"][0]]["operation"]==RF_PRIOR_AFFINE
            and len(records[row["parents"][0]]["parents"])==1
            and records[records[row["parents"][0]]["parents"][0]]["operation"]=="source"}
        exact_rf_prior_affine={
            row["parents"][0] for row in records.values()
            if row["operation"]==JOINT_RF and len(row["parents"])==1
            and records[row["parents"][0]]["operation"]==RF_PRIOR_AFFINE} | exact_bg_prior_affine
        exact_semantic_rf = set()
        for consumer in records.values():
            if consumer["operation"] not in {BACKGROUND_RF,JOINT_RF,WEATHER_RF} or len(consumer["parents"])!=1:
                continue
            selected=records[consumer["parents"][0]]
            timestamps=selected.get("parameters",{}).get("timestamps")
            if (selected["operation"]=="bridge.select_time" and len(selected["parents"])==1
                    and isinstance(timestamps,(tuple,list)) and len(timestamps)==1
                    and records[selected["parents"][0]]["operation"] in SEMANTIC):
                exact_semantic_rf.add(selected["parents"][0])
        rf_distinct_targets = {
            row["parents"][0]:row["operation"] for row in records.values()
            if len(row["parents"])==1 and (records[row["parents"][0]]["operation"],row["operation"]) in {
                (WEATHER_RF,RF_RESAMPLE),(WEATHER_RF,RF_NEAREST),(WEATHER_RF,RF_ORDINARY),
                (BACKGROUND_RF,RF_RESAMPLE),(BACKGROUND_RF,"raster_task.spatial.nearest"),(JOINT_RF,RF_MODERN_BILINEAR),(WEATHER_RF,WEATHER_MODERN_NEAREST),
                (BACKGROUND_RF,RF_MODERN_BILINEAR),(WEATHER_RF,RF_MODERN_BILINEAR),(BACKGROUND_RF,WEATHER_MODERN_NEAREST),
                *((JOINT_RF, operation) for operation in DISTINCT_JOINT_PREDICT_GRID),
                *((WEATHER_RF, operation) for operation in DISTINCT_WEATHER_RASTER_CENTRES),
                *((BACKGROUND_RF, operation) for operation in DISTINCT_BACKGROUND_RASTER_CENTRES)}
            and len(records[row["parents"][0]]["parents"])==1
            and records[records[row["parents"][0]]["parents"][0]]["operation"]=="source"
            and sum(row["parents"][0] in item["parents"] for item in records.values())==1
            and isinstance(self.context.parameters.get("target_grid"), xr.Dataset)
        }
        from .spatiotemporal_detail import NATIVE_DETAIL_TARGET, NATIVE_CENTRE_TARGET
        detail_local_grid_nodes=set()
        detail_centre_producers=set()
        detail_centre_successors=set()
        detail_area_successors=set()
        detail_ordinary_producers=set()
        if isinstance(self.context.parameters.get("target_grid"),xr.Dataset):
            for current_key,current in records.items():
                if len(current["parents"])!=1 or current["operation"] not in {
                        "spatial.conservative","spatial.regrid.conservative","spatial.nearest","spatial.bilinear","spatial.regrid.nearest","spatial.regrid.bilinear","raster_task.station.metpy_linear",
                        "raster_task.fusion.idw","raster_task.pchip","raster_task.spatial.bilinear","raster_task.spatial.nearest","spatial.xarray_cubic",
                        "raster_task.station.pykrige_ordinary"}:
                    continue
                previous=current["parents"][0]
                if sum(previous in item["parents"] for item in records.values())!=1:
                    continue
                if current["operation"] in {"raster_task.station.metpy_linear","raster_task.fusion.idw","raster_task.pchip","raster_task.spatial.bilinear","raster_task.spatial.nearest",
                                            "raster_task.station.pykrige_ordinary"}:
                    selector=records[previous]
                    labels=selector["parameters"].get("timestamps")
                    if (selector["operation"]!="bridge.select_time" or len(selector["parents"])!=1
                            or not isinstance(labels,(list,tuple)) or len(labels)!=1):
                        continue
                    previous=selector["parents"][0]
                if (records[previous]["operation"]=="fusion.spatiotemporal_detail"
                        and sum(previous in item["parents"] for item in records.values())==1):
                    detail_local_grid_nodes.add(previous)
                    if current["operation"]=="spatial.regrid.conservative":
                        detail_area_successors.add(current_key)
                    if current["operation"]=="raster_task.station.pykrige_ordinary":
                        detail_ordinary_producers.add(previous)
                    if current["operation"] in {"spatial.nearest","spatial.bilinear","spatial.regrid.nearest","spatial.regrid.bilinear","raster_task.fusion.idw",
                            "raster_task.pchip","raster_task.spatial.bilinear","raster_task.spatial.nearest","spatial.xarray_cubic",
                            "raster_task.station.pykrige_ordinary"}:
                        detail_centre_producers.add(previous)
                        detail_centre_successors.add(current_key)
        from .station_rf_scoped_weather_upstream import COMPILE as WEATHER_FITTER,compiled as compile_weather_fitters
        weather_fitters=compile_weather_fitters(records)
        from .detail_qp_area import KEY as DETAIL_QP, RAW as RAW_QP
        from .detail_nonnegative_native_snapshot import KEY as DETAIL_PROJECT
        owned_pm_projections=set()
        for row in records.values():
            i=row["parameters"].get("fine_index")
            if row["operation"]=="fusion.spatiotemporal_detail" and len(row["parents"])==2 and type(i) is int and i in (0,1):
                p=row["parents"][i]
                previous=records[p]
                if (previous["operation"]=="raster_task.nonnegative" and len(previous["parents"])==1
                        and records[previous["parents"][0]]["operation"]=="source"
                        and sum(p in item["parents"] for item in records.values())==1):
                    owned_pm_projections.add(p)
        qp_sources={}
        qp_parents=set()
        raw_qp={}
        if isinstance(self.context.parameters.get("target_grid"),xr.Dataset):
            for consumer in records.values():
                i=consumer["parameters"].get("fine_index")
                if consumer["operation"]!="fusion.spatiotemporal_detail" or len(consumer["parents"])!=2 or type(i) is not int or i not in (0,1):
                    continue
                p=consumer["parents"][i]; o=consumer["parents"][1-i]; candidate=records[p]
                if (candidate["operation"]=="downscale.qp" and len(candidate["parents"])==1
                        and all(records[k]["operation"]=="source" for k in (candidate["parents"][0],o))
                        and sum(p in x["parents"] for x in records.values())==1):
                    raw_qp[p]=tuple(int(records[k]["parameters"]["source"][6:]) for k in (candidate["parents"][0],o))
            for key,row in records.items():
                if row["operation"]!="downscale.qp" or len(row["parents"])!=1:
                    continue
                parent=row["parents"][0]
                previous=records[parent]
                if (previous["operation"]=="fusion.spatiotemporal_detail" and len(previous["parents"])==2
                        and all(records[k]["operation"]=="source" for k in previous["parents"])
                        and sum(parent in item["parents"] for item in records.values())==1):
                    qp_sources[key]=tuple(int(records[k]["parameters"]["source"][6:]) for k in previous["parents"])
                    qp_parents.add(parent)
        from .qp_original_for_selected_joint import KEY as QP_JOINT_OWNER
        qp_for_selected_joint={
            source["parents"][0] for pick,source in records.items()
            if source["operation"]=="bridge.select_time" and len(source["parents"])==1
            and (producer:=records[source["parents"][0]])["operation"]=="downscale.qp" and len(producer["parents"])==1
            and records[producer["parents"][0]]["operation"]=="source"
            and sum(source["parents"][0] in c["parents"] for c in records.values())==1
            and any(c["operation"]=="fusion.station_rf_joint" and c["parents"]==[pick] for c in records.values())
        }

        from .detail_stack_actual_epoch import KEY as DETAIL_STACK, compiler_nodes as compile_detail_stack

        detail_stacks=compile_detail_stack(records)
        from .detail_station_ratio_replay import KEY as DETAIL_GAUGE, compilation as detail_gauge_roles

        detail_gauge=detail_gauge_roles(records,self.context)
        stack_unit_producers = {
            row["parents"][0] for row in records.values()
            if row["operation"] == "units.harmonize" and len(row["parents"]) == 1
        }
        temporal_linear_producers = {row["parents"][0] for row in records.values()
                                     if row["operation"] in CONSUMERS and len(row["parents"]) == 1}
        from .raster_linear_instant_scope import STACK_KEY as LINEAR_STACK,raw_linear_stack_parents
        linear_stacks=raw_linear_stack_parents(records)
        native_baseline_producers = {row["parents"][0] for row in records.values()
                                     if row["operation"] in BASELINES and len(row["parents"]) == 1}
        from .monthly_extreme_prior import KEY as MONTHLY_EXTREME, compilation as monthly_extreme_roles

        monthly_extreme=monthly_extreme_roles(records,self.context)
        from .rf_prior_native_snapshot import KEY as NATIVE_RF_PRIOR, PAIRS as NATIVE_RF_PAIRS, SELECTED_PRIOR

        native_rf_prior_nodes={
            node["parents"][0] for node in records.values()
            if len(node["parents"])==1
            and (records[node["parents"][0]]["operation"],node["operation"]) in NATIVE_RF_PAIRS
            and len(records[node["parents"][0]]["parents"])==1
            and records[records[node["parents"][0]]["parents"][0]]["operation"]=="source"
        }
        for row in records.values():
            if row["operation"]!="fusion.station_rf_background" or len(row["parents"])!=1:
                continue
            selected=records[row["parents"][0]]
            if selected["operation"]!="bridge.select_time" or len(selected["parents"])!=1:
                continue
            fitted=records[selected["parents"][0]]
            if (fitted["operation"] in SELECTED_PRIOR and len(fitted["parents"])==1
                    and records[fitted["parents"][0]]["operation"]=="source"):
                native_rf_prior_nodes.add(selected["parents"][0])
        from .rf_original_nearest import (PRODUCERS as NEAR_RF_PRODUCERS, B as NEAR_RF_B, BACK as LINEAR_RF_BG,
                                          LINEAR as LINEAR_RF_SOURCE, KEY as NEAR_RF_KEY, ROOT as NEAR_RF_ROOT)

        native_rf_temporal_producers=set()
        native_rf_original_roots={}
        for key,row in records.items():
            if row["operation"] not in {NEAR_RF_B, LINEAR_RF_BG} or len(row["parents"])!=1:
                continue
            a,=row["parents"]
            prior=records[a]
            allowed=(NEAR_RF_PRODUCERS if row["operation"]==NEAR_RF_B else {LINEAR_RF_SOURCE})
            if prior["operation"] in allowed and len(prior["parents"])==1:
                raw=records[prior["parents"][0]]
                if raw["operation"]=="source":
                    native_rf_temporal_producers.add(a)
                    native_rf_original_roots[key]=int(raw["parameters"]["source"][6:])
        from .rf_ordinary_model_parent import KEY as ORDINARY_RF_KEY, A as ORDINARY_RF_A, B as ORDINARY_RF_B
        exact_ordinary_rf={
            row["parents"][0] for row in records.values()
            if row["operation"]==ORDINARY_RF_B and len(row["parents"])==1
            and records[row["parents"][0]]["operation"]==ORDINARY_RF_A
            and len(records[row["parents"][0]]["parents"])==1
            and records[records[row["parents"][0]]["parents"][0]]["operation"]=="source"
        }
        from .station_rf_prior_monthly import A as RF_MONTHLY_A, B as RF_MONTHLY_B, KEY as RF_MONTHLY_KEY
        exact_monthly_rf={
            row["parents"][0] for row in records.values()
            if row["operation"]==RF_MONTHLY_B and len(row["parents"])==1
            and records[row["parents"][0]]["operation"]==RF_MONTHLY_A
            and len(records[row["parents"][0]]["parents"])==1
            and records[records[row["parents"][0]]["parents"][0]]["operation"]=="source"
        }
        def visit(key):
            if key in visited:return
            row=records[key]
            for parent in row['parents']:visit(parent)
            params=dict(row['parameters'])
            if row['operation']!='source':params['mode']='arity_'+str(len(row['parents']))
            if key in detail_gauge:
                params[DETAIL_GAUGE]=detail_gauge[key]
            if row["operation"]==RF_MONTHLY_A:
                params[RF_MONTHLY_KEY]=key in exact_monthly_rf
            if row["operation"]==ORDINARY_RF_A:
                params[ORDINARY_RF_KEY]=key in exact_ordinary_rf
            if row["operation"] in NEAR_RF_PRODUCERS:
                params[NEAR_RF_KEY]=key in native_rf_temporal_producers
            if row["operation"] in {NEAR_RF_B, LINEAR_RF_BG}:
                params[NEAR_RF_ROOT]=native_rf_original_roots.get(key)
            if row["operation"] in {method for method,_ in NATIVE_RF_PAIRS}:
                params[NATIVE_RF_PRIOR]=key in native_rf_prior_nodes
            if key in monthly_extreme:
                params[MONTHLY_EXTREME]=monthly_extreme[key]
            if row["operation"] in {"reconstruction.grid_gap_cubic","raster_task.spatial.bilinear"}:
                from .native_daily_spatial_xclim import KEY as NATIVE_DAILY_SPATIAL

                params[NATIVE_DAILY_SPATIAL] = key in daily_state_producers
            if row["operation"] in {WEATHER_RF,BACKGROUND_RF,JOINT_RF}:
                consumer=rf_distinct_targets.get(key)
                params[WEATHER_RF_NATIVE]=consumer in {RF_RESAMPLE,RF_NEAREST,RF_MODERN_BILINEAR,WEATHER_MODERN_NEAREST,*DISTINCT_JOINT_PREDICT_GRID,*DISTINCT_WEATHER_RASTER_CENTRES,*DISTINCT_BACKGROUND_RASTER_CENTRES}
                params[WEATHER_RF_ORDINARY]=consumer==RF_ORDINARY and row["operation"] in {WEATHER_RF,JOINT_RF}
                params[WEATHER_RF_CONSUMER]=consumer
            if row["operation"] in {JOINT_RF,WEATHER,BACKGROUND_RF}:
                params[JOINT_RF_CLOCK]=key in multi_utc_rf_producers
            if row["operation"] == NATIVE_GP:
                params[GP_ORDINARY] = key in native_gp_ordinary_producers
            if row["operation"] == "fusion.visible_anchor_residual":
                params[VISIBLE_METPY_KEY] = key in native_visible_metpy_producers
                params[VISIBLE_BILINEAR_KEY] = key in native_visible_bilinear_producers
                params[VISIBLE_SUCCESSOR] = key in visible_native_producers
                params[VISIBLE_UNIT_SUCCESSOR] = key in stack_unit_producers
                from .station_rf_visible_selected import KEY as VISIBLE_JOINT_RF

                params[VISIBLE_JOINT_RF] = len(row["parents"])==2 and all(
                    records[j]["operation"]=="source" for j in row["parents"]) and any(
                    selection["operation"]=="bridge.select_time" and selection["parents"]==[key]
                    and any(consumer["operation"]=="fusion.station_rf_joint" and consumer["parents"]==[pick]
                            for consumer in records.values())
                    for pick,selection in records.items())
            if row["operation"] == "raster_task.nonnegative":
                params[NATIVE_PARTICULATE_PROJECTION] = key in native_gap_projectors
            if row["operation"] == "raster_task.coarse_consistency":
                from .qp_affine_coarse_anchor import INDEX, OPTION, guard_inputs_before_fit, original_index

                if params.get(OPTION) is True:
                    params[INDEX] = original_index(records, row["parents"][0])
                    guard_inputs_before_fit(self.context, params[INDEX])
            if row["operation"] in SEMANTIC:
                params[RF_SEMANTIC_CLOCK]=key in exact_semantic_rf
            if row["operation"]==RF_PRIOR_AFFINE:
                params[RF_PRIOR_KEY]=key in exact_rf_prior_affine
                params["_background_affine_prior_scope"]=key in exact_bg_prior_affine
            if row["operation"]=="fusion.kriging_edk":
                from .station_rf_surface_edk import KEY as JOINT_RF_EDK_SCOPE

                params[JOINT_RF_EDK_SCOPE]=(len(row["parents"])==1 and records[row["parents"][0]]["operation"]=="source"
                    and any(other["operation"]=="fusion.station_rf_joint" and other["parents"]==[key]
                            for other in records.values()))
            if row["operation"]==LIVE_STATION_AFF:
                params[DISTINCT_RF_STATION_AFFINE]=key in exact_rf_station_affine
            from .gp_observation_interpolation_parent import FOREST_SURFACE
            from .station_rf_separate_model_fit import FOREST_FIT_SCOPE

            from .station_rf_points_lineage import KEY as FOREST_POINT_GRID, POINTS as FOREST_POINTS

            if row["operation"] in {*FOREST_SURFACE, FOREST_POINTS}:
                flag=FOREST_POINT_GRID if row["operation"]==FOREST_POINTS else FOREST_FIT_SCOPE
                params[flag]=any(
                    other["operation"] in {"fusion.station_rf_joint", "fusion.station_rf_background"}
                    and other["parents"] == [key] for other in records.values())
            if row["operation"]=="fusion.station_rf_joint":
                from .station_rf_model_feature import AREA_INDEX, AREA_OPERATIONS

                area=records[row["parents"][0]] if len(row["parents"])==1 else {}
                orig=records[area["parents"][0]] if area.get("operation") in AREA_OPERATIONS and len(area["parents"])==1 else {}
                params[AREA_INDEX]=(int(orig["parameters"]["source"][6:]) if orig.get("operation")=="source" else None)
            if row["operation"]=="raster_task.nonnegative":
                params[DETAIL_PROJECT]=key in owned_pm_projections
            if row["operation"]=="spatial.xarray_mean":
                params["_scoped_mean_before_bounded_detail"]=any(
                    other["operation"]=="fusion.spatiotemporal_detail" and key in other["parents"]
                    for other in records.values())
            if row["operation"] in {"downscale.qp","bias.dynamic_regime"}:
                params[WEATHER_FITTER]=key in weather_fitters
            if row["operation"]=="downscale.qp":
                params[QP_JOINT_OWNER]=key in qp_for_selected_joint
                params[DETAIL_QP]=qp_sources.get(key)
                params[RAW_QP]=raw_qp.get(key)
            from .raster_ordinary_live_centres import DETAIL_SOURCE as DETAIL_ORDINARY, JOINT_AFFINE_SOURCE

            if row["operation"]==JOINT_RF:
                params[JOINT_AFFINE_SOURCE]=any(
                    other["operation"]=="bias.station_affine" and other["parents"]==[key]
                    for other in records.values())
            if row["operation"]=="fusion.spatiotemporal_detail":
                params[DETAIL_ORDINARY]=key in detail_ordinary_producers
                params[DETAIL_QP]=key in qp_parents
                params[NATIVE_DETAIL_TARGET]=key in detail_local_grid_nodes
                params[NATIVE_CENTRE_TARGET]=key in detail_centre_producers
            if row["operation"] in {"spatial.nearest","spatial.bilinear","spatial.regrid.nearest","spatial.regrid.bilinear","raster_task.fusion.idw",
                            "raster_task.pchip","raster_task.spatial.bilinear","raster_task.spatial.nearest","spatial.xarray_cubic",
                            "raster_task.station.pykrige_ordinary"}:
                params["_verified_detail_distinct_centre_successor"]=key in detail_centre_successors
            if row["operation"]=="spatial.regrid.conservative":
                from .detail_native_conservative import KEY as DETAIL_EXACT_AREA

                params[DETAIL_EXACT_AREA]=key in detail_area_successors
            if row["operation"] == "scale.semantic_stack":
                params[DETAIL_STACK]=key in detail_stacks
                params["_scoped_stack_raw_unit_successor"] = key in stack_unit_producers and self.context.variable != "feature_stack"
                from .stack_named_pm_station import KEY as STACK_PM_SOURCE

                params[STACK_PM_SOURCE]=len(row["parents"])==2 and all(
                    records[j]["operation"]=="source" for j in row["parents"]) and any(
                    convert["operation"]=="units.harmonize" and convert["parents"]==[key] and any(
                        q["operation"]=="fusion.station_rf_background" and q["parents"]==[u] for q in records.values())
                    for u,convert in records.items())
            if row["operation"]=="bias.xsdba_scaling":
                from .detail_balanced_prior import KEY as DETAIL_BALANCE

                params[DETAIL_BALANCE]=None
                if len(row["parents"])==1:
                    before=records[row["parents"][0]]
                    raw=before["parents"]
                    if (before["operation"]=="fusion.spatiotemporal_detail" and len(raw)==2
                            and all(records[k]["operation"]=="source" for k in raw)):
                        recipe=before["parameters"]
                        params[DETAIL_BALANCE]=dict(roots=tuple(int(records[k]["parameters"]["source"][6:]) for k in raw),
                            fine_index=recipe["fine_index"],detail_strength=recipe["detail_strength"])
            if row["operation"] in {"bias.xsdba_qdm","bias.xsdba_dqm","bias.xsdba_eqm"}:
                axes = quantile_native_pressure.get(key, ())
                params["_verified_quantile_native_pressure_successor"] = next(iter(axes)) if len(axes) == 1 else None
            if row["operation"]=="temporal.raster_nearest":
                params[NEAREST_SWITCH]=key in nearest_clock_producers
                params[DQM_NEAREST_SWITCH]=key in nearest_dqm_producers
                params[NATIVE_NEAREST_EDK]=key in native_nearest_edk
                params["_detail_nearest_edk_original_axes"]=detail_nearest_edk_inputs.get(key)
            if row["operation"]==NATIVE_NEAREST_B:
                params[NATIVE_NEAREST_EDK]=len(row["parents"])==1 and row["parents"][0] in native_nearest_edk
                params[EDK_NATIVE_INTERIOR]=key in edk_live_raw_repair_nodes
                from .station_rf_edk_epoch import A as RF_BACKGROUND, DIRECT as RF_EDK
                if len(row["parents"]) == 1:
                    producer = records[row["parents"][0]]
                    params[RF_EDK] = (producer["operation"] in {RF_BACKGROUND,JOINT_RF,WEATHER_RF} and len(producer["parents"]) == 1
                                      and records[producer["parents"][0]]["operation"] == "source")
                else:
                    params[RF_EDK] = False
            if row['operation'] == 'temporal.raster_linear':
                params[KEY] = key in temporal_linear_producers
                params[LINEAR_STACK] = key in linear_stacks
                params[BASELINE_KEY] = key in native_baseline_producers
                params[DAILY_STATE_SUCCESSOR] = key in daily_state_producers
                params[COARSE_LINEAR] = key in raster_linear_coarse
                params[DETAIL_LINEAR] = key in detail_native_linears
            if row['operation'] != 'source':
                from .prior_graph_replay import BIAS_ALGORITHMS, compile_prefix, guard_no_double_correction

                managed_station_fill = False
                if "_station_grid_workflow" in self.context.parameters:
                    from .station_grid_workflow import STATION_GRID_ALGORITHMS, compile_station_grid_prefix
                    if row['operation'] in STATION_GRID_ALGORITHMS:
                        # This separate binder proves originals are unchanged, uses
                        # only new missing slots, and pairs same-prefix earlier history.
                        managed_station_fill = True
                        params['_station_grid_prefix'] = compile_station_grid_prefix(records, key)
                if not managed_station_fill:
                    guard_no_double_correction(records, key)
                if row['operation'] in BIAS_ALGORITHMS:
                    params['_training_replay_prefix'] = compile_prefix(records, key)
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
        bundle = result['outputs']['field'].value
        return (bundle if keep_bundle else bundle.dataset),result['trace']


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
