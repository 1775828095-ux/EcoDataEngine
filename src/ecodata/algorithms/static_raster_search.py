"""Static rasters -> existing graph service using a declared reduced-scale proxy.

No synthetic timestamp, new kernel, local optimizer or independent accuracy claim.
"""
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import xarray as xr
from ecodata.algorithms.numerical_search import save
from ecodata.algorithms.autonomous_decision import clean,Executor
from ecodata.algorithms.raster_reconstruction_task import edges,overlap_weights
from ecodata.algorithms.search_accounting import SearchAccount
from ecodata.evaluation.quality_gates import ResultQualityGate


def submit(inputs,request,evaluation,folder,*,budget,seed,progress=None,validation=None):
    from ecodata.algorithms.platform_search import (parse_inputs,make_context,SearchInput,
        RasterSearchValidation,platform_registry)
    from ecodata.algorithms.field_mutation import submit as search
    from ecodata.algorithms.autonomous_field import field_registry
    started=perf_counter()
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    parsed,audit=parse_inputs(inputs)
    parsed=[(role,ds.sortby('lat').sortby('lon')) for role,ds in parsed]
    source_roles=[role for role,_ in parsed if role in {'primary','background'}]
    if source_roles.count('primary')!=1:
        raise ValueError('Static validation needs exactly one primary reference source; label other fields as background')
    primary_index=source_roles.index('primary')
    primary_key=f's{primary_index}'
    context,quality,_=make_context(parsed,request,allow_unaligned_time=True)
    variable=context.variable;primary=context.sources[primary_index].dataset
    if context.semantic_type!='continuous':raise ValueError('Static proxy requires continuous rasters; categorical averaging is forbidden')
    if min(primary.sizes['lat'],primary.sizes['lon'])<4:raise ValueError('Static spatial validation requires at least four real cells per axis')
    alignment=[]
    aligned_sources=[]
    registry=platform_registry()
    for index,source in enumerate(context.sources):
        if any(not np.array_equal(source.dataset[axis],primary[axis]) for axis in ('lat','lon')) or source.dataset.attrs.get('crs')!=primary.attrs.get('crs'):
            support=source.dataset[variable].attrs.get('spatial_semantics')
            if support in {'cell_mean','flux','cell_total'}:
                raise ValueError('Static proxy alignment needs an explicit conservative support contract for cell means, fluxes or totals')
            bridge=registry.get('bridge.reproject_crs')
            result=bridge.run(replace(context,sources=(source,context.sources[primary_index])))
            source=result.data
            alignment.append(dict(source_index=index,algorithm=bridge.spec.id,report=result.report))
        aligned_sources.append(source)
    context=replace(context,sources=tuple(aligned_sources))
    source_iter=iter(context.sources)
    parsed=[(role,next(source_iter).dataset if role in {'primary','background'} else ds) for role,ds in parsed]
    # Downstream degradation and explicit-reference search both consume these
    # actual prepared fields, not the uploaded pre-conversion bytes.
    inputs=[SearchInput(item.filename,role,bytes(ds.to_netcdf(engine='h5netcdf')),netcdf_prepared=True)
            for item,(role,ds) in zip(inputs,parsed)]
    save(folder/'input_preparation.json',dict(grid_alignment=alignment,unit=request['unit'],raw_inputs=audit))
    for axis in ('lat','lon'):
        target=request.get('target_'+axis)
        if target is not None and not np.array_equal(np.asarray(target),primary[axis].values):
            raise ValueError('Static reduced-scale validation needs a reference on the declared target grid; target is never silently replaced')
    child=dict(request,adapter='static_raster_execution',soft_guidance=False,
        target_lat=primary.lat.values.tolist(),target_lon=primary.lon.values.tolist())
    child.pop('processing_goal',None)
    if not child.get('model_profile') and not child.get('application_contract'):
        child['application_contract']=dict(id='static-raster',version='1',field=variable,unit=request['unit'],
            semantic_type='continuous',valid_range=None,issues=[],evidence='Explicit static raster unit, geometry and physical variable; no observation time inferred')
    selection_reference = validation
    prepared=[];operators={}
    if validation is None:
        if not request.get('bound_grid_alignment'):
            for axis in ('lat','lon'):
                fine=edges(primary[axis].values);coarse=np.r_[fine[::2],fine[-1]] if (len(fine)-1)%2 else fine[::2]
                centres=(coarse[1:]+coarse[:-1])/2
                operators[axis]=(centres,overlap_weights(fine,coarse,axis=='lat').toarray())
        for item,(role,ds) in zip(inputs,parsed):
            if role not in {'primary','background'}:raise ValueError('Static proxy auxiliary/state resources need their own compatible degradation contract')
            values=np.asarray(ds[variable].transpose('lat','lon').values,float)
            if not np.isfinite(values).all():raise ValueError('Static reduced-scale proxy needs finite native cells; natural missing values are not reference truth')
            if request.get('bound_grid_alignment'):
                from affine import Affine
                from ecodata.spatial.regridding import reconstruction_grid_input,window_alignment_methods
                lat=ds.lat.values;lon=ds.lon.values
                dy,dx=lat[1]-lat[0],lon[1]-lon[0]
                if not (np.allclose(np.diff(lat),dy) and np.allclose(np.diff(lon),dx)):
                    raise ValueError('Window alignment requires regular coordinates')
                transform=Affine(dx,0,lon[0]-.5*dx,0,dy,lat[0]-.5*dy)
                coarse=ds[[variable]].copy(deep=False)
                coarse[variable]=ds[variable].transpose('lat','lon').copy(data=reconstruction_grid_input(
                    values,transform,ds.attrs['crs'],window_alignment_methods()[request['bound_grid_alignment']]))
            else:
                reduced=operators['lat'][1]@values@operators['lon'][1].T
                coarse=xr.Dataset({variable:(('lat','lon'),reduced,dict(ds[variable].attrs))},
                    coords={axis:operators[axis][0] for axis in ('lat','lon')},attrs=dict(ds.attrs))
            prepared.append(SearchInput(item.filename,item.role,bytes(clean(coarse).to_netcdf(engine='h5netcdf')),netcdf_prepared=True))
        reference=primary[variable].copy(deep=True);reference.attrs['split']='search_validation'
        validation=RasterSearchValidation(reference,variable)
        validation.protocol.update(reference_scope='Uploaded native product at reduced scale; NOT independent truth',accuracy_claim=False)
        protocol=dict(kind='static_reduced_resolution_proxy',operator='Existing latitude-area/longitude overlap weights; 2-cell intervals',
            synthetic_timestamp=False,reference_leaves_prediction_input=True,independent_confirmation=False,
            operators={axis:dict(coarse_centres=centres.tolist(),weights=weights.tolist()) for axis,(centres,weights) in operators.items()})
        if request.get('bound_grid_alignment'):
            protocol.update(operator='Same window degradation and bound reconstruction used by the recommendation pretrial',
                            bound_grid_alignment=request['bound_grid_alignment'])
            protocol.pop('operators')
    else:
        from ecodata.algorithms.platform_search import BlockedSearchValidation, BlockedReference
        from ecodata.evaluation.blocked_confirmation import validate_partition_support

        prepared=list(inputs)
        if isinstance(evaluation, BlockedReference):
            if not isinstance(selection_reference, BlockedSearchValidation):
                selection_reference = BlockedSearchValidation(selection_reference.reference, variable, axes=['space'])
            validate_partition_support(selection_reference.blocks, evaluation.blocks)
            validation = selection_reference
        else:
            validation = RasterSearchValidation(selection_reference.reference,variable)
        protocol=dict(kind='explicit_static_validation',synthetic_timestamp=False,
                      independent_confirmation=isinstance(evaluation, BlockedReference))
    protocol.update(primary_key=primary_key,source_order=source_roles)
    save(folder/'static_protocol.json',dict(protocol,inputs=audit,quality=quality,budget=budget,seed=seed))
    backend_metric = None if getattr(evaluation, 'protocol', {}).get('kind') == 'reference_error' else evaluation
    result=search(prepared,child,backend_metric,folder/'search',budget=budget,seed=seed,progress=progress,validation=validation)
    result['static_protocol']=protocol
    result['confirmed_initial']=[]
    if result.get('best'):
        record=json.loads((folder/'search/selection_freeze.json').read_text(encoding='utf8'))
        records=record['graph'];ranked=result['frozen_transfer_order']
        result['selected_graph']=dict(key=record['key'],records={k:records[k] for k in ranked[0]['nodes']})
        context=replace(context,target_lat=tuple(child['target_lat']),target_lon=tuple(child['target_lon']))
        registry=field_registry(platform_registry(),context)
        costs=result['total_cost']
        kernel_limit=budget.get('total_call_limit') or budget['objective_limit']
        remaining=max(0,kernel_limit-costs['used'])
        seconds=max(0.,budget['wall_seconds']-costs['service_seconds'])
        ledger=SearchAccount(remaining,seconds)
        executor=Executor(context,registry,account=ledger,phase='deploy')
        attempts=[]
        result['candidate_trial_available']=False
        for entry in ranked:
            if len(attempts)>=budget['proposal_limit'] or ledger.exhausted('deploy'):
                break
            key=entry['key'];graph={k:records[k] for k in entry['nodes']}
            attempt=dict(key=key,proxy_rank=len(attempts)+1)
            attempts.append(attempt)
            try:
                candidate,trace=executor.execute(graph,key)
                actual=candidate[variable];target=primary[variable]
                if (set(actual.dims)!=set(target.dims) or actual.attrs.get('units')!=request['unit']
                    or any(not np.array_equal(actual[axis],target[axis]) for axis in target.dims)):
                    raise ValueError('Static transfer does not match target dimensions, coordinates or unit')
                checks=ResultQualityGate().validate(primary,candidate,variable=variable,
                    semantic_type=context.semantic_type,nonnegative=bool(context.model_constraints.get('nonnegative')))
                if checks['status']=='BLOCK' or not np.isfinite(actual.values).all():
                    raise ValueError('Static transfer failed output quality or finite coverage')
                attempt.update(status='PASS',quality=checks,
                    identical_to_primary_values=bool(np.array_equal(actual.transpose(*target.dims).values,
                                                                    target.values,equal_nan=True)))
                used = {str(k) for k, value in graph.items() if value.get('operation') == 'source'}
                attempt['source_inputs'] = sorted(used)
                result.update(transfer_graph=dict(key=key,records=graph),transfer_trace=trace)
                if key!=primary_key:
                    path=folder/'candidate.nc';clean(candidate).to_netcdf(path,engine='h5netcdf')
                    with xr.open_dataset(path) as restored:xr.testing.assert_allclose(candidate,restored.load())
                    result.update(candidate_product=str(path),candidate_trial_available=True)
                    if (protocol['independent_confirmation'] and key == record['key'] and len(used) > 1):
                        from ecodata.evaluation.blocked_confirmation import review

                        gate = review(validation(candidate), validation(primary), evaluation(candidate),
                                      evaluation(primary), quality_pass=True,
                                      risk_limits=request.get('review_risk_limits'))
                        gate.update(reference_basis='EXPLICIT_DISJOINT_STATIC_REFERENCE',
                                    axes=['space'], accuracy_recommended=gate['recommended'])
                        result['recommendation_review'] = gate
                        if gate['recommended']:
                            result.update(delivered_graph=result['transfer_graph'], delivered_best=result['best'],
                                          final_validation_best_delivered=True, candidate_trial_available=False)
                break
            except (ValueError,RuntimeError,KeyError) as exc:
                attempt.update(status='REJECTED',reason=str(exc),trace=getattr(exc,'trace',[]))
        transfer=ledger.receipt()
        result.update(transfer_attempts=attempts,transfer_kernel_calls=transfer['used'],transfer_cost=transfer,
            transfer_stop='COMPATIBLE_FROZEN_GRAPH' if result.get('transfer_graph') else
                'BUDGET_STOP' if len(attempts)<len(ranked) else 'NO_COMPATIBLE_FROZEN_GRAPH',
        )
        recommended = result.get('recommendation_review', {}).get('recommended', False)
        product=folder/'product.nc'
        if recommended:
            clean(candidate).to_netcdf(product,engine='h5netcdf')
            with xr.open_dataset(product) as restored:xr.testing.assert_allclose(candidate,restored.load())
        else:
            result.update(delivered_graph=dict(key=primary_key,records={primary_key:records[primary_key]}),
                          final_validation_best_delivered=record['key']==primary_key)
            clean(primary).to_netcdf(product,engine='h5netcdf')
            with xr.open_dataset(product) as restored:xr.testing.assert_allclose(primary,restored.load())
        result.update(search_status=result['status'],status='PASS',product=str(product),
                      delivery_status='ENHANCEMENT_RECOMMENDED' if recommended else 'BASELINE_RETAINED')
        if 'recommendation_review' not in result:
            from ecodata.evaluation.blocked_confirmation import unavailable
            reason = ('Static product reconstruction is not independent environmental accuracy evidence'
                      if not protocol['independent_confirmation'] else 'Frozen fusion did not reach independent assessment')
            result['recommendation_review'] = unavailable(reason, basis=protocol['kind'], axes=['space'])
        result['post_mutation_acceptance'] = result['recommendation_review']
        result['end_to_end_cost']=dict(kernel_calls=costs['used']+transfer['used'],kernel_limit=kernel_limit,
            remaining_kernel_calls=remaining-transfer['used'],transfer_seconds_available=seconds,
            remaining_numerical_seconds=max(0.,seconds-transfer['service_seconds']),wall_seconds=perf_counter()-started)
    if not result.get('product') and protocol['kind'] == 'static_reduced_resolution_proxy':
        checks = ResultQualityGate().validate(primary, primary, variable=variable,
            semantic_type=context.semantic_type, nonnegative=bool(context.model_constraints.get('nonnegative')),
            expected_output_unit=request['unit'])
        if checks['status'] != 'BLOCK' and np.isfinite(primary[variable].values).all():
            baseline = folder/'product.nc'
            clean(primary).to_netcdf(baseline, engine='h5netcdf')
            with xr.open_dataset(baseline) as restored:
                xr.testing.assert_allclose(primary, restored.load())
            result.update(product=str(baseline), delivery_status='BASELINE_RETAINED',
                          delivery_quality=checks, candidate_trial_available=False,
                          delivered_graph=dict(key=primary_key, records={primary_key: dict(
                              operation='source', parents=[], parameters=dict(source='source'+str(primary_index)))}))
    save(folder/'summary.json',result)
    return result
