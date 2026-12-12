import numpy as np
import pandas as pd
import pytest
import xarray as xr
from dataclasses import replace

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import (
    apply_prepared_recommendation, execute_field_graph, proposal_request, recommendation_session,validate,
)
from ecodata.core.schemas import EcoDataBundle


def graph(algorithm, parents, **parameters):
    return dict(nodes=[dict(id='result',algorithm=algorithm,parents=parents,parameters=parameters)],output='result')


def test_producer_ports_are_exhaustive_and_unused_inputs_cannot_be_attached():
    registry=platform_registry()
    for spec in registry.specs():
        if spec.status=='available' and spec.category!='validation':
            assert 'source_arity' in spec.input_contract or 'min_sources' in spec.input_contract,spec.id
    for algorithm in ['spatial.median_filter','temporal.xclim_statistics','vertical.metpy','fusion.idw']:
        with pytest.raises(ValueError,match='arity'):
            validate(graph(algorithm,['source:0','source:1']),registry,2)
    with pytest.raises(ValueError,match='arity'):
        validate(graph('fusion.primary_weighted_mean',['source:0']),registry,1)
    with pytest.raises(ValueError,match='Duplicate'):
        validate(graph('fusion.primary_weighted_mean',['source:0','source:0']),registry,1)
    with pytest.raises(ValueError,match='parameters'):
        validate(graph('raster_task.coarse_consistency',['source:0'],coarse_reference=[1]),registry,1)
    assert registry.get('fusion.idw').spec.input_contract['source_roles']==['target_geometry']
    assert registry.get('raster_task.fusion.idw').spec.input_contract['source_roles']==['field_values']


def test_fitted_history_uses_matching_entity_and_prior_data_instead_of_refitting():
    registry=platform_registry()
    dates=pd.date_range('2015-10-01',periods=4,freq='h')
    ds=xr.Dataset({'rain':('time',[1.,np.nan,2.,3.],dict(
        units='mm',spatial_semantics='point',temporal_semantics='instantaneous'))},
        coords={'time':dates},attrs={'entity_id':'A','time_basis':'UTC'})
    state=dict(variable='rain',unit='mm',training_end='2014-12-31',medians=np.arange(24.)+9.)
    ctx=AlgorithmContext((EcoDataBundle(ds),),'rain','continuous',parameters=dict(entity_history={'A':state}))
    proposal=graph('baseline.temporal_hour_median',['source:0'])
    result,trace=execute_field_graph(proposal,registry,ctx)
    assert result.rain.values.tolist()==[1.,10.,2.,3.]
    assert any(e['to'].endswith('.resource_entity_history') for node in trace for e in node['edges'])
    from sklearn.neighbors import KNeighborsRegressor
    from ecodata.algorithms.mixed_gap_dag import calendar_features
    past=pd.date_range('2014-10-01',periods=4,freq='h')
    state['knn']=KNeighborsRegressor(n_neighbors=1).fit(calendar_features(past),[4.,7.,8.,9.])
    knn,_=execute_field_graph(graph('baseline.temporal_calendar_knn',['source:0']),registry,ctx)
    assert knn.rain.values.tolist()==[1.,7.,2.,3.]
    missing=proposal_request(registry, replace(ctx, parameters={}), {"task": "temporal"})
    assert not missing["requirements"]["matches"]["baseline.temporal_hour_median"]["eligible"]
    state['training_end']='2016-01-01'
    with pytest.raises(Exception,match='Training end must precede'):
        execute_field_graph(proposal,registry,ctx)


def test_other_branch_cannot_lend_its_time_anchor():
    registry=platform_registry()
    bounds=pd.date_range('2016-01-01',periods=5,freq='D').values
    def source(times):
        return EcoDataBundle(xr.Dataset({'rain':('time',[2.,3.,4.,5.]),'time_bounds':(('time','b'),np.column_stack([bounds[:-1],bounds[1:]]))},
                                        coords={'time':times}))
    ctx=AlgorithmContext((source(bounds[:-1]),source(bounds[1:])),'rain','continuous')
    product,_=execute_field_graph(graph('baseline.temporal_nearest',['source:1']),registry,ctx)
    np.testing.assert_array_equal(product.time,bounds[1:])


def test_frozen_explicit_graph_survives_active_provider(tmp_path):
    request=dict(recommended_graphs=[graph('spatial.median_filter',['source:0'])],recommendations_frozen=True)
    with recommendation_session(lambda payload:pytest.fail('frozen graph was overwritten')):
        assert apply_prepared_recommendation(None,None,request,tmp_path)==(request,0.)


def test_recommendation_checks_actual_parent_subset_and_preserves_quality_block(tmp_path):
    registry = platform_registry()
    field = xr.Dataset({"rain": ("time", [-2., 3.], {"units": "mm", "physical_variable": "precipitation"})},
                       coords={"time": pd.date_range("2021-01-01", periods=2, freq="h")})
    source = EcoDataBundle(field)
    context = AlgorithmContext((source, source), "rain", "continuous", model_constraints={"nonnegative": True})
    operation = "constraint.series_nonnegative"
    request = {"task": "temporal"}
    assert not registry.get(operation).compatibility(context).eligible
    proposed = graph(operation, ["source:1"])

    def provider(payload):
        assert payload["algorithms"][operation]["executable"]
        assert "discovery" not in payload
        return {"graph": proposed}

    with recommendation_session(provider):
        prepared, _ = apply_prepared_recommendation(registry, context, request, tmp_path)
    result, _ = execute_field_graph(prepared["recommended_graphs"][0]["graph"], registry, context)
    np.testing.assert_allclose(result.rain, [0., 3.])
    blocked = replace(context, input_quality={"status": "BLOCK"})
    assert not proposal_request(registry, blocked, request)["requirements"]["matches"][operation]["eligible"]


def test_discovery_uses_real_parameter_proposals_without_overriding_explicit_values():
    registry = platform_registry()
    source = EcoDataBundle(xr.Dataset({"v": ("time", [1., 2.], {"units": "1", "physical_variable": "v"})},
                                      coords={"time": [0, 1]}))
    context = AlgorithmContext((source, source), "v", "continuous")
    operation = "fusion.primary_weighted_mean"
    request = {"task": "temporal"}
    payload = proposal_request(registry, context, request)
    row = next(row for row in payload["discovery"]["algorithms"] if row["id"] == operation)
    parameters = row["trials"][0]["parameters"]
    assert 0.5 < parameters["primary_share"] < 1
    assert payload["requirements"]["matches"][operation]["eligible"]
    result, _ = execute_field_graph(graph(operation, ["source:0", "source:1"], **parameters), registry, context)
    np.testing.assert_allclose(result.v, [1., 2.])
    invalid = replace(context, parameters={"primary_share": .1})
    assert not proposal_request(registry, invalid, request)["requirements"]["matches"][operation]["eligible"]
    different = EcoDataBundle(source.dataset.assign(v=source.dataset.v.assign_attrs(physical_variable="other")))
    mismatch = replace(context, sources=(source, different))
    assert not proposal_request(registry, mismatch, request)["requirements"]["matches"][operation]["eligible"]


def test_daily_month_mean_graph_uses_prior_state_and_preserves_observed_values():
    registry = platform_registry()
    time = pd.date_range("2021-02-01", periods=3)
    field = xr.Dataset({"rain": (("time", "lat", "lon"), [[[2.]], [[np.nan]], [[4.]]],
                       {"units": "mm/day", "physical_variable": "precipitation_amount",
                        "spatial_semantics": "point", "temporal_semantics": "accumulation"})},
                       coords={"time": time, "lat": [32.], "lon": [66.]}, attrs={"source_id": "A"})
    state = xr.Dataset({"month_mean": ("month", np.arange(12.) + 8.)},
                       attrs={"training_end": "2020-12-31", "calibration_source_id": "A"})
    context = AlgorithmContext((EcoDataBundle(field),), "rain", "continuous", parameters={"fitted_state": state})
    proposed = graph("reconstruction.daily_month_mean", ["source:0"])
    result, trace = execute_field_graph(proposed, registry, context)
    np.testing.assert_array_equal(result.rain.values.ravel(), [2., 9., 4.])
    np.testing.assert_array_equal(result.time, time)
    assert any(edge["to"].endswith(".state") for node in trace for edge in node["edges"])
    missing = replace(context, parameters={})
    assert not registry.get("reconstruction.daily_month_mean").compatibility(missing).eligible
    assert not proposal_request(registry, missing, {"task": "temporal"})["requirements"]["matches"]["reconstruction.daily_month_mean"]["eligible"]


def test_three_real_parent_values_flow_and_unrelated_axes_cannot_broadcast():
    registry=platform_registry()
    def source(value,axis):
        return EcoDataBundle(xr.Dataset({'v':(axis,[value,value+1.],{'units':'1','physical_variable':'v'})},coords={axis:[0,1]}))
    graph3=graph('fusion.primary_weighted_mean',['source:2','source:0','source:1'],primary_index=1,primary_share=.6)
    ctx=AlgorithmContext((source(1.,'time'),source(10.,'time'),source(100.,'time')),'v','continuous')
    actual,_=execute_field_graph(graph3,registry,ctx)
    np.testing.assert_allclose(actual.v,[22.6,23.6])
    from dataclasses import replace
    changed=replace(ctx,sources=(source(1.,'time'),source(20.,'time'),source(100.,'time')))
    other,_=execute_field_graph(graph3,registry,changed)
    np.testing.assert_allclose(other.v-actual.v,[2.,2.])
    with pytest.raises(Exception,match='incompatible named axes'):
        execute_field_graph(graph3,registry,replace(ctx,sources=(*ctx.sources[:2],source(100.,'depth'))))


def test_projections_match_physical_pixels_even_if_square_or_stored_in_reverse():
    from dataclasses import replace
    from ecodata.algorithms.raster_reconstruction_task import CoarseObservationProjection,NonnegativeRaster,degradation
    row=np.arange(6.)*.01+33;col=np.arange(6.)*.01+120
    fine=xr.Dataset({'v':(('lat','lon'),np.arange(36.).reshape(6,6),dict(
        units='1',physical_variable='relative_humidity',spatial_semantics='cell_mean'))},
        coords={'lat':row,'lon':col},attrs={'crs':'EPSG:4326'})
    coarse,op=degradation(fine,3,'v')
    ctx=AlgorithmContext((EcoDataBundle(fine),),'v','continuous',tuple(row),tuple(col),parameters={'coarse_reference':coarse,'degradation_operator':op})
    qp=CoarseObservationProjection()
    for plugin in [qp,NonnegativeRaster()]:
        shifted=replace(ctx,sources=(EcoDataBundle(fine.assign_coords(lon=col+.1)),))
        assert not plugin.compatibility(shifted).eligible
    # All three layouts intentionally differ. Values are verified by their labels.
    permuted=replace(ctx,sources=(EcoDataBundle(fine.transpose('lon','lat').sortby('lon',ascending=False)),),
        target_lat=tuple(row[::-1]),parameters=dict(ctx.parameters,coarse_reference=coarse.transpose('lon','lat').sortby('lat',ascending=False)))
    for plugin in [qp,NonnegativeRaster()]:
        actual=plugin.run(permuted).data.dataset.v
        np.testing.assert_array_equal(actual.lat,row[::-1])
        np.testing.assert_allclose(actual.sortby('lat'),fine.v,atol=1e-6)
    shifted_coarse=replace(ctx,parameters=dict(ctx.parameters,coarse_reference=coarse.assign_coords(lon=coarse.lon+.01)))
    assert not qp.compatibility(shifted_coarse).eligible


def test_daily_recovery_assessment_selects_the_same_physical_mask_after_axis_reordering():
    from ecodata.algorithms.autonomous_decision import RecoveryAssessment
    time=pd.date_range('2010-01-01','2010-02-28')
    data=xr.Dataset({'v':(('lat','time','lon'),np.arange(len(time),dtype=float).reshape(1,len(time),1),{'units':'mm','temporal_semantics':'accumulation'})},
                    coords={'lat':[32.],'lon':[66.],'time':time})
    assessment=RecoveryAssessment(AlgorithmContext((EcoDataBundle(data),),'v','continuous'))
    def prediction(panel):
        labels=panel['context'].sources[0].dataset.time
        output=data.sel(time=labels).sortby('time',ascending=False).copy(deep=True)
        output.v.values[:]+=2.
        return output
    outputs=[prediction(p) for p in assessment.search]
    assert assessment.metrics(outputs)['RMSE']==pytest.approx(2.)
    with pytest.raises(ValueError,match='coordinate queue mismatch'):
        assessment.terminal(outputs[0].assign_coords(lon=[65.]),assessment.search[0])


def test_generic_field_score_uses_named_queue_for_sealed_reference_subset():
    from ecodata.algorithms.autonomous_field import measured
    labels=pd.date_range('2018-01-01',periods=3)
    v=xr.DataArray(np.arange(12.,dtype=float).reshape(3,2,2),dims=('time','lat','lon'),coords={'time':labels,'lat':[11.,22.],'lon':[33.,44.]},
                   name='v',attrs=dict(units='mm',physical_variable='precipitation',spatial_semantics='cell_mean',temporal_semantics='accumulation'))
    context=AlgorithmContext((EcoDataBundle(v.to_dataset()),),'v','continuous')
    truth=v.isel(time=[2,0]).transpose('lon','time','lat')
    actual=v.sortby('lat',ascending=False).transpose('lat','lon','time').copy(deep=True)
    actual.values[:]+=3.
    metrics=measured(actual.to_dataset(),truth,context)
    assert metrics['RMSE']==pytest.approx(3.)


def test_same_grid_feature_connection_preserves_its_values_and_reorders_coordinates():
    grid=np.array([1.13,1.14,1.15],dtype='float32')
    def source(name,values):
        return EcoDataBundle(xr.Dataset({name:(('lat','lon'),values,{'units':'1','data_kind':'continuous','spatial_semantics':'cell_mean'})},
                            coords={'lat':grid,'lon':grid},attrs={'crs':'EPSG:4326'}))
    data=np.arange(9.).reshape(3,3)
    ctx=AlgorithmContext((source('a',data),source('b',-data)),'feature_stack','multidimensional_array',tuple(grid[::-1]),tuple(grid))
    result,trace=execute_field_graph(graph('scale.semantic_stack',['source:0','source:1']),platform_registry(),ctx)
    np.testing.assert_array_equal(result.a,data[::-1]);np.testing.assert_array_equal(result.b,-data[::-1])
    assert result.feature_stack.sizes['feature']==2
