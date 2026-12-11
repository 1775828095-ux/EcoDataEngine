"""Output boundary, not an online provider, model-ingestion, or accuracy claim."""
import json

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import platform_search as api
from ecodata.algorithms.recommendation_contract import parameter_value, review_manifest, review_receipt
from ecodata.desktop import deepseek_transport, service
from test_public_starting_options import BUDGET, declared


@pytest.mark.parametrize('value,domain,expected',[
    (.72,{'type':'number','exclusiveMinimum':.5,'exclusiveMaximum':1},True),
    (1,{'type':'number','exclusiveMinimum':.5,'exclusiveMaximum':1},False),
    (float('nan'),{'type':'number'},False),(2.5,{'type':'integer'},False),
    ('nearest',['nearest','linear'],True),(False,[0,1],False),(True,[True],True),
    ([1,2],{'type':'array','items':{'type':'integer'}},True),
    ([1,False],{'type':'array','items':{'type':'integer'}},False),
])
def test_registered_domain_types(value,domain,expected):
    if expected:
        assert parameter_value('value',value,domain)==value
    else:
        with pytest.raises(ValueError,match='domain'):
            parameter_value('value',value,domain)


def test_duplicate_unknown_and_unsupported_receipts_do_not_inflate_coverage():
    space=review_manifest(['a','b','c'],'test')
    review=review_receipt(space,[dict(ids=['a','a','z'],decision='shortlist',reason='extra source'),
        dict(ids=['b'],decision='defer',reason=''),dict(ids=['b','c'],decision='bogus',reason='irrelevant')])
    assert (review['denominator'], review['minimum'],review['declared_reviewed'],review['met'])==(3,2,1,False)


def test_daily_dynamic_parameter_has_a_typed_domain():
    from ecodata.algorithms.registered_graph import validate
    registry = api.platform_registry()
    graph = dict(nodes=[dict(id='recover', algorithm='reconstruction.daily_linear',
        parents=['source:0'], parameters=dict(max_gap_days=2))], output='recover')
    assert validate(graph, registry, 1)['nodes'][0]['parameters']['max_gap_days'] == 2
    for invalid in (0, True, 2.5, '2'):
        graph['nodes'][0]['parameters']['max_gap_days'] = invalid
        with pytest.raises(ValueError):
            validate(graph, registry, 1)


def test_object_domain_accepts_declared_properties_and_rejects_conflicts():
    domain = dict(type='object', properties=dict(clock=dict(type='string')),
                  required=['clock'], additionalProperties=False)
    assert parameter_value('window', {'clock':'UTC'}, domain) == {'clock':'UTC'}
    for value in ({}, {'clock':1}, {'clock':'UTC', 'unexpected':True}, 'UTC'):
        with pytest.raises(ValueError):
            parameter_value('window', value, domain)


def test_paired_catalogue_scans_all_and_exposes_temporal_operators():
    from ecodata.algorithms.paired_station_search import graph_catalogue
    from ecodata.desktop.recommendations import paired_station_graph_components
    components, audit = graph_catalogue(nonnegative=True)
    assert components == paired_station_graph_components(nonnegative=True)
    assert {row['id'] for row in audit} == {spec.id for spec in api.platform_registry().specs()}
    assert {'temporal.whittaker', 'temporal.raster_linear', 'reconstruction.daily_linear'} <= set(components)
    rows = {row['id']:row for row in audit}
    assert not rows['station.pykrige_ordinary']['globally_unavailable']
    assert rows['station.pykrige_ordinary']['reasons']
    assert rows['super_resolution.thera']['globally_unavailable']


def test_candidate_cannot_invent_physical_bounds():
    from dataclasses import replace
    import xarray as xr
    from ecodata.core.schemas import EcoDataBundle
    from ecodata.algorithms.contracts import AlgorithmContext
    from ecodata.algorithms.registered_graph import execute_field_graph
    source = xr.Dataset({'v': ('time', [-2., 3.], {'units':'K'})}, coords={'time':pd.date_range('2020-01-01',periods=2)})
    ctx = AlgorithmContext((EcoDataBundle(source),),'v','continuous')
    graph = dict(nodes=[dict(id='clip',algorithm='constraint.declared_range_projection',parents=['source:0'],
                            parameters=dict(target_valid_range=[0.,1000.]))],output='clip')
    with pytest.raises(ValueError,match='Task-bound parameter'):
        execute_field_graph(graph,api.platform_registry(),ctx)
    declared = replace(ctx,parameters=dict(target_valid_range=[0.,1000.]))
    product,_ = execute_field_graph(graph,api.platform_registry(),declared)
    np.testing.assert_array_equal(product.v,[0.,3.])
    graph['nodes'][0]['parameters']['target_valid_range']=[0.,2.]
    with pytest.raises(ValueError,match='Task-bound parameter'):
        execute_field_graph(graph,api.platform_registry(),declared)


def test_registered_fractional_parameter_passes_typed_public_trial_and_first_round_wire(tmp_path,monkeypatch):
    inputs,req,_=declared()
    req['registry_expansion']=True
    calls=[]
    def fetch(http_request,opener,stage,digest,progress):
        envelope=json.loads(http_request.data)
        wire=json.loads(envelope['messages'][1]['content'])
        calls.append(wire)
        manifest=wire['first_round_catalogue']
        assert set(manifest['algorithm_ids'])|set(manifest['conditional_port_ids'])==set(wire['components'])
        assert not set(manifest['algorithm_ids']) & set(manifest['conditional_port_ids'])
        discovered = {row['id'] for row in wire['discovery']['algorithms']}
        platform_only = set(wire['recommendation_scope']['platform_only_algorithm_ids'])
        assert wire['discovery']['inspected']==len(discovered)
        assert not discovered & platform_only
        assert discovered | platform_only == set(wire['algorithms'])
        assert 'fusion.primary_weighted_mean' in manifest['algorithm_ids']
        assert 'constraint.declared_range_projection' not in manifest['algorithm_ids']
        if len(calls)==1:
            ids=manifest['algorithm_ids'][:manifest['minimum_review_count']]
            response=dict(algorithm_review=[dict(ids=ids,decision='defer',reason='Compare with independently paired observations before selection.')],
                action='propose',graph=dict(nodes=[dict(id='weighted',algorithm='fusion.primary_weighted_mean',
                    parents=['source:0','source:1'],parameters=dict(primary_index=0,primary_share=.72))],output='weighted'))
        else:
            trial,=wire['development_trials']
            assert trial['status']=='PASS',trial
            assert trial['metrics']['count']>0
            response=dict(action='stop',reason='Scored both sources on the same development set.')
        return dict(choices=[dict(message=dict(content=json.dumps(response)))])
    monkeypatch.setattr(deepseek_transport,'fetch',fetch)
    result=api.prepare_search_options(inputs,req,tmp_path/'options',budget=BUDGET,provider=service.prepared_graph_provider('fixture-key'))
    coverage=result['fusion_agent_audit']['catalogue_coverage']
    assert len(calls)==2 and .6<=coverage['first_response']['fraction']<=1
    assert coverage['admitted_review']['met'] and coverage['proposed_ids']==['fusion.primary_weighted_mean']
    assert len(coverage['passing_trial_ids'])==1
    weighted=next(o for o in result['options'] if o['origin']=='DeepSeek')
    assert weighted['graph']['nodes'][0]['parameters']['primary_share']==.72


def test_unknown_coverage_does_not_erase_passing_graph(tmp_path):
    inputs,req,_=declared()
    calls=[]
    def provider(message):
        calls.append(message)
        if len(calls)==1:
            return dict(action='propose', graph=dict(nodes=[dict(id='fit', algorithm='spatial.affine',
                            parents=['source:0','observations'])],output='fit'))
        assert message['catalogue_review_reminder']['minimum']>0
        return dict(action='stop')
    provider.requires_catalogue_review=True
    result=api.prepare_search_options(inputs,req,tmp_path/'options',budget=BUDGET,provider=provider)
    audit=result['fusion_agent_audit']
    assert not audit['catalogue_coverage']['first_response']['met']
    assert audit['catalogue_coverage']['admitted_review'] is None
    assert audit['development_trials'][0]['status']=='PASS'


def test_wrf_adapter_serializes_only_gap_target_summary_through_desktop_transport(monkeypatch,tmp_path):
    from pyproj import CRS,Transformer
    import xarray as xr
    from ecodata.desktop import wrf_station_gap as gap
    from ecodata.desktop.scan import inventory

    package=tmp_path/'wrf';package.mkdir()
    axis=np.arange(7,dtype=float)*300_000
    xx,yy=np.meshgrid(axis,axis)
    projection=CRS.from_epsg(3857)
    inverse=Transformer.from_crs(projection,'EPSG:4326',always_xy=True)
    lon,lat=inverse.transform(xx,yy)
    grid=xr.Dataset(coords={'x':('x',axis,dict(units='m')),'y':('y',axis,dict(units='m'))},
                    attrs={'analysis_time_utc':'2008-02-05T12:00:00Z'})
    grid['mapping']=xr.DataArray(0,attrs=projection.to_cf())
    for name,values,units in [('T2',275+xx/1e6+yy/1e6,'K'),('HGT',xx/30000,'m'),
                              ('latitude',lat,'degrees_north'),('longitude',lon,'degrees_east')]:
        grid[name]=(('y','x'),values,dict(units=units,grid_mapping='mapping'))
    grid.to_netcdf(package/'grid.nc')
    xy=np.stack(np.meshgrid(axis[:6]+50_000,axis[:6]+50_000),axis=-1).reshape(-1,2)
    lon,lat=inverse.transform(xy[:,0],xy[:,1]); stations=pd.DataFrame(dict(station_id=[f'S{i}' for i in range(len(xy))],
        report_index=range(len(xy)), time_utc='2008-02-05T12:00:00Z',platform='FM-12 SYNOP',longitude=lon,
        latitude=lat,elevation_m=np.arange(len(xy)),temperature_K=276+xy[:,0]/1e6,temperature_K_qc=0))
    stations.loc[:2,'temperature_K_qc']=1
    stations.to_csv(package/'stations.csv',index=False)
    scan=dict(path=package,signature=tuple(inventory(package)))
    task=gap.discover(scan); assert task is not None
    fields=[]
    def fetch(req,opener,stage,digest,progress):
        payload=json.loads(json.loads(req.data)['messages'][1]['content'])
        fields.append(payload)
        manifest=payload['first_round_catalogue']
        response=dict(action='stop',reason='Test provider only.',algorithm_review=[
            dict(decision='defer',ids=manifest['algorithm_ids'],reason='Test fixture: no trial requested.')])
        return dict(choices=[dict(message=dict(content=json.dumps(response)))])
    monkeypatch.setattr(deepseek_transport,'fetch',fetch)
    run=gap.prepare(scan,task,tmp_path/'prepared',api_key='fixture-key')
    assert run['inventory']['cohorts']['gap']==3 and len(fields)==1
    target=fields[0]['target']['delivery_target']
    assert target['gap_count']==3 and '2 m air temperature' in target['purpose'] and 'paired' in target['geometry']
    assert fields[0]['resources']['observations_summary']['splits']==['train']
    assert 'final_evidence' not in fields[0] and 'spatial_validation' not in fields[0]


def test_station_graph_and_compact_legacy_ports_both_enter_reviewer():
    from ecodata.desktop.station_recommendation import proposal_task, TIME_METHODS
    from ecodata.desktop.recommendations import paired_station_graph_components
    graph_ops=paired_station_graph_components()
    task=dict(id='S',context={},verified_checks=[],engineering_note='',pretrial_evidence=dict(source_sample_counts={}),
              graph_protocol=dict(components=graph_ops))
    prepared=proposal_task(task,dict(unit='K',quantity='air_temperature'),[TIME_METHODS[0]])
    first=prepared['first_round_catalogue']
    assert set(graph_ops)<=set(first['algorithm_ids'])
    assert TIME_METHODS[0] in first['algorithm_ids'] and 'original_grid' not in first['algorithm_ids']
    assert 'task_algorithm_reviews' in json.loads(service.preview(dict(stage='station_proposal',tasks=[prepared])).body)['messages'][0]['content']
