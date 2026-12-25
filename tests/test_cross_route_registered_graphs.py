"""Synthetic contract tests for desktop sampled routes. No model or external API is mocked as numerical truth."""
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop import deepseek_transport, recommendations, station_grid
from ecodata.desktop.grid_preparation import trial_recipe
from ecodata.algorithms.paired_station_search import predict_partition


def node(identifier,algorithm,parents,**parameters):
    return dict(id=identifier,algorithm=algorithm,parents=parents,parameters=parameters)


def test_sampled_station_proposes_and_scores_a_field_graph(tmp_path,monkeypatch):
    from test_desktop_station_recommendation import station_input
    from ecodata.desktop import selected_processing

    sources=tmp_path/'sources'
    sources.mkdir()
    scan,approved,decisions,plan,gated=station_input(sources,withheld=25)
    graph=dict(nodes=[node('offset','bias.prior_series_affine',['source:0'])],output='offset')
    def fetch(request,opener,stage,digest,progress):
        payload=json.loads(json.loads(request.data)['messages'][1]['content'])
        task,=payload['tasks']
        if stage=='station_proposal':
            assert task['graph_protocol']['source_count']==1 and payload['shared_algorithm_catalogue']
            reply=dict(proposals=[dict(task=task['id'],time_matching=station_grid.EXACT,graph=graph)])
        else:
            assert stage=='recommendation'
            assert task['development_trials'][0]['candidate']['RMSE']==0
            reply=dict(recommendations=[dict(task=task['id'],recipe='DS1',reason='measured held-time trial')])
        return dict(choices=[dict(message=dict(content=json.dumps(reply)))])
    monkeypatch.setattr(deepseek_transport,'fetch',fetch)
    rows,_=recommendations.recommend_plan(plan,decisions,scan=scan,gated=gated,api_key='fixture')
    recommendations.review_holdouts(scan,approved,plan,rows,gated)
    row,=rows
    assert row['graph']==graph and row['scope']=={'variable':'air_temperature'}
    assert row['execution_release']['status']=='released'
    assert row['station_report']['sampled_scores'][0]['candidate']['RMSE']==0
    task=dict(gated['C1','fusion'],recipes=[[]],station_graph_time_matching=[row['time_matching']],
              recommended_graphs=[row],runtime_fields=row['execution_fields'])
    result=selected_processing.run(scan,[(row['task'],task)],tmp_path/'output',model_id='data_only')
    report=result['original_report'][0]['report'][0]['mutation_search']
    assert any(r.get('recommendation',{}).get('graph')==graph and r['status']=='PASS'
               for r in report['recommendation_validation'])


def test_prior_station_node_uses_held_background_only_and_rejects_incompatible_followup():
    keys=['station','grid_time','background']
    fit=pd.DataFrame(dict(station='a',grid_time=pd.date_range('2024-01-01',periods=12,freq='h'),
                          background=np.arange(12.)+4,observed=np.arange(12.)+6))
    application=pd.DataFrame(dict(station='a',grid_time=pd.date_range('2024-01-02',periods=7,freq='h'),
                                  background=np.arange(7.)+3))
    first=node('addition','bias.prior_series_affine',['source:0'])
    graph=dict(nodes=[first],output='addition')
    np.testing.assert_allclose(predict_partition(graph,fit,application[keys],'wind_speed','m/s'),application.background+2)
    with pytest.raises(ValueError,match='background values only'):
        predict_partition(graph,fit,application.assign(observed=9999),'wind_speed','m/s')
    bad=dict(nodes=[first,node('again','bias.prior_series_ratio',['addition'])],output='again')
    from ecodata.algorithms.prior_graph_replay import DOUBLE_CORRECTION
    with pytest.raises(ValueError) as rejected:
        predict_partition(bad,fit,application[keys],'wind_speed','m/s')
    assert str(rejected.value) == DOUBLE_CORRECTION


def test_indexed_station_tables_score_the_submitted_graph_on_real_file_keys(tmp_path):
    from ecodata.desktop import indexed_table_recipe
    from test_desktop_joint_recipe_sampling import row

    graph=dict(nodes=[node('bias','bias.prior_series_affine',['source:0'])],output='bias')
    field=dict(name='wind_speed',unit='m/s',temporal_semantics='instantaneous')
    dates=pd.date_range('2025-03-01',periods=15,freq='h',tz='UTC')
    sources=[]
    for index,offset in enumerate([2.,0.]):
        path=tmp_path/f'{index}.csv'
        pd.DataFrame(dict(station_id='surface-anemometer',time_utc=dates,
                          wind_speed=np.arange(len(dates))+5+offset)).to_csv(path,index=False)
        sources.append(row(path,'CSV',field))
    scan=dict(rows=sources)
    task=dict(quantity='wind_speed',unit='m/s',fields=[(0,'wind_speed'),(1,'wind_speed')],
              field_metadata=[field,field],trial_graph=graph)
    report=indexed_table_recipe.review(scan,task,[],independent=True)
    assert report['graph_execution'],report
    score,=report['sampled_scores']
    assert score['reference']=='reconstructed_primary_table_proxy'
    assert score['candidate']['RMSE']==0 and score['baseline']['RMSE']==2 and score['count']==8


def test_precipitation_screen_executes_frozen_weights_and_upstream_edges():
    yy,xx=np.indices((24,24))
    def grid(values,label):
        return xr.Dataset(dict(precipitation=(('time','lat','lon'),values[None],
                       dict(units='mm',physical_variable='precipitation',temporal_semantics='accumulation',
                            spatial_semantics='cell_mean',data_kind='continuous'))),
              coords=dict(time=[np.datetime64('2025-02-03')],lat=20+np.arange(24)*.1,lon=115+np.arange(24)*.1),
              attrs=dict(crs='EPSG:4326',source_id=label))
    inputs=[grid(5+yy+.7*xx,'west'),grid(2+3*np.cos(yy*.25)+.5*xx,'east')]
    def assess(weight,primary):
        graph=dict(nodes=[node('blend','spatial.blend',['source:0','source:1'],weight=weight),
                          node('residual','spatial.residual_idw',['blend','observations'],power=2.)],output='residual')
        _,audit,metrics,_=trial_recipe(inputs,primary,[],native=inputs,graph=graph)
        assert metrics and metrics['count']>0
        assert [x['operation'] for x in audit['graph_trace']][-3:]==['spatial.blend','spatial.observations','spatial.residual_idw']
        return metrics
    a=assess(.25,0);b=assess(.75,0)
    assert a['count']==b['count'] and a['baseline']==b['baseline']
    assert not np.isclose(a['candidate']['RMSE'],b['candidate']['RMSE'])
