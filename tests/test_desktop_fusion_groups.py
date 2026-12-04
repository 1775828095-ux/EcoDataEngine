from ecodata.desktop import discovery
import pytest


def test_three_field_fusion_is_reported_without_blocking_a_separate_pair(tmp_path):
    import numpy as np
    import xarray as xr
    from ecodata.desktop import catalog_decision, issues
    from ecodata.desktop.scan import Scanner
    for i in range(3):
        ds=xr.Dataset({'temperature':(('lat','lon'),np.full((2,2),float(i)),dict(units='K'))},
                      coords=dict(lat=[1.,2.],lon=[1.,2.]),attrs=dict(crs='EPSG:4326'))
        ds.to_netcdf(tmp_path/f'source{i}.nc',engine='scipy')
    scan,_=Scanner().scan(tmp_path)
    summary,_=discovery.discover(scan,'data_only')
    originals,details=catalog_decision.local_fields(scan,summary)
    ids=[fid for fid,(_,_,field) in originals.items() if field['name']=='temperature']
    decisions=[dict(fields=refs,action='fusion') for refs in (ids,ids[::-1],ids[:2],[*ids,'outside'])]
    candidates,approved,_=catalog_decision.materialize(scan,summary,originals,details,[(set(ids),dict(decisions=decisions))])
    assert approved['field_group_proposals']==[ids]
    assert [pair['fields'] for pair in approved['candidates']]==[ids[:2]]
    checked,_=discovery.check(scan,candidates,dict(decisions=[]),approved)
    issue,=checked
    assert issue['fields']==ids and issue['disposition']=='SKIPPED_UNSUPPORTED_PROPOSAL'
    assert '未生成联合图' in issue['reason']
    assert issues.checks(checked)[0]['status']=='已自动跳过'


@pytest.mark.parametrize('constraint', ['outside_one_station','renamed_grid','conflicting_alias', 'already_exposed', 'duplicate_background', 'observation_identity', 'declared_station_dependency'])
def test_typed_station_group_uses_real_input_contract(tmp_path,constraint):
    from io import BytesIO
    import xarray as xr
    from test_spatial_relationship_fusion import fixture
    from ecodata.desktop import catalog_decision,holdout_plan
    from ecodata.desktop.scan import Scanner

    items,_,observations=fixture()
    grids=[i for i in items if i.role in {'primary','background'}]
    for item in grids:
        original=grids[0] if constraint=='duplicate_background' else item
        with xr.open_dataset(BytesIO(original.content)) as ds:
            ds=ds.load()
        ds.attrs.update(source_role=item.role, source_id=item.role)
        if item.role=='background' and constraint in {'renamed_grid','conflicting_alias'}:
            ds=ds.rename({'temperature':'sensor_channel_17'})
            if constraint=='conflicting_alias':
                ds.sensor_channel_17.attrs['standard_name']='sea_surface_temperature'
        if item.role=='background' and constraint=='declared_station_dependency':
            ds.attrs['derived_from']='["network"]'
        ds.to_netcdf(tmp_path/item.filename,engine='scipy')
    observations['source_role']='observations'
    observations['source_id']='primary' if constraint=='observation_identity' else 'network'
    observations.loc[observations.station_id=='a','latitude']=34.
    observations.to_csv(tmp_path/'obs.csv',index=False)
    scan,_=Scanner().scan(tmp_path)
    summary,_=discovery.discover(scan,'data_only')
    assert {r.get('declared_source_role') for r in summary['sources']}=={None,'primary','background'}
    originals,details=catalog_decision.local_fields(scan,summary)
    ids=[fid for fid,(_,_,field) in originals.items() if field['name'] in {'temperature','sensor_channel_17','value'}]
    index,_,field=next(t for t in originals.values() if t[2]['name']=='value')
    assert not holdout_plan.export_field(scan,index,field,phase='field_probe')['perturbed_samples']
    if constraint=='already_exposed':
        assert holdout_plan.export_field(scan,index,field,phase='recommendation')['perturbed_samples']
    candidates,approved,_=catalog_decision.materialize(scan,summary,originals,details,[(set(ids),dict(decisions=[dict(fields=ids,action='fusion')]))])
    checked,gated=discovery.check(scan,candidates,dict(decisions=[]),approved,sampled_workflow=True)
    row,=checked
    if constraint in {'outside_one_station','renamed_grid'}:
        assert row['station_group_support']['observed_rows']==50
        assert row['station_group_support']['within_both_extents']==40
        assert list(gated.values())[0]['route']=='station_search'
        for on_demand in (True,False):
            scan['on_demand']=on_demand
            assert not holdout_plan.export_field(scan,index,field,phase='recommendation')['perturbed_samples']
    else:
        assert not gated and row['disposition']=='SKIPPED_UNSUPPORTED_PROPOSAL'
        assert {'conflicting_alias':'Conflicting physical variable','already_exposed':'前序步骤抽样','duplicate_background':'坐标及数值完全相同','observation_identity':'区别于两份背景', 'declared_station_dependency':'派生关系'}[constraint] in row['reason']
