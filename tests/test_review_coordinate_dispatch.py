import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import sparse

from ecodata.algorithms.platform_search import EngineeringMetric, with_frozen_graphs
from ecodata.evaluation.blocked_confirmation import review_axes


def test_dispatch_recognizes_location_coordinates_even_when_dimension_is_not_lat_lon():
    from ecodata.algorithms.spatial_fusion_task import applies
    data=xr.DataArray(np.arange(18).reshape(6,3),dims=('time','station'),coords={
        'time':pd.date_range('2021-01-01',periods=6),'station':['A','B','C'],
        'lon':('station',[100,101,102]),'lat':('station',[31,32,33])})
    assert review_axes(data,'multisource')==['space','time']
    assert review_axes(data.transpose(),'multisource')==['space','time']
    assert review_axes(data.isel(time=0,drop=True),'spatial')==['space']
    assert review_axes(data,'temporal')==['time']
    request=dict(task='multisource',variable='v')
    assert applies([('primary',data.rename('v').to_dataset())],request)
    grid=xr.DataArray(np.ones((4,2,3)),dims=('lon','time','lat'),name='v')
    assert not applies([('primary',grid.to_dataset())],request)
    assert not applies([('primary',grid.transpose().to_dataset())],request)
    with pytest.raises(ValueError,match='coordinate'):
        review_axes(data.drop_vars('lat'),'multisource')


def test_engineering_matrix_binds_geographic_axes_before_flattening():
    a=xr.DataArray([[1.,3.,7.],[9.,20.,26.]],name='field',dims=('lat','lon'),
                   coords={'lat':[21,22],'lon':[100,101,102]})
    m=sparse.csr_matrix([[.5,.5,0,0,0,0],[0,0,0,0,.5,.5]])
    score=EngineeringMetric('field','coarse_consistency',operator=m,coarse=[2.,23.],
                            target_grid={dim:a[dim].values for dim in a.dims})
    transposed=a.transpose().isel(lon=slice(None,None,-1))
    assert score(transposed.to_dataset())['objective']==0
    with pytest.raises(ValueError,match='target grid'):
        score(a.assign_coords(lon=a.lon+1).to_dataset())
    with pytest.raises(ValueError,match='Incomplete prediction'):
        score(a.where(a!=26).to_dataset())


def test_frozen_variable_scope_is_checked_before_the_search():
    plan=dict(variable='rain')
    frozen=[dict(id='search-start',scope=dict(variable='rain'),graph=dict(nodes=[],output='source:0'))]
    assert with_frozen_graphs(plan,[]) is plan
    request=with_frozen_graphs(plan,frozen)
    assert request['recommended_graphs'][0]['graph']==frozen[0]['graph'] and request['recommendations_frozen']
    with pytest.raises(ValueError,match='variable'):
        with_frozen_graphs(dict(variable='wind'),frozen)


def test_static_pair_uses_real_dag_without_inventing_time(tmp_path,monkeypatch):
    from io import BytesIO
    from ecodata.desktop import pair_processing
    from ecodata.algorithms.registered_graph import recommendation_session

    name='depth'
    planes=[]
    for i in range(2):
        arr=xr.DataArray(np.arange(64.,dtype=float).reshape(8,8)+i,name=name,dims=('lat','lon'),
            coords={'lat':np.arange(8.)+30,'lon':np.arange(8.)+100},
            attrs=dict(units='m',physical_variable=name,data_kind='continuous',spatial_semantics='grid_estimate'))
        ds=arr.to_dataset().assign_attrs(crs='EPSG:4326',source_id=f's{i}')
        ds['uncertainty']=xr.ones_like(arr).assign_attrs(units='m')
        planes.append(ds)
    task=dict(fields=[(0,name),(1,name)],quantity=name,unit='m',action='fusion')
    monkeypatch.setattr(pair_processing,'fields',lambda *args:(planes,['a','b']))
    task['methods']=pair_processing.methods(planes,task)
    assert task['static_pair'] and task['weighted_methods']
    task['recipes']=[[task['weighted_methods'][0]]]
    scan=dict(rows=[dict(format='NetCDF'),dict(format='NetCDF')])
    calls=[]
    graph=dict(nodes=[dict(id='remap',algorithm='raster_task.spatial.nearest',parents=['source:0'],parameters={}),
                      dict(id='positive',algorithm='raster_task.nonnegative',parents=['remap'],parameters={})],
               output='positive')
    def provider(payload):
        calls.append(payload)
        return {'graph':graph}
    with recommendation_session(provider):
        outcome=pair_processing.run(scan,'X',task,tmp_path,'data_only',None)
    search=next(iter(outcome['grid_searches'].values()))
    assert calls and any(r['status']=='PASS' and r['recommendation']['graph']==graph
                         for r in search['recommendation_validation'])
    import json
    receipt=json.loads((tmp_path/'method-1'/'summary.json').read_text(encoding='utf8'))
    assert receipt['candidate_trial_available'],receipt['transfer_attempts']
    attempts=receipt['transfer_attempts']
    order=[entry['key'] for entry in receipt['frozen_transfer_order']]
    assert [a['key'] for a in attempts]==order[:len(attempts)]
    assert attempts[0]['status']=='REJECTED' and attempts[0]['reason']
    assert attempts[0]['key']==receipt['best']['key']==receipt['selected_graph']['key']
    assert attempts[-1]['status']=='PASS' and attempts[-1]['key']==receipt['transfer_graph']['key']
    assert receipt['delivered_graph']['key']=='s0' and receipt['delivery_status']=='BASELINE_RETAINED'
    assert receipt['post_mutation_acceptance']['recommended'] is False
    cost=receipt['end_to_end_cost']
    assert cost['kernel_calls']==receipt['total_cost']['used']+receipt['transfer_cost']['used']<=cost['kernel_limit']
    with xr.open_dataset(receipt['candidate_product']) as candidate:
        for axis in ['lat','lon']:xr.testing.assert_equal(candidate[axis],planes[0][axis])
    with xr.open_dataset(BytesIO(outcome['files'][0][1])) as restored:
        xr.testing.assert_allclose(restored[name],planes[0][name])
        assert 'time' not in restored


def test_static_primary_follows_role_without_renumbering_graph_sources(tmp_path):
    from ecodata.algorithms.platform_search import SearchInput,submit_search
    from ecodata.algorithms.static_raster_search import submit

    values=np.arange(64.,dtype=float).reshape(8,8)
    sources=[]
    for role,offset in [('background',250.),('primary',0.)]:
        field=xr.DataArray(values+offset,dims=('lat','lon'),coords=dict(lat=np.arange(8.)+30,lon=np.arange(8.)+100),
                           attrs=dict(units='m',physical_variable='depth',physical_definition='surface layer depth',
                                      data_kind='continuous',spatial_semantics='grid_estimate'))
        ds=field.to_dataset(name='depth').assign_attrs(crs='EPSG:4326',source_id=role)
        sources.append(SearchInput(role+'.nc',role,bytes(ds.to_netcdf(engine='scipy'))))
    graph=dict(nodes=[dict(id='node',algorithm='raster_task.spatial.nearest',parents=['source:0'],parameters={})],output='node')
    req=with_frozen_graphs(dict(task='multisource',variable='depth',unit='m',semantic_type='continuous'),
                           [dict(id='explicit-background',graph=graph,scope=dict(variable='depth'))])
    budget=dict(objective_limit=60,total_call_limit=80,proposal_limit=25,wall_seconds=30)
    result=submit_search(sources,req,None,tmp_path/'reversed',budget=budget,seed=19)
    assert result['static_protocol']['primary_key']==result['delivered_graph']['key']=='s1'
    assert result['static_protocol']['source_order']==['background','primary']
    receipt,=result['recommendation_validation']
    assert receipt['status']=='PASS'
    records=__import__('json').loads((tmp_path/'reversed'/'search'/'graphs.json').read_text(encoding='utf8'))
    assert records[receipt['keys'][0]]['parents']==['s0']
    with xr.open_dataset(result['product']) as product:np.testing.assert_array_equal(product.depth.values,values)
    for role in ('background','primary'):
        with pytest.raises(ValueError,match='exactly one primary'):
            submit([SearchInput(x.filename,role,x.content) for x in sources],req,None,tmp_path/role,budget=budget,seed=19)



@pytest.mark.parametrize("model_id", ["wrf","swat_plus","cmaq","camx","calpuff"])
def test_wrf_grid_gap_uses_recommended_resolution_before_interpolation(tmp_path, monkeypatch, model_id):
    from io import BytesIO
    from ecodata.algorithms.registered_graph import recommendation_session
    from ecodata.desktop import pair_processing

    name = 'air_temperature'
    attrs = dict(units='K', physical_variable=name, data_kind='continuous', spatial_semantics='grid_estimate',
                 temporal_semantics='instantaneous')
    def field(axis):
        y, x = np.meshgrid(axis, axis, indexing='ij')
        return xr.Dataset({name: (('lat', 'lon'), 280. + 2 * y + 3 * x, attrs)},
                          coords=dict(lat=axis, lon=axis), attrs=dict(crs='EPSG:4326'))
    primary, donor = field(np.arange(8.) / 10.), field(np.arange(15.) / 20.)
    expected = float(primary[name].values[2, 3])
    primary[name].values[2, 3] = np.nan
    monkeypatch.setattr(pair_processing, 'fields', lambda *_: ([primary, donor], ['a', 'b']))
    calls = []
    def recommend(payload):
        calls.append(payload['wrf_gap_protocol'])
        return dict(graph=dict(nodes=[
            dict(id='alignment', algorithm='raster_task.spatial.bilinear', parents=['source:1'], parameters={}),
            dict(id='fill', algorithm='fusion.series_missing_fallback', parents=['source:0', 'alignment'],
                 parameters=dict(primary_index=0)),
            dict(id='interpolation', algorithm='reconstruction.grid_gap_nearest', parents=['fill'], parameters={})],
            output='interpolation'))
    task = dict(action='fusion', quantity=name, unit='K', fields=[(0,name),(1,name)], recipes=[])
    scan = dict(rows=[dict(format='NetCDF'), dict(format='NetCDF')])
    with recommendation_session(recommend):
        result = pair_processing.run(scan, 'C1:fusion', task, tmp_path, model_id, None)
    assert calls and calls[0]['source_grids'][0]['resolution'] != calls[0]['source_grids'][1]['resolution']
    report = result['original_report'][0]['wrf_gap_trial' if model_id=="wrf" else 'dual_source_gap_trial']
    assert report['alignment'] == {'source:1':'bilinear'}
    assert report['donor_cells'] == 1 and report['dual_rmse'] < report['single_rmse']
    filename = 'wrf-two-source-candidate.nc' if model_id=="wrf" else 'two-source-candidate.nc'
    with xr.open_dataset(BytesIO(dict(result['files'])[filename])) as ds:
        np.testing.assert_allclose(ds[name].values[2, 3], expected)
        assert ds.ecodata_gap_donor.values[2, 3] == 1
        assert int(ds.ecodata_gap_donor.sum()) == 1
    with xr.open_dataset(BytesIO(dict(result['files'])['product.nc'])) as ds:
        assert ds[name].values[2, 3] != expected


def test_swat_confirmation_adds_only_later_unexposed_complete_days():
    from ecodata.desktop.independent_alignment import reserve_swat_confirmation

    days = pd.date_range('2024-01-01', periods=12)
    task = dict(locked_holdout={'days':days[4:].strftime('%Y-%m-%d').tolist()},
                mutation_reservation=dict(status='RESERVED', recommendation_review_times=[days[4].isoformat()]),
                mutation_confirmation_times=[days[-1].isoformat()])
    reservation = reserve_swat_confirmation(task, days.delete(9))
    assert reservation['confirmation_days_added'] == 2
    assert reservation['confirmation_days_shortfall'] == 0
    assert days[9] not in pd.DatetimeIndex(reservation['confirmation_times'])
    assert min(pd.DatetimeIndex(reservation['confirmation_times'])) > days[4]
    small = reserve_swat_confirmation(task, days[:5].append(days[-1:]))
    assert small['status'] == 'INSUFFICIENT'
    assert small['confirmation_days_shortfall'] == 2


def test_static_independent_winner_is_the_default_product(tmp_path):
    from ecodata.algorithms.platform_search import SearchInput, submit_search

    axis = np.arange(12., dtype=float)
    lat, lon = np.meshgrid(axis, axis, indexing='ij')
    truth = 270. + lat + lon
    attrs = dict(units='K', physical_variable='air_temperature', physical_definition='Air temperature',
                 data_kind='continuous', spatial_semantics='grid_estimate')
    def field(values):
        return xr.DataArray(values, dims=('lat','lon'), coords=dict(lat=axis,lon=axis+100),
                            name='air_temperature', attrs=attrs)
    inputs = [SearchInput(role+'.nc',role,field(truth + bias).to_dataset().assign_attrs(
        crs='EPSG:4326',source_id=role).to_netcdf(engine='scipy'))
        for role,bias in (('primary',-4.),('background',4.))]
    selected = (lat.astype(int) + lon.astype(int)) % 2 == 0
    from ecodata.desktop.wrf_grid_gaps import static_references

    refs = []
    for split, mask in (('search_validation', selected), ('independent_validation', ~selected)):
        path = tmp_path / (split + '.nc')
        field(np.where(mask,truth,np.nan)).assign_attrs(split=split).to_dataset().assign_attrs(
            source_id=split+'-gauge', ecodata_resource_for='primary', ecodata_resource_role=split,
            ecodata_resource_variable='air_temperature', ecodata_resource_provenance='measured',
            split=split, crs='EPSG:4326').to_netcdf(path)
        refs.append(dict(format='NetCDF', bytes=path.stat().st_size, ref=(path,None,None,None),
                         fields=[dict(name='air_temperature')]))
    primary = field(truth-4).to_dataset().assign_attrs(source_id='primary', crs='EPSG:4326')
    references = static_references(dict(rows=[{}, {}, *refs]), dict(fields=[(0,'air_temperature'),(1,'air_temperature')]),
                                  primary, 'air_temperature')
    val, held = references['static_selection_reference'], references['static_independent_reference']
    graph = dict(nodes=[dict(id='average',algorithm='fusion.primary_weighted_mean',
                             parents=['source:0','source:1'],parameters=dict(primary_index=0,primary_share=.6))],
                 output='average')
    request = with_frozen_graphs(dict(task='multisource',variable='air_temperature',unit='K',semantic_type='continuous'),
        [dict(id='known-blend',graph=graph,scope=dict(variable='air_temperature'))])
    result = submit_search(inputs,request,held,tmp_path,validation=val,
                           budget=dict(objective_limit=65,total_call_limit=120,proposal_limit=50,wall_seconds=30))
    assert result['delivery_status'] == 'ENHANCEMENT_RECOMMENDED', result.get('recommendation_review')
    assert result['recommendation_review']['recommended']
    assert result['delivered_graph']['key'] == result['selected_graph']['key']
    from ecodata.algorithms.autonomous_decision import Executor
    from ecodata.algorithms.autonomous_field import field_registry
    from ecodata.algorithms.platform_search import make_context, parse_inputs, platform_registry

    replay = dict(request, target_lat=axis.tolist(), target_lon=(axis + 100).tolist())
    context, _, _ = make_context(parse_inputs(inputs)[0], replay, allow_unaligned_time=True)
    executor = Executor(context, field_registry(platform_registry(), context))
    winner, _ = executor.execute(result['delivered_graph']['records'], result['delivered_graph']['key'])
    with xr.open_dataset(result['product']) as ds:
        xr.testing.assert_allclose(ds.air_temperature, winner.air_temperature)
        assert np.sqrt(np.mean((ds.air_temperature.values[~selected] - truth[~selected]) ** 2)) < 4



def test_native_window_reader_keeps_primary_gaps_for_two_source_trial(tmp_path):
    from io import BytesIO
    from test_desktop_joint_recipe_sampling import row, task_for
    from ecodata.desktop import windowed_grid_recipe as windows

    rows, fields = [], []
    axes = np.arange(8.) / 10
    y,x = np.meshgrid(axes,axes,indexing="ij")
    truth = 12 + x + y
    for i in range(2):
        field = dict(name="temperature",unit="degC", physical_definition="temperature on the same grid",
                     spatial_semantics="point", temporal_semantics="instantaneous")
        values = truth.copy()
        if i==0:
            values[2,3] = np.nan
        path=tmp_path/f"surface-{i}.nc"
        xr.Dataset({"temperature":(("lat","lon"),values,dict(units="degC", **field))},
                   coords=dict(lat=30+axes,lon=110+axes),attrs=dict(crs="EPSG:4326")).to_netcdf(path)
        rows.append(row(path,"NetCDF",field))
        fields.append(field)
    task,_=task_for("windowed_grid_recipe",fields,"raster_task.spatial.nearest")
    task["dual_source_gap_recovery"]=True
    result=windows.run(dict(rows=rows),"C1:fusion",task,tmp_path/"out","camx",None)
    report=result["original_report"][0]["dual_source_gap_trial"]
    assert report["donor_cells"]==1 and report["original_missing_cells"]==1
    with xr.open_dataset(BytesIO(dict(result["files"])["two-source-candidate.nc"])) as ds:
        np.testing.assert_allclose(ds.air_temperature.sel(lat=30.2,lon=110.3,method="nearest"),truth[2,3])


def test_indexed_table_keeps_original_keys_and_reports_dual_gap_comparison(tmp_path):
    from io import BytesIO
    from test_desktop_joint_recipe_sampling import row, task_for
    from ecodata.desktop import indexed_table_recipe as indexed

    measured=np.arange(18,dtype=float)**2+20
    fields=[dict(name="temp [degC]",unit="degC",temporal_semantics="instantaneous") for _ in range(2)]
    rows=[]
    for i,field in enumerate(fields):
        data=measured.copy()
        if i==0:
            data[6]=np.nan
        path=tmp_path/f"station-{i}.csv"
        pd.DataFrame(dict(station_id="AQ",time_utc=pd.date_range("2024-01-01",periods=18,freq="h",tz="UTC"),
                          **{field["name"]:data})).to_csv(path,index=False)
        rows.append(row(path,"CSV",field))
    task,_=task_for("indexed_table_recipe",fields,indexed.LINEAR)
    task["dual_source_gap_recovery"]=True
    output=indexed.run(dict(rows=rows),"C1:fusion",task,tmp_path/"out","cmaq",None)
    comparison=output["original_report"][0]["dual_source_gap_trial"]
    assert comparison["donor_cells"]==1 and comparison["common_rmse_change"]<0
    pairs=pd.read_parquet(BytesIO(dict(output["files"])["two-source-candidate.parquet"]))
    assert len(pairs)==18 and pairs.air_temperature.iloc[6]==measured[6]



def test_station_grid_donor_keeps_original_coordinates_and_observation_time(tmp_path):
    from io import BytesIO
    from ecodata.desktop import station_grid
    from test_bulk_station_execution import station_task

    scan,task=station_task(tmp_path,"CSV")
    path=scan["rows"][1]["ref"][0]
    data=pd.read_csv(path,dtype={"station":str})
    data.loc[data.station.eq("001") & data.time_utc.str.contains("03:00:00"),"temperature"]=np.nan
    data.to_csv(path,index=False)
    scan["rows"][1]["bytes"]=path.stat().st_size
    task["dual_source_gap_recovery"]=True
    outcome=station_grid.run(scan,"C1:fusion",task,tmp_path/"out","calpuff",None)
    report=outcome["original_report"][0]["dual_source_gap_trial"]
    assert report["held_cells"]>0 and report["donor_cells"]>=1
    frame=pd.read_parquet(BytesIO(dict(outcome["files"])["two-source-candidate.parquet"]))
    recovered=frame.loc[frame.station_id.astype(str).eq("001") & frame.donor]
    assert 12. in recovered.air_temperature.values
    assert recovered.longitude.eq(3).all()
    assert pd.to_datetime(recovered.time).equals(pd.to_datetime(recovered.matched_grid_time).rename("time"))


@pytest.mark.parametrize("reserve_days", [False, True])
def test_swat_daily_dual_gap_uses_checked_intervals_and_common_mask(tmp_path, reserve_days):
    from io import BytesIO
    from ecodata.desktop import independent_alignment, scan
    from test_desktop_joint_recipe_sampling import row

    times=pd.date_range("2024-01-01",periods=14 if reserve_days else 4)
    axes=np.arange(8.) / 10.
    y,x=np.meshgrid(axes,axes,indexing="ij")
    truth=np.broadcast_to(2.+x+y,(len(times),8,8)).copy()
    rows=[]
    for i in range(2):
        values=truth.copy()
        if i==0:
            values[1,2,3]=np.nan
        name=tmp_path/f"rain-{i}.nc"
        dataset=xr.Dataset({"rain":(("time","lat","lon"),values,dict(units="mm",spatial_semantics="cell_mean",
                              temporal_semantics="accumulation",time_basis="UTC")),
                            "time_bounds":(("time","bounds"),np.stack([times.values,(times+pd.Timedelta(days=1)).values],axis=1))},
                           coords=dict(time=times,lat=30+axes,lon=110+axes),
                           attrs=dict(crs="EPSG:4326",time_basis="UTC"))
        dataset.time.attrs["bounds"]="time_bounds"
        dataset.time.encoding["units"]="days since 2024-01-01"
        dataset.to_netcdf(name)
        rows.append(row(name,"NetCDF",dict(name="rain")))
    current=dict(rows=rows,path=tmp_path,signature=tuple(scan.inventory(tmp_path)))
    task=dict(route="independent_grid_search",action="fusion",cf_daily=True,dual_source_gap_recovery=True,
              fields=[(0,"rain"),(1,"rain")],recipes=[["spatial.regrid.conservative"]])
    if reserve_days:
        task.update(locked_holdout=dict(days=times[-6:].strftime("%Y-%m-%d").tolist()),
                    mutation_reservation=dict(recommendation_review_times=[times[4].isoformat()]),
                    mutation_confirmation_times=[times[-6].isoformat()],
                    review_risk_limits=dict(basis="fixture tolerance",unit="mm",max_rmse_increase=0.))
    result=independent_alignment.run(current,[("C1:fusion",task)],tmp_path/"out",model_id="swat_plus")
    evidence=result["original_report"][0]["dual_source_gap_trial"]
    assert evidence["donor_cells"]==1 and evidence["common_cells"]>0
    name = "pair-1-two-source-candidate.nc"
    if reserve_days:
        assert evidence["independent_recovery_confirmed"], evidence["recovery_review"].get("reason", evidence["recovery_review"])
        assert evidence["fused_default"]
        assert not evidence["independent_accuracy_confirmed"]
        assert evidence["confirmation_reservation"]["confirmation_times"] == [t.isoformat() for t in times[-6:]]
        name = evidence["default_file"]
    with xr.open_dataset(BytesIO(dict(result["files"])[name])) as product:
        np.testing.assert_allclose(product.precipitation.isel(time=1,lat=2,lon=3),truth[1,2,3])
        np.testing.assert_array_equal(product.time_bounds.values[:,0],times.values)
