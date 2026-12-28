import io
import numpy as np
import pandas as pd
import xarray as xr
from ecodata.desktop import pair_processing


def test_time_graph_and_mutations_keep_both_sources_on_requested_clock(tmp_path):
    from ecodata.desktop.scan import Scanner
    rows=[]
    for i,step in enumerate([1,2]):
        times=pd.date_range('2020-01-01',periods=6//step+1,freq=f'{step}h')
        values=(np.arange(len(times))*step+i*10.)[:,None,None]*np.ones((1,2,2))
        ds=xr.Dataset({'temperature':(('time','lat','lon'),values)},coords=dict(time=times,lat=[1.,2.],lon=[1.,2.]),
                      attrs=dict(crs='EPSG:4326',source_id=str(i)))
        ds.temperature.attrs.update(units='K',physical_variable='temperature',data_kind='continuous',
                                    spatial_semantics='cell_mean',temporal_semantics='instantaneous')
        ds.to_netcdf(tmp_path/f'{i}.nc',engine='scipy')
    scan,_=Scanner().scan(tmp_path)
    graph=dict(nodes=[dict(id='unit',algorithm='units.harmonize',parents=['source:0'],parameters=dict(target_unit='K')),
                      dict(id='time',algorithm='temporal.semantic_resample',parents=['unit'],parameters={})],output='time')
    task=dict(action='align_time',fields=[(0,'temperature'),(1,'temperature')],unit='K',quantity='temperature',
              recipes=[],recommended_graphs=[dict(graph=graph)])
    result=pair_processing.run(scan,'test',task,tmp_path/'output',None,None)
    assert len(result['files'])==2
    for i,(_,raw) in enumerate(result['files']):
        with xr.open_dataset(io.BytesIO(raw)) as ds:
            np.testing.assert_allclose(ds.temperature[:,0,0],[0+i*10,2+i*10,4+i*10,6+i*10])
    trials=result['original_report'][0]['trials']
    assert trials[0]['status']=='PASS'
    assert any(r['origin']=='mutation' and r['status']=='PASS' for r in trials)
