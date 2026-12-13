import json
import zipfile
import numpy as np
import pytest
import xarray as xr

from ecodata.desktop.grid_replay import replay
from ecodata.desktop.scan import inventory
from ecodata.desktop.service import export_bundle
from ecodata.algorithms.streaming_deployment import stream_frozen_graph
from test_streaming_deployment import graph


def test_dense_memory_check_accounts_for_stack(monkeypatch):
    from types import SimpleNamespace
    from ecodata.desktop.windowed_grid_recipe import check_grid_memory, Window
    import psutil
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=2048))
    check_grid_memory(Window(0,0,8,8),range(2))
    with pytest.raises(ValueError, match="未启动全量计算"):
        check_grid_memory(Window(0,0,8,8),range(3))


def test_replay_reversed_inventory_and_verified_export(tmp_path):
    folder = tmp_path/'inputs'
    folder.mkdir()
    paths = []
    for i in range(2):
        v = np.full((5,3,4), i+1., dtype='f4')
        if i == 0:
            v[:,1,1] = np.nan
        ds = xr.Dataset({'rain':(('time','lat','lon'),v,dict(units='mm',physical_variable='precipitation_amount',
            spatial_semantics='grid_estimate',temporal_semantics='instantaneous'))},
            coords={'time':range(5),'lat':range(3),'lon':range(4)},
            attrs={'source_id':f'source{i}','crs':'EPSG:4326'})
        paths.append(folder/f'{i}.nc')
        ds.to_netcdf(paths[-1])
    receipt = stream_frozen_graph(paths,'rain',graph(),tmp_path/'original.nc',model_constraints={'nonnegative':True})
    scan = dict(path=folder,signature=tuple(inventory(folder)),rows=[
        dict(format='NetCDF',ref=(p,'',None,None),bytes=p.stat().st_size) for p in reversed(paths)])
    result = replay(scan,receipt,tmp_path/'ok',lambda _: None)
    dst = tmp_path/'export.zip'
    export_bundle(result,dst)
    with zipfile.ZipFile(dst) as z:
        assert z.testzip() is None
        assert json.loads(z.read('replay.json'))['replay_verified']
        assert z.read('reproduced.nc')==result['grid_product'].read_bytes()
    with pytest.raises(ValueError,match='sha256_numeric'):
        replay(scan,dict(receipt,sha256_numeric='bad'),tmp_path/'bad',lambda _: None)
    with pytest.raises(ValueError,match='separability'):
        g=graph()
        g['records']['p']['operation']='temporal.raster_linear'
        replay(scan,dict(receipt,graph=g),tmp_path/'invalid',lambda _: None)
