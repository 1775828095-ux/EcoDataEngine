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
    assert not (tmp_path/'bad/reproduced.nc').exists()
    assert not (tmp_path/'bad/reproduced.receipt.json').exists()
    with pytest.raises(ValueError,match='separability'):
        g=graph()
        g['records']['p']['operation']='temporal.raster_linear'
        replay(scan,dict(receipt,graph=g),tmp_path/'invalid',lambda _: None)


def test_desktop_replay_resumes_only_verified_slabs(tmp_path, monkeypatch):
    from ecodata.desktop import grid_resume
    from types import SimpleNamespace

    folder = tmp_path / "source"
    folder.mkdir()
    paths = []
    for i in range(2):
        values = np.full((9, 3, 4), i + 1., dtype="f4")
        path = folder / f"{i}.nc"
        xr.Dataset({"rain": (("time", "lat", "lon"), values, dict(
            units="mm", physical_variable="precipitation_amount",
            spatial_semantics="grid_estimate", temporal_semantics="instantaneous"))},
            coords={"time": range(9), "lat": range(3), "lon": range(4)},
            attrs={"source_id": f"source{i}", "crs": "EPSG:4326"}).to_netcdf(path)
        paths.append(path)
    scan = dict(path=folder, signature=tuple(inventory(folder)), rows=[
        dict(format="NetCDF", ref=(p, "", None, None), bytes=p.stat().st_size) for p in paths])
    receipt = stream_frozen_graph(paths, "rain", graph(), tmp_path/"original.nc",
                                  model_constraints={"nonnegative": True})
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert grid_resume.checkpoint_root(values, 4, tmp_path/"new.nc") is None
    monkeypatch.setattr(grid_resume, "MIN_BYTES", 1)
    monkeypatch.setattr(grid_resume.shutil, "disk_usage", lambda _: SimpleNamespace(free=1024))
    assert grid_resume.checkpoint_root(values, 4, tmp_path/"new.nc") is None
    monkeypatch.setattr(grid_resume.shutil, "disk_usage", lambda _: SimpleNamespace(free=2**32))

    def stop(message):
        if "4/9" in message:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        replay(scan, receipt, tmp_path/"first", stop)
    assert not (tmp_path/"first/reproduced.nc").exists()
    result = replay(scan, receipt, tmp_path/"retry", lambda _: None)
    report = result["original_report"][0]
    assert report["checkpoints"]["reused"] == 1
    assert report["sha256_numeric"] == receipt["sha256_numeric"]
    assert not list(tmp_path.rglob("*.slab"))

def test_replay_binds_the_recorded_variable_even_with_equal_shapes(tmp_path):
    folder = tmp_path/"sources"
    folder.mkdir()
    files = []
    for i in range(2):
        values = np.full((4,2,2), 1.+i)
        attrs = dict(units="mm",physical_variable="precipitation_amount",
                     spatial_semantics="grid_estimate", temporal_semantics="instantaneous")
        var = (("time","lat","lon"),values,attrs)
        data = {"rain":var}
        if i==1:
            data["extra"] = var
        path = folder/f"{i}.nc"
        xr.Dataset(data, coords=dict(time=range(4),lat=range(2),lon=range(2)),
                   attrs=dict(source_id=f"source{i}",crs="EPSG:4326")).to_netcdf(path)
        files.append(path)
    receipt = stream_frozen_graph(files,"rain",graph(),tmp_path/"original.nc",
                                  model_constraints={"nonnegative":True})
    scan = dict(path=folder,signature=tuple(inventory(folder)),rows=[
        dict(format="NetCDF",ref=(p,"",None,None),bytes=p.stat().st_size) for p in reversed(files)])
    result = replay(scan,receipt,tmp_path/"recovered",lambda _: None)
    assert result["original_report"][0]["variable"] == receipt["variable"] == "rain"
    with pytest.raises(ValueError):
        replay(scan,dict(receipt,variable="extra"),tmp_path/"missing",lambda _: None)
    legacy = receipt.copy()
    legacy.pop("variable")
    assert replay(scan,legacy,tmp_path/"legacy",lambda _: None)["processing_completed"]
