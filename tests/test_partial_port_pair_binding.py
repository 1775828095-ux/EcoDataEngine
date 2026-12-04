"""Bounded WRF format fixture; exercise actual search, native writes and readback."""
from io import BytesIO
import json
import zipfile

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms import platform_search
from ecodata.algorithms.automatic_preparation import prepare_uploads
from ecodata.desktop.scan import Scanner
from ecodata.desktop.service import _execution_admission
from test_unified_engineering_ports import request, upload


@pytest.mark.parametrize('reject_auxiliary',[False,True],ids=['independent_pairs','failed_source_uncertainty'])
def test_wrf_released_pairs_only_write_usable_targets(tmp_path, monkeypatch,reject_auxiliary):
    monkeypatch.delenv('DEEPSEEK_API_KEY',raising=False)
    monkeypatch.setattr(platform_search,'CURRENT_INPUT_BUDGET',
        dict(objective_limit=40,proposal_limit=100,total_call_limit=200,wall_seconds=8))
    with zipfile.ZipFile(request('wrf',multi=True)) as archive:
        members={name:archive.read(name) for name in archive.namelist()}
    first='project/unusual.nc';second='project/second.nc';third='project/third.nc'
    for name in (second,third):members[name]=members[first]
    members['unusable.csv']=b'observation\nmissing\n'
    metadata=json.loads(members['semantics.json'])
    metadata['resources'].extend(dict(metadata['resources'][0],resource=name) for name in (second,third))
    members['semantics.json']=json.dumps(metadata).encode()
    bundle=tmp_path/'inputs.zip'
    with zipfile.ZipFile(bundle,'w') as archive:
        for name,raw in members.items():archive.writestr(name,raw)
    original=bundle.read_bytes()
    scan,_=Scanner().scan(bundle)

    def ref(path,field):
        index=next(i for i,row in enumerate(scan['rows']) if row['name']==path)
        offset=next(j for j,col in enumerate(scan['rows'][index]['fields'],1) if col['name']==field)
        return (index,field,f'D{index+1}.F{offset}')

    pairs={first:'source.nc',second:'source_2.nc'}
    released=[dict(scope=dict(variable='air_temperature'),execution_fields=[
        ref(source,'arbitrary_name'),ref(port,'custom_field')]) for port,source in pairs.items()]
    # No recommendation mentions the third native port, even as a rejected target.
    blocked=[dict(execution_fields=[ref('unusable.csv','observation')])]
    if reject_auxiliary:
        # The existing WRF fixture explicitly binds sigma as the source's
        # uncertainty. This failed field feeds A, but never B or its native port.
        assert 'sigma' in xr.load_dataset(BytesIO(members['source.nc'])).arbitrary_name.attrs['ancillary_variables'].split()
        blocked.append(dict(execution_fields=[ref('source.nc','sigma')]))
    admission=_execution_admission(scan,released,blocked)
    result=prepare_uploads([upload(bundle.name,original)],'wrf',tmp_path/'run',admission=admission)
    manifest=result['manifest']
    assert manifest['status']=='PROJECT_UPDATED',manifest['preparation']
    assert manifest['native_writeback_verified'] and not manifest['native_model_executed']
    expected={second:pairs[second]} if reject_auxiliary else pairs
    assert {r['path'] for r in manifest['changes']}==set(expected)
    tasks=manifest['preparation']['tasks']
    assert {t['native_resource']:[s['resource'] for s in t['sources']] for t in tasks}=={
        port:[source] for port,source in expected.items()}
    assert all(t['execution']['route']=='platform_search.process_current_input'
               and t['execution']['result']['selected_graph'] for t in tasks)
    with zipfile.ZipFile(result['archive']) as product:
        assert product.testzip() is None and product.read(third)==members[third]
        if reject_auxiliary:assert product.read(first)==members[first]
        for port,source in expected.items():
            with xr.open_dataset(BytesIO(product.read(port))) as output, xr.open_dataset(BytesIO(members[source])) as input_ds:
                np.testing.assert_allclose(output.custom_field.values.reshape(2,4),input_ds.arbitrary_name.values)
    assert bundle.read_bytes()==original
