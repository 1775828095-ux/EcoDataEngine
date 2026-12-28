from io import BytesIO

import xarray as xr

from ecodata.algorithms import platform_search as api
from ecodata.algorithms.spatial_fusion_task import SpatialTask
from test_spatial_relationship_fusion import fixture


def test_explicit_chemical_identity_is_case_normalized_across_request_and_sources():
    items,request,obs=fixture()
    obs['variable']='O3';obs['unit']='ppm'
    changed=[api.SearchInput('obs.csv','observations',obs.to_csv(index=False).encode())]
    for item in items[1:]:
        if item.role=='target':
            changed.append(item);continue
        with xr.open_dataset(BytesIO(item.content)) as opened:
            ds=opened.load().rename({'temperature':'O3'})
        ds.O3.attrs.update(units='ppm',physical_variable='O3')
        changed.append(api.SearchInput(item.filename,item.role,ds.to_netcdf()))
    request.update(variable='O3',physical_variable='O3',unit='ppm')
    parsed,audit=api.parse_inputs(changed)
    task=SpatialTask.build(parsed,request,audit)
    assert task.fields[0].O3.attrs['physical_variable']=='o3'
    assert task.observations.variable.eq('o3').all()
