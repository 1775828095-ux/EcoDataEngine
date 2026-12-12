"""Check genuine modeled RF point and gridding conversions, not fake station truth."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_actual_station_rf_and_gap_roles import rf,V,T


def data(group):
    c,d,o,cov,_=rf()
    y=np.linspace(d.lat.values[0]+.025,d.lat.values[-1]-.024,5)
    x=np.linspace(d.lon.values[0]+.023,d.lon.values[-1]-.027,5)
    i,j=np.meshgrid(y,x,indexing='ij')
    pts=xr.Dataset(coords=dict(point=np.arange(i.size),lat=('point',i.ravel()),lon=('point',j.ravel())),
        attrs=dict(crs='EPSG:4326',source_id='actual surveyed geometry not values'))
    g=xr.Dataset(coords=dict(lat=np.linspace(y[0]+.007,y[-1]-.015,4),lon=np.linspace(x[0]+.009,x[-1]-.016,4)),
        attrs=dict(crs='EPSG:4326',source_id='actual distinct final geometry'))
    c=replace(c,sources=(EcoDataBundle(d),EcoDataBundle(pts),EcoDataBundle(g)),
              parameters={**c.parameters,'feature_groups':{group:list(cov.data_vars)}})
    return c,d,o,g

S=('S','bridge.grid_to_points',['A','source:1'],dict(method='linear'))
B=('B','bridge.points_to_grid',['S','source:2'],dict(method='linear'))


@pytest.mark.parametrize('group',['background','weather'])
def test_scoped_model_role_chain_numeric_same_utc_and_no_false_footprint(group):
    c,d,o,g=data(group)
    a=('A','fusion.station_rf_'+group,['source:0'],{})
    pipeline=graph(a,S) if group=='background' else graph(a,S,B)
    res=run(c,pipeline);ds=res.data.dataset
    assert ds.time.values==T and ds[V].attrs['source_role']=='model_estimate'
    if group=='background':
        assert ds[V].dims==('point',) and ds[V].attrs['spatial_semantics']=='point_estimate'
        assert backend_report(res,S[1])['sampled_live_background_rf'] is True
    else:
        assert ds[V].shape==(4,4) and ds[V].attrs['spatial_semantics']=='grid_estimate'
        assert backend_report(res,B[1])['used_modeled_points_not_observations'] is True
        outside=g.assign_coords(lat=np.linspace(float(d.lat.min())-.06,float(g.lat.max()),len(g.lat)))
        with pytest.raises(ValueError,match='inside its actual sampled footprint'):
            run(replace(c,sources=(*c.sources[:2],EcoDataBundle(outside))),pipeline)
    dif=o.copy(deep=True);dif.loc[6:10,'value']+=.83
    other=run(replace(c,observations=dif),pipeline).data.dataset
    assert abs(other[V]-ds[V]).max().item()>.09
    with xr.open_dataset(BytesIO(artifact(ds,'actual-modeled-estimates-original-utc.nc',V)[0][1])) as nc:
        np.testing.assert_array_equal(nc[V],ds[V]);assert nc.time.values==T
