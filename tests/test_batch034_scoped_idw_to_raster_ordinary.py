"""Truly different IDW and raster Kriging grids without aliasing station values."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.open_source_stations import METPY_TARGET_ROLE
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_scoped_metpy_aggregation_grids import fixture,V,CLOCK


def test_010_actual_independent_station_IDW_uses_approved_grid_then_ordinary_new_grid():
    case,fine,_=fixture()
    obs=case.observations.copy(deep=True)
    obs['variable']='air_temperature';obs['station_id']=[f'true-{i}' for i in range(len(obs))]
    obs['qc_flag']='VALID';obs.attrs.update(temporal_semantics='instantaneous',crs='EPSG:4326')
    y=np.linspace(fine.lat.values[1]-.01,fine.lat.values[-2]+.01,5)
    x=np.linspace(fine.lon.values[1]-.012,fine.lon.values[-2]+.012,6)
    c=replace(case,target_lat=tuple(y),target_lon=tuple(x),observations=obs,
              parameters={**case.parameters,'target_grid':xr.Dataset(coords=dict(lat=y,lon=x),attrs={'crs':'EPSG:4326'})})
    a=('actual-native-idw','fusion.idw',['source:0'],{})
    b=('new-geometry','raster_task.station.pykrige_ordinary',['actual-native-idw'],{})
    prefix=run(c,graph(a)).data.dataset
    np.testing.assert_array_equal(prefix.lat,fine.lat)
    np.testing.assert_array_equal(prefix.lon,fine.lon)
    out=run(c,graph(a,b)).data.dataset
    np.testing.assert_array_equal(out.lat,y);np.testing.assert_array_equal(out.lon,x)
    assert out[V].shape==(5,6) and out.time.values==CLOCK and np.isfinite(out[V]).all()
    assert out[V].attrs['spatial_semantics']=='grid_estimate'
    from pykrige.ok import OrdinaryKriging
    from pyproj import CRS,Transformer
    metric=CRS.from_proj4(f'+proj=aeqd +lat_0={float(np.mean(y))} +lon_0={float(np.mean(x))} +datum=WGS84 +units=m')
    project=Transformer.from_crs('EPSG:4326',metric,always_xy=True)
    sx,sy=project.transform(*np.meshgrid(fine.lon.values,fine.lat.values))
    tx,ty=project.transform(*np.meshgrid(x,y))
    independent=OrdinaryKriging(sx.ravel(),sy.ravel(),prefix[V].values.ravel(),variogram_model='linear',
                               enable_plotting=False,verbose=False)
    oracle,_=independent.execute('points',tx.ravel(),ty.ravel())
    np.testing.assert_allclose(out[V],np.asarray(oracle).reshape(5,6),atol=.015,rtol=0)
    bumped=obs.copy(deep=True);bumped.loc[0,'value']+=1.35
    altered=run(replace(c,observations=bumped),graph(a,b)).data.dataset
    shift=float(abs(altered[V]-out[V]).max()); assert shift>.08
    for wrong, message in [(fine.assign(unjustified=('lat',np.ones(8))),'geometry-only'),
                           (fine.assign_attrs(crs='EPSG:3857'),'CRS differs')]:
        with pytest.raises(ValueError,match=message):
            run(replace(c,parameters={**c.parameters,METPY_TARGET_ROLE:wrong}),graph(a,b))
    f,_=artifact(out,'distinct-scoped-idw-ordinary-utc.nc',V)
    with xr.open_dataset(BytesIO(f[1])) as opened:
        xr.testing.assert_equal(opened[V],out[V]);assert opened.time.values==CLOCK
    print(json.dumps(dict(case=10,native_IDW_shape=list(prefix[V].shape),genuine_new_B_shape=list(out[V].shape),
                         actual_independent_station_A_only_value_moves_B_K=shift, netcdf=True)))
