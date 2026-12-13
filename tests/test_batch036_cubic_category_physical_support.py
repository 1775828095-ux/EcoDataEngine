"""A spline can overshoot coherent class probabilities; keep a convex alternative."""
from dataclasses import replace
import json
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run,netcdf


def test_062_live_category_fractions_cannot_use_unbounded_cubic_probabilities():
    v='actual_cover'
    y=28.75+np.arange(8)*.5;x=111.25+np.arange(8)*.5
    i,j=np.indices((8,8));classes=np.where(i<4,np.where(j<4,1,2),np.where(j<4,3,1))
    raw=xr.Dataset({v:(('lat','lon'),classes,dict(units='1',physical_variable='land_cover_category',
                data_kind='categorical',spatial_semantics='category'))},coords=dict(lat=y,lon=x),attrs={'crs':'EPSG:4326'})
    support=xr.Dataset(coords=dict(lat=y.reshape(4,2).mean(axis=1),lon=x.reshape(4,2).mean(axis=1)),attrs={'crs':'EPSG:4326'})
    yy=np.linspace(support.lat.values[0]+.13,support.lat.values[-1]-.13,5)
    xx=np.linspace(support.lon.values[0]+.19,support.lon.values[-1]-.14,6)
    geom=xr.Dataset(coords=dict(lat=yy,lon=xx),attrs={'crs':'EPSG:4326'})
    c=AlgorithmContext((EcoDataBundle(raw),),v,'categorical',tuple(yy),tuple(xx),
                       parameters={'target_grid':support,'cubic_target_grid':geom})
    a=('true-area-fractions','spatial.xarray_fractions',['source:0'],{})
    valid=('point-composition','spatial.bilinear',['true-area-fractions'],{})
    bad=('uncontrolled-spline','spatial.xarray_cubic',['true-area-fractions'],{})
    with pytest.raises(ValueError, match='valid category composition'):
        run(c,graph(a,bad))
    out=run(c,graph(a,valid)).data.dataset
    assert out[v].attrs['spatial_semantics']=='category_fraction_estimate'
    assert bool(((0<=out[v]) & (out[v]<=1+1e-10)).all())
    np.testing.assert_allclose(out[v].sum('category'),1,rtol=0,atol=1e-10)
    netcdf(out,v)
    scalar=raw.copy(deep=True);scalar[v].values[:]=i+j*j
    scalar[v].attrs.update(data_kind='continuous',spatial_semantics='grid_estimate',physical_variable='air_temperature',units='K')
    sc=replace(c,sources=(EcoDataBundle(scalar),),semantic_type='continuous')
    standard=run(sc,graph((*bad[:2],['source:0'],{}))).data.dataset
    assert bool(np.isfinite(standard[v]).all()) and 'category' not in standard[v].dims
    print(json.dumps(dict(case=62, scientifically_invalid_overshoot_refused=True,
                         safe_bilinear_alternative_actual_output_nc=True, independent_scalar_cubic_unchanged=True)))
