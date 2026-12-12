"""Actual regridded fraction values do not claim destination areal proportions."""
from dataclasses import replace
import json
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, netcdf, run


def test_actual_fractions_then_distinct_bilinear_is_modelled_composition_not_areal_support():
    v='physical_cover_class'
    lat=29.75+np.arange(8)*.5;lon=109.75+np.arange(8)*.5
    i,j=np.indices((8,8));cat=(i+2*j)%3
    src=xr.Dataset({v:(('lat','lon'),cat,dict(data_kind='categorical',units='1',spatial_semantics='category',
                               physical_variable='land_cover_category'))},coords=dict(lat=lat,lon=lon),attrs={'crs':'EPSG:4326'})
    middle=xr.Dataset(coords=dict(lat=lat.reshape(4,2).mean(axis=1),lon=lon.reshape(4,2).mean(axis=1)),attrs={'crs':'EPSG:4326'})
    yt=np.linspace(middle.lat.values[0]+.17,middle.lat.values[-1]-.16,5)
    xt=np.linspace(middle.lon.values[0]+.19,middle.lon.values[-1]-.12,6)
    c=AlgorithmContext((EcoDataBundle(src),),v,'categorical',tuple(yt),tuple(xt),
          model_constraints={'unit':'1'},parameters={'target_grid':middle})
    a=('coverage','spatial.xarray_fractions',['source:0'],{})
    b=('points','spatial.bilinear',['coverage'],{})
    share=run(c,graph(a)).data.dataset
    out=run(c,graph(a,b)).data.dataset
    np.testing.assert_allclose(out[v],share[v].interp(lat=yt,lon=xt),rtol=0,atol=1e-9)
    np.testing.assert_allclose(out[v].sum('category'),1.,rtol=0,atol=1e-9)
    assert out[v].attrs['spatial_semantics']=='category_fraction_estimate'
    assert out[v].attrs['areal_support_status']=='unverified_centre_estimate'
    altered=src.copy(deep=True);altered[v].values[2,2]=(altered[v].values[2,2]+1)%3
    rec=run(replace(c,sources=(EcoDataBundle(altered),)),graph(a,b)).data.dataset
    change=float(abs(rec[v]-out[v]).max());assert change>.10
    bogus=share.copy(deep=True);bogus[v].values[0,0,0]=1.34
    with pytest.raises(ValueError,match='normalized composition'):
        run(replace(c,sources=(EcoDataBundle(bogus),),semantic_type='continuous'),
            graph((*b[:2],['source:0'],{})))
    with pytest.raises(ValueError,match='inside the actual source'):
        run(replace(c,target_lat=(middle.lat.values[0]-.3,*tuple(yt[1:]))),graph(a,b))
    netcdf(out,v)
    print(json.dumps(dict(case=27,A_source_class_only_changes_B_probability=change,
                          independent_composition_oracle=True,areal_destination_claim_refused=True,netcdf=True)))
