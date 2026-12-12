"""Even a valid class-wise prior may not be broadcast onto a closed land-cover composition."""
from dataclasses import replace
import json
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch027_affine_and_eqm_physical_routes import physical_grid
from test_raster_pchip_scoped_interval import VAR

DQM="bias.xsdba_dqm"
MO="bias.prior_series_monthly_ratio"

def change(c,d):return replace(c,sources=(EcoDataBundle(d),))

def log(**x):print(json.dumps(x),flush=True)

def categories(start,n,truth=False):
    d=physical_grid(start,n,reference=truth,instantaneous=True)
    t=pd.date_range(start,periods=n,freq='D').values
    d=d.assign_coords(time=t);d.time.attrs.update(timezone='UTC')
    j=np.arange(n)[:,None,None];y,x=np.indices((6,6))
    v=(x//2+y//2+j//5)%3
    if truth:
        v=(x//2+y//2+j//5+(x%2+(j//3)%2==1))%3
        v[:,0:2,:]=1
    d[VAR].values[:]=v
    d[VAR].attrs.update(units='1',physical_variable='land_cover_category',data_kind='categorical',spatial_semantics='category',
                       physical_definition='nominal land cover class of original cell at the recorded UTC survey')
    y=tuple(d.lat.values.reshape(3,2).mean(1));x=tuple(d.lon.values.reshape(3,2).mean(1))
    target=xr.Dataset(coords=dict(lat=list(y),lon=list(x)),attrs=dict(crs='EPSG:4326'))
    c=AlgorithmContext((EcoDataBundle(d),),VAR,'categorical',y,x,parameters={'target_grid':target})
    return d,c

@pytest.mark.parametrize('n,A,B',[(9,'spatial.xarray_fractions',MO),(49,'spatial.xarray_most_common',DQM)])
def test_never_scale_categorical_ids_or_independent_parts_of_closed_composition(n,A,B):
    d,c=categories('2025-07-01',45);a=('A',A,['source:0'],{});b=('B',B,['A'],{})
    raw,old=categories('2022-01-01',365);measure,refr=categories('2022-01-01',365,True)
    earlier=run(old,graph(a)).data.dataset; observer=run(refr,graph(a)).data.dataset
    prod=run(c,graph(a)).data.dataset
    move=d.copy(deep=True);move[VAR].values[8,2:4,2:4]=(move[VAR].values[8,2:4,2:4]+1)%3
    shifted=run(change(c,move),graph(a)).data.dataset
    assert (shifted[VAR]!=prod[VAR]).any()
    assert np.array_equal(earlier.time,observer.time) and observer.time.values[-1]<prod.time.values[0]
    if n==9:
        assert prod[VAR].attrs['spatial_semantics']=='category_fraction'
        np.testing.assert_allclose(prod[VAR].sum('category'),1.,rtol=0,atol=1.e-10)
        # A convenient direct proof: closed inputs do not license scalar
        # multiplicative bias. The monthly ratio for physical class 1 only is
        # real, but broadcasting it onto all three breaks probability closure.
        ref=observer[VAR].sel(category=1).groupby('time.month').sum(('time','lat','lon'))
        h=earlier[VAR].sel(category=1).groupby('time.month').sum(('time','lat','lon'))
        coeff=(ref/h).reset_coords('category',drop=True);assert np.isfinite(coeff).all() and float(abs(coeff-1).max())>.001
        state=xr.Dataset(dict(monthly_ratio=coeff),attrs=dict(calibration_source_id=prod.attrs['source_id'],
            training_end=str(earlier.time.values[-1]),unit='1'))
        p=dict(c.parameters,fitted_state=state)
        reason='closed|composition|categorical|类别'
    else:
        p=dict(c.parameters,historical_simulation=earlier[VAR].assign_attrs(split='train'),
             training_reference=observer[VAR].assign_attrs(split='train'),calibration_source_id=prod.attrs['source_id'],nquantiles=10)
        reason='categorical|semantic type|class'
    with pytest.raises(ValueError,match=reason) as err:
        unsafe=run(replace(c,parameters=p),graph(a,b)).data.dataset
        if n==9:
            log(case=n, verdict="unsafe_unpatched", actual_closed_A_sum=float(prod[VAR].sum("category").max()),
                actual_B_discarded_probability_closure_max=float(abs(unsafe[VAR].sum("category")-1).max()))
    netcdf(prod,VAR)
    log(case=n,verdict='H',earlier_actual_model_separately_measured_dates=len(earlier.time),
        actual_original_A_class_change=True,rejection=str(err.value),netcdf_A=True)

