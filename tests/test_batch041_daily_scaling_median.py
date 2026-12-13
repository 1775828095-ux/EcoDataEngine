"""Scaling must reach the real complete native days of spatial-only median."""
from dataclasses import replace
import json
import numpy as np
import pytest
from scipy.ndimage import median_filter
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch027_affine_and_eqm_physical_routes import pair
from test_batch035_median_gp_quality_time import known_day,ctx,VAR

A=('A','bias.xsdba_scaling',['source:0'],{})
B=('B','spatial.median_filter',['A'],{})

def scenario():
    h,o,a=known_day('2022-06-01',72),known_day('2022-06-01',72),known_day('2025-07-01',8)
    o.attrs.update(source_role='measured',source_id='independent-native-daily-actual-grid-measurement-04152')
    u=np.arange(len(o.time))[:,None,None];y,x=np.indices(o[VAR].shape[-2:])
    o[VAR].values[:]=283.+.25*y+.13*x+.053*u+.52*np.cos(u*.2+x*.16)
    rng=np.random.default_rng(41052)
    a[VAR].values[:]+=rng.normal(0.,.37,a[VAR].shape)
    for src in (h,o,a):src[VAR].attrs['physical_definition']='actual UTC day near-surface temperature at native grid centre'
    return a,h,o,replace(ctx(a),parameters=pair(a,h,o))

def test_052_scaling_then_actual_native_daily_spatial_only_filter_and_netcdf():
    a,h,o,c=scenario()
    front=run(c,graph(A)).data.dataset
    out=run(c,graph(A,B)).data.dataset
    np.testing.assert_allclose(out[VAR],median_filter(front[VAR].values,size=(1,3,3),mode='reflect'),atol=1.e-10,rtol=0)
    assert len(out.time)==8 and out[VAR].attrs['spatial_semantics']=='grid_estimate'
    np.testing.assert_array_equal(out.time_bounds,a.time_bounds)
    q=a.copy(deep=True);q[VAR].values[4,2:5,2:5]+=.72
    follow=run(replace(c,sources=(EcoDataBundle(q),)),graph(A,B)).data.dataset
    delta=(follow[VAR]-out[VAR]).values
    assert delta[4,3,3]==pytest.approx(.72)
    assert not np.any(delta[np.arange(8)!=4])
    netcdf(out,VAR)
    print(json.dumps(dict(case=52,verdict='N',independent_actual_paired_earlier_days=len(h.time),later_spatial_only_days=len(out.time),
                          only_A_spatial_donor_reaches_B_K=delta[4,3,3],netcdf=True)))

@pytest.mark.parametrize('fault,reason',[('shift','true continuous midnight-to-midnight'),('partial','spatial median needs finite contiguous'),('physical','matching physical units')])
def test_052_no_silent_fill_moved_actual_date_or_untyped_quantity(fault,reason):
    a,h,o,c=scenario()
    if fault=='shift':
        a.time_bounds.values[3,:]+=np.timedelta64(1,'h')
    if fault=='partial':
        a[VAR].values[3,2,2]=np.nan
    if fault=='physical':
        # The untyped cell is rejected earlier by the actual Scaling contract.
        a[VAR].attrs.pop('physical_variable')
        reason='Explicit matching physical variable'
    with pytest.raises(ValueError,match=reason):
        run(c,graph(A,B))
