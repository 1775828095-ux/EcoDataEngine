"""Exact native daily anchored-model gap fills retain source/estimate provenance."""
from dataclasses import replace

import numpy as np
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch031_daily_visible_anchors import inputs, V, A


def test_077_native_coarse_local_hole_has_bounded_visible_estimate_and_typed_mask():
    f,d,c=inputs()
    y=np.linspace(31.,31.6,25);x=np.linspace(110.,110.6,25)
    yy=np.linspace(30.95,31.65,13);xx=np.linspace(109.95,110.65,13)
    f=f.reindex(lat=y,lon=x)
    d=d.reindex(lat=yy,lon=xx)
    f[V].values[:]=np.arange(f.sizes['time'])[:,None,None]+3.
    d[V].values[:]=np.arange(d.sizes['time'])[:,None,None]+2.
    d[V].values[1,6,6]=np.nan
    c=replace(c,sources=(EcoDataBundle(f),EcoDataBundle(d)),
              target_lat=tuple(y),target_lon=tuple(x))
    a=('anchor',A,['source:0','source:1'],{'fine_index':0,'residual_strength':.4})
    b=('gap','reconstruction.grid_gap_nearest',['anchor'],{'grid_gap_recovery':True})
    initial=run(c,graph(a)).data.dataset
    mask=initial[V].isnull()
    assert mask.sum()>1 and mask.sum()<45 and int(mask.isel(time=1).sum())==int(mask.sum())
    full=run(c,graph(a,b)).data.dataset
    np.testing.assert_array_equal(full.grid_gap_recovered.values,mask.values)
    np.testing.assert_array_equal(full[V].values[~mask],initial[V].values[~mask])
    assert np.isfinite(full[V]).all()
    bump=f.copy(deep=True);bump[V].values[-1]+=.9
    moved=run(replace(c,sources=(EcoDataBundle(bump),c.sources[1])),graph(a,b)).data.dataset
    np.testing.assert_allclose((moved[V]-full[V]).values[mask],.12,rtol=0,atol=1e-10)
    arbitrary=run(replace(c,sources=(EcoDataBundle(initial),)),graph((*b[:2],['source:0'],b[-1]))).data.dataset
    assert 'grid_gap_recovered' not in arbitrary
    assert full.attrs['areal_support_status']==initial.attrs['areal_support_status']
    np.testing.assert_array_equal(full.time_bounds,d.time_bounds)
    netcdf(full,V)
