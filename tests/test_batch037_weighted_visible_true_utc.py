"""Actual inverse-variance contributors must not become their own coarse reference."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from test_batch035_two_source_verified_visible_time import execute, fixture
from test_raster_pchip_scoped_interval import VAR


def case():
    c,_,t=fixture(False)
    first,low=(b.dataset.copy(deep=True) for b in c.sources)
    first.attrs['source_id']='actual-fine-model-one'
    first[VAR].attrs['uncertainty_variable']='uncertainty'
    second=first.copy(deep=True).assign_attrs(source_id='actual-independent-fine-model-two')
    yy,xx=np.indices(first[VAR].shape[1:])
    for ds,sigma in ((first,.20+.018*yy+.007*xx),(second,.38+.011*yy+.026*xx)):
        ds['uncertainty']=xr.DataArray(np.broadcast_to(sigma,ds[VAR].shape),dims=ds[VAR].dims,
            attrs={'units':ds[VAR].attrs['units'],'uncertainty_kind':'standard_deviation'})
    second[VAR].values[:]+=.27+.022*yy*xx
    weighted=dict(id='A',algorithm='fusion.uncertainty_weighted',parents=['source:0','source:1'],parameters={})
    visible=dict(id='B',algorithm='fusion.visible_anchor_residual',parents=['A','source:2'],
                 parameters={'fine_index':0,'residual_strength':.7})
    c=replace(c,sources=tuple(EcoDataBundle(d) for d in (first,second,low)))
    return c,dict(nodes=[weighted,visible],output='B'),t


def test_actual_weighted_to_visible_keeps_real_values_and_utc_and_drops_old_sigma():
    c,g,t=case()
    final=execute(c,g).data.dataset
    p,q,b=(s.dataset for s in c.sources)
    f=(p[VAR]/p.uncertainty**2+q[VAR]/q.uncertainty**2)/(p.uncertainty**-2+q.uncertainty**-2)
    alt=xr.Dataset({VAR:f.assign_attrs(p[VAR].attrs)}).assign_attrs(p.attrs)
    direct=dict(g['nodes'][1],parents=['source:0','source:1'])
    restored=execute(replace(c,sources=(EcoDataBundle(alt),c.sources[2])),dict(nodes=[direct],output='B')).data.dataset
    np.testing.assert_allclose(final[VAR],restored[VAR],rtol=0,atol=1e-9)
    p=p.copy(deep=True);p[VAR].values[1,3,3]+=2.71
    a=execute(replace(c,sources=(EcoDataBundle(p),*c.sources[1:])),g).data.dataset
    b=b.copy(deep=True);b[VAR].values[3]+=.681
    peer=execute(replace(c,sources=(*c.sources[:2],EcoDataBundle(b))),g).data.dataset
    assert float(abs(a[VAR]-final[VAR]).max())>.5
    assert float(abs(peer[VAR]-final[VAR]).max())>.4
    assert 'uncertainty' not in final and 'uncertainty_variable' not in final[VAR].attrs
    output,_,_=export_dataset_as(final,'verified-weighted-visible','NetCDF',VAR)
    with xr.open_dataset(BytesIO(output)) as z:
        assert z.time.attrs['time_basis']=='UTC'
        np.testing.assert_array_equal(z.time,t)
        np.testing.assert_array_equal(z[VAR],final[VAR])


@pytest.mark.parametrize('violation', ['actual_duplicate_coarse_identity','later_coarse_clock','other_quantity','interval_peer',
    'same_calibration_as_protected','zero_fine_contribution'])
def test_weighted_visible_refuses_false_complete_sources(violation):
    c,g,t=case()
    fine,peer,low=(s.dataset for s in c.sources)
    if violation=='actual_duplicate_coarse_identity':
        low=low.copy(deep=True).assign_attrs(source_id=peer.attrs['source_id'])
        msg='distinct actual inverse-variance contributors'
    elif violation=='later_coarse_clock':
        low=low.assign_coords(time=low.time.values+np.timedelta64(2,'D'))
        low.time.attrs.update(time_basis='UTC')
        msg='bracketing by both actual UTC clocks'
    elif violation=='other_quantity':
        low=low.copy(deep=True)
        low[VAR].attrs['physical_variable']='other_mass_quantity'
        msg='same actual quantity'
    elif violation=='interval_peer':
        low=low.copy(deep=True)
        low[VAR].attrs['temporal_semantics']='interval_mean'
        msg='finite surface rasters'
    elif violation=='same_calibration_as_protected':
        low=low.copy(deep=True).assign_attrs(split='holdout')
        msg='[Pp]rotected'
    else:
        g['nodes'][1]['parameters']['residual_strength']=0.
        msg='coarse-only'
    with pytest.raises(DAGError,match=msg):
        execute(replace(c,sources=(c.sources[0],c.sources[1],EcoDataBundle(low))),g)
