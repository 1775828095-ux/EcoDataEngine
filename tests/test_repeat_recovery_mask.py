import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.recovery import recover, serialize
from ecodata.recognition import recognise_file


@pytest.mark.parametrize('spatial', [False, True], ids=['time', 'grid'])
def test_declared_masks_preserve_prior_estimates_and_sibling_repairs(spatial):
    if spatial:
        dims = ('lat', 'lon')
        coords = dict(lat=np.arange(5.), lon=np.arange(5.))
        values = np.arange(25.).reshape(5, 5)
        attrs = dict(units='K', spatial_semantics='grid_estimate')
        anchor, gap = (2, 1), (2, 2)
    else:
        dims = ('time',)
        coords = dict(time=pd.date_range('2020-01-01', periods=20, freq='h'))
        values = np.arange(20.)
        attrs = dict(units='K', temporal_semantics='instantaneous')
        anchor, gap = (4,), (5,)

    values[gap] = np.nan
    ds = xr.Dataset(coords=coords, attrs=dict(crs='EPSG:4326', time_basis='UTC'))
    for name in ('prior', 'dangling', 'fresh'):
        ds[name] = (dims, values.copy(), attrs.copy())
    ds.prior.values[anchor] = 999
    ds.prior.attrs['recovery_mask'] = 'prior_estimates'
    ds.dangling.attrs['recovery_mask'] = 'absent_mask'
    flags = np.zeros_like(values, dtype='uint8')
    flags[anchor] = 1
    ds['prior_estimates'] = (dims, flags, dict(flag_values=[0, 1]))

    source, _ = recognise_file('source.nc', serialize(ds))
    result, report = recover(source, 'source.nc')
    reopened, _ = recognise_file('result.nc', serialize(result))
    assert set(report['repairs']) == {'fresh'}
    assert {event['field'] for event in report['metadata'] if event['action'] == 'UNRESOLVED_GAP'} == {
        'prior', 'dangling'}
    assert np.isfinite(reopened.fresh.values[gap]) and reopened.fresh__recovered.values[gap] == 1
    for name in ('prior', 'dangling'):
        np.testing.assert_array_equal(reopened[name].values, ds[name].values)
        assert reopened[name].attrs['recovery_mask'] == ds[name].attrs['recovery_mask']
        assert name + '__recovered' not in reopened
    xr.testing.assert_identical(reopened.prior_estimates, source.prior_estimates)


def test_new_temporal_and_spatial_repairs_share_mask_in_one_run():
    y, x = np.indices((5, 5))
    values = 280. + np.arange(10)[:, None, None] + y + x
    values[3, 1, 1] = np.nan
    # The longer gap exceeds the temporal missing-fraction limit.
    values[2:6, 3, 3] = np.nan
    ds = xr.Dataset({'v': (('time', 'lat', 'lon'), values,
                            dict(units='K', temporal_semantics='instantaneous', spatial_semantics='grid_estimate'))},
                    coords=dict(time=pd.date_range('2020-01-01', periods=10, freq='h'),
                                lat=np.arange(5.), lon=np.arange(5.)), attrs=dict(crs='EPSG:4326'))
    expected = np.isnan(values)
    result, report = recover(ds, 'fresh.nc')
    assert [method['method'] for method in report['repairs']['v']['methods']] == [
        'existing_temporal_linear', 'reconstruction.grid_gap_linear']
    np.testing.assert_array_equal(result.v__recovered, expected)
    assert np.isfinite(result.v.values).all() and report['repairs']['v']['filled'] == 5
