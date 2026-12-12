"""Reviewed raw-history ratio -> daily linear entry for actual station rasters."""
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop.field_workflows import execute, verify
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources
from ecodata.desktop.workflow_resources import _fit_direct_daily_ratio, _is_direct_daily_ratio_reconstruction

from test_workflow_prior_gap49 import VAR, rain

A = 'bias.prior_series_ratio'
B = 'reconstruction.daily_linear'


def inputs():
    coords = ([30.1], [110.2])
    app = rain('2025-03-01', 10, coords, [1, 2, np.nan, 8, 9, 6, 2, 1, 3, 9])
    history = rain('2024-01-01', 31, coords, 2. + np.arange(31) / 7, role='historical_simulation')
    ref = rain('2024-01-01', 31, coords, 4. + np.arange(31) / 3, role='training_reference')
    app.attrs['source_role'] = history.attrs['source_role'] = 'model_estimate'
    ref.attrs['source_role'] = 'measured'
    return app, history, ref


def proposed(primary):
    return dict(nodes=[dict(id="a", algorithm=A, parents=[primary], parameters={}),
                       dict(id="b", algorithm=B, parents=["a"], parameters={})], output="b")


def task(path, app, history, ref):
    path.mkdir()
    for dataset, name in ((app, 'current'), (history, 'earlier_model'), (ref, 'earlier_gauge')):
        dataset.to_netcdf(path / (name + '.nc'))
    scan, _ = Scanner().scan(path)
    field_ids, approved = {}, {}
    for i, event in enumerate(scan['rows'], 1):
        j, field = next((j, field) for j, field in enumerate(event['fields'], 1) if field['name']==VAR)
        field_ids[event['name']] = identifier = f'D{i}.F{j}'
        approved[identifier] = dict(variable_name=VAR, header=field.get('original_header', VAR))
    field = field_ids['current.nc']
    protocol = make_field_workflow_protocol(scan, {'fields': [field]}, {}, approved)
    include_training_resources(scan, protocol, approved)
    row = field_workflow_option(dict(graph=proposed(field)), dict(id='raw-ratio-linear', field_workflow_protocol=protocol))
    assert not row['resource_bindings']  # Desktop resolves both uniquely typed files at execution; no hand binding.
    assert _is_direct_daily_ratio_reconstruction(row['graph'])
    return scan, row


def test_raw_ratio_then_daily_linear_desktop_refits_measured_history_and_reads_back(tmp_path):
    app, history, ref = inputs()
    ratio = ref[VAR].sum().item() / history[VAR].sum().item()
    for changed, h, expected in ((False, history, ratio), (True, history.copy(deep=True), ratio/2)):
        if changed:
            h[VAR].values[:] *= 2
        scan, row = task(tmp_path / f'{changed}', app, h, ref)
        verify(scan, [row])
        assert row['field_trial_passed'], row['field_trials']
        product, _, report = execute(scan, row, full=True)
        evidence = report['resources']['fitted_state']
        assert evidence['fields'] == ['mean_ratio'] and evidence['records'] == 31
        assert evidence['source_id'] == ref.attrs['source_id']
        assert evidence['coefficient'] == pytest.approx(expected)
        assert evidence['used_application_values_for_fitting'] is False
        with xr.open_dataset(BytesIO(product[1])) as actual:
            np.testing.assert_allclose(actual[VAR].values[:,0,0],
                expected * np.asarray([1, 2, 5, 8, 9, 6, 2, 1, 3, 9]))
            assert actual[VAR+'__recovered'].isel(time=2).item() == 1
            assert actual[VAR+'__recovered'].sum().item() == 1
            assert actual.attrs['source_role'] == 'model_estimate'
            np.testing.assert_array_equal(actual.time_bounds.values, app.time_bounds.values)


@pytest.mark.parametrize(('invalid', 'error'), [
    ('protected', 'split=train'),
    ('same-source', 'independent source_id'),
    ('other-station', 'identities differ'),
    ('wrong-position', 'coordinates differ'),
    ('recovered-measurements', 'Recovered values'),
    ('missing-measurement-mask', 'recovery provenance is missing'),
    ('negative-earlier', 'finite, nonnegative'),
    ('negative-measured', 'finite, nonnegative'),
    ('missing-earlier-day', 'consecutive'),
    ('different-intervals', 'start-labeled'),
    ('overlap', 'prior|original application'),
    ('conflicting-model-role', 'not gauge inputs'),
])
def test_raw_ratio_cannot_fit_nonindependent_or_unaligned_resources(invalid, error):
    app, hist, ref = inputs()
    if invalid == 'protected':
        ref.attrs['split'] = 'validation'
    elif invalid == 'same-source':
        ref.attrs['source_id'] = hist.attrs['source_id']
    elif invalid == 'other-station':
        ref.attrs['station_id'] = 'other'
    elif invalid == 'wrong-position':
        ref = ref.assign_coords(lat=[30.2])
    elif invalid == 'recovered-measurements':
        ref[VAR+'__recovered'] = xr.ones_like(ref[VAR], dtype='uint8')
    elif invalid == 'missing-measurement-mask':
        ref[VAR].attrs['recovery_mask'] = 'missing'
    elif invalid == 'negative-earlier':
        hist[VAR].values[4,0,0] = -1
    elif invalid == 'negative-measured':
        ref[VAR].values[4,0,0] = -1
    elif invalid == 'missing-earlier-day':
        ref = ref.drop_isel(time=4)
    elif invalid == 'different-intervals':
        ref.time_bounds.values[:] = ref.time_bounds.values - np.timedelta64(1, 'D')
    elif invalid == 'overlap':
        ref = ref.assign_coords(time=ref.time.values + np.timedelta64(500, 'D'))
        ref.time_bounds.values[:] = ref.time_bounds.values + np.timedelta64(500, 'D')
    else:
        hist[VAR].attrs['source_role'] = 'measured'
    with pytest.raises(ValueError, match=error):
        _fit_direct_daily_ratio(app, hist, ref, VAR, pd.Timestamp(app.time.values[0]))


def test_other_graphs_do_not_select_the_reviewed_desktop_refit():
    assert _is_direct_daily_ratio_reconstruction(proposed('source:0'))
    assert not _is_direct_daily_ratio_reconstruction(proposed('source:1'))
    row = proposed('source:0')
    row['nodes'][1]['algorithm'] = 'reconstruction.daily_ffill'
    assert not _is_direct_daily_ratio_reconstruction(row)
    row = proposed('source:0')
    row['nodes'].insert(0, dict(id='prep', algorithm='bridge.unit_convert', parents=['source:0'], parameters={}))
    row['nodes'][1]['parents'] = ['prep']
    assert not _is_direct_daily_ratio_reconstruction(row)
