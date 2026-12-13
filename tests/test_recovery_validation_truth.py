import io

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms import platform_search as search
from ecodata.desktop import research_dispatch


@pytest.mark.parametrize(("key", "mock", "expected"), [("test", False, True), ("test", True, False), (None, False, False)])
def test_declared_search_uses_prepared_recommender(tmp_path, monkeypatch, key, mock, expected):
    from ecodata.algorithms.registered_graph import has_recommender
    from ecodata.desktop import service

    class Resources:
        def __init__(self, scan, file):
            pass

        def preflight(self, specs, records):
            pass

    def execute(task, data, stage, progress):
        assert has_recommender() is expected
        return {"status": "PASS"}

    monkeypatch.setattr(research_dispatch, "assert_current", lambda scan: None)
    monkeypatch.setattr(research_dispatch, "Resources", Resources)
    monkeypatch.setattr(service, "prepared_graph_provider", lambda api_key, progress: lambda payload: {})
    monkeypatch.setattr(research_dispatch, "platform_search", execute)
    entry = dict(file="task.json", tool="platform_search", label="test", request={"inputs": []})
    result = research_dispatch.run({}, [entry], tmp_path / "run", api_key=key, mock=mock)
    assert result["research_records"][0]["status"] == "PASS"
    assert not has_recommender()


def recovered():
    return xr.Dataset(
        {'v': ('time', [1., 1000., np.nan, 4., 5., 6.],
               {'units': 'K', 'split': 'search_validation', 'recovery_mask': 'filled'}),
         'filled': ('time', np.array([0, 1, 0, 0, 0, 0], dtype='uint8'))},
        coords={'time': pd.date_range('2020-01-01', periods=6)},
    )


@pytest.mark.parametrize('as_coordinate', [False, True])
def test_external_reference_uses_only_original_observations(as_coordinate):
    ds = recovered()
    source = ds.set_coords('filled').v if as_coordinate else ds
    ref = search.SearchValidation(source, 'v')
    prediction = ds[['v']].copy(deep=True)
    prediction.v.values[1] = np.nan
    metrics = ref(prediction)
    assert metrics['denominator'] == 4 and metrics['RMSE'] == 0
    assert np.isnan(ref.reference.values[1]) and ds.v.values[1] == 1000.
    assert 'filled' not in ref.reference.coords and 'recovery_mask' not in ref.reference.attrs
    assert ds.v.attrs['recovery_mask'] == 'filled'
    assert search.BlockedSearchValidation(ref.reference, 'v')(prediction)['denominator'] == 4
    with pytest.raises(ValueError, match='coordinate queue'):
        search.DatasetReference(source, 'v')(prediction.assign_coords(time=ds.time + np.timedelta64(1, 'D')))


@pytest.mark.parametrize('kind', ['missing', 'orphan_array', 'wrong_dims', 'nonbinary', 'float', 'self'])
def test_incomplete_reference_mask_rejected(kind):
    ds = recovered()
    if kind == 'missing':
        ds = ds.drop_vars('filled')
    elif kind == 'orphan_array':
        ds = ds.v
    elif kind == 'wrong_dims':
        ds['filled'] = ('other', np.zeros(6, dtype='uint8'))
    elif kind == 'nonbinary':
        ds.filled.values[1] = 2
    elif kind == 'float':
        ds['filled'] = ds.filled.astype(float)
    elif kind == 'self':
        ds['v'] = ds.filled.copy()
        ds.v.attrs['recovery_mask'] = 'v'
    with pytest.raises(ValueError, match='掩码'):
        search.DatasetReference(ds, 'v')


def test_canonical_mask_and_empty_observed_cohort():
    ds = recovered().rename(filled='v__recovered')
    del ds.v.attrs['recovery_mask']
    assert search.DatasetReference(ds, 'v').mask.sum() == 4
    ds.v__recovered.values[:] = 1
    with pytest.raises(ValueError, match='No finite reference'):
        search.DatasetReference(ds, 'v')


@pytest.mark.parametrize('evaluator', [search.SearchValidation, search.RasterSearchValidation])
def test_search_requires_field_split_before_reading_labels(evaluator):
    ds = recovered().drop_vars('filled')
    ds.attrs['split'] = 'search_validation'
    ds.v.attrs['split'] = 'test'
    with pytest.raises(ValueError, match='Explicit'):
        evaluator(ds, 'v')


def test_primary_can_be_reused_as_labels_and_background_keeps_its_estimates():
    ds = recovered().set_coords('filled')
    raw = bytes(ds.to_netcdf(engine='h5netcdf'))
    parsed, _ = search.parse_inputs([search.SearchInput('v.nc', role, raw) for role in ('primary', 'background')])
    (_, primary), (_, background) = parsed
    assert np.isnan(primary.v.values[1]) and background.v.values[1] == 1000.
    assert 'recovery_mask' not in primary.v.attrs
    assert background.v.attrs['recovery_mask'] == 'filled'
    evaluator = search.SearchValidation(primary.v, 'v')
    assert evaluator(ds[['v']].drop_vars('filled'))['denominator'] == 4


@pytest.fixture
def fine_background():
    from test_autonomous_field import example

    inputs, request, _ = example()
    variable = request['variable']
    with xr.open_dataset(io.BytesIO(inputs[0].content)) as source:
        fine = source.load()
    mask = xr.zeros_like(fine[variable], dtype='uint8')
    mask.values[:, 0, 0] = 1
    fine['estimated'] = mask
    fine[variable].attrs['recovery_mask'] = 'estimated'
    inputs = [search.SearchInput('coarse.nc', 'primary', inputs[1].content),
              search.SearchInput('fine.nc', 'background', bytes(fine.to_netcdf(engine='h5netcdf')))]
    return inputs, request, fine


def test_internal_holdout_keeps_background_estimates_off_the_reference(tmp_path, fine_background):
    from ecodata.algorithms.autonomous_field import submit

    inputs, request, fine = fine_background
    variable = request['variable']
    submit(inputs, request, None, tmp_path, budget=dict(objective_limit=0, proposal_limit=1, wall_seconds=1))
    with xr.open_dataset(tmp_path / 'internal_validation.nc') as held:
        expected = fine[variable].isel(time=[fine.sizes['time'] // 2])
        np.testing.assert_allclose(held[variable], expected.where(held.estimated == 0))
        assert 'recovery_mask' not in held[variable].attrs
    parsed, _ = search.parse_inputs(inputs)
    assert np.isfinite(parsed[1][1][variable].values[:, 0, 0]).all()


def test_explicit_background_labels_in_current_input_folds(fine_background):
    from ecodata.algorithms.autonomous_field import build_context
    from ecodata.algorithms.current_input import raster_validation_folds

    inputs, request, fine = fine_background
    request = dict(request, protect_observed_source=fine.attrs['source_id'])
    context, _, _ = build_context(inputs, request)
    folds, _ = raster_validation_folds(inputs, request, context)
    assert folds
    for fold in folds:
        reference = fold['validation'].reference
        assert np.isnan(reference.values[:, 0, 0]).all() and np.isfinite(reference.values).any()
        assert 'recovery_mask' not in reference.attrs
        parsed, _ = search.parse_inputs(fold['inputs'])
        assert np.isfinite(parsed[1][1][request['variable']].values[:, 0, 0]).all()


@pytest.mark.parametrize('client', ['desktop', 'toolkit'])
def test_uploaded_sibling_mask_is_available_to_both_evaluators(client, tmp_path, monkeypatch):
    ds = recovered()
    path = tmp_path / 'labels.nc'
    ds.to_netcdf(path, engine='h5netcdf')
    config = dict(request={'variable': 'v'}, inputs=[], mode='Profile',
                  evaluation={'kind': 'reference_error', 'path': str(path)},
                  search_validation={'path': str(path)})
    def score(inputs, request, evaluation, stage, *, validation, **options):
        return [evaluator(ds[['v']])['denominator'] for evaluator in (evaluation, validation)]
    monkeypatch.setattr(search, 'submit_search', score)
    if client == 'desktop':
        result = research_dispatch.platform_search(config, {str(path): (path.name, path.read_bytes())}, tmp_path, None)
    else:
        result = search.submit_file_request(config, tmp_path)
    assert result == [4, 4]

@pytest.mark.parametrize(("goal", "declared", "expected"), [
    ("spatial_fusion", None, 300),
    ("spatial_fusion", 500, 300),
    ("spatial_fusion", 240, 240),
    ("spatial_fusion", 190, 190),
    ("gap_fill", None, 200),
])
def test_desktop_spatial_fusion_call_allowance(tmp_path, monkeypatch, goal, declared, expected):
    monkeypatch.setattr(search, "process_current_input",
                        lambda inputs, request, stage, *, budget, progress: budget)
    config = dict(inputs=[], decision_policy="current_input",
                  request=dict(task="multisource", processing_goal=goal))
    if declared is not None:
        config["budget"] = dict(search.CURRENT_INPUT_BUDGET, total_call_limit=declared)
    budget = research_dispatch.platform_search(config, {}, tmp_path, None)
    assert budget == dict(objective_limit=200, proposal_limit=200, wall_seconds=120,
                          total_call_limit=expected, probe_call_limit=200)
