"""Keep desktop fallback, ASOS indexing and remote proposal repair separate."""
import json
import shutil

import pytest
from ecodata.desktop import catalog_decision as catalog, discovery, indexed_table_recipe as index
from ecodata.desktop import recommendations, service, station_recommendation as station, station_grid
from ecodata.desktop.scan import Scanner
from test_station_input_discovery import inspect_pair
from test_desktop_station_recommendation import station_input


def test_valid_needs_verified_station_clock_and_unique_header():
    header = ['station', 'valid', 'tmpc']
    field = dict(name='tmpc')
    with pytest.raises(ValueError):
        index.columns(header, field)
    clock = dict(time_column='valid', timezone='UTC')
    assert index.columns(header, field, station_clock=clock) == (2, 1, 0)
    for bad in (header + ['valid'], header + ['tmpc'], ['site', 'valid', 'tmpc']):
        with pytest.raises(ValueError):
            index.columns(bad, field, station_clock=clock)
    with pytest.raises(ValueError):
        index.columns(header, field, station_clock=dict(time_column='valid'))


@pytest.mark.parametrize('ambiguous', [False, True])
def test_two_grids_require_unambiguous_station_variable(tmp_path, ambiguous):
    fields = {'air_temperature (degC)': [10.]}
    if ambiguous:
        fields['air_temperature (K)'] = [283.15]
    inspect_pair(tmp_path, fields)
    shutil.copyfile(tmp_path/'grid.nc', tmp_path/'another.nc')
    scan, _ = Scanner().scan(tmp_path)
    summary, _ = discovery.discover(scan, 'cmaq', task_goal='evaluate_gain')
    original, detail = catalog.local_fields(scan, summary)
    args = scan, summary, original, detail, [(set(original), {})]
    assert not catalog.materialize(*args)[0]
    result = catalog.materialize(*args, local_fallback=True)[0]
    assert len(result) == (0 if ambiguous else 2)


def test_local_trials_make_no_deepseek_request(tmp_path, monkeypatch):
    scan, _, decisions, plan, gated = station_input(tmp_path, withheld=30)
    scan['file_agent_audit'] = dict(status='LOCAL_FALLBACK')
    monkeypatch.setattr(service, 'send', lambda *a, **k: pytest.fail('network attempt'))
    rows, receipt = recommendations.recommend_plan(plan, decisions, scan=scan, gated=gated)
    assert receipt['status'] == 'PLATFORM_FALLBACK' and not receipt['api_receipts']
    assert rows[0]['recommendation_origin'].startswith('platform_')
    assert any(score['status'] == 'scored' for score in rows[0]['development_trials'])


def test_repair_invalid_clock_before_trial(tmp_path, monkeypatch):
    scan, _, decisions, plan, gated = station_input(tmp_path, withheld=30)
    def unavailable(*args, **kwargs):
        raise ValueError('no regime partition')
    monkeypatch.setattr(recommendations, 'classify_development_sample', unavailable)
    requests = []
    def send(req, *args, **kwargs):
        body = json.loads(json.loads(req.body)['messages'][1]['content'])
        task, = body['tasks']
        if body.get('stage') == 'station_proposal':
            requests.append(body)
            return dict(proposals=[dict(task=task['id'], time_matching='bogus' if len(requests)==1 else 'exact',
                                        correction=station_grid.BIAS)])
        return dict(recommendations=[dict(task=task['id'], id=station.RETAIN, steps=[], reason='control')])
    monkeypatch.setattr(service, 'send', send)
    rows, receipt = recommendations.recommend_plan(plan, decisions, scan=scan, gated=gated, api_key='test-only')
    assert len(requests) >= 2 and 'time_matching' in str(requests[1]['repair_feedback'])
    assert 'proposal_binding_repair' in receipt['station_request_sha256']
    assert any(s['recipe'] == 'DS1' and s['status'] == 'scored' for s in rows[0]['development_trials'])


def test_generated_parameter_domain_respects_actual_training_prefix():
    from types import SimpleNamespace
    import xarray as xr
    from ecodata.algorithms.contracts import AlgorithmContext
    from ecodata.algorithms.field_mutation import GraphMutation
    spec = SimpleNamespace(id="trial", input_contract={"parameter_domains": {
        "replay_training_prefix": [True, False], "other": [1, 2]}})
    g = SimpleNamespace(context=AlgorithmContext((), "temperature", "continuous"),
                        registry={"trial": object()}, states={"a": xr.Dataset(), "b": xr.Dataset()},
                        records={"a": {"operation": "source"}, "b": {"operation": "units.harmonize"}})
    raw = list(GraphMutation.options(g, spec, ["a"]))
    assert raw == [{"replay_training_prefix": False, "other": n} for n in (1, 2)]
    assert len(list(GraphMutation.options(g, spec, ["b"]))) == 4


def test_billing_failure_does_not_retry_and_next_scan_can_reconnect(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from ecodata.desktop import three_phase
    from ecodata.desktop.__main__ import Window
    sent = []
    def fail(*args, **kwargs):
        sent.append(True)
        raise service.ProviderAccountError(402, "DeepSeek HTTP 402")
    monkeypatch.setattr(service, "send", fail)
    request = dict(stage="file_classification", target_model={"id":"cmaq"},
                   files=[dict(id="F1",format="CSV", member_bytes=123)])
    (tmp_path / 'test.csv').write_text('station,value\nA,1\n', encoding='utf-8')
    scan, _ = Scanner().scan(tmp_path)
    scan['on_demand'] = True
    with pytest.raises(service.ProviderAccountError):
        three_phase.classify(scan, {}, {}, False, 'test-only', lambda *_: None,
                             lambda *_: None, {}, request=request)
    assert len(sent) == 1
    w = SimpleNamespace(scan={"file_agent_audit":{"account_http_status":402}}, effective_api_key=lambda:'test-only')
    assert not Window.workflow_api_key(w)
    w.scan = {}
    assert Window.workflow_api_key(w) == "test-only"


def sample_case(folder, mode):
    from ecodata.desktop.wrf_grid_gaps import run
    import numpy as np
    import xarray as xr
    from io import BytesIO
    name = 'air_temperature'
    attrs = dict(units='K', physical_variable=name, data_kind='continuous',
                 spatial_semantics='grid_estimate', temporal_semantics='instantaneous')
    y, x = np.indices((48, 48))
    truth = 280. + .1*y + .17*x + .4*np.sin(.3*x)
    def ds(values):
        return xr.Dataset({name: (('lat', 'lon'), values, attrs)},
                          coords={'lat': 20+np.arange(48.)/10., 'lon': 110+np.arange(48.)/10.},
                          attrs={'crs': 'EPSG:4326'})
    a, b = truth.copy(), truth.copy()+.001
    a[2, 3] = np.nan
    if mode == 'worse':
        b[(y+2*x) % 7 == 3] += 5
    if mode == 'no_donor':
        b[2, 3] = np.nan
    task = dict(action='fusion', quantity=name, unit='K', fields=[(0, name), (1, name)], recipes=[])
    scan = dict(rows=[dict(format='NetCDF'), dict(format='NetCDF')])
    res = run(scan, 'C1:fusion', task, [ds(a), ds(b)], folder, model_id='wrf')
    e = res['original_report'][0]['wrf_gap_trial']
    files = dict(res['files'])
    with xr.open_dataset(BytesIO(files['product.nc'])) as product:
        grid = product[name].values.copy()
        valid = np.isfinite(a)
        np.testing.assert_allclose(grid[valid], a[valid], rtol=0, atol=2e-5)
        donor_mark = int(product.ecodata_gap_donor.sum()) if 'ecodata_gap_donor' in product else 0
    return e, grid[2, 3], b[2, 3], donor_mark, files


@pytest.mark.parametrize("mode", ["good", "worse", "no_donor"])
def test_static_gap_default_is_the_verified_artifact(tmp_path, mode):
    import math

    evidence, value, donor, marked, files = sample_case(tmp_path, mode)
    from ecodata.desktop.output_review import cards
    report = dict(task="C1:fusion", report=[dict(wrf_gap_trial=evidence)], backend="windowed_grid_recipe")
    rendered = cards(dict(mode="selected_operations", original_report=[report], grid_searches={}),
                     dict(source_formats=["NetCDF"], target_format="NetCDF"))
    assert all(row["format_line"] and "parameters" in row for row in rendered)
    assert [row["source_type"] for row in rendered if row["selected"]] == [
        "融合" if mode == "good" else "单源"]
    assert evidence["development_improved"]
    assert not evidence["independent_accuracy_confirmed"]
    assert evidence["fused_default"] == (mode == "good")
    if mode == "no_donor":
        assert evidence["donor_cells"] == marked == 0
        assert math.isfinite(value)
        assert evidence["donor_status"] == "NO_DONOR_CONTRIBUTION"
    else:
        review = evidence["recovery_review"]
        assert review["overlap_cells"] == 0
        assert review["confirmation_scores"]["common_cells"] == 329
        assert review["recommended"] == (mode == "good")
        assert (value == pytest.approx(donor)) == (mode == "good")
        assert marked == (mode == "good")
    assert ("wrf-single-source-baseline.nc" if mode == "good" else "wrf-two-source-candidate.nc") in files


def test_static_reserve_excludes_previously_exposed_cells():
    import numpy as np
    import xarray as xr
    from ecodata.desktop.wrf_grid_gaps import _static_holdout

    ds = xr.Dataset({"v": (("lat", "lon"), np.ones((48, 48)))},
                    coords={"lat": range(48), "lon": range(48)}, attrs={"crs": "EPSG:4326"})
    scan = dict(numeric_exposure={(2, "v", None, None): {"development": {"windows": [
        {"index_ranges": {"lat": (0, 8), "lon": (0, 8)}}]}}})
    task = dict(fields=[(2, "v"), (3, "v")])
    mask, _ = _static_holdout(scan, task, ds, ds, "v", None)
    assert mask.any() and not mask[:8, :8].any() and not mask[-8:, -8:].any()
    task["static_independent_reference"] = object()
    assert _static_holdout(scan, task, ds, ds, "v", None) == (None, None)


@pytest.mark.parametrize("model", ["camx", "data_only"])
def test_desktop_static_pair_detects_primary_holes_without_explicit_gap_flag(tmp_path, model):
    import numpy as np
    import xarray as xr
    from io import BytesIO
    from test_desktop_joint_recipe_sampling import row, task_for
    from ecodata.desktop import windowed_grid_recipe

    fields, rows = [], []
    axes = np.arange(48.) / 10
    y, x = np.meshgrid(axes, axes, indexing="ij")
    truth = 15 + x + 2 * y + .2 * np.cos(x)
    for i in range(2):
        field = dict(name="temperature", unit="degC", standard_name="air_temperature",
                     physical_definition="2 m air temperature", spatial_semantics="grid_estimate",
                     temporal_semantics="instantaneous")
        values = truth.copy()
        if not i:
            values[2, 3] = np.nan
        path = tmp_path / f"surface-{i}.nc"
        xr.Dataset({"temperature": (("lat", "lon"), values, dict(units="degC", **field))},
                   coords=dict(lat=30+axes, lon=110+axes), attrs=dict(crs="EPSG:4326")).to_netcdf(path)
        fields.append(field)
        rows.append(row(path, "NetCDF", field))
    scan, _ = Scanner().scan(tmp_path)
    summary, _ = discovery.discover(scan, model, task_goal="evaluate_gain")
    original, detail = catalog.local_fields(scan, summary)
    result = catalog.materialize(scan, summary, original, detail, [(set(original), {})], local_fallback=True)
    assert len(result[0]) == 1
    task, _ = task_for("windowed_grid_recipe", fields, "raster_task.spatial.nearest")
    task["locked_holdout"] = {"window": [0, 0, 48, 9], "times": [(None, None)]}
    result = windowed_grid_recipe.run(dict(rows=rows), "C1:fusion", task, tmp_path/"out", model, None)
    evidence = result["original_report"][0]["dual_source_gap_trial"]
    assert evidence["independent_recovery_confirmed"] and not evidence["independent_accuracy_confirmed"]
    assert evidence["donor_cells"] == 1
    with xr.open_dataset(BytesIO(dict(result["files"])["product.nc"])) as product:
        assert int(product.ecodata_gap_donor.sum()) == 1
        assert float(product.air_temperature.isel(lat=2, lon=3)) == pytest.approx(truth[2, 3])


def test_prepared_window_excludes_old_sampling_and_trial_coordinates():
    import numpy as np
    import xarray as xr
    from ecodata.desktop.wrf_grid_gaps import _static_holdout

    ds = xr.Dataset({"v": (("lat", "lon"), np.ones((48, 48)))},
                    coords={"lat": range(48), "lon": range(48)}, attrs={"crs": "EPSG:4326"})
    scan = dict(numeric_exposure={(2, "v", None, None): {"development": {"windows": [
        {"index_ranges": {"lat": (0, 8), "lon": (0, 8)}}]}}})
    task = dict(fields=[(2, "v"), (3, "v")], locked_holdout={"window": [0, 0, 48, 9]})
    prepared = dict(window_origin=[0, 0], source_shape=[48, 48], native_reversed=[True, False])
    mask, _ = _static_holdout(scan, task, ds, ds, "v", prepared)
    assert mask.any() and not mask[:8, :8].any() and not mask[-9:].any()
    assert mask[:8, 12:].any()
