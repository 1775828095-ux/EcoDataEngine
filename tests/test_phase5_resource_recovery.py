from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import SearchInput, make_context, parse_inputs, platform_registry
from ecodata.algorithms.resource_sources import NCEI_CLOCK, PROVIDER
from ecodata.algorithms.task_resources import acquire_context_resources
from ecodata.algorithms.uploaded_resources import bind_external_training, bind_trial_inputs
from ecodata.core.schemas import EcoDataBundle


STATION = "USW00094728"


def station_source():
    days = pd.date_range("2020-01-01", periods=15)
    values = np.arange(len(days), dtype=float)
    values[4] = np.nan
    attrs = dict(units="mm/day", physical_variable="precipitation_amount", spatial_semantics="point",
                 temporal_semantics="accumulation", interval_seconds=86400, data_kind="continuous")
    return xr.Dataset({"precipitation": (("time", "lat", "lon"), values[:, None, None], attrs)},
        coords=dict(time=days, lat=[40.77898], lon=[-73.96925]),
        attrs=dict(crs="EPSG:4326", source_id=STATION, entity_id=STATION, time_basis=NCEI_CLOCK))


def request():
    return dict(task="temporal", variable="precipitation", unit="mm/day", semantic_type="continuous",
                nonnegative=True, allow_training=True)


class Response:
    def __init__(self, url, body):
        self.url, self.body = url, body

    def geturl(self):
        return self.url

    def read(self, size):
        return self.body[:size]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def response_rows():
    return [dict(DATE=str(day.date()), STATION=STATION, LATITUDE="40.77898", LONGITUDE="-73.96925",
                 PRCP="12", PRCP_ATTRIBUTES=",,W,2400")
            for day in pd.date_range("2019-01-01", "2019-12-31")]


def test_external_freezes_resource_and_uses_cache(monkeypatch, tmp_path):
    calls = []

    def api(url, timeout):
        calls.append(url)
        assert "startDate=2019-01-01" in url and "endDate=2019-12-31" in url
        return Response(url, json.dumps(response_rows()).encode())

    monkeypatch.setattr("ecodata.algorithms.resource_sources.urlopen", api)
    inputs = [SearchInput("station.nc", "primary", bytes(station_source().to_netcdf()))]
    policy = dict(provider=PROVIDER, allow_network=True, cache_directory=str(tmp_path))
    frozen, declaration = bind_external_training(inputs, dict(request(), resource_acquisition=policy))
    assert len(frozen) == 2 and len(calls) == 1
    context, _, _ = make_context(parse_inputs(frozen)[0], declaration)
    evidence = context.parameters["resource_preparation"]
    assert evidence["training_reference"]["method"] == "external_service"
    assert evidence["fitted_state"]["training_end"].startswith("2019-12-31")
    assert context.parameters["fitted_state"].month_mean.values.tolist() == [12] * 12
    offline, cached = bind_external_training(inputs, dict(request(),resource_acquisition=dict(policy, allow_network=False)))
    assert len(offline) == 2 and cached["_resource_acquisition_receipt"]["method"] == "history_cache"
    assert len(calls) == 1
    supplied, _ = bind_external_training(frozen, dict(request(), resource_acquisition=policy))
    assert len(supplied) == 2 and len(calls) == 1


@pytest.mark.parametrize("problem", ["wrong_station", "wrong_position", "leak", "duplicate", "poor_quality"])
def test_bad_download_is_blocked(monkeypatch, tmp_path, problem):
    rows = response_rows()
    if problem == "poor_quality":
        rows = [dict(row, PRCP_ATTRIBUTES=",Q,W,2400") for row in rows]
    elif problem == "duplicate":
        rows.append(rows[-1])
    else:
        key, value = {"wrong_station": ("STATION", "USW00094729"), "wrong_position": ("LATITUDE", "41"),
                      "leak": ("DATE", "2020-01-01")}[problem]
        rows[0][key] = value
    monkeypatch.setattr("ecodata.algorithms.resource_sources.urlopen",
                        lambda url, timeout: Response(url, json.dumps(rows).encode()))
    context, _, _ = make_context([("primary", station_source())], request())
    result = acquire_context_resources(context, dict(provider=PROVIDER, allow_network=True, cache_directory=str(tmp_path)))
    assert result.parameters["resource_preparation"]["training_reference"]["status"] == "UNAVAILABLE"
    assert "fitted_state" not in result.parameters
    assert not list(tmp_path.iterdir())


def test_method_replacement_requires_opt_in_and_short_interior_gaps():
    source = station_source()
    context, _, _ = make_context([("primary",source)], dict(request(), allow_training=False))
    graph = dict(nodes=[dict(id="fit", algorithm="reconstruction.daily_month_mean", parents=["source:0"])], output="fit")
    pipeline = UnifiedAlgorithmPipeline(platform_registry())
    with pytest.raises(ValueError, match="fitted_state"):
        pipeline.run_graph(context, graph)
    result = pipeline.run_graph(context, graph, allow_method_replanning=True)
    replacement = result.report["trace"][-1]["adaptation"]["selected_path"][0]["replacement"]
    assert replacement["scientific_method_changed"]
    assert result.algorithm_id == "reconstruction.daily_linear"
    assert float(result.data.dataset.precipitation.isel(time=4).item()) == 4
    long = source.copy(deep=True)
    long.precipitation.values[4:7,0,0] = np.nan
    with pytest.raises(ValueError, match="fitted_state"):
        pipeline.run_graph(replace(context, sources=(EcoDataBundle(long),)), graph, allow_method_replanning=True)


def test_historical_directory_follows_local_priority(tmp_path):
    current = station_source()
    primary = SearchInput("station.nc", "primary", bytes(current.to_netcdf()))
    history = current.assign_coords(time=pd.date_range("2019-01-01", periods=15)).assign_attrs(
        ecodata_resource_for=STATION, ecodata_resource_role="training_reference",
        ecodata_resource_variable="precipitation", ecodata_resource_provenance="measured", split="train")
    local, previous = tmp_path/"local", tmp_path/"prior"
    local.mkdir()
    previous.mkdir()
    history.to_netcdf(previous/"retained.nc")
    policy = dict(request(), resource_catalog_directory=str(local), historical_resource_directory=str(previous))
    inputs = bind_trial_inputs([primary],policy)
    assert inputs[1].metadata["resource_catalogue"]["method"] == "historical_catalogue"
    history.to_netcdf(local/"nearer.nc")
    inputs = bind_trial_inputs([primary],policy)
    assert inputs[1].metadata["resource_catalogue"]["method"] == "local_catalogue"


def test_vertical_conversion_retains_labels_and_rejects_extrapolation():
    source = xr.Dataset({"temperature": ("level", [2.,4.,6.], {"units":"degC"})},
        coords={"level": ("level", [90000.,80000.,70000.], {"standard_name":"air_pressure","units":"Pa"}),
                "time": np.datetime64("2020-01-01")})
    context = AlgorithmContext((EcoDataBundle(source),), "temperature", "continuous")
    plugin = platform_registry().get("vertical.metpy")
    if plugin.spec.status != "available":
        pytest.skip("MetPy not installed")
    exact = replace(context, parameters={"target_levels":[900.,700.],"target_vertical_unit":"hPa"})
    output = plugin.run(exact).data.dataset
    np.testing.assert_array_equal(output.temperature,[2.,6.])
    assert output.level.attrs["units"] == "hPa" and output.time == source.time
    assert source.level.attrs["units"] == "Pa"
    mixed = replace(exact, parameters=dict(exact.parameters,target_levels=[900.,850.,700.]))
    np.testing.assert_allclose(plugin.run(mixed).data.dataset.temperature,[2.,3.,6.])
    illegal = replace(exact, parameters=dict(exact.parameters,target_levels=[1000.]))
    assert not plugin.compatibility(illegal).eligible


def test_edge_acquisition_respects_original_input_clock_after_time_selection(monkeypatch, tmp_path):
    calls = []

    def api(url, timeout):
        calls.append(url)
        return Response(url, json.dumps(response_rows()).encode())

    monkeypatch.setattr("ecodata.algorithms.resource_sources.urlopen", api)
    source = station_source()
    context, _, _ = make_context([("primary", source)], request())
    graph = dict(nodes=[dict(id="subset", algorithm="bridge.select_time", parents=["source:0"],
                             parameters={"timestamps":[str(day) for day in source.time.values[2:]]}),
                        dict(id="fit", algorithm="reconstruction.daily_month_mean", parents=["subset"])], output="fit")
    pipeline = UnifiedAlgorithmPipeline(platform_registry())
    result = pipeline.run_graph(context, graph,
        resource_acquisition=dict(provider=PROVIDER, allow_network=True, cache_directory=str(tmp_path)))
    assert len(calls) == 1 and "endDate=2019-12-31" in calls[0]
    assert result.report["resource_preparation"]["fitted_state"]["training_end"].startswith("2019-12-31")
    np.testing.assert_array_equal(result.data.dataset.time, source.time[2:])
    assert float(result.data.dataset.precipitation.isel(time=2).item()) == 12
