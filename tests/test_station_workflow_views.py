"""Frozen paired training support can be used without exposing the held source."""
from contextlib import ExitStack
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop import field_workflows, recommendations
from ecodata.desktop.holdout_plan import field_key
from ecodata.desktop.release_gate import selectable
from ecodata.desktop.scan import Scanner
from ecodata.desktop.station_workflow_views import training_protocol
from ecodata.desktop.workflow_inputs import bind_workflow_inputs


@pytest.fixture
def frozen(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    clock = pd.date_range("2020-01-01", periods=8)
    observations = pd.DataFrame(dict(time_utc=clock.astype(str), station_id="A", latitude=10., longitude=20.,
                                     rain=[1., 2., 3., 4., 5., 6., 777., 999.]))
    observations.to_csv(inputs / "stations.csv", index=False)
    field = np.repeat(observations.rain.to_numpy(), 4).reshape(8, 2, 2)
    xr.Dataset({"rain": (("time", "lat", "lon"), field, {"units": "mm"})},
               coords={"time": clock, "lat": [10., 11.], "lon": [20., 21.]}).to_netcdf(inputs / "grid.nc")
    scan, _ = Scanner().scan(inputs)
    sources = {}
    for i,row in enumerate(scan["rows"]):
        index,variable = next((n,f) for n,f in enumerate(row["fields"]) if f["name"] == "rain")
        scan.setdefault("station_reserved_fields", set()).add(field_key(i, variable))
        sources[row["format"]] = (i, f"D{i+1}.F{index+1}")
    grid, grid_id = sources["NetCDF"]
    table, obs_id = sources["CSV"]
    execution = dict(table_index=table, grid_index=grid, route="station_grid", table_name="rain",
                     grid_name="rain", unit="mm", locked_holdout={"groups": ["A"]})
    protocol = recommendations.make_field_workflow_protocol(scan, {"fields": [grid_id, obs_id]}, execution, {})
    frame = observations.rename(columns={"rain": "observed", "station_id": "station"}).assign(
        time=clock, grid_time=clock, background=field[:,0,0], matched_observations=1,
        native_t=np.arange(8), native_x=0, native_y=0)
    trial = SimpleNamespace(training=frame.iloc[:6], development=frame.iloc[6:7], formal=frame.iloc[7:])
    return scan, protocol, execution, trial


def chain(source):
    return dict(nodes=[dict(id="u", algorithm="units.harmonize", parameters={"target_unit":"cm"},
                            parents=[source])], output="u")


def test_real_grid_trial_does_not_release_full_fields(frozen):
    scan, raw, execution, trial = frozen
    scoped = training_protocol(scan, "T", raw, execution, trial)
    assert all(s["protected"] and "training_view" in s for s in scoped["sources"])
    row = recommendations.field_workflow_option(dict(graph=chain("source:0")), dict(id="T", field_workflow_protocol=scoped))
    field_workflows.verify(scan, [row])
    assert row["field_trial_passed"], row["field_trials"]
    assert row["execution_release"]["status"] == "training_only"
    assert not selectable(row)
    with pytest.raises(ValueError, match="应用期"):
        field_workflows.execute(scan, row, full=True)
    with ExitStack() as stack:
        with pytest.raises(ValueError, match="reserved"):
            bind_workflow_inputs(scan, raw["sources"], chain("source:0"), stack, task_id="T")
        with pytest.raises(ValueError, match="another task"):
            bind_workflow_inputs(scan, scoped["sources"], chain("source:0"), stack, task_id="other")
        tampered = deepcopy(scoped["sources"])
        tampered[0]["training_view"]["id"] = "unregistered"
        with pytest.raises(ValueError, match="expired"):
            bind_workflow_inputs(scan, tampered, chain("source:0"), stack, task_id="T")
        for ref in ("source:0", "source:1"):
            ctx, _, receipts = bind_workflow_inputs(scan, scoped["sources"], chain(ref), stack, task_id="T")
            ds = ctx.sources[0].dataset
            expected = trial.training.iloc[[0,1,3,5]]
            assert np.array_equal(ds.rain.values.reshape(-1), expected.observed.values)
            assert receipts[0]["scope"] == "frozen_station_training"
            assert ds.rain.attrs["units"] == "mm"
        ctx, _, _ = bind_workflow_inputs(scan, scoped["sources"], chain("source:1"), stack,
                                         resources={"target_time":scoped["sources"][0]["field_id"]},task_id="T")
        assert list(pd.DatetimeIndex(ctx.parameters["target_grid"].time.values)) == list(expected.time)


def test_overlap_and_independent_source_declarations_stay_locked(frozen):
    scan, raw, execution, trial = frozen
    changed = deepcopy(raw)
    changed["sources"][0].pop("reservation")
    scoped = training_protocol(scan, "T", changed, execution, trial)
    assert "training_view" not in scoped["sources"][0]
    assert "training_view" in scoped["sources"][1]
    trial.development = trial.training.iloc[-1:]
    assert training_protocol(scan, "T", raw, execution, trial) == raw
    with ExitStack() as stack, pytest.raises(ValueError, match="expired"):
        bind_workflow_inputs(scan, scoped["sources"], chain("source:1"), stack, task_id="T")


def test_native_training_grid_only_binds_authorized_cells_and_times(frozen):
    scan, raw, execution, trial = frozen
    # A second station makes the bounding box 2x2 while only one native
    # cell is authorized at each of the four sampled times.
    trial.training = trial.training.copy()
    trial.training.loc[trial.training.index[-1], ['station','latitude','longitude','native_y','native_x']] = ['B',11.,21.,1,1]
    scoped = training_protocol(scan, "T", raw, execution, trial)
    source = next(s for s in scoped['sources'] if s['training_view']['role']=='background')
    source_ref = 'source:'+str(scoped['sources'].index(source))
    with ExitStack() as stack:
        context, _, _ = bind_workflow_inputs(scan, scoped['sources'], chain(source_ref), stack, task_id='T')
        grid = context.sources[0].dataset.rain
        expected = np.full((4,2,2), np.nan)
        expected[:3,0,0] = [1.,2.,4.]
        expected[3,1,1] = 6.
        np.testing.assert_equal(grid.values, expected)
        assert grid.dims == ('time','lat','lon') and grid.attrs['units'] == 'mm'


def test_station_pairing_preserves_source_qc_and_refuses_conflicting_flags(frozen):
    from ecodata.desktop import station_grid
    scan, _, execution, _ = frozen
    table = pd.read_csv(scan["rows"][execution["table_index"]]["ref"][0])
    table["qc_flag"] = ["VALID", "REJECTED", *["VALID"] * 6]
    duplicate = table.iloc[[2]].assign(qc_flag="REJECTED")
    task = dict(execution, obs_unit="mm", quantity="precipitation", table_header="rain")
    for frame in station_grid.load(scan, task, table_data=pd.concat([table, duplicate])).values():
        assert frame.qc_flag.iloc[:2].tolist() == ["VALID", "REJECTED"]
        assert pd.isna(frame.qc_flag.iloc[2])


def test_residual_consumes_only_certified_measured_epoch():
    from ecodata.algorithms.contracts import AlgorithmContext
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.core.schemas import EcoDataBundle
    from ecodata.desktop.station_workflow_views import bind_observation_port

    clock = pd.date_range("2010-03-01", periods=2)
    attr = dict(units="K", physical_variable="air_temperature", temporal_semantics="instantaneous")
    grid = xr.Dataset(dict(temp=(("time","lat","lon"), np.full((2,2,2), 270.), attr)),
                      coords=dict(lat=[1.,2.], lon=[10.,11.], time=clock), attrs={"crs":"EPSG:4326"})
    obs = xr.Dataset(dict(temp=("record", [273., 999.], attr), qc_flag=("record", ["VALID","BAD"])),
                     coords=dict(station_id=("record", ["s1","s2"]), reported_time=("record", clock),
                                 latitude=("record", [1.,2.]), longitude=("record", [10.,11.])),
                     attrs=dict(crs="EPSG:4326", source_role="observations"))
    registry = platform_registry()
    graph = dict(nodes=[dict(id="r", algorithm="fusion.residual", parents=["source:0","source:1"],
                             parameters={"interpolation":"nearest","outside_hull":"nearest"})], output="r")
    context = AlgorithmContext((EcoDataBundle(grid), EcoDataBundle(obs)), "temp", "continuous",
                               parameters=graph["nodes"][0]["parameters"])
    with pytest.raises(ValueError, match="UTC"):
        bind_observation_port(context, graph, registry)
    obs.reported_time.attrs["verified_utc_instant"] = 1
    bound = bind_observation_port(context, graph, registry)
    assert bound.observations.value.tolist() == [273.]
    assert bound.observations.split.tolist() == ["train"]
    assert bound.sources[0].dataset.time == clock[0]
    result = registry.get("fusion.residual").run(bound)
    np.testing.assert_allclose(result.data.dataset.temp, 273.)
