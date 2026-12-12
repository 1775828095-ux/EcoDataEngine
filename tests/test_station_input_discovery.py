import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop import catalog_decision, discovery
from ecodata.desktop.scan import Scanner


def inspect_pair(directory, observation_columns):
    grid = xr.Dataset(
        {"air_temperature": (("time", "lat", "lon"), np.ones((2, 2, 2)),
                             {"units": "K", "standard_name": "air_temperature"})},
        coords={"time": pd.date_range("2018-07-01", periods=2, freq="h"),
                "lat": [40.0, 41.0], "lon": [-76.0, -75.0]},
    )
    grid.to_netcdf(directory / "grid.nc")
    pd.DataFrame({"station": ["A"], "time": ["2018-07-01 01:00"],
                  "lat": [40.0], "lon": [-76.0], **observation_columns}).to_csv(
        directory / "station.csv", index=False)
    scan, _ = Scanner().scan(directory)
    summary, _ = discovery.discover(scan, "cmaq", task_goal="evaluate_gain")
    original, detail = catalog_decision.local_fields(scan, summary)
    return scan, summary, original, detail


def test_single_verified_binding_can_enter_normal_fusion_check(tmp_path):
    scan, summary, original, detail = inspect_pair(tmp_path, {"air_temperature (degC)": [12.]})
    candidates, approved, dialogue = catalog_decision.materialize(
        scan, summary, original, detail, [(set(original), {})])
    assert len(candidates) == 1
    assert approved["candidates"][0]["match_basis"] == "verified_station_grid_fields"
    cid, = candidates
    _, gated = discovery.check(scan, candidates, dialogue[cid], approved, sampled_workflow=True)
    assert gated[cid, "fusion"]["route"] == "station_grid"
    resolved = approved["candidates"][0]["fields"]
    _, _, explicit = catalog_decision.materialize(scan, summary, original, detail, [
        (set(original), {"decisions": [{"fields": resolved, "action": "reject"}]})])
    assert [row["action"] for row in explicit[cid]["decisions"]] == ["reject"]
    separate_batches = [({fid}, {}) for fid in original]
    assert not catalog_decision.materialize(scan, summary, original, detail, separate_batches)[0]


@pytest.mark.parametrize("observations", [
    {"unknown_quantity": [12.]},
    {"air_temperature (degC)": [12.], "air_temperature (K)": [285.15]},
])
def test_unresolved_or_ambiguous_station_is_not_dropped_or_guessed(tmp_path, observations):
    scan, summary, original, detail = inspect_pair(tmp_path, observations)
    assert not scan["native_model_probes"]["cmaq"]["component_candidate"]
    assert not catalog_decision.materialize(scan, summary, original, detail, [(set(original), {})])[0]


def test_unresolved_inputs_keep_the_file_and_reason_in_the_ui():
    from ecodata.desktop.issues import inspection_checks

    scan = {"rows": [{"name": "station.csv", "asos_pending": "观测时区冲突"}],
            "file_agent_audit": {"dependency_completion": [
                {"ok": False, "target": "case/grid.nc", "error": "文件不存在"}],
                "result": {"unknowns": [{"path": "station.csv", "evidence": "时间基准待确认"}]}}}
    items = inspection_checks(scan, "cmaq", {})
    assert {(row["target"], row["problem"]) for row in items} == {
        ("station.csv", "观测时区冲突"), ("case/grid.nc", "文件不存在"), ("station.csv", "时间基准待确认")}
