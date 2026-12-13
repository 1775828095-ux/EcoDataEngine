"""Regression coverage through the desktop field workflow, with actual NetCDF products."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.platform_search import platform_registry
from ecodata.desktop import field_workflows as workflow, workflow_sampling as sampling
from ecodata.desktop.scan import inventory


def fixture(folder, days=45):
    clock = pd.date_range("2024-01-01", periods=days)
    roots = []
    for name, data, metadata in (
        ("input", np.r_[-4., np.nan, np.full(days-2, 1.)], {"source_id":"native"}),
        ("support", np.full(days, .7), {"source_id":"support"}),
        ("reference", np.ones(days), {"source_id":"recorded", "source_role":"validation_reference"}),
        ("short", np.ones(days-12) * .7, {"source_id":"short"}),
    ):
        values = data[:, None, None]
        ds = xr.Dataset(dict(precipitation=(("time", "lat", "lon"),values)),
                        coords=dict(time=clock[:len(data)],lat=[11.6],lon=[37.36]),
                        attrs=dict(crs="EPSG:4326",**metadata))
        ds.time.attrs["standard_name"] = "time"
        ds.precipitation.attrs.update(units="cm/day" if name in {"support", "short"} else "mm/day",physical_variable="precipitation_amount",
            physical_definition="daily site precipitation estimate",spatial_semantics="point",
            temporal_semantics="accumulation",data_kind="continuous")
        path = folder/f"{name}.nc"
        ds.to_netcdf(path)
        roots.append(dict(format="NetCDF", ref=(str(path), None, None, None), bytes=path.stat().st_size,
                          fields=[dict(name="precipitation",unit=ds.precipitation.attrs["units"])], metadata=metadata))
    scan = dict(path=folder, rows=roots, signature=tuple(inventory(folder)))
    rows = [dict(id=f"source:{i}",field_id=f"D{i+1}.F1",variable="precipitation") for i in range(4)]
    rows[2].update(protected=True,role="validation_reference")
    row = dict(task="temperature-and-precipitation",field_workflow=True,scope=dict(variable="precipitation"),
               field_bindings=rows,acceptance_reference="D3.F1",output_requirements={"unit":"mm/day"},
               graph=dict(nodes=[
                   dict(id="convert",algorithm="units.harmonize",parents=["source:0"],parameters={"target_unit":"cm/day"}),
                   dict(id="fill",algorithm="fusion.series_missing_fallback",parents=["convert","source:1"],parameters={"primary_index":0}),
                   dict(id="unit",algorithm="units.harmonize",parents=["fill"],parameters={"target_unit":"mm/day"}),
               ],output="unit"))
    return scan,row


def test_trace_reverse_splits_deterministically_and_runs_real_graph(tmp_path, monkeypatch):
    scan,row = fixture(tmp_path)
    plan = sampling.prepare(scan,row,platform_registry())
    assert [item["id"] for item in plan.requirements["backward"]] == ["unit","fill","convert"]
    assert plan.requirements["backward"][0]["raw_inputs"] == ("source:0","source:1")
    assert len(plan.lock.days) == 9
    assert plan.windows[0].stop < plan.lock.window.start
    real = sampling.read_window
    calls = []
    def checked(*args,**kwargs):
        if kwargs.get("reference"):
            calls.append("reference-values")
        return real(*args,**kwargs)
    monkeypatch.setattr(sampling,"read_window",checked)
    workflow.verify(scan,[row])
    assert row["field_trial_passed"], row["field_trials"]
    assert not calls
    trial = row["field_trials"][-1]
    assert [node["id"] for node in trial["public_executed_graph"]["nodes"]] == ["convert","fill","unit"]
    assert trial["bindings"][0]["scope"] == "development"
    result = workflow.selected_result(scan,row,provider=lambda _: pytest.fail("No model call during acceptance"))
    report = result["original_report"][0]["formal_acceptance"]
    assert calls == ["reference-values"]
    assert report["lock"]["id"] == plan.lock.signature
    assert report["score"]["status"] == "scored" and report["score"]["rmse"] == pytest.approx(0)
    assert report["score"]["pairs"] == 9
    with xr.open_dataset(BytesIO(result["files"][0][1])) as output:
        np.testing.assert_allclose(output.precipitation.values[:2].ravel(),[-4,7])


def test_leaking_reference_and_changing_locked_sample_are_rejected(tmp_path):
    scan,row = fixture(tmp_path)
    plan = sampling.prepare(scan,row,platform_registry())
    no_reference = deepcopy(row)
    assert sampling.prepare(scan,no_reference,platform_registry()).lock.days == plan.lock.days
    leaked = deepcopy(row)
    leaked["graph"]["nodes"][1]["parents"][1] = "source:2"
    with pytest.raises(sampling.SamplePlanError,match="受保护"):
        sampling.prepare(scan,leaked,platform_registry())
    changed = deepcopy(row)
    changed["graph"]["nodes"][1]["parents"][1] = "source:3"
    # Before the first run a changed graph may set a different common reservation.
    new_plan = sampling.prepare(scan,changed,platform_registry())
    assert new_plan.lock.days != plan.lock.days
    with pytest.raises(sampling.SamplePlanError,match="没有换样"):
        sampling.prepare(scan,changed,platform_registry(),locked=plan.lock)


def test_known_sample_shortage_expands_development_only(tmp_path,monkeypatch):
    scan,row = fixture(tmp_path)
    execute = workflow.execute
    attempts = []
    def checked(*args,**kwargs):
        if kwargs.get("window"):
            attempts.append(kwargs["window"])
        if len(attempts) == 1:
            raise ValueError("Insufficient training samples")
        return execute(*args,**kwargs)
    monkeypatch.setattr(workflow,"execute",checked)
    workflow.verify(scan,[row])
    assert row["field_trial_passed"], row["field_trials"]
    lock = scan["_workflow_sample_locks"][(row["task"],row["scope"]["variable"])]
    assert len(attempts) == 2 and attempts[0].stop < attempts[1].stop <= lock.window.start


def test_minimum_acceptance_is_not_rows_or_a_success_claim(tmp_path):
    scan,row = fixture(tmp_path, days=14)
    scan["workflow_min_acceptance_days"] = 15
    workflow.verify(scan,[row])
    assert not row["field_trial_passed"]
    assert "需要至少 15 天" in row["description"]
    assert not scan["_workflow_sample_locks"]


def test_replays_ape_path_without_replanning_formal_run(tmp_path):
    scan,row = fixture(tmp_path)
    # Let APE insert the harmonizer needed by the first input edge of the fusion.
    row["graph"]["nodes"].pop(0)
    row["graph"]["nodes"][0]["parents"][0] = "source:0"
    workflow.verify(scan,[row])
    assert row["field_trial_passed"], row["field_trials"]
    frozen = row["_workflow_frozen"]["graph"]
    assert len(frozen["nodes"]) > len(row["graph"]["nodes"])
    result = workflow.selected_result(scan,row)
    formal = result["original_report"][0]["formal_acceptance"]
    assert formal["graph"] == frozen and formal["score"]["status"] == "scored"


def test_window_excludes_intervals_that_touch_both_partitions():
    window = sampling.Window("2024-01-03","2024-01-05")
    labels = np.asarray(["2024-01-03","2024-01-04"],dtype="datetime64[D]")
    bounds = np.asarray([["2024-01-02","2024-01-03"],["2024-01-03","2024-01-04"]],dtype="datetime64[D]")
    np.testing.assert_array_equal(window.indices(labels,bounds),[1])


def test_new_candidate_cannot_reuse_an_already_scored_batch(tmp_path):
    scan,row = fixture(tmp_path)
    workflow.verify(scan,[row])
    assert row["field_trial_passed"]
    workflow.selected_result(scan,row)
    changed = deepcopy(row)
    changed["graph"]["nodes"].append(dict(id="again",algorithm="units.harmonize",
                                          parents=["unit"],parameters={"target_unit":"mm/day"}))
    changed["graph"]["output"] = "again"
    workflow.verify(scan,[changed])
    assert not changed["field_trial_passed"]
    assert "新候选需要独立验收批次" in changed["description"]


def test_reference_need_not_exist_in_the_development_period(tmp_path):
    scan,row = fixture(tmp_path)
    path = scan["rows"][2]["ref"][0]
    with xr.open_dataset(path) as dataset:
        late = dataset.isel(time=slice(-9,None)).load()
    late.to_netcdf(path,mode="w")
    scan["rows"][2]["bytes"] = Path(path).stat().st_size
    scan["signature"] = tuple(inventory(tmp_path))
    workflow.verify(scan,[row])
    assert row["field_trial_passed"], row["field_trials"]
    formal = workflow.selected_result(scan,row)["original_report"][0]["formal_acceptance"]
    assert formal["score"]["pairs"] == 9
