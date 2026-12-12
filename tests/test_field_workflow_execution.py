"""Check the same recommended field edges through trial, selection and export."""
from copy import deepcopy
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop import manual_workflows, recommendations, selected_processing, service
from ecodata.desktop.field_workflows import verify
from ecodata.desktop.release_gate import selectable
from ecodata.desktop.scan import Scanner


@pytest.fixture
def task(tmp_path):
    directory = tmp_path / "inputs"
    directory.mkdir()
    times = pd.date_range("2020-01-01", periods=40)
    dataset = xr.Dataset({"rain": ("time", np.arange(40, dtype=float), {"units": "mm"})}, coords={"time": times})
    # The second file has an independent identity even with a shared field name.
    dataset.to_netcdf(directory / "first.nc")
    (dataset * 2).assign(rain=lambda d: d.rain.assign_attrs(units="mm")).to_netcdf(directory / "second.nc")
    scan, _ = Scanner().scan(directory)
    chosen = [(1, "primary")]
    brief = service.planning_summary(scan, chosen, "convert", "NetCDF")
    result = manual_workflows.extend_plan(brief, scan, chosen, variable="rain")
    assert brief["sources"][0]["source"] == "D2"
    t = result["field_workflow_tasks"][0]
    fid = t["field_workflow_protocol"]["sources"][0]["field_id"]
    assert fid.startswith("D2.")
    return scan, t, fid


def proposal(task, fid, *, unit="cm"):
    return dict(task=task["id"], recipe="field_workflow", graph=dict(nodes=[
        dict(id="first", algorithm="units.harmonize", parents=[fid], parameters={"target_unit":unit}),
        dict(id="second", algorithm="units.harmonize", parents=["first"], parameters={"target_unit":"m"})],
        output="second"))


def test_later_file_manual_request_runs_and_exports_actual_chain(task, tmp_path):
    scan, t, fid = task
    row = manual_workflows.explicit_entry(json.dumps(proposal(t, fid)), t)
    assert not selectable(row)
    verify(scan, [row])
    assert selectable(row), row["field_trials"]
    folder = tmp_path / "run"
    folder.mkdir()
    result = selected_processing.run(scan, [(t["id"], dict(route="field_workflow", workflow=row, recipes=[]))], folder)
    assert not result["failed_tasks"]
    expected = xr.open_dataset(scan["rows"][1]["ref"][0])
    with expected, xr.open_dataset(BytesIO(result["files"][0][1])) as product:
        xr.testing.assert_allclose(product.rain, expected.rain / 1000)
        assert product.rain.attrs["units"] == "m"
    report = result["original_report"][0]["report"][0]
    assert report["bindings"][0]["field_id"] == fid
    assert report["connection"]["status"] == "QUALITY_ACCEPTED"
    assert report["output_read_back"]


@pytest.mark.parametrize(("requirement", "success"), [
    ({"unit": "m", "frequency": "D"}, True), ({"unit": "cm"}, False), ({"frequency": "h"}, False)])
def test_declared_target_survives_trial_and_selection(task, requirement, success):
    scan, t, fid = task
    t["field_workflow_protocol"]["output_requirements"] = requirement
    row = manual_workflows.explicit_entry(json.dumps(proposal(t, fid)), t)
    verify(scan, [row])
    assert selectable(row) == success, row["field_trials"]


def test_selected_workflow_reports_an_unwritable_requested_format(task, tmp_path):
    scan, t, fid = task
    row = manual_workflows.explicit_entry(json.dumps(proposal(t, fid)), t)
    verify(scan, [row])
    folder = tmp_path / "incompatible_export"
    folder.mkdir()
    result = selected_processing.run(scan,[(t["id"],dict(route="field_workflow",workflow=row,recipes=[],
                                                        target_format="GeoTIFF",quantity="rain"))],folder)
    assert not result["processing_completed"]
    assert result["failed_tasks"][0]["stage"] == "target_format"
    assert result["failed_tasks"][0]["numerical_report"][0]["quality"] == "QUALITY_ACCEPTED"


def test_numerical_repair_reuses_public_aliases_and_original_nodes(task):
    scan, t, fid = task
    bad = proposal(t, fid, unit="K")
    row = manual_workflows.explicit_entry(json.dumps(bad), t)
    requests = []
    def repair(request):
        requests.append(request)
        return proposal(t, fid)
    verify(scan, [row], provider=repair)
    assert requests[0]["previous_feedback"]["reason"]
    assert requests[0]["required_graph"]["nodes"][0]["algorithm"] == "units.harmonize"
    assert [trial["status"] for trial in row["field_trials"]] == ["FAILED", "PASS"]
    assert selectable(row)


def test_repair_cannot_silently_drop_requested_step(task):
    scan, t, fid = task
    row = manual_workflows.explicit_entry(json.dumps(proposal(t, fid, unit="K")), t)
    changed = proposal(t, fid)
    del changed["graph"]["nodes"][1]
    changed["graph"]["output"] = "first"
    verify(scan, [row], provider=lambda _: changed)
    assert row["field_trials"][-1]["status"] == "REPAIR_FAILED"
    assert not selectable(row)


def test_recheck_cannot_reuse_earlier_success_for_changed_binding(task):
    scan, t, fid = task
    row = manual_workflows.explicit_entry(json.dumps(proposal(t, fid)), t)
    verify(scan, [row])
    assert selectable(row)
    row["field_bindings"][0]["variable"] = "other"
    verify(scan, [row])
    assert not selectable(row)
    assert "Field name changed" in row["description"]


def test_same_name_in_swapped_files_cannot_reuse_existing_trial(task):
    scan, t, fid = task
    row = manual_workflows.explicit_entry(json.dumps(proposal(t, fid)), t)
    verify(scan, [row])
    swapped = dict(scan, rows=list(reversed(scan["rows"])))
    verify(swapped, [row])
    assert not selectable(row)
    assert "Source member changed" in row["description"]


@pytest.mark.parametrize(("invalid_index", "phase"), [(-1, "acceptance"), (-9, "full")])
def test_frozen_failure_is_reported_without_replanning(tmp_path, invalid_index, phase):
    from ecodata.desktop.field_workflows import selected_result
    folder = tmp_path / "records"
    folder.mkdir()
    rain = np.ones(40)
    rain[invalid_index] = np.inf
    xr.Dataset({"rain": ("time", rain, {"units": "mm"})},
               coords={"time": pd.date_range("2020-01-01", periods=40)}).to_netcdf(folder / "rain.nc")
    scan, _ = Scanner().scan(folder)
    selection = [(0, "primary")]
    brief = service.planning_summary(scan, selection, "convert", "NetCDF")
    t = manual_workflows.extend_plan(brief, scan, selection)["field_workflow_tasks"][0]
    fid = t["field_workflow_protocol"]["sources"][0]["field_id"]
    row = manual_workflows.explicit_entry(json.dumps(proposal(t, fid)), t)
    verify(scan, [row])
    assert selectable(row)
    calls = []
    def repair(message):
        calls.append(message)
        return proposal(t, fid, unit="km")
    with pytest.raises(ValueError) as failure:
        selected_result(scan, row, provider=repair)
    assert not calls
    assert row["graph"]["nodes"][0]["parameters"]["target_unit"] == "cm"
    failed = failure.value.workflow_trials[-1]
    assert failed["status"] == "FAILED"
    assert failed["phase"] == phase
    assert "Inf" in failed["failure"]["reason"]
    if phase == "full":
        assert failure.value.workflow_trials[0]["phase"] == "acceptance"
        assert failure.value.workflow_trials[0]["status"] == "PASS"


def test_manual_plan_preserves_checked_alignment_scope_and_rejects_unknown_field(task):
    scan, t, fid = task
    entry = proposal(t, fid)
    changed = deepcopy(entry)
    changed["graph"]["nodes"][0]["parents"] = ["D999.F1"]
    reply = manual_workflows.decode([changed, entry], [t])
    assert len(reply["field_workflows"]) == len(reply["field_workflow_rejections"]) == 1
    gated = [(("pair", "align_time"), {"fields":[(1,"rain",fid)]})]
    brief = manual_workflows.extend_plan({"stage":"algorithm"}, scan, checked=gated)
    task = brief["field_workflow_tasks"][0]
    assert task["id"] == "pair:align_time"
    assert [s["field_id"] for s in task["field_workflow_protocol"]["sources"]] == [fid]
