"""Native execution may not consume another task's formal inputs, or vice versa."""
import pytest

from ecodata.algorithms.native_cubic_intervals import A, B
from ecodata.algorithms.platform_search import platform_registry
from ecodata.desktop import field_workflows, workflow_sampling as sampling
from test_workflow_sampling import fixture


def native(row, source="source:0", target="D4.F1"):
    # These tests exercise the split boundary, not the cubic implementation.
    return dict(task="other", field_workflow=True, scope=row["scope"], field_bindings=row["field_bindings"],
                resource_bindings={"target_grid": target}, graph=dict(nodes=[
                    dict(id="a", algorithm=A, parents=[source], parameters={}),
                    dict(id="b", algorithm=B, parents=["a"], parameters={"target_time_frequency":"2h"}),
                ], output="b"))


@pytest.mark.parametrize("source,resource", [
    ("source:0", "D4.F1"), ("source:3", "D2.F1"), ("source:3", "D3.F1"),
])
def test_other_task_reserves_input_resource_and_reference(tmp_path, source, resource):
    scan, row = fixture(tmp_path)
    registry = platform_registry()
    formal = sampling.prepare(scan, row, registry).lock
    scan["_workflow_sample_locks"] = {(row["task"], row["scope"]["variable"]): formal}
    with pytest.raises(sampling.SamplePlanError, match="其他任务"):
        sampling.prepare(scan, native(row, source, resource), registry)
    # Unrelated fields can still be checked on the same scan.
    assert sampling.prepare(scan, native(row, "source:3"), registry).lock is None


def test_failed_native_attempt_cannot_be_reused_as_unseen_confirmation(tmp_path, monkeypatch):
    scan, row = fixture(tmp_path)
    trial = native(row)
    calls = []
    def stop(*args, **kwargs):
        calls.append(True)
        raise ValueError("failed after reading original clock")
    monkeypatch.setattr(field_workflows, "execute", stop)
    field_workflows.verify(scan, [trial])
    assert calls and not trial["field_trial_passed"]
    registry = platform_registry()
    # Repeating an unscored development trial does not create a validation claim.
    assert sampling.prepare(scan, trial, registry).lock is None
    with pytest.raises(sampling.SamplePlanError, match="整段试跑"):
        sampling.prepare(scan, row, registry)
