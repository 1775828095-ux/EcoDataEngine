"""A PM2.5 direct review must never look like a dynamic search or automatic approval."""

import re

import pytest

from ecodata.desktop.output_review import selection_summaries


def _summary(**changes):
    report = dict(
        task="paired_fusion",
        uniform_routing=dict(launch_groups=False, reason="uniform_first"),
        verdict="UNIFORM_VALIDATED",
        three_way_verdict="PRUNED_TO_GLOBAL",
        three_way_confirmation=dict(global_best={"RMSE": 2.3}, fixed_stratum={"RMSE": 2.2},
                                    dynamic_regime={"RMSE": 1.9}, sklearn_honest_tree=None),
    )
    report.update(changes)
    return selection_summaries([], [], [], result={"dynamic_regime_report": report})[0]


@pytest.mark.parametrize("status, message", [
    ("RECOMMENDED_WITHIN_OBSERVED_WINDOWS", "默认交付统一方案"),
    ("TRIAL_AVAILABLE", "统一方案仅供试用"),
    ("LOCAL_RISK_FAILED", "统一方案未获默认交付"),
    ("COMPARISON_ONLY", "统一方案仅供对照"),
])
def test_uniform_review_keeps_delivery_separate(status, message):
    row = _summary(group_delivery_status=status)
    assert row["steps"] == ["regime.uniform_review"]
    assert "未启动动态分组" in row["title"]
    reason = row["reason"]
    assert message in reason and status in reason and "UNIFORM_VALIDATED" in reason
    assert "冻结方案 RMSE=1.9" in reason and "PRUNED_TO_GLOBAL" not in reason
    assert ("默认交付统一方案" in reason) == (status == "RECOMMENDED_WITHIN_OBSERVED_WINDOWS")


def test_direct_background_and_confirmation_failure_are_distinct():
    row = _summary(verdict="PRUNED_TO_GLOBAL", uniform_routing=dict(launch_groups=False, reason="no_uniform_gain"))
    assert "保留背景" in row["reason"] and "独立复核" not in row["reason"]
    row = _summary(verdict="GROUP_AUDIT_FAILED")
    assert "未通过独立复核" in row["reason"] and "GROUP_AUDIT_FAILED" in row["reason"]
    assert "默认交付" not in row["reason"]


@pytest.mark.parametrize("routing", [None, {"launch_groups": True}])
def test_group_and_legacy_comparisons_keep_their_labels(routing):
    row = _summary(uniform_routing=routing)
    assert row["title"] == "动态条件分群 · 三方对照结论"
    assert row["steps"] == ["regime.dynamic_partition"]


def test_uniform_review_in_english():
    pytest.importorskip("PySide6")
    from ecodata.desktop.i18n import english

    row = _summary(group_delivery_status="TRIAL_AVAILABLE")
    assert "Dynamic grouping skipped" in english(row["title"])
    reason = english(row["reason"])
    assert "trial only" in reason and "Frozen plan RMSE=1.9" in reason
    assert not re.search(r"[\u3400-\u9fff]", reason)
