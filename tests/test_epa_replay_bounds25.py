"""Exercise the verified AirData replay and the independent 60-day application."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms import paired_station_search
from ecodata.algorithms.registered_graph import graph_signature
from ecodata.desktop import paired_regimes
from ecodata.desktop.group_graph_trials import unary
from test_pm25_day_support import fixture
from tools.downstream.epa_day_support import add_bounds

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path[:0] = [str(TOOLS), str(TOOLS / "downstream")]
from pm25_network17 import one


def test_local_day_bounds_do_not_fill_gaps_or_relabel_utc(tmp_path):
    frame, sites = fixture(tmp_path)
    frame = frame.drop(index=[2, 3, 99])
    bounded = add_bounds(frame, sites)
    assert bounded.attrs["epa_gmt_offset_hours"] == -5
    assert bounded.interval_start.equals(frame.grid_time)
    assert bounded.interval_end.equals(frame.grid_time + pd.Timedelta(days=1))
    assert "interval_start" not in frame and "epa_gmt_offset_hours" not in frame.attrs
    bounded.attrs["epa_gmt_offset_hours"] = -6
    with pytest.raises(ValueError, match="GMT offset"):
        add_bounds(bounded, sites)


@pytest.mark.parametrize("field", ["station", "grid_time", "interval_end", "temporal_semantics"])
def test_single_conflicting_future_row_blocks_verification(tmp_path, field):
    frame, sites = fixture(tmp_path)
    frame = add_bounds(frame, sites)
    i = frame.index[-17]
    frame.at[i, field] = {"station": "B", "grid_time": frame.grid_time.iloc[-17] + pd.Timedelta(hours=1),
                          "interval_end": frame.grid_time.iloc[-17], "temporal_semantics": "instantaneous"}[field]
    with pytest.raises(ValueError):
        one(frame, 2018, 1, "auto", "combined", site_table=sites)


def test_replay_preserves_graph_support_across_seal_and_future(tmp_path, monkeypatch):
    monkeypatch.setenv("ECODATA_PM25_STUDY_POLICY", "stable")
    monkeypatch.setenv("ECODATA_DS_MAX_CALLS", "0")
    frame, sites = fixture(tmp_path)
    frame["observed"] = frame.background * 1.03
    frame["disagreement"] = .25
    graph = unary("bias.prior_series_affine")
    key = graph_signature(graph)
    seen, reports = [], []
    predict, evaluate = paired_station_search.predict_partition, paired_regimes.evaluate

    def track(graph, train, query, *args, **kwargs):
        assert "observed" not in query
        assert train.grid_time.equals(frame.grid_time.iloc[:60])
        assert train.interval_end.max() <= query.interval_start.min()
        earlier = query.grid_time.max() < frame.grid_time.iloc[-60]
        expected = frame.grid_time.iloc[60:-60] if earlier else frame.grid_time.iloc[-60:]
        np.testing.assert_array_equal(query.grid_time, expected)
        if graph_signature(graph) == key:
            seen.append("earlier" if earlier else "future")
        return predict(graph, train, query, *args, **kwargs)

    def capture(front, station, request, directory, **kwargs):
        assert front.grid_time.equals(frame.grid_time.iloc[:-60])
        verified = station["paired_protocol"].get("intervals_verified")
        for path in ("idw.nc", "application_input.nc"):
            with xr.open_dataset(directory / path) as source:
                assert ("time_bounds" in source) == bool(verified)
                if verified:
                    assert source.attrs["gmt_offset_hours"] == -5
                    np.testing.assert_array_equal(source.time_bounds, front[["interval_start", "interval_end"]])
        if verified:
            request["recommended_graphs"] = [dict(graph=graph)]
        report, product = evaluate(front, station, request, directory, **kwargs)
        reports.append(report)
        return report, product

    monkeypatch.setattr(paired_station_search, "predict_partition", track)
    monkeypatch.setattr(paired_regimes, "evaluate", capture)
    result, _, days = one(frame, 2018, 1, "auto", "combined", site_table=sites)
    assert not result["interval_blocked"] and len(days) == 60
    assert len(reports) == 2  # The second evaluation perturbs confirmation labels.
    for report in reports:
        support = report["graph_support"][key]
        assert support["fit_background_rows"] == support["training_pairs"] == 60
        assert support["application_rows"] == len(frame) - 120
    assert seen.count("future") == 2 and seen.count("earlier") >= 4

    changed = frame.copy()
    changed.loc[changed.index[-60:], ["background", "idw", "observed"]] += 100.
    later, _, _ = one(changed, 2018, 1, "auto", "combined", site_table=sites)
    assert later["key"] == result["key"]
    assert later["review_dynamic"] == result["review_dynamic"]
    assert later["review_uniform"] == result["review_uniform"]
    assert reports[2]["frozen_tree"] == reports[0]["frozen_tree"]
    seen.clear()
    legacy, _, _ = one(frame, 2018, 1, "auto", "combined")
    assert legacy["interval_blocked"] and not seen


def test_graph_trace_counts_sources_through_nested_recipes_not_local_ids():
    from pm25_replay8 import catalogue_trace, group_trace
    graph = unary("bias.prior_series_affine")
    key = graph_signature(graph)
    protected = "pm25.robust/" + key
    blend = "pm25_graph_blend_0_0"
    report = dict(
        active_candidates_on_confirmation=[protected, blend, "original_background"],
        candidate_graphs={key: graph}, graph_support={key: {"routes": [{"graph": graph}]}},
        group_optimization=dict(
            recipes={blend: dict(operation="spatial.blend", parents=["original_background", protected], weight=.25)},
            groups=[dict(reason="local_gain_verified", selected=blend, graph_trials=[
                dict(status="SCORED", leaf_review=dict(reason="eligible"))])],
            repair_comparison={}),
        initial_partition={"feature": "background"}, frozen_tree={"candidate_id": blend},
        three_way_verdict="KEEP_GLOBAL_DEFAULT", verdict="KEEP_GLOBAL_DEFAULT", freeze_review={})
    assert group_trace(2024, 1, 123, report)["confirmed_methods"] == "bias.prior_series_affine"
    info = catalogue_trace(report)
    assert info["local_graphs"] == info["confirmed_graphs"] == info["eligible"] == 1
    assert info["delivered_graphs"] == 0
    report["deployed_candidate_counts"] = {blend: 12, "original_background": 48}
    assert catalogue_trace(report)["delivered_graphs"] == 1


def test_only_noncoincident_complete_days_allow_legacy_review(tmp_path, monkeypatch):
    import check_pm25_release22 as release

    frame, sites = fixture(tmp_path)
    row = dict(year="2018", index="1", category="pm25main", key="case")
    sites.loc["010010002", "GMT Offset"] = "-6"

    def claimed_product(*a, **kwargs):
        assert kwargs["site_table"] is None
        return {"product": True}, None, None

    monkeypatch.setattr(release, "one", claimed_product)
    with pytest.raises(ValueError, match="Unverified daily support"):
        release.evaluate(row, frame, site_table=sites)
    sites.loc["010010002", "Datum"] = "NAD27"
    with pytest.raises(ValueError, match="wrong datum"):
        release.evaluate(row, frame, site_table=sites)


def test_catalogue_summary_rejects_changed_holdouts_and_double_counts():
    from summarize_pm25_catalogue import join, summarize

    old = dict(key="one", panel="pm25main", year="2016", aqs="010010001", cohort28="1",
               route="local_degradation", product="0", sse="60", wins="0", high="0", ordinary="0",
               severe="0", three_way="KEEP_GLOBAL_DEFAULT", verdict="KEEP_GLOBAL_DEFAULT",
               background_sse="60", confirm="sealed", output="original")
    new = dict(old, product="True", verified_day="True", trial="False", verdict="DYNAMIC_VALIDATED",
               sse="15", output="changed", graph_attempts="8", trial_groups="1", scored="6", eligible="1",
               local_graphs="1", confirmed_graphs="1", delivered_graphs="1", retained_groups="0")
    for key in ("route", "cohort28", "year", "aqs", "panel"):
        new.pop(key)
    result = summarize(list(join([old], [new.copy()])))
    assert result["before_dynamic"] == 0 and result["dynamic"] == result["changed"] == 1
    assert result["rmse"] == .5 and result["days"] == 60
    with pytest.raises(ValueError, match="Duplicate"):
        list(join([old], [new.copy(), new.copy()]))
    with pytest.raises(ValueError, match="Different evaluation data"):
        list(join([old], [dict(new, confirm="other")]))
    with pytest.raises(ValueError, match="Missing daily"):
        list(join([old], [dict(new, verified_day="False")]))
