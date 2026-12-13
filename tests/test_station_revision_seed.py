import pandas as pd
import pytest

from ecodata.desktop.station_recommendation import incompatible_search_seed


@pytest.mark.parametrize("changes,expected", [
    ({}, True),
    ({"allow_grouped_regime_mutation": False}, False),
    ({"search_admission": None}, False),
    ({"search_admission": {"status": "RELEASED"}}, False),
])
def test_only_exclude_unusable_graph_in_authorized_search(changes, expected):
    failures = [dict(rule="station_graph_incompatible: insufficient history")]
    report = dict(status="failed", sampled_scores=[], acceptance_sampling=dict(failures=failures))
    row = dict(allow_grouped_regime_mutation=True, search_admission=dict(status="SEARCH_ONLY"),
               station_report=report)
    row['graph'] = dict(nodes=[dict(algorithm='bias.prior_series_monthly_ratio')])
    plan = dict(times=pd.date_range('2020-01-01', periods=50).tolist(), split=dict(train_end=25))
    task = dict(station_acceptance_plans={'a':plan})
    row.update(changes)
    assert incompatible_search_seed(row, task) is expected
    long = dict(times=pd.date_range('2020-01-01', periods=800).tolist(), split=dict(train_end=400))
    assert not incompatible_search_seed(row, dict(station_acceptance_plans={'a':plan, 'b':long}))
    assert not incompatible_search_seed(row, {})
    assert report["status"] == "failed"
    report["sampled_scores"] = [dict(count=3)]
    assert not incompatible_search_seed(row, task)
    report["sampled_scores"] = []
    failures.append(dict(rule="recipe_score_below_single_source"))
    assert not incompatible_search_seed(row, task)
    report["status"] = "checked"
    failures.pop()
    assert not incompatible_search_seed(row, task)
