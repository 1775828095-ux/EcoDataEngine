"""PM2.5 routing is a discovery decision, never a second acceptance test."""
import numpy as np
import pandas as pd

from ecodata.algorithms.dynamic_regime_selection import resolve_scale_budget
from ecodata.algorithms.pm25_routing import uniform_first


def _route(predictions):
    days = np.arange(90)
    background = np.full(len(days), 10.)
    features = pd.DataFrame({"pollutant_level": days % 3})
    return uniform_first(features, {"source": background, **predictions}, np.full(len(days), 12.),
                         days, "source", resolve_scale_budget(len(days), days), .01, .5, .20)


def test_no_improvement_or_uniform_harm_alone_cannot_trigger_partition():
    route = _route({"worse": np.full(90, 9.), "tie": np.full(90, 10.)})
    assert not route["launch_groups"] and route["reason"] == "no_uniform_gain"
    assert route["candidate"] == "source"


def test_lower_ranked_alternative_cannot_hide_local_risk_of_uniform_winner():
    risky = np.where(np.arange(90) % 3 == 2, 9.9, 12.)
    route = _route({"risky": risky, "safe": np.full(90, 10.5)})
    assert route["best"] == "risky" and route["launch_groups"]
    assert route["risk"]["candidate"] == "risky"
    assert _route({"risky": risky})["launch_groups"]


def test_broad_failure_without_gain_on_the_complement_stays_on_source():
    values = np.where(np.arange(90) % 3 == 2, 12., 9.)
    assert not _route({"mixed": values})["launch_groups"]


def test_local_loss_even_when_uniform_aggregate_loses_to_source():
    values = np.where(np.arange(90) % 3 == 2, 8., 11.)
    route = _route({"mixed": values})
    assert route["launch_groups"] and route["reason"] == "local_degradation"
    assert route["risk"]["axis"] == "pollutant_level"
    assert route["risk"]["candidate"] == "mixed"


def test_repeated_moderate_loss_in_the_middle_band():
    values = np.where(np.arange(90) % 3 == 1, 9.9, 11.)
    route = _route({"mixed": values})
    assert route["launch_groups"] and route["risk"]["band"] == "middle"
    assert route["risk"]["severe_blocks"] == 0


def test_small_gain_and_quiet_ties_have_no_license_to_split():
    route = _route({"weak": np.full(90, 10.001)})
    assert not route["launch_groups"] and route["candidate"] == "source"
