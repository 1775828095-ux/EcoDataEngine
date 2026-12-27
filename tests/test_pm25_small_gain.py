import numpy as np
from ecodata.algorithms.pm25_local import station_gain, stable_delivery


def test_small_but_repeated_and_stable_only():
    x = np.ones(20)
    def passes(pred, margin=.01):
        return station_gain(pred, x, np.zeros(20), np.arange(20), margin, .5, {})
    assert passes(.995*x)
    assert not passes(.995*x, .02)
    assert not passes(np.r_[.92, x[1:]])
    assert not passes(np.r_[.9, .999, .999, 1.02, x[4:]])
    assert not passes(x)


def test_additional_delivery_cannot_override_a_veto():
    def run(status="TRIAL_AVAILABLE", risk="NO_OBSERVED_DEGRADATION", upper=-.01):
        phase = dict(sufficient=True, aggregate_gain=True, roundoff_only_tolerance=1e-12,
                     uncertainty=dict(leave_one_unit_out_range=[-.1, upper]),
                     local_risk=dict(status=risk))
        gate = dict(status=status, selection=phase, confirmation=phase,
                    recommended=False, candidate_trial_available=True)
        stable_delivery(gate, np.ones(30), np.full(30, .95), np.zeros(30), np.arange(30), .2)
        return gate["recommended"]
    assert run()
    assert not run(status="LOCAL_RISK_FAILED")
    assert not run(risk="LIMIT_EXCEEDED")
    assert not run(risk="UNASSESSED_TOLERANCE")
    assert not run(upper=0)
