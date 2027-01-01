"""Particulate gains, risk reviews and trial exports retain the original gates."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.pm25_local import PREFIX, station_gain
from ecodata.desktop import paired_regimes


def test_station_gain_keeps_strict_margin_and_block_support():
    baseline = np.full(20, 100.)

    def passes(pred, margin=.01):
        return station_gain(pred, baseline, np.zeros(20), np.arange(20), margin, .5, {})

    assert passes(np.full(20, 98.9))
    assert not passes(np.full(20, 99.))
    assert not passes(np.full(20, 99.5))
    assert not passes(np.full(20, 98.9), .02)
    assert not passes(np.r_[np.full(9, 80.), np.full(11, 101.)])
    assert not passes(baseline)


@pytest.mark.parametrize("status", ["TRIAL_AVAILABLE", "LOCAL_RISK_FAILED"])
def test_paired_station_cannot_promote_trial_or_overrule_veto(tmp_path, monkeypatch, status):
    times = pd.date_range("2020-01-01", periods=90)
    bg = 10. + np.arange(90) % 7
    observed = bg + 1. + np.arange(90) % 2
    frame = pd.DataFrame(dict(station="A", grid_time=times, background=bg, observed=observed))
    for name, values in (("application_input", bg), ("candidate", bg + .1)):
        xr.Dataset({"PM25": ("time", values[30:], {"units": "ug/m3"})},
                   coords={"time": times[30:]}).to_netcdf(tmp_path / (name + ".nc"), engine="h5netcdf")
    station = dict(station="A", paired_protocol=dict(train_times=times[:30], test_times=times[-30:]),
                   candidate_product=tmp_path / "candidate.nc", candidate_frozen_before_confirmation=True,
                   best=dict(key="idw", quality=dict(status="PASS")))
    request = dict(variable="PM25", unit="ug/m3", nonnegative=True, temporal_semantics="mean")
    # Stable gains used to promote an explicit trial at the station export step.
    phase = dict(sufficient=True, aggregate_gain=True, roundoff_only_tolerance=1e-12,
                 uncertainty=dict(leave_one_unit_out_range=[-.1, -.01]),
                 local_risk=dict(status="NO_OBSERVED_DEGRADATION"))
    trial = status == "TRIAL_AVAILABLE"
    monkeypatch.setattr(paired_regimes, "review", lambda *a, **k: dict(
        status=status, recommended=False, candidate_trial_available=trial, selection=phase, confirmation=phase))
    monkeypatch.setattr(paired_regimes, "recommend_regime_plan", lambda *a, **k: dict(
        verdict="UNIFORM_VALIDATED", confirmed_severe_blocks=0,
        frozen_tree=dict(node_id="root", candidate_id=PREFIX + "idw")))

    report, product = paired_regimes.evaluate(frame, station, request, tmp_path, api_key=None)
    assert "pm25_state" in report and report["group_delivery_status"] == status
    assert not report["delivery_review"]["recommended"]
    assert product is None and not (tmp_path / "regime_product.nc").exists()
    assert (tmp_path / "regime_trial.nc").exists() == trial
    if trial:
        with xr.open_dataset(tmp_path / report["trial_artifact"]) as ds:
            assert ds.attrs["delivery_status"] == "TRIAL_ONLY"
            assert (ds.PM25.values > bg[30:]).all()
