"""A pruned, verified root must still face the same sealed and delivery reviews."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop import paired_regimes
from ecodata.desktop.result_summary import station_group_delivery


def replay(path, *, bad=False, incumbent=False, gain=.75, selection=None):
    t = pd.date_range("2020-01-01", periods=240)
    observed = 12. + np.arange(len(t)) % 8
    bg = observed + 4.
    pred = bg - gain*4.
    if bad:
        observed[-60:] = bg[-60:]
    frame = pd.DataFrame(dict(station="A", grid_time=t, background=bg, observed=observed))
    for name, values in (("application_input", bg), ("candidate", pred)):
        xr.Dataset({"PM25": ("time", values[60:], {"units": "ug/m3"})},
                   coords={"time": t[60:]}).to_netcdf(path/(name+".nc"), engine="h5netcdf")
    station = dict(station="A", paired_protocol=dict(train_times=t[:60], test_times=t[-60:]),
                   candidate_product=path/"candidate.nc", candidate_frozen_before_confirmation=True,
                   best=dict(key="idw", quality=dict(status="PASS")),
                   product=str(path/"candidate.nc" if incumbent else path/"application_input.nc"),
                   delivery_status="ACCEPTED" if incumbent else "BASELINE_RETAINED",
                   post_mutation_acceptance={"recommended":incumbent})
    if selection is not None:
        station.update(evaluation_protocol="blocked_confirmation_v1",
                       recommendation_review=dict(selection=selection, recommended=incumbent))
    req = dict(variable="PM25", unit="ug/m3", nonnegative=True, temporal_semantics="mean")
    report, product = paired_regimes.evaluate(frame, station, req, path, api_key=None)
    return report, product, station, pred[60:]


def test_uniform_root_reaches_unchanged_reviews_and_writes_selected_values(tmp_path):
    report, product, station, pred = replay(tmp_path)
    assert report["freeze_review"]["selected"] == "idw"
    assert report["verdict"] == "UNIFORM_VALIDATED"
    assert report["delivery_review"]["recommended"] and product
    assert report["confirmation_metrics"]["count"] == 60
    summary = station_group_delivery(report, station, "station.nc")
    assert summary["kind"] == "uniform" and summary["counts"] == {"idw":180}
    with xr.open_dataset(product) as ds:
        np.testing.assert_array_equal(ds.PM25, pred)
    other = tmp_path/"other"
    other.mkdir()
    rejected, path, _, _ = replay(other, bad=True)
    assert rejected["frozen_tree"] == report["frozen_tree"]
    assert rejected["frozen_uniform_candidate"] == "idw"
    assert rejected["verdict"] in {"GROUP_AUDIT_FAILED","UNIFORM_NOT_IMPROVED"}
    assert path is None


@pytest.mark.parametrize("args", [{"incumbent": True}, {"gain":.001}])
def test_uniform_root_cannot_displace_approved_product_or_skip_minimum_gain(tmp_path, args):
    report, path, _, _ = replay(tmp_path, **args)
    assert report["verdict"] == "PRUNED_TO_GLOBAL"
    assert path is None and "delivery_review" not in report

@pytest.mark.parametrize("approved", [False, True])
def test_failed_primary_confirmation_does_not_unlock_a_second_default(tmp_path, approved):
    selection = dict(aggregate_gain=True, sufficient=True, stable_gain=True,
                     local_risk={"status": "NO_OBSERVED_DEGRADATION"})
    report, path, _, _ = replay(tmp_path, incumbent=approved, selection=selection)
    assert report["confirmation_route"] == "incumbent"
    assert path is None and report["group_delivery_status"] == "COMPARISON_ONLY"
    assert "delivery_review" not in report
    assert not (tmp_path / "regime_product.nc").exists()


def test_failed_primary_development_leaves_the_reserve_for_group_review(tmp_path):
    selection = dict(aggregate_gain=False, sufficient=True, stable_gain=False,
                     local_risk={"status": "NO_OBSERVED_DEGRADATION"})
    report, path, _, _ = replay(tmp_path, selection=selection)
    assert report["confirmation_route"] == "group"
    assert path and report["delivery_review"]["recommended"]
    assert report["confirmation_metrics"]["count"] == 60
