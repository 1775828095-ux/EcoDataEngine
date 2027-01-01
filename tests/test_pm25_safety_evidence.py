"""Published PM2.5 station-day evidence remains aligned with the original two controls."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/validation/downstream/followup/pm_local_safety"


def load(name):
    return pd.read_csv(DATA / name, dtype={"aqs": str})


def test_comparison_uses_whole_window_scale_and_rejects_false_zero(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools/downstream"))
    from pm25_compare_local import check_days

    frame = pd.DataFrame(dict(aqs="010000001", day=np.arange(60), high=False, train_p90=3.,
                              observed=1., background=2., candidate=2., delivered=2., product=False,
                              allowance=.2, severe=False))
    frame.loc[0, "candidate"] = 2.3
    with pytest.raises(AssertionError):
        check_days(frame)
    frame.loc[0, "severe"] = True
    check_days(frame)
    frame.loc[0, "allowance"] = .25
    with pytest.raises(AssertionError):
        check_days(frame)


def test_published_station_day_panels_reproduce_reported_risk_and_product_totals():
    pairs = load("paired.csv")
    assert not pairs.duplicated(["panel", "aqs"]).any()
    assert pairs.aqs.nunique() == 126
    for row in load("comparison.csv").itertuples():
        sites = pairs[pairs.panel == row.panel]
        prefix = "old_" if row.version == "before" else "new_"
        assert len(sites) == row.stations and row.days == 60 * len(sites)
        assert sites[prefix + "high"].sum() == row.candidate_high
        assert sites[prefix + "other"].sum() == row.candidate_other
        assert sites[prefix + "product"].sum() == row.products
        for source, target in [("rmse", "candidate"), ("delivered", "delivered")]:
            assert np.sqrt(np.mean(sites[prefix + source]**2)) == pytest.approx(getattr(row, target), rel=1e-7)
    prior = pd.read_csv(DATA.parent / "pm_specialists/pm25.csv", dtype={"aqs": str})
    current = load("pm25.csv")
    keys = ["panel", "aqs", "year", "site", "before", "global_rmse", "fixed_rmse", "confirmation_key"]
    pd.testing.assert_frame_equal(current[keys], prior[keys], check_exact=True)
    known = current[current.panel == "known"]
    products = known[known["product"]]
    files = load("exports.csv")
    assert set(products.aqs) == set(files.loc[files.artifact == "regime_product.nc", "aqs"])
    assert set(known.loc[known.trial, "aqs"]) == set(files.loc[files.artifact == "regime_trial.nc", "aqs"])
    assert (products.verdict == "DYNAMIC_VALIDATED").sum() == 4
    for (site, version), routes in load("two_sites.csv").groupby(["aqs", "version"]):
        assert routes.n.sum() == 60
        data = current if version == "after" else prior
        record = data[(data.panel == "known") & (data.aqs == site)].iloc[0]
        np.testing.assert_allclose(routes.extra_squared_error.sum(),
                                   60*(record.tree_rmse**2 - record.global_rmse**2), rtol=1e-7)


def test_interleaved_windows_account_for_all_days_and_separate_actual_delivery():
    folder = DATA.parent / "pm_cut_check"
    summary = pd.read_csv(folder / "comparison.csv")
    pairs = pd.read_csv(folder / "paired.csv", dtype={"aqs": str})
    sensitivity = pd.read_csv(folder / "sensitivity.csv")
    assert not pairs.duplicated(["panel", "aqs"]).any()
    assert len(pairs) == 340 and pairs.aqs.nunique() == 126
    for _, windows in pairs.groupby("aqs"):
        ordered = windows.sort_values("first")
        assert all(a < b for a, b in zip(ordered["last"], ordered["first"].iloc[1:]))
    final = summary.query('version == "after"').reset_index(drop=True)
    repeated = sensitivity.query('version == "final"').reset_index(drop=True)
    pd.testing.assert_frame_equal(final.drop(columns="version"), repeated.drop(columns="version"))
    assert final.days.sum() == 20400
    assert final.delivery_other.sum() == final.delivery_high.sum() == 0
    for row in final.itertuples():
        panel = pairs[pairs.panel == row.panel]
        assert len(panel) == row.stations
        assert panel.new_other.sum() == row.candidate_other and panel.new_high.sum() == row.candidate_high
        assert panel.new_product.sum() == row.products
        assert np.sqrt(np.mean(panel.new_delivered**2)) == pytest.approx(row.delivered, rel=1e-7)
    retained = pd.read_csv(folder / "withheld.csv", dtype={"aqs": str})
    assert len(retained) == final.candidate_other.sum() == 3
    assert (retained.excess > retained.allowance).all() and not retained.high.any()
    assert not retained["product"].any()
    np.testing.assert_array_equal(retained.delivered, retained.background)
