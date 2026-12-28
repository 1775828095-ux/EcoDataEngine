"""Regression checks for common-hour ozone scoring and prior-window isolation."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools.downstream import camx_window as window


def cohort():
    df = pd.DataFrame({"site": ["a"] * 11, "hour_utc": window.HOURS,
                       "observed_ppb": [0., 2., 2.] + [1.] * 8})
    for name in window.ARMS:
        df[name + "_ppb"] = df.observed_ppb + 1
    df["trial_ppb"] = df.observed_ppb
    df.loc[3, "trial_ppb"] = 4.
    return df


def test_peaks_are_earliest_and_lag_is_signed():
    metrics, peaks, hourly = window.summarize(cohort().iloc[::-1])
    assert len(hourly) == 55
    assert metrics.iloc[0].bias_ppb == 1
    assert metrics.iloc[0].station_hours == 11
    row = peaks.set_index("arm").loc["trial"]
    assert row.observed_hour == 3 and row.lag_hours == 2
    assert row.peak_error_ppb == 2
    assert metrics.set_index("arm").loc["trial", "rmse_ppb"] == pytest.approx(3 / np.sqrt(11))


def test_intervals_default_and_finite_check():
    df = cohort()
    for bad in (df.iloc[:-1], pd.concat([df, df.iloc[:1]]), df.assign(hour_utc=df.hour_utc - 1),
                df.assign(default_ppb=8.), df.assign(fixed_ppb=np.nan)):
        with pytest.raises(ValueError):
            window.summarize(bad)


def test_complete_sites_only_and_no_wrong_datum():
    r, c = next((r, c) for r in range(2, 8) for c in range(2, 8) if window.aqs.role(r, c) == "evaluation")
    sites = pd.DataFrame(dict(site=["01-001-0001", "01-001-0002"], row_0=r, col_0=c,
                              latitude=36., longitude=-80., datum="NAD83"))
    rows = [{"State Code": "01", "County Code": "001", "Site Num": site, "Parameter Code": "44201",
             "POC": "1", "Qualifier": "", "Method Type": "FEM", "Datum": "NAD83",
             "Units of Measure": "Parts per million", "Latitude": "36", "Longitude": "-80",
             "Date GMT": "2016-06-10", "Time GMT": f"{h:02d}:00", "Sample Measurement": "0.043"}
            for site in ("0001", "0002") for h in window.HOURS]
    rows[-1]["Datum"] = "WGS84"
    pairs, coverage = window.eligible(pd.DataFrame(rows), sites)
    assert coverage.eligible_hours.tolist() == [11, 10]
    assert len(pairs) == 11 and pairs.observed_ppb.eq(43).all()


def test_window_arm_guard(tmp_path):
    with pytest.raises(ValueError, match="unexpected arm"):
        window.native.solve(tmp_path, tmp_path / "continuous", "continuous", extended=True)


def test_archived_window():
    folder = Path(__file__).resolve().parents[1] / "docs/validation/downstream/followup/window"
    pairs = pd.read_csv(folder / "pairs.csv", dtype={"state":str})
    coverage = pd.read_csv(folder / "coverage.csv", dtype={"state":str})
    assert len(coverage) == 237 and coverage.site.is_unique
    assert coverage.eligible_hours.value_counts().to_dict() == {11:162, 10:66, 9:8, 3:1}
    assert set(coverage.loc[coverage.eligible_hours.eq(11), "site"]) == set(pairs.site)
    for name, df in zip(("metrics", "peaks", "hourly"), window.summarize(pairs)):
        pd.testing.assert_frame_equal(pd.read_csv(folder / (name + ".csv")), df, atol=1e-10, rtol=1e-10)
    if os.environ.get("CAMX_WINDOW_DATA"):
        fields, sites, _ = window.validated_fields(*(Path(os.environ[key]) for key in
            ("CAMX_PUBLIC_DATA", "CAMX_WINDOW_DATA", "CAMX_RESTART_DATA")))
        actual, checked = window.read_pairs(Path(os.environ["CAMX_PUBLIC_DATA"])/"checks/hourly_44201_2016.zip", sites)
        pd.testing.assert_frame_equal(coverage, checked, check_dtype=False)
        pd.testing.assert_frame_equal(pairs[actual.columns], actual, check_dtype=False)
        for name in window.ARMS:
            np.testing.assert_allclose(pairs[name + "_ppb"],
                                       fields[name][pairs.hour_utc - 2, pairs.row_0, pairs.col_0], atol=1e-10)
