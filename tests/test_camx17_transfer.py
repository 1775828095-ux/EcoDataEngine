import numpy as np
import pandas as pd
import pytest

from tools.downstream import camx8_history as h, camx17_transfer as tr


REPORT = h.BASE / "air17"


@pytest.mark.parametrize("fault", ["unknown", "stale", "short", "missing", "off_hour", "negative"])
def test_history_rejects_ineligible_records_before_median(fault):
    start = pd.Timestamp("2019-05-15T06:00:00Z")
    times = pd.date_range(end=start - pd.Timedelta(days=1), periods=15, freq="D")
    frame = pd.DataFrame(dict(site="TX-027-1045", code="480271045", role="development",
                              window="TX19-0515", start_utc=times, end_utc=times+h.a.HOUR,
                              o3_ppb=20., modeled=12., longitude=-97.43, latitude=31.12))
    if fault == "unknown":
        frame["window"] = "TX19-0516"
    elif fault == "stale":
        frame.loc[0, ["start_utc", "end_utc"]] -= pd.Timedelta(days=16)
    elif fault == "short":
        frame.loc[0, "end_utc"] -= pd.Timedelta(minutes=20)
    elif fault == "missing":
        frame.loc[0, "end_utc"] = pd.NaT
    elif fault == "off_hour":
        frame.loc[0, ["start_utc", "end_utc"]] += pd.Timedelta(minutes=5)
    else:
        frame.loc[0, "modeled"] = -999.
    with pytest.raises(ValueError, match="historic sample"):
        h.freeze(frame)


def test_unseen_intervals_and_coverage():
    times = [t for _, days in tr.periods() for t in days]
    assert len(set(times)) == 58
    assert all(t.hour == 6 and t > h.a.ref.STARTS[t.strftime("%Y%m")] for t in times)
    coverage = pd.read_csv(REPORT / "coverage.csv")
    days = pd.read_csv(REPORT / "days.csv", dtype={"window": str})
    tr.verify_coverage(coverage, days)
    with pytest.raises(ValueError, match="incomplete"):
        tr.verify_coverage(coverage.iloc[1:], days)
    with pytest.raises(ValueError, match="disagree"):
        tr.verify_coverage(coverage, days[days.model.ne(tr.CMAQ)])
    with pytest.raises(ValueError, match="Mismatched"):
        tr.summarize(days[days.model.ne(tr.ADJUSTED)])
    pd.testing.assert_frame_equal(tr.summarize(days), pd.read_csv(REPORT / "scores.csv"),
                                  rtol=0, atol=2e-9)
    pd.testing.assert_frame_equal(tr.site_report(days), pd.read_csv(REPORT / "sites.csv"),
                                  rtol=0, atol=2e-9)


def test_transfer_reproduces_archive_by_utc_hour_without_using_target_observations():
    rules = tr.freeze().sort_values(["month", "site", "utc_hour"]).reset_index(drop=True)
    saved = pd.read_csv(REPORT / "frozen.csv", dtype={"month": str}, keep_default_na=False)
    pd.testing.assert_frame_equal(rules, saved, rtol=0, atol=1e-10)
    data = pd.read_csv(REPORT / "paired.csv", parse_dates=["utc"])
    assert len(data) == (303 + 329 - 286) * 24
    assert not data.duplicated(["site", "utc"]).any()
    assert data.groupby("site")[["longitude", "latitude"]].nunique().eq(1).all().all()
    local = data.utc - 6 * h.a.HOUR
    raw = data.assign(month=local.dt.strftime("%Y%m"), utc_hour=data.utc.dt.hour)
    camx = raw[raw[tr.CAMX].notna()].merge(rules, on=["month", "site", "utc_hour"], validate="m:1")
    assert len(camx) == 7272 and camx.donors.ne("").sum() == 5544
    expected = np.maximum(0., camx[tr.CAMX] + camx.correction_ppb)
    np.testing.assert_allclose(camx[tr.ADJUSTED], expected, atol=2e-9, rtol=0)
    retained = camx[camx.donors.eq("")]
    np.testing.assert_array_equal(retained[tr.CAMX], retained[tr.ADJUSTED])


def test_daily_scores_match_paired_endpoints_including_first_peak():
    pairs = pd.read_csv(REPORT / "paired.csv", parse_dates=["utc"])
    days = pd.read_csv(REPORT / "days.csv").set_index(["date", "site", "model"])
    checked = 0
    for (date, site), group in pairs.groupby([(pairs.utc - 6 * h.a.HOUR).dt.strftime("%Y-%m-%d"), "site"]):
        assert len(group) == 24 and group.utc.iloc[0].hour == 6
        assert group.utc.diff().iloc[1:].eq(h.a.HOUR).all()
        for method in (tr.CAMX, tr.ADJUSTED, tr.CMAQ):
            if group[method].isna().all():
                assert (date, site, method) not in days.index
                continue
            values = tr.day_score(group.observed_ppb.to_numpy(), group[method].to_numpy())
            actual = days.loc[(date, site, method), list(values)].to_numpy(dtype=float)
            np.testing.assert_allclose(actual, list(values.values()), atol=3e-9, rtol=0)
            checked += 1
    assert checked == len(days)
    first = np.zeros(24)
    first[[2, 8]] = 5
    assert tr.day_score(first, np.roll(first, 1))["peak_time_ae"] == 1
    with pytest.raises(ValueError, match="Incomplete"):
        tr.day_score(first[:23], first[:23])
