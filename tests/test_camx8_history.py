import numpy as np
import pandas as pd
import pytest
from tools.downstream import camx8_history as h


def test_prior_only_and_minimum_evidence():
    start = pd.Timestamp("2019-05-15T06:00:00Z")
    times = pd.date_range(end=start-pd.Timedelta(days=1), periods=15, freq="D")
    values = pd.DataFrame(dict(site="A", code="480000001", role="development",
        window="TX19-0515", start_utc=times, end_utc=times+h.a.HOUR, o3_ppb=12.,
        modeled=15., longitude=-97., latitude=31.))
    assert h.freeze(values)["median"].tolist() == [-3.]
    assert h.freeze(values.iloc[1:]).empty
    assert h.freeze(pd.concat([values, values.assign(role="review", o3_ppb=200.)]))["median"].tolist() == [-3.]
    with pytest.raises(ValueError):
        h.freeze(values.assign(end_utc=start+h.a.HOUR))
    with pytest.raises(ValueError):
        h.freeze(pd.concat([values, values]))
    with pytest.raises(ValueError):
        h.freeze(values.assign(code=next(iter(h.a.targets()))))


def test_prior_support_requires_three_unique_neighbors():
    points = pd.DataFrame(dict(site=list("ABC"), median=[2., 2., 2.],
                               longitude=[-97., -97.1, -97.2], latitude=31.))
    value, ids = h.weighted_residual(points, "X", -96.9, 31.)
    assert value == pytest.approx(2.) and ids == "A|B|C"
    assert h.weighted_residual(points.iloc[:2], "X", -96.9, 31.) == (0., "")
    assert h.weighted_residual(points, "X", -110., 31.) == (0., "")
    with pytest.raises(ValueError):
        h.weighted_residual(points, "A", -96.9, 31.)


def test_archived_cohort_and_replay_are_identical():
    folder = h.BASE / "camx8"
    coverage = pd.read_csv(folder / "coverage.csv")
    frozen = pd.read_csv(folder / "frozen.csv")
    assert coverage.groupby("role").accepted.sum().to_dict() == {"development": 58323, "review": 19971}
    assert set(frozen.site) <= set(coverage[coverage.role.eq("development")].site)
    assert frozen["count"].between(15, 30).all()
    replay = h.apply(frozen)
    assert len(replay) == 288 and replay.donors.ne("").sum() == 240
    assert set(replay.site).isdisjoint(frozen.site)
    assert (replay.loc[replay.donors.eq(""), "correction_ppb"] == 0).all()
    reported = pd.read_csv(folder / "applied.csv", keep_default_na=False)
    np.testing.assert_allclose(replay.proposed_ppb, reported.proposed_ppb, rtol=0, atol=2e-9)
    summary = pd.read_csv(folder / "scores.csv", dtype={"window": str})
    pd.testing.assert_frame_equal(h.summary(replay), summary, atol=2e-9, rtol=0)
