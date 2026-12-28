"""The SWAT+ extension keeps one target per basin and reuses the USGS calendar."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/downstream"))
try:
    from swat17_extend import FOLLOW, OLD, expansion, roster, rows, select
    from swat17_diagnostic import compare_pairs, replace_links
    from swat17_pdds import bind
    from swat17_routing import geometry, closure
    from swat17_summary import BATCHES, check_days, omit_week, read, verdict
finally:
    sys.path.pop(0)


def inputs():
    prior = rows(OLD / "cases.csv") + rows(FOLLOW / "swat3/cases.csv") + rows(FOLLOW / "swat4/2019/cases.csv")
    return prior, rows(FOLLOW / "swat3/screening.csv"), rows(FOLLOW / "swat3/eligible.csv")


def test_frozen_order_and_stations():
    prior, pool, eligible = inputs()
    chosen = select(prior, pool[::-1], eligible[::-1])
    assert len(chosen) == 15 and chosen == roster()
    assert chosen[0]["huc"] == "07100007" and chosen[-1]["huc"] == "07070001"
    assert {r["huc8"] for r in prior}.isdisjoint(r["huc"] for r in chosen)
    assert len({r["station_id"] for r in prior} | {r["site"] for r in chosen}) == 50
    assert sum(int(r["eligible_days"]) for r in chosen) >= 15 * 120
    assert len(expansion()) == 20


@pytest.mark.parametrize("bad", ["date", "site", "inflow", "duplicate", "calendar", "short"])
def test_bad_enrollment_blocks_the_run(bad):
    prior, pool, eligible = inputs()
    sample = next(item for item in eligible if item["huc"] == "07100007")
    screen = next(item for item in pool if item["huc"] == sample["huc"])
    if bad == "date":
        prior[0]["year"] = "2020"
    elif bad == "site":
        screen["site"] = sample["site"] = prior[0]["station_id"]
    elif bad == "inflow":
        sample["external_recalls"] = "1"
    elif bad == "duplicate":
        eligible.append(sample)
    elif bad == "calendar":
        screen["eligible_days"] = "0"
    else:
        eligible.remove(sample)
    with pytest.raises(ValueError):
        select(prior, pool, eligible)


def case():
    row = rows(OLD / "cases.csv")[0]
    pairs = read(FOLLOW / "swat8review/daily.csv")
    scores = read(BATCHES["calendar"] / "scores.csv")
    pairs["date"] = pd.to_datetime(pairs.date)
    return (pairs[pairs.huc.eq(row["huc8"])].copy(), scores[scores.huc.eq(row["huc8"])].set_index("arm"),
            row["station_id"], int(row["eligible_days"]))


@pytest.mark.parametrize("bad", ["date", "mask", "flow", "site", "score", "duplicate"])
def test_reject_changed_evidence(bad):
    days, scores, site, n = case()
    check_days(days, scores, site, n)
    if bad == "date":
        days.loc[days.index[0], "date"] = days.date.iloc[1]
    elif bad == "mask":
        days.loc[days.eligible.eq(0), "observed"] = 0
    elif bad == "flow":
        days.loc[days.eligible.eq(1), "delivered"] += 5
    elif bad == "site":
        site = "99999999"
    elif bad == "score":
        scores.loc["delivered", "kge"] += .1
    else:
        scores = pd.concat([scores, scores.iloc[:1]])
    with pytest.raises(ValueError):
        check_days(days, scores, site, n)


def test_week_omission_is_on_calendar_days_with_gaps():
    days, _, _, _ = case()
    obs, actual, fixed = (days[name].to_numpy() for name in ("observed", "delivered", "fixed"))
    expected = []
    for i in range(359):
        take = np.isfinite(obs)
        take[i:i + 7] = False
        expected.append(np.mean((obs[take] - actual[take]) ** 2) ** .5
                        - np.mean((obs[take] - fixed[take]) ** 2) ** .5)
    result = omit_week(obs, actual, fixed)
    assert result["lowest"] == pytest.approx(min(expected))
    assert result["highest"] == pytest.approx(max(expected))
    assert result["worse_windows"] == sum(verdict(v) == "worse" for v in expected)
    assert result["worst_start"] == str(days.date.iloc[np.argmax(expected)].date())
    assert verdict(0.) == verdict(1e-10) == "tie"
    with pytest.raises(ValueError):
        omit_week(obs[1:], actual[1:], fixed[1:])


def test_comid_and_area_match_before_a_different_channel_number_is_accepted():
    example = {"UN_CHA_ID": "13454484", "HUC12": "071200021001", "DA_ha_SWAT+": "177805.5"}
    channel = "1163 m_5_1163 13454484 lcha 071200021001 5 m 477.9 177805.5".split()
    assert bind([channel], example) == "1163"
    with pytest.raises(ValueError):
        bind([channel, channel], example)
    with pytest.raises(ValueError):
        bind([channel[:-1] + ["2929.32"]], example)


def test_checked_nldi_links_need_a_continuous_geometry_and_the_gauge():
    def line(code, left, right):
        return {"properties": {"nhdplus_comid": code}, "geometry": {
            "type": "LineString", "coordinates": [[left, 4], [right, 4]]}}
    features = [line(123, 0, 1), line(456, 1, 2), line(789, 2, 3)]
    data = {"type": "FeatureCollection", "features": features}
    assert geometry(data, "123", "456", "789") == 2
    assert geometry(data, "123", "456", "987") is None
    with pytest.raises(ValueError):
        geometry(data, "123", "789", "789")
    features[1] = line(456, 1.3, 2)
    with pytest.raises(ValueError):
        geometry(data, "123", "456", "789")


def test_key_area_closure_and_link_only_override():
    first = "624 t_1_624 4638077 lcha 071401040111 1 t 122.13 122.13 122.13 lcha 4639081 1".split()
    second = "643 m_5_643 4638061 lcha 071401040111 5 m 1086.21 67946.85 67946.85 lcha 4639081 1".split()
    child = "482 m_5_482 4639081 lcha 071401040108 5 m 288.9 68357.88 68357.88 lcha 4639079 1".split()
    assert closure(child, [first, second]) == (0., True)
    assert not closure(child, [second])[1]
    raw = b"title\r\nfields\r\n  643 m_5_643 1 67946.85 37.8 -90.5 244 643 071401040111 0 0 0 1 out 11 tot 1\r\n"
    edge = dict(source="643", channel_in_key="482", diagnostic=True)
    reverse = {("out", "11"): {("sdc", "643")}}
    applied = replace_links(raw, [edge], reverse)
    assert applied.split() == raw.replace(b"out 11", b"sdc 482").split()
    assert applied.endswith(b"\r\n")
    with pytest.raises(ValueError):
        replace_links(raw, [dict(edge, diagnostic=False)], reverse)
    with pytest.raises(ValueError):
        replace_links(raw, [edge, edge], reverse)
    reverse[("sdc", "643")] = {("sdc", "482")}
    with pytest.raises(ValueError, match="cycle"):
        replace_links(raw, [edge], reverse)


def test_published_routing_counts_are_separate_from_frozen_assessment():
    coverage = rows(FOLLOW / "swat17/routing.csv")
    discrepancies = rows(FOLLOW / "swat17/edges.csv")
    assert len(coverage) == len({r["huc"] for r in coverage}) == 50
    assert sum(int(r["boundary_conflicts"]) for r in coverage) == len(discrepancies) == 11
    for entry in discrepancies:
        if entry["diagnostic"] == "True":
            assert int(entry["nldi_hops_to_gauge"]) >= 1 and entry["con_upstream"] == "False"
            assert entry["con_target"].startswith("out ")
    assert len({r["huc"] for r in discrepancies if r["diagnostic"] == "True"}) == 4



def test_diagnostic_only_changes_routing_and_reads_the_original_calendar(tmp_path):
    before, scores, site, _ = case()
    h = before.huc.iloc[0]
    after = tmp_path / "changed"
    after.mkdir()
    pairs = before.drop(columns=["site", "huc"])
    pairs.to_csv(tmp_path / "pairs.csv", index=False)
    pairs.to_csv(after / "pairs.csv", index=False)
    actual = scores.reset_index().to_dict("records")
    recheck = compare_pairs(h, site, tmp_path, after, actual)
    assert recheck.site.eq(site).all()
    assert all(row["original_vs_single"] == row["diagnostic_vs_single"] for row in actual)
    actual[0]["changed_rain_days"] += 1
    with pytest.raises(ValueError, match="precipitation"):
        compare_pairs(h, site, tmp_path, after, actual)
    pairs.loc[pairs.eligible.eq(1), "observed"] *= .98
    pairs.to_csv(after / "pairs.csv", index=False)
    with pytest.raises(ValueError, match="evaluation calendar"):
        compare_pairs(h, site, tmp_path, after, actual)
