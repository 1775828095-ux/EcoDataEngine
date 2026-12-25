"""Calendar and control integrity without a native executable."""
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'downstream'))
try:
    from swat_arms import change_rain
    from swat_calendar import same_columns
    from swat_calendar_report import ARMS, check_pairs, link_weather, review_summary
    from swat_calendar_effects import (
        check_frozen, compare_archive, daily_diagnosis, load_table, peak_diagnosis, rainy_days,
    )
    from swat_native import digest
    from swat_results import metrics
finally:
    sys.path.pop(0)


@pytest.mark.parametrize('year', [2014,2019,2020])
def test_preserve_other_precipitation_dates_and_check_every_input_day(tmp_path,year):
    dates = pd.date_range(f'{year}-01-01',f'{year}-12-31')
    source = tmp_path/'gauge.pcp'
    start = f'header\nline2\nline3\n{year-1} 365 9.50\n'
    end = f'{year+1} 1 5.25\n'
    source.write_bytes((start+''.join(f'{year} {d} 1.00\n' for d in dates.day_of_year)+end).encode())
    data = pd.Series(2.,index=dates)
    with pytest.raises(ValueError):
        change_rain(source,data.iloc[:-1],year=year)
    change_rain(source,data,year=year)
    assert source.read_bytes().startswith(start.encode()) and source.read_bytes().endswith(end.encode())
    assert source.read_text().count('2.00') == len(dates)


def test_reuse_only_identical_arm_and_calendar(tmp_path):
    base, current = tmp_path/'old',tmp_path/'new'
    table = pd.DataFrame(dict(date=['2019-01-01','2019-01-02'], single=[1,2], fixed=[1,2],
                              uniform=[2,2], candidate=[3,4],delivered=[1,2]))
    for dest in (base,current):
        (dest/'policy').mkdir(parents=True)
        table.to_csv(dest/'policy/z.csv',index=False)
    table.loc[0,'delivered'] = 3
    table.to_csv(current/'policy/z.csv',index=False)
    assert same_columns(base,current,['z']) == {'single','fixed','uniform','candidate'}
    table.iloc[::-1].to_csv(current/'policy/z.csv',index=False)
    with pytest.raises(ValueError,match='Different primary'):
        same_columns(base,current,['z'])


def test_comparison_rechecks_original_discharge_and_dates(tmp_path):
    dates = pd.date_range("2014-01-01", "2014-12-31")
    raw = tmp_path/"discharge.csv"
    gauge = pd.DataFrame(dict(station_id="00123", date=dates, unit="m3/s", eligible=1,
                              flow_m3s=8.5, qualifier="", approval_status="Approved"))
    gauge.loc[5, ["qualifier", "eligible"]] = ["ESTIMATED", 0]
    gauge.to_csv(raw, index=False)
    table = pd.DataFrame({arm:7.5 for arm in ARMS}, index=dates)
    table["eligible"] = gauge.eligible.to_numpy()
    table["observed"] = gauge.flow_m3s.where(gauge.eligible == 1).to_numpy()
    assert len(check_pairs(table, raw, "00123", 2014)) == 364
    with pytest.raises(ValueError, match="gauge values"):
        check_pairs(table.assign(observed=table.observed + 1), raw, "00123", 2014)
    with pytest.raises(ValueError, match="eligibility"):
        check_pairs(table.assign(eligible=1), raw, "00123", 2014)
    with pytest.raises(ValueError, match="gauge"):
        check_pairs(table, raw, "456", 2014)


def test_summary_keeps_missing_and_pending_cases_out_of_comparisons():
    ledger = [dict(huc="a", status="verified", paired_days=300),
              dict(huc="b", status="pending"), dict(huc="c", status="no_verified_gauge_series")]
    frame = pd.DataFrame(dict(control=ARMS[:-1], huc="a", result="better",
                              delta_rmse=-0.1, delta_abs_peak=0.2))
    result = review_summary(2014, ledger, frame)
    assert result["verified"] == 1 and result["enrolled"] == 3
    assert result["paired_days"] == 300
    assert result["controls"]["single"]["rmse_better_but_peak_worse"] == 1
    with pytest.raises(ValueError, match="comparator"):
        review_summary(2014, ledger, pd.concat([frame,frame.iloc[:1]]))


def test_exposure_requires_same_upstream_changes_and_keeps_missing_proxy():
    table = pd.DataFrame([dict(huc="a", site="o", arm="delivered", changed_rain_days=3,
                               upstream_changes=1, changed_flow_days=0)])
    comparisons = pd.DataFrame([dict(huc="a", site="o", control="single", upstream_days=1,
                                     result="tie", delta_rmse=0, delta_abs_peak=0, delta_abs_lag=0)])
    zones = pd.DataFrame(dict(huc=["a","a"], zone=[1,2], connected=[1,0], changed_days=[1,2],
                              aux_amount_days=[0,2], proxy_n=[0,15]))
    proxy = pd.DataFrame([dict(huc="a", zone_days=0, proxy_rmse_delivered=0, proxy_rmse_single=0)])
    joined = link_weather(table, comparisons, zones, proxy)
    assert joined.upstream_aux_amount_days.iloc[0] == 0
    assert joined.delta_upstream_proxy_rmse_mm.isna().all()
    with pytest.raises(ValueError, match="Inconsistent"):
        link_weather(table, comparisons, zones.assign(connected=1), proxy)


def test_unchanged_neighbors_cannot_supply_missing_reference_for_changed_zone():
    table = pd.DataFrame([dict(huc="07130012", site="05586745", arm="delivered",
                               changed_rain_days=127, upstream_changes=43, changed_flow_days=365)])
    comparisons = pd.DataFrame([dict(huc="07130012", site="05586745", control="single",
                                     upstream_days=43, result="worse", delta_rmse=.008,
                                     delta_abs_peak=-2.95, delta_abs_lag=0)])
    zones = pd.DataFrame(dict(huc=["07130012"]*3, zone=[1,2,3], connected=[1,1,0],
                              changed_days=[43,0,84], aux_amount_days=[43,0,0],
                              proxy_n=[0,300,100]))
    proxy = pd.DataFrame([dict(huc="07130012", zone_days=300,
                               proxy_rmse_delivered=4., proxy_rmse_single=4.)])
    row = link_weather(table, comparisons, zones, proxy).iloc[0]
    assert pd.isna(row.delta_upstream_proxy_rmse_mm)
    assert row.upstream_changed_zones == row.upstream_changed_zones_missing_proxy == 1
    assert row.upstream_reference_days == 300


def test_high_flow_decomposition_keeps_peak_and_other_day_disagreement():
    days = pd.date_range("2014-01-01", periods=10)
    table = pd.DataFrame({arm:range(1,11) for arm in ARMS}, index=days)
    table["observed"] = table.single
    table["eligible"] = 1
    table.loc[days[0], "single"] = 4
    table.loc[days[-1], "delivered"] = 12
    scores = pd.DataFrame([metrics(table.observed, table[a]) for a in ARMS], index=ARMS)
    out = daily_diagnosis(table, scores)
    assert out["delivered_vs_single"] == "better" and out["delivered_vs_candidate"] == "worse"
    assert out["high_days"] == 1 and out["eligible_changed"] == 2
    assert out["delta_high_sse"] == 4 and out["delta_other_sse"] == -9
    assert out["max_loss_date"] == "2014-01-10" and out["max_gain_date"] == "2014-01-01"
    with pytest.raises(ValueError, match="peak date"):
        daily_diagnosis(table, scores.assign(peak_day="2014-01-05"))
    with pytest.raises(ValueError, match="unpaired"):
        daily_diagnosis(table.assign(eligible=0), scores)


def test_no_transfer_after_refitting_or_changing_the_gauge_network():
    first = dict(application_year=2019, reference="r", donors_km={"d":1},
                 source_sha256="source", accepted=True)
    later = dict(first, application_year=2020, refitted=False, frozen_policy_sha256="policy")
    check_frozen(first, later, "policy")
    for change in (dict(refitted=True), dict(donors_km={"d":1.5}), dict(reference="s"),
                   dict(frozen_policy_sha256="tampered"), dict(accepted=False)):
        with pytest.raises(ValueError, match="not the frozen"):
            check_frozen(first, dict(later, **change), "policy")


def test_transfer_blind_spot_when_observations_miss_only_the_changed_dates(tmp_path):
    days = pd.date_range("2020-02-28", periods=3)
    frame = pd.DataFrame({a:[1.,2.,3.] for a in ARMS}, index=days)
    frame.loc[days[1], "delivered"] = 4.
    path = tmp_path/"zone.csv"
    frame.to_csv(path,index_label="date")
    ref = pd.DataFrame({"r":[1.,float("nan"),3.]}, index=days)
    plan = dict(accepted=True, reference="r", sha256=digest(path))
    row = pd.Series(dict(accepted=1, changed_days=1, proxy_n=2,
                         **{"proxy_rmse_"+arm:0. for arm in ARMS}))
    evidence = rainy_days(path, plan, row, days, ref)
    assert evidence["changed"] == 1 and evidence["scored_changes"] == 0
    assert evidence["result"] == "no_reference" and pd.isna(evidence["delta_rmse_mm"])
    with pytest.raises(ValueError, match="calendar"):
        rainy_days(path, plan, row, days.delete(1), ref)


def test_peak_day_windows_use_calendar_days_and_allow_opposite_error_changes():
    days = pd.date_range("2014-01-01", periods=10)
    observations = pd.DataFrame(dict(observed=[3,10,7],single=[11,5,1],delivered=[3,8,12]),
                                index=days[[1,4,8]])
    rain = pd.Series(range(10), index=days)
    result = peak_diagnosis(observations, rain)
    assert result["delta_abs_peak_error_m3s"] == 1
    assert result["delta_abs_observed_day_error_m3s"] == -3
    assert result["single_lag_days"] == -3 and result["delivered_lag_days"] == 4
    assert result["delta_abs_lag_days"] == 1
    assert result["delta_rain_observed_prior3_mm"] == 6
    assert result["delta_rain_observed_day_mm"] == 4
    assert result["delta_rain_observed_next3_mm"] == 18
    assert pd.isna(result["delta_rain_single_prior3_mm"])
    assert pd.isna(result["delta_rain_delivered_next3_mm"])


def test_archived_and_replayed_outputs_are_matched_before_comparison(tmp_path):
    original = Path(__file__).resolve().parents[1]/"docs/validation/downstream/swat/calendar/2019"
    zones = load_table(original/"zone_audit.csv")
    report = compare_archive(original, zones)
    assert report.result.value_counts().to_dict() == {"better":6,"tie":23,"worse":1}
    assert report.loc[report.result.eq("worse"),"huc"].tolist() == ["07130012"]
    with pytest.raises(ValueError, match="upstream"):
        compare_archive(original, zones.assign(changed_vs_archive=0))
    receipts = load_table(original/"receipts.csv")
    receipts.loc[receipts.arm.eq("single"),"observations_sha256"] = "changed"
    receipts.to_csv(tmp_path/"receipts.csv",index=False)
    with pytest.raises(AssertionError):
        compare_archive(tmp_path, zones)
