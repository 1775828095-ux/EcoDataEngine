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
finally:
    sys.path.pop(0)


@pytest.mark.parametrize('year', [2014,2019,2020])
def test_preserve_other_precipitation_dates_and_check_every_input_day(tmp_path,year):
    dates = pd.date_range(f'{year}-01-01',f'{year}-12-31')
    source = tmp_path/'gauge.pcp'
    start = f'header\nline2\nline3\n{year-1} 365 9.50\n'
    end = f'{year+1} 1 5.25\n'
    source.write_bytes((start+''.join(f'{year} {d} 1.00\n' for d in dates.dayofyear)+end).encode())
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
