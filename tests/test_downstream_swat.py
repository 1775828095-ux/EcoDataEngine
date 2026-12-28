"""Small deterministic checks for the downstream comparison contract."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "downstream"))
try:
    import swat_arms as arms
    import swat_diagnostics as diagnostics
    import swat_comparison as comparison
    import swat_native as native
    import swat_policy as policy
    import swat_impact as impact
    import swat_weather as weather
    import swat_results as results
finally:
    sys.path.pop(0)


def test_frozen_region_and_gauge_coverage_must_not_cross():
    assert weather.region_for("07020002") == "mn"
    assert weather.region_for("07110005") == "mo"
    assert not set(weather.MISSOURI).intersection(weather.MINNESOTA)
    with pytest.raises(ValueError):
        weather.region_for("unknown")


def test_sparse_zones_cannot_swallow_invalid_precipitation(tmp_path):
    dates = policy.DATES
    source = tmp_path/"zone.pcp"
    source.write_text("zone\nheader\n5 0 39 -92 100\n" +
                      "".join(f"{d.year} {d.timetuple().tm_yday} 1.25\n" for d in dates))
    loc = pd.DataFrame(dict(latitude=[39.,39.,39.], longitude=[-92.01,-92.1,-92.2]))
    with pytest.raises(policy.InsufficientSupport, match="fewer_than_3") as exc:
        policy.local_inputs(source, pd.DataFrame(), loc)
    table, info = policy.keep_unsupported(source, tmp_path/"policy", exc.value)
    assert table.index.equals(results.YEAR_DAYS)
    assert (table == 1.25).all().all() and not info["accepted"] and not info["trial"]
    assert info["reference"] is None and info["verdict"] == "UNSUPPORTED"
    loc.latitude = 49.
    with pytest.raises(policy.InsufficientSupport, match="no_reference"):
        policy.local_inputs(source, pd.DataFrame(), loc)
    source.write_text(source.read_text().replace("1.25", "-1.25", 1))
    with pytest.raises(ValueError, match="precipitation incomplete"):
        policy.local_inputs(source, pd.DataFrame(), loc)


def test_impact_distinguishes_actual_donor_and_other_changes():
    rows = pd.DataFrame(dict(zone=["a","b"], accepted=[1,1], connected=[1,0],
                             changed_days=[5,8], aux_amount_days=[0,8], verdict=["OK","OK"]))
    out = impact.exposure(rows, 3)
    assert out["written"] == 13 and out["upstream"] == 5 and out["upstream_auxiliary"] == 0
    assert out["exposure"] == "upstream_without_direct_amount"
    rows.loc[0, "aux_amount_days"] = 3
    assert impact.exposure(rows, 3)["exposure"] == "upstream_auxiliary_amount"
    rows.connected = 0
    assert impact.exposure(rows, 0)["exposure"] == "outside_gauge_network"
    with pytest.raises(ValueError, match="routing"):
        impact.exposure(rows, 1)
    rows.loc[0, "accepted"] = 0
    with pytest.raises(ValueError, match="review"):
        impact.exposure(rows, 0)


def test_missing_month_is_not_a_tie_and_changes_use_only_scored_days():
    days = results.YEAR_DAYS
    frame = pd.DataFrame({arm: 3. for arm in arms.ARMS}, index=days)
    frame["eligible"] = (days.month == 2).astype(int)
    frame["observed"] = np.where(frame.eligible.eq(1), 2., np.nan)
    frame["delivered"] = 2.
    out = impact.monthly(frame)
    assert (out.comparison == "no_observations").sum() == 11
    assert out.eligible_flow_changes.sum() == 28
    assert out.loc[0, "eligible"] == 0 and np.isnan(out.loc[0, "rmse_single"])
    assert out.loc[1, "comparison"] == "better" and out.loc[1, "rmse_delivered"] == 0
    frame.loc[days[0], "observed"] = 9.
    with pytest.raises(ValueError, match="eligible"):
        impact.monthly(frame)


def test_comparison_requires_unique_months_and_consistent_paired_sums(tmp_path, monkeypatch):
    monkeypatch.setitem(comparison.COHORTS, "sample", {"001": ("002", 4, 2)})
    months = pd.DataFrame({"huc":"001","site":"002","month":range(1,13),
                           "eligible":1,"sse_change":-3.})
    arms_table = pd.DataFrame({"huc":"001","site":"002","arm":arms.ARMS,"n":12,"rmse":[2.,1.,1.,.5,1.]})
    exposure = pd.DataFrame([dict(huc="001",site="002",eligible=12)])
    for name, table in [("metrics",arms_table), ("months",months), ("exposure",exposure)]:
        table.to_csv(tmp_path/(name+".csv"),index=False)
    rows, delta = comparison.collect({"sample":tmp_path})
    assert rows.eligible.sum() == rows.annual_eligible.iloc[0] == 12
    assert len(rows) == 12 and set(delta.outcome) == {"better", "tie", "worse"}
    assert list(delta.site.unique()) == ["002"]
    arms_table.loc[0, "n"] = 11
    arms_table.to_csv(tmp_path/"metrics.csv", index=False)
    with pytest.raises(ValueError, match="Different observations"):
        comparison.collect({"sample":tmp_path})
    arms_table.loc[0, "n"] = 12
    arms_table.to_csv(tmp_path/"metrics.csv", index=False)
    months.loc[0, "sse_change"] = 0
    months.to_csv(tmp_path/"months.csv",index=False)
    with pytest.raises(AssertionError):
        comparison.collect({"sample":tmp_path})
    months.loc[0, "month"] = 2
    months.to_csv(tmp_path/"months.csv",index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        comparison.collect({"sample":tmp_path})


def test_upstream_proxy_weights_zone_days_and_keeps_unsupported_zones_unscored():
    frame = pd.DataFrame(dict(huc=["A"]*4 + ["B"], connected=[1,1,0,1,1], proxy_n=[1,3,200,0,0]))
    for arm in arms.ARMS:
        frame["proxy_rmse_" + arm] = [2., 4., 8., np.nan, np.nan]
    table = diagnostics.upstream_proxy(frame).set_index("huc")
    assert table.loc["A", "linked"] == 3 and table.loc["A", "with_reference"] == 2
    assert table.loc["A", "zone_days"] == 4
    assert table.loc["A", "proxy_rmse_single"] == pytest.approx(np.sqrt(13))
    assert np.isnan(table.loc["B", "proxy_rmse_delivered"])
    frame.loc[0, "proxy_rmse_delivered"] = np.nan
    with pytest.raises(ValueError, match="proxy metric"):
        diagnostics.upstream_proxy(frame)


def test_scores_have_signed_peak_and_volume_and_true_dates():
    days = pd.to_datetime(["2019-01-01", "2019-01-03", "2019-01-04"])
    y = pd.Series([3., 1., 2.], index=days)
    record = results.metrics(y,y)
    assert record["nse"] == pytest.approx(1.)
    assert record["kge"] == pytest.approx(1.)
    assert record["pbias"] == 0 == record["rmse"]
    r = results.metrics(y, pd.Series([2., 6., 4.], index=days))
    assert r["peak_lag_days"] == 2 and r["peak_error_m3s"] == 3
    assert r["pbias"] == pytest.approx(100.)
    with pytest.raises(ValueError, match="index"):
        results.metrics(y, y[::-1])
    with pytest.raises(ValueError, match="Invalid"):
        results.metrics(y, y*0)


def test_native_replay_does_not_consume_archived_outputs(tmp_path, monkeypatch):
    z = tmp_path / "07110006.zip"
    with ZipFile(z, "w") as f:
        for name in ("success.fin", "SWIFT/retained.out", "stale.out", "07110006_swat.exe",
                     "files_out.out", "basin_wb_yr.txt", "retained.out"):
            f.writestr(name, name)
        f.writestr("recall.rec", "title\nheader\n1 in_upstream 1 retained.out\n")
    from hashlib import sha256
    monkeypatch.setattr(native,"ENGINE",sha256(b"07110006_swat.exe").hexdigest())
    target = tmp_path/"clean"
    native.prepare(z,target)
    assert (target/"retained.out").read_text() == "retained.out"
    assert not any((target/n).exists() for n in
                   ("success.fin","files_out.out","basin_wb_yr.txt","stale.out","SWIFT/retained.out"))
    with pytest.raises(FileExistsError):
        native.prepare(z,target)


def test_archive_cannot_escape_fresh_directory(tmp_path):
    z = tmp_path/"07110006.zip"
    with ZipFile(z,"w") as f:
        f.writestr("../external","must not be extracted")
    with pytest.raises(ValueError, match="archive path"):
        native.prepare(z,tmp_path/"clean")
    assert not (tmp_path/"external").exists()


def test_precipitation_edits_preserve_warmup_and_unrelated_years(tmp_path):
    p = tmp_path/"071100060204.pcp"
    body = [f"2019\t{j}\t 0.00" for j in range(1,366)]
    p.write_bytes(("\r\n".join(["name","columns","meta","2018 365 1.50",*body,"2020 1 3.00"])).encode())
    series = pd.Series(0.,index=results.YEAR_DAYS)
    series.iloc[71] = 2.431
    initial = p.read_bytes().splitlines(keepends=True)
    arms.change_rain(p,series)
    final = p.read_bytes().splitlines(keepends=True)
    assert [i for i,(a,b) in enumerate(zip(initial,final,strict=True)) if a != b] == [75]
    assert final[75].endswith(b"2.43\r\n")
    with pytest.raises(ValueError):
        arms.change_rain(p,series.iloc[1:])
    with pytest.raises(ValueError):
        arms.change_rain(p,-series)


def test_excludes_flow_year_from_review_and_nearby_duplicate_donors(tmp_path):
    dates = policy.DATES
    stations = pd.DataFrame(dict(latitude=[39,39,39,39,39],longitude=[-92,-92.001,-92.05,-92.1,-92.2]),
                            index=list("abcde"))
    panel = pd.DataFrame(np.tile([40.,40.,2.,4.,8.],(len(dates),1)),index=dates,columns=stations.index)
    panel.iloc[-1,2:] = np.nan
    p = tmp_path/"zone.pcp"
    p.write_text("zone\nheader\n5 0 39 -92 100\n" + "".join(f"{d.year} {d.timetuple().tm_yday} 1\n" for d in dates))
    table, usable, meta = policy.local_inputs(p,panel,stations)
    assert meta["reference"] == "a" and list(meta["donors_km"]) == list("cde")
    assert table[table.grid_time.dt.year.eq(2019)].observed.isna().all()
    assert not usable[-1] and table.idw.iloc[-1] == 1
    assert 2 < table.idw.iloc[0] < 4
    table.loc[len(table)-1,"observed"] = 10.
    with pytest.raises(ValueError,match="Evaluation labels"):
        policy.route(table,usable,tmp_path/"invalid")


def test_upstream_support_uses_direction_and_excludes_zero_fraction(tmp_path):
    for n in ("outlet.con","chandeg.con","reservoir.con"):
        (tmp_path/n).write_text("title\nheader\n")
    with (tmp_path/"chandeg.con").open("a") as f:
        for idx, frac, downstream in ((1,1,2),(2,1,3),(3,1,4),(5,0,2)):
            f.write(f"{idx} chan 1 0 0 0 0 1 area{idx} 0 0 0 1 sdc {downstream} tot {frac}\n")
    assert results.upstream(tmp_path,2) == {"area1","area2"}


def test_reuse_cannot_mask_a_different_run(tmp_path):
    attrs = dict(success=True, huc="07110005", inputs={"input":"a"}, exit=0,
                 time_sim=["0","2016","0","2019","0"], arm="single")
    (tmp_path/"single.json").write_text(json.dumps(attrs))
    (tmp_path/"delivered.json").write_text(json.dumps(dict(attrs,inputs={"input":"b"},
                                                            arm="delivered",reused="single")))
    with pytest.raises(ValueError,match="matched solve"):
        results.read_run(tmp_path,"07110005","delivered")


def test_volume_to_rate_and_unit_verification(tmp_path,monkeypatch):
    calendar = pd.date_range("2019-01-01","2019-01-31")
    monkeypatch.setattr(results,"RUN_DAYS",calendar)
    p = tmp_path/"comid_25.out"
    p.write_text("jday mon day yr name type flo\n" +
                 "".join(f"{i} 1 {i} 2019 chandeg reach 172800\n" for i in range(1,32)))
    out = tmp_path/"channel_sd_mon.txt"
    header = "jday mon day yr unit gis name      flo_out\n"
    out.write_text("Rev 2024.61.0\n" + header + " "*header.index("flo_out")+"m^3/s\n" +
                   "31 1 31 2019 3 0 reach 2.00\n")
    np.testing.assert_equal(results.flow(tmp_path,25,3,"reach").to_numpy(), np.full(31,2.))
    out.write_text(out.read_text().replace("m^3/s","m^3"))
    with pytest.raises(ValueError,match="rate units"):
        results.flow(tmp_path,25,3,"reach")
