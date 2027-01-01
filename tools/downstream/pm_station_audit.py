"""Reproduce the strict station review from the pinned AirData panels, without rescoring."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "docs/validation/downstream/followup"
DYNAMIC = "DYNAMIC_VALIDATED"


def pm10_replay(archives, out):
    """Check both the displayed source chain and the effect of replacing IDW by the background."""
    from check_air_transfer import prepare, evaluate_arm, paired_regimes
    from ecodata.algorithms.paired_station_search import correction_coefficients
    from ecodata.desktop.result_summary import station_group_delivery
    from ecodata.desktop.station_recommendation import RATIO

    roster = pd.read_csv(ROOT / "pm10_review/stations.csv")
    original = paired_regimes.evaluate
    records, excluded = [], []
    for year in (2023, 2024, 2025, 2022, 2021, 2020, 2019, 2017, 2018, 2016):
        source, = [folder / f"daily_81102_{year}.zip" for folder in archives
                   if (folder / f"daily_81102_{year}.zip").is_file()]
        ids = []
        frames, _ = prepare(source, year=year, exclude=excluded if year >= 2019 else [],
                            identities=ids, allow_empty=True)
        if year >= 2019:
            excluded.extend(ids)
        known = roster.loc[roster.year == year].sort_values("site")
        if year >= 2017:
            assert [f.attrs["sites"][0][0] for f in frames] == list(known.aqs)
        for site, frame in enumerate(frames, 1):
            record = dict(year=year, site=site, aqs=frame.attrs["sites"][0][0])
            captured = {}

            def observe(*args, **kwargs):
                report, path = original(*args, **kwargs)
                captured.update(report)
                if path:
                    summary = station_group_delivery(report, args[1], str(path))
                    record.update(steps="|".join(summary["steps"]), family=summary["family"])
                return report, path

            def trace(held, candidate, assignments, tree, used):
                if not used:
                    return
                clock = pd.DatetimeIndex(frame.grid_time)
                bg = frame.background.to_numpy()
                ratio = correction_coefficients(frame.iloc[:60])[1]
                inputs = {"original_background": bg, "idw": frame.idw.to_numpy(), RATIO: bg * ratio}
                features = paired_regimes.observable_features(frame, clock, bg, "PM10", "ug/m3")
                replay = paired_regimes.apply_delivery_policy
                values, _ = replay(captured, features, inputs.copy(), clock)
                np.testing.assert_allclose(values[-60:], candidate, atol=1.e-10, rtol=0)
                control, _ = replay(captured, features, dict(inputs, idw=bg.copy()), clock)
                impact = np.abs(values - control) > 1.e-6
                record.update(front=int(impact[:-60].sum()), idw_used=int(impact[-60:].sum()))
                if impact[:-60].any():
                    assert record["family"] == "MULTISOURCE" and "spatial.idw" in record["steps"].split("|")
                assert captured["confirmation_metrics"]["count"] == 60
                if captured["verdict"] == DYNAMIC:
                    assert captured["three_way_verdict"] == DYNAMIC
                    assert len(captured["active_candidates_on_confirmation"]) >= 2

            with patch.object(paired_regimes, "evaluate", observe):
                _, (result,) = evaluate_arm([frame], "auto", "combined", trace=trace)
            default = result["default_rule"]
            record.update(before=result["base"]["rmse"], after=default["rmse"], severe=default["severe"],
                          accepted=bool(result["product"] and default["changed"]), verdict=result["verdict"])
            if year >= 2017:
                assert abs(record["before"] - known.loc[known.site == site, "before"].item()) < 1.e-8
            records.append(record)
    pd.DataFrame(records).to_csv(out / "checked10.csv", index=False)


def station_summary(out, *, pm25_only=False):
    """One row per station/window. The 60 future days never participate in the verdict."""
    records = []
    for panel, folder, size in (("known", "pm25main", 104), ("reserve", "pm25reserve", 22),
                                ("midyear", "pm25mid", 78)):
        sites = pd.read_csv(out / folder / "sites.csv")
        daily = pd.read_csv(out / folder / "daily.csv")
        directory = ROOT / "pm8" / panel
        prefix = "before/" if panel == "midyear" else "before_"
        original = pd.read_csv(directory / (prefix + "daily.csv"))
        cols = ["year", "site", "aqs", "day", "observed", "background", "idw", "allowance", "high"]
        pd.testing.assert_frame_equal(original[cols], daily[cols], check_exact=True)
        assert daily.aqs.nunique() == size and daily.groupby("aqs").size().eq(60).all()
        if panel == "midyear":
            sites = sites.loc[sites.included].set_index("aqs")
        else:
            before = pd.read_csv(directory / (prefix + "sites.csv"))
            assert sites.key.equals(before.key)
            np.testing.assert_allclose(sites[["review_global", "review_fixed"]],
                                       before[["review_global", "review_fixed"]], rtol=0, atol=1.e-10)
            sites = sites.set_index(["year", "site"])
        for aqs, data in daily.groupby("aqs"):
            year, site = data.year.iloc[0], data.site.iloc[0]
            row = sites.loc[aqs] if panel == "midyear" else sites.loc[(year, site)]
            accepted = bool(row["product"])
            assert data["product"].eq(accepted).all()
            np.testing.assert_allclose(data.delivered, data.candidate if accepted else data.background)
            if row.verdict == DYNAMIC and panel != "midyear":
                assert row.active >= 2 and not row.review_boundary
                assert row.review_dynamic < row.review_global and row.review_dynamic <= row.review_fixed
            background_error = data.background - data.observed
            error = data.delivered - data.observed
            severe = error.abs() - background_error.abs() > data.allowance
            assert (data.severe == ((data.candidate - data.observed).abs()
                                   - background_error.abs() > data.allowance)).all()
            routes = data.route.value_counts() if accepted else {}
            records.append(dict(
                panel=panel, year=year, site=site, aqs=f"{aqs:09d}", verdict=row.verdict,
                product=accepted, trial=bool(row.trial), changed=int(((data.delivered-data.background).abs() > 1.e-6).sum()),
                routes="|".join(f"{key}={n}" for key, n in routes.items()),
                before=np.sqrt(np.mean(background_error**2)), after=np.sqrt(np.mean(error**2)),
                severe=int(severe.sum()), candidate_high=int((data.high & data.severe).sum()),
                candidate_other=int((~data.high & data.severe).sum()),
                global_rmse=row.get("review_global"), fixed_rmse=row.get("review_fixed"),
                tree_rmse=row.get("review_dynamic"), confirmation_key=row.get("key")))
    pd.DataFrame(records).to_csv(out / "pm25.csv", index=False, lineterminator="\n")
    if pm25_only:
        return
    data = pd.read_csv(out / "checked10.csv")
    assert data.groupby(data.year >= 2019).size().to_dict() == {False: 48, True: 63}
    assert not data.duplicated(["year", "aqs"]).any()
    data["aqs"] = data.aqs.astype(str).str.zfill(9)
    data[["year", "site", "aqs", "verdict", "accepted", "before", "after", "severe", "family",
          "steps", "front", "idw_used"]].to_csv(out / "pm10.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path, help="Contains pm25main, pm25reserve and pm25mid replay folders")
    choice = cli.add_mutually_exclusive_group()
    choice.add_argument("--pm25-only", action="store_true", help="Check the PM2.5 panels without PM10 archives")
    choice.add_argument("--pm10", nargs="+", type=Path, help="Archive directories; omit to reuse checked10.csv")
    args = cli.parse_args()
    if args.pm10:
        pm10_replay(args.pm10, args.out)
    station_summary(args.out, pm25_only=args.pm25_only)
