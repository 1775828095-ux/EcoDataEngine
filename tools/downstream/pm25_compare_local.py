"""Compare the same locked PM2.5 station-days before and after a local change."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pm25_days7 import FACTS


def read(path, name):
    return pd.read_csv(path / name, dtype={"aqs": str})


def metrics(data, field):
    err = data[field] - data.observed
    return np.sqrt(np.mean(err**2))


def check_days(data):
    if data.duplicated(["aqs", "day"]).any() or not data.groupby("aqs").size().eq(60).all():
        raise ValueError("Expected exactly 60 distinct dates per station")
    error = (data.background - data.observed).abs()
    scale = np.sqrt(error.pow(2).groupby(data.aqs).transform("mean"))
    np.testing.assert_allclose(data.allowance, .20 * np.maximum(error, scale))
    np.testing.assert_array_equal(data.high, data.observed >= data.train_p90)
    np.testing.assert_array_equal(data.severe, (data.candidate - data.observed).abs() - error > data.allowance)
    np.testing.assert_allclose(data.delivered, np.where(data["product"], data.candidate, data.background),
                               rtol=0, atol=1e-10)


def compare(before, after, label):
    prior, current = [read(p, "daily.csv") for p in (before, after)]
    a, b = [read(p, "sites.csv") for p in (before, after)]
    pd.testing.assert_frame_equal(prior[FACTS], current[FACTS], check_exact=True)
    if "included" in a:
        fields = ["panel", "year", "site", "aqs", "included", "detail", "days",
                  "last_fit", "confirm", "first_test", "last_test"]
        pd.testing.assert_frame_equal(a[fields], b[fields], check_exact=True)
        if len(b) != 126 or set(b.loc[b.included, "aqs"]) != set(current.aqs):
            raise ValueError("Missing or unexpected members of the fixed roster")
    else:
        fields = ["year", "site", "key", "review_global", "review_fixed", "base_rmse", "idw_rmse"]
        pd.testing.assert_frame_equal(a[fields], b[fields], check_exact=True)
        pd.testing.assert_frame_equal(read(before, "roster.csv"), read(after, "roster.csv"), check_exact=True)
    for table, sites in ((prior, a), (current, b)):
        check_days(table)
        if "included" in sites:
            sites = sites[sites.included]
        products = sites.set_index(["year", "site"] if "panel" not in sites else ["panel", "year", "site"])["product"]
        if not products.index.is_unique or len(sites) != table.aqs.nunique():
            raise ValueError("Unexpected station decisions")
        decisions = table.set_index(products.index.names)["product"]
        np.testing.assert_array_equal(decisions, products.reindex(decisions.index))
    summary, details = [], []
    for version, data in (("before", prior), ("after", current)):
        err = (data.delivered-data.observed).abs() - (data.background-data.observed).abs()
        nonhigh = data[~data.high]
        summary.append(dict(panel=label, version=version, stations=data.aqs.nunique(),
                            days=len(data), high_days=int(data.high.sum()),
                            background=metrics(data, "background"), candidate=metrics(data, "candidate"),
                            delivered=metrics(data, "delivered"),
                            candidate_high=int((data.severe & data.high).sum()),
                            candidate_other=int((data.severe & ~data.high).sum()),
                            delivery_high=int(((err > data.allowance) & data.high).sum()),
                            delivery_other=int(((err > data.allowance) & ~data.high).sum()),
                            ordinary_rmse=metrics(nonhigh, "delivered") if len(nonhigh) else None,
                            ordinary_worse=int(((err > 1.e-6) & ~data.high).sum()),
                            products=data.loc[data["product"], "aqs"].nunique(),
                            changed=int(((data.delivered-data.background).abs() > 1e-6).sum())))
    for site, new in current.groupby("aqs"):
        old = prior[prior.aqs == site]
        details.append(dict(panel=label, aqs=site, first=new.day.min(), last=new.day.max(),
                            old_rmse=metrics(old, "candidate"), new_rmse=metrics(new, "candidate"),
                            old_high=int((old.high & old.severe).sum()), new_high=int((new.high & new.severe).sum()),
                            old_other=int((~old.high & old.severe).sum()), new_other=int((~new.high & new.severe).sum()),
                            old_product=bool(old["product"].all()), new_product=bool(new["product"].all()),
                            old_delivered=metrics(old, "delivered"), new_delivered=metrics(new, "delivered")))
    return summary, details


def attribution(before, after, dest):
    """Optional diagnostics from --trace-local and the three --omit runs."""
    main = after / "pm25main"
    prior = before / "pm25main"
    if (main / "confirmation_routes.csv").is_file() and (prior / "confirmation_routes.csv").is_file():
        parts = []
        for label, folder in (("before", prior), ("after", main)):
            routes = read(folder, "confirmation_routes.csv")
            if routes.aqs.nunique() != 104 or not routes.groupby("aqs").n.sum().eq(60).all():
                raise ValueError("Incomplete confirmation trace")
            parts.append(routes[routes.aqs.isin(["120110033", "410390059"])].assign(version=label))
        pd.concat(parts).to_csv(dest / "two_sites.csv", index=False, float_format="%.10g", lineterminator="\n")
    components = ("pool", "anchors", "quiet")
    if not any((after / f"omit_{name}").exists() for name in components):
        return
    arms = {"before": prior}
    for name in components:
        folder = after / f"omit_{name}"
        if (folder / "omitted.txt").read_text(encoding="utf8").strip() != name:
            raise ValueError("Incorrect ablation label")
        arms[f"no_{name}"] = folder
    arms["full"] = main
    rows = []
    for label, folder in arms.items():
        scores, _ = compare(prior, folder, label)
        row = scores[1]
        row.pop("version")
        targets = read(folder, "roster.csv").query('role == "target"')[["year", "site", "aqs"]]
        sites = read(folder, "sites.csv").merge(targets, on=["year", "site"], validate="1:1")
        row["dynamic_products"] = int((sites["product"] & sites.verdict.eq("DYNAMIC_VALIDATED")).sum())
        for site in ("120110033", "410390059"):
            record = sites[sites.aqs == site].iloc[0]
            row["confirm_" + site] = record.review_dynamic
            row["product_" + site] = record["product"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(dest / "ablation.csv", index=False, float_format="%.10g", lineterminator="\n")


def run(before, after, dest, *, adjacent=False):
    summary, details = [], []
    panels = ("pm25main", "pm25reserve", "pm25mid", "earlier", "older")
    seen = set()
    for label in panels + (("back1", "back3") if adjacent else ()):
        rows, audit = compare(before / label, after / label, label)
        if adjacent:
            days = read(after / label, "daily.csv")
            keys = set(zip(days.aqs, days.day))
            if keys & seen:
                raise ValueError("Evaluation dates repeated for the same station across panels")
            seen.update(keys)
        summary.extend(rows)
        details.extend(audit)
    dest.mkdir(parents=True, exist_ok=True)
    attribution(before, after, dest)
    for name, data in (("comparison", summary), ("paired", details)):
        pd.DataFrame(data).to_csv(dest / f"{name}.csv", index=False, lineterminator="\n", float_format="%.9g")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for folder in ("before", "after", "dest"):
        cli.add_argument(folder, type=Path)
    cli.add_argument("--adjacent", action="store_true",
                     help="Include the intervening one- and three-year retrospective windows")
    run(**vars(cli.parse_args()))
