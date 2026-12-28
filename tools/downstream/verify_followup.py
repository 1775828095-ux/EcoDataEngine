"""Audit the follow-up tables. Runs with pandas, no model inputs or network."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[2]/"docs/validation/downstream"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def air(folder):
    runs = []
    for version in ["before", "after"]:
        df = pd.read_csv(folder/f"{version}_sites.csv")
        keys = ["year","mode","arm","site"]
        require(not df.duplicated(keys).any(), "Repeated PM10 results")
        index = df.set_index(keys).sort_index()
        if version == "before":
            original = index
        else:
            pd.testing.assert_frame_equal(original[["base_rmse","base_n","idw_rmse"]],
                                          index[["base_rmse","base_n","idw_rmse"]])
        require(df.base_n.eq(60).all() and df.default_rule_n.eq(60).all(), "Incomplete future panel")
        require(np.array_equal(df.default_rule_rmse, np.where(df["product"], df.candidate_rmse,
                                                            df.base_rmse)), "Wrong delivery")
        for (year, mode, arm), g in df.groupby(keys[:3]):
            runs.append(dict(version=version, year=year, mode=mode, arm=arm, sites=len(g),
                future_days=int(g.base_n.sum()), slice_proposals=int(g.origin.eq("sliceline_discovery").sum()),
                products=int(g["product"].sum()), candidate_severe=int(g.candidate_severe.sum()),
                default_severe=int(g.default_rule_severe.sum()),
                **{name: round(float(np.sqrt((g[name]**2).mean())),6)
                   for name in ("base_rmse","candidate_rmse","default_rule_rmse")}))
    return pd.DataFrame(runs)


def swat(folder):
    rows = []
    for year in (2014, 2019):
        path = HERE/"swat/calendar"/str(year)
        def load(name):
            return pd.read_csv(path/(name+".csv"), dtype={"huc":str,"site":str})
        df = load("peaks").merge(load("diagnostics"), on=["huc","site"], how="outer",
                                 validate="one_to_one")
        link = load("rain_vs_flow")
        df = df.merge(link[["huc","site","delta_rmse","delta_abs_peak","delta_abs_lag"]],
                      on=["huc","site"], how="outer", validate="one_to_one")
        require(len(df) == (26 if year == 2014 else 30) and df.result.eq(df.delivered_vs_single).all(),
                "Bad gauge linkage")
        np.testing.assert_allclose(df.delta_abs_peak_error_m3s,df.delta_abs_peak,atol=1e-9)
        np.testing.assert_array_equal(df.delta_abs_lag_days,df.delta_abs_lag)
        df.insert(0,"year",year)
        rows.append(df.loc[df.result.eq("better") & df.delta_abs_peak.gt(1e-9),
            ["year","huc","site","eligible","delta_rmse","delta_abs_peak","delta_abs_lag",
             "delta_abs_observed_day_error_m3s","delta_high_sse","delta_other_sse",
             "observed_peak_date","single_peak_date","delivered_peak_date"]])
    run = pd.read_csv(folder/"native_flow.csv", dtype={"huc":str,"site":str})
    old = load("scores")
    pd.testing.assert_frame_equal(run.reset_index(drop=True),
        old[old.huc.eq("07020005")].reset_index(drop=True), check_exact=True)
    return pd.concat(rows,ignore_index=True)


def wrf(folder):
    stations = json.loads((folder/"sources.json").read_bytes())
    ledger = pd.read_csv(folder/"new_ledger.csv")
    pairs = pd.read_csv(folder/"new_pairs.csv")
    roles = pd.read_csv(HERE/"wrf/paired_coverage.csv").set_index("cycle").role.to_dict()
    require(len(stations)==6 and len(roles)==30 and not ledger.duplicated(["cycle","station"]).any()
            and set(zip(ledger.cycle,ledger.station))=={(day,s) for day in roles for s in stations},
            "Incomplete coverage ledger")
    valid = ledger[ledger.status.eq("paired")]
    expected = set(zip(valid.cycle,valid.station))
    require(not pairs.duplicated(["cycle","station","arm"]).any(), "Duplicated station")
    columns = ["obs_utc","wrf_utc","obs_C","obs_m_s","lat","lon","row","col"]
    groups = pairs.groupby(["cycle","station"])
    require(set(groups.groups)==expected and groups.size().eq(4).all()
            and set(pairs.arm)=={"single","fixed","platform","trial"}
            and groups[columns].nunique().eq(1).all().all(), "Unpaired station data")
    require(pairs.cycle.map(roles).eq(pairs.role).all() and pairs.offset_minutes.abs().le(10).all(),
            "Changed reference time or role")
    summary = []
    for units in ("C","m_s"):
        diff = pairs["wrf_"+units]-pairs["obs_"+units]
        require(np.isfinite(diff).all(), "Invalid observation or forecast")
        scores = np.sqrt(diff.pow(2).groupby([pairs.role,pairs.cycle,pairs.arm]).mean()).round(5).unstack()
        require(len(scores)==len(roles), "Missing weather period")
        for role, panel in scores.groupby(level=0):
            np.testing.assert_array_equal(panel.platform, panel.single)
            for arm in ("platform","trial","fixed"):
                for ref in ("single","fixed"):
                    if arm==ref:
                        continue
                    delta = panel[arm]-panel[ref]
                    summary.append(dict(role=role, metric="rmse_"+units, arm=arm, reference=ref,
                        improved=int((delta<0).sum()), equal=int((delta==0).sum()),
                        worse=int((delta>0).sum()), mean_delta=round(float(delta.mean()),8)))
    return pd.DataFrame(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=HERE/"followup")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for name, fn in (("air",air),("swat",swat),("wrf",wrf)):
        table = fn(args.folder)
        path = args.folder/(name+"_summary.csv")
        data = table.to_csv(index=False, lineterminator="\n")
        if args.write:
            path.write_text(data, encoding="utf8", newline="\n")
        else:
            require(path.read_text(encoding="utf8")==data, "Summary changed: "+name)
        print(name,len(table))
