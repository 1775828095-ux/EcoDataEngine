"""Compare unchanged candidates, sealed releases and retrospective 60-day station results."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[2] / "docs/validation/downstream/followup/pm25"
KEYS = ["year", "mode", "arm", "site"]


def load(path):
    cases = pd.read_csv(path).set_index(KEYS).sort_index()
    if not cases.index.is_unique or not cases.base_n.eq(60).all() or not cases.confirmation_n.eq(60).all():
        raise ValueError("Unexpected site protocol")
    if (cases.trial & cases["product"]).any():
        raise ValueError("Trial and release cannot coexist")
    for metric in ("rmse","changed","severe"):
        expected = cases["candidate_"+metric].where(cases["product"], cases["base_"+metric])
        if not cases["default_rule_"+metric].equals(expected):
            raise ValueError("Released result differs from the checked output")
    return cases


def report(folder):
    old, new = [load(folder/(v+".csv")) for v in ("prior-root","post-root")]
    fixed = [c for c in old if c.startswith(("candidate_", "base_", "uniform_", "idw_"))]
    pd.testing.assert_frame_equal(old[fixed+["origin","pilot","pruning","frozen"]],
                                  new[fixed+["origin","pilot","pruning","frozen"]], check_exact=True)
    roster = pd.read_csv(folder/"roster.csv",dtype={"aqs":str})
    if (roster.aqs.duplicated().any() or roster.duplicated(["latitude","longitude"]).any()
            or (roster.last_fit >= roster.first_confirmation).any()
            or (roster.first_confirmation >= roster.first_evaluation).any()):
        raise ValueError("Station overlap or temporal leakage")
    answers = []
    for version, cases in (("prior-root", old), ("post-root", new)):
        for (year,mode,arm), rows in cases.reset_index().groupby(["year","mode","arm"]):
            panel = roster.loc[roster.year.eq(year)]
            if len(panel)!=3*len(rows) or any(set(rows.site)!=set(panel[panel.role==s].site)
                                             for s in ("target","first","second")):
                raise ValueError("Different targets or donors")
            stats = dict(year=year, panel="diagnostic" if year in (2024,2025) else "new_sites",
                         version=version, mode=mode, arm=arm, sites=len(rows), site_days=rows.base_n.sum(),
                         releases=rows["product"].sum(), trials=rows.trial.sum())
            for col in ("base","idw","uniform","candidate","default_rule"):
                stats[col+"_rmse"] = np.sqrt(np.mean(rows[col+"_rmse"]**2))
                stats[col+"_severe"] = rows[col+"_severe"].sum()
            for ref in ("base","idw"):
                change = rows.default_rule_rmse - rows[ref+"_rmse"]
                stats["better_vs_"+ref] = (change<0).sum()
                stats["tied_vs_"+ref] = (change==0).sum()
                stats["worse_vs_"+ref] = (change>0).sum()
            answers.append(stats)
    return pd.DataFrame(answers)


if __name__ == "__main__":
    summary = report(HERE)
    summary.to_csv(HERE/"summary.csv", index=False, float_format="%.8f", lineterminator="\n")
    main = summary[summary["mode"].eq("auto") & summary.arm.eq("combined")]
    print(main[["year","version","releases","base_rmse","candidate_rmse","default_rule_rmse",
                "candidate_severe","default_rule_severe"]].to_string(index=False))
