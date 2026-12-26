"""Verify equal panels and the actual PM2.5 release decisions for both versions."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parents[2]/"docs/validation/downstream/followup/pm6"
KEY = ["year","site"]


def compare(folder=FOLDER):
    roster = pd.read_csv(folder/"roster.csv", dtype={"aqs":str})
    dates = roster[["last_fit","first_confirmation","first_evaluation"]]
    sets = roster.groupby(KEY).role.agg(list)
    if (len(sets) != 104 or not sets.map(lambda row: row == ["target","first","second"]).all()
            or not roster.aqs.is_unique or roster.duplicated(["latitude","longitude"]).any()
            or not ((dates.last_fit < dates.first_confirmation) &
                    (dates.first_confirmation < dates.first_evaluation)).all()):
        raise ValueError("Station or time isolation failed")
    manifest = json.loads((folder/"sources.json").read_bytes())
    if {int(k): v["targets"] for k,v in manifest.items() if v["targets"]} != roster.query(
            "role=='target'").year.value_counts().to_dict():
        raise ValueError("Panel size changed")
    prior = pd.read_csv(FOLDER.parent/"pm4/reference.csv").query(
        "mode == 'auto' and arm == 'combined'").set_index(KEY).sort_index()
    result = []
    for version in ("before","after"):
        df = pd.read_csv(folder/(version+".csv")).set_index(KEY).sort_index()
        if not df.index.equals(sets.index) or df["product"].dtype != bool or (df["product"] & df.trial).any():
            raise ValueError("Station or delivery identity changed")
        cols = ["base_rmse","idw_rmse","base_n","idw_n","pilot","independent_blocks","leaf_samples"]
        if version == "before":
            original = df
            pd.testing.assert_frame_equal(df.loc[prior.index,["verdict","product","candidate_rmse"]],
                                          prior[["verdict","product","candidate_rmse"]])
        else:
            pd.testing.assert_frame_equal(original[cols], df[cols])
        for suffix in ("rmse","changed","severe","n"):
            wanted = np.where(df["product"],df["candidate_"+suffix],df["base_"+suffix])
            if not np.allclose(wanted,df["default_rule_"+suffix],rtol=0,atol=1e-12):
                raise ValueError("Unverified delivery")
        scores = df[["review_global","review_fixed","review_dynamic"]]
        if not np.isfinite(scores.to_numpy()).all() or not df.active.ge(1).all():
            raise ValueError("Missing independent confirmation evidence")
        dynamic = df.split & df.active.gt(1)
        better = ((df.review_dynamic < df.review_global) &
                  (df.review_dynamic <= df.review_fixed) & ~df.review_boundary)
        if (df.verdict.eq("KEEP_GLOBAL_DEFAULT") & (~dynamic | better)).any():
            raise ValueError("Inconsistent three-way comparison")
        if (df.verdict.eq("PRUNED_TO_GLOBAL") & dynamic).any():
            raise ValueError("Active split incorrectly classified as collapsed")
        if (df.verdict.eq("GROUP_AUDIT_FAILED") & (df.audit_reason.isna() | df["product"])).any():
            raise ValueError("Audit failure needs a reason and must not be delivered")
        year = df.index.get_level_values("year")
        for name, frame in [("prior",df[year>=2022]),("extension",df[(year>=2018)&(year<2022)]),
                            ("unused",df[year<2018])]:
            row = dict(batch=name, version=version, sites=len(frame),days=len(frame)*60,
                       returned_parent=int(frame.returned_parent.sum()),split=int(frame.split.sum()),
                       pruned=int(frame.verdict.eq("PRUNED_TO_GLOBAL").sum()),
                       retained=int(frame.verdict.eq("KEEP_GLOBAL_DEFAULT").sum()),
                       audit_failed=int(frame.verdict.eq("GROUP_AUDIT_FAILED").sum()),
                       delivered=int(frame["product"].sum()), trial=int(frame.trial.sum()))
            for k in ("base","idw","candidate","default_rule"):
                if not frame[k+"_n"].eq(60).all() or not np.isfinite(frame[k+"_rmse"]).all():
                    raise ValueError("Incomplete evaluation")
                row[k+"_rmse"] = float(np.sqrt(np.mean(frame[k+"_rmse"]**2)))
                row[k+"_severe"] = int(frame[k+"_severe"].sum())
            result.append(row)
    return pd.DataFrame(result)


def assemble(old, new):
    for name in ("roster.csv","sources.json"):
        if (old/name).read_bytes() != (new/name).read_bytes():
            raise ValueError("Paired inputs changed")
        shutil.copyfile(old/name, FOLDER/name)
    for src, name in [(old,"before"),(new,"after")]:
        shutil.copyfile(src/"sites.csv", FOLDER/(name+".csv"))
    compare().to_csv(FOLDER/"summary.csv",index=False,lineterminator="\n")


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assemble",type=Path,nargs=2)
    args=cli.parse_args()
    if args.assemble:
        assemble(*args.assemble)
    pd.testing.assert_frame_equal(compare(),pd.read_csv(FOLDER/"summary.csv"))
    print(compare().round(5).to_string(index=False))
