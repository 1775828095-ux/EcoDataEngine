"""Compare daily rain estimates with identical independent confirmation and future windows.

Run once per source version, with the target version's src first on PYTHONPATH.
'delivered' measures the confirmation days in the actual product (or background).
'future' replays the approved rule on the following unseen 60 days, retaining
the background at all stations without a default product, including trials.
"""
import argparse
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
from unittest.mock import patch

from replay_environment_review import evaluate
from summarize_environment_review import pooled


def summarize(rows):
    if not rows or any(r[k]["n"] != 60 for r in rows
                       for k in ("baseline", "idw", "candidate", "future", "delivered")):
        raise ValueError("Incomplete 60-day panels")
    if any(r["trial"] and r["product"] or
           not r["product"] and r["future"]["changed"] for r in rows):
        raise ValueError("A rejected or trial-only rule was deployed")
    for row in rows:
        for field in ("confirmation_candidates", "future_candidates"):
            if sum(row[field].values()) != 60 or (not row["product"] and row[field] != {"original_background": 60}):
                raise ValueError("Delivery counts disagree with the approved product")
        if not row["product"] and (row["confirmation_auxiliary_days"] or row["default_auxiliary_days"]):
            raise ValueError("A retained background cannot have credited auxiliary days")
    accepted = [r for r in rows if r["product"]]
    fusion = [r for r in accepted if r["default_fusion"]]
    idw_status = Counter(r["idw_confirmation"]["status"] for r in rows)
    control = [dict(value=r["idw"] if r["idw_confirmation"]["status"] == "checked"
                    else r["baseline"]) for r in rows]
    return dict(
        stations=len(rows), products=len(accepted), trials=sum(r["trial"] for r in rows),
        default_fusion=len(fusion), rain_fitted=sum(r["rain_fitted"] for r in rows),
        future_fusion=sum(r["default_auxiliary_days"] > 0 for r in accepted),
        idw_last_window_diagnostic=Counter(r["idw_last_window_diagnostic"] for r in rows),
        delivered_confirmation_auxiliary_days=sum(r["confirmation_auxiliary_days"] for r in accepted),
        candidate_fusion=sum(r["candidate_auxiliary_days"] > 0 for r in rows),
        netcdf_checked_rows=sum(r["netcdf_checked_rows"] for r in accepted),
        netcdf_contributing_rows=sum(r["netcdf_contributing_rows"] for r in accepted),
        default_auxiliary_days=sum(r["default_auxiliary_days"] for r in accepted),
        candidate_auxiliary_days=sum(r["candidate_auxiliary_days"] for r in rows),
        origins=Counter(r["origin"] for r in rows),
        verdicts=Counter(r["verdict"] for r in rows),
        blocked_by=Counter(r["blocked_by"] for r in rows if not r["product"]),
        final_gate=Counter(r["final_gate"] or "not_reached" for r in rows),
        products_by_kind=Counter(r["validation_kind"] for r in accepted),
        fusion_by_kind=Counter(r["validation_kind"] for r in fusion),
        idw_confirmation=idw_status, idw_confirmed=idw_status["checked"],
        idw_if_accepted=pooled(control, "value"),
        **{k: pooled(rows, k) for k in ("baseline", "idw", "candidate", "future", "delivered")})


def run(work, mode="auto"):
    from ecodata.desktop import paired_risk
    cases = json.loads((work / "cases.json").read_text(encoding="utf8"))
    quarters = ("Q1", "Q2", "Q3", "Q4")
    if (len(set(cases)) != 48 or
            Counter(c.split("-")[1] for c in cases) != dict.fromkeys(quarters, 12)):
        raise ValueError("Require 48 unique targets, 12 per reserved quarter")
    with (nullcontext() if mode == "auto" else patch.object(paired_risk, "propose", return_value=None)):
        rows = [evaluate(c, work, mode, rain_diagnostics=True) for c in cases]
    return dict(mode=mode, all=summarize(rows),
                by_quarter={q: summarize([r for r in rows if r["case"].split("-")[1] == q])
                            for q in quarters}, rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--mode", choices=("auto", "tree"), default="auto")
    args = cli.parse_args()
    result = run(args.work, args.mode)
    data = json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(data + "\n", encoding="utf8")
    print(json.dumps(result["all"], allow_nan=False))
