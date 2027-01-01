"""Optional EPA local-day experiment with verified station graph inputs."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from check_air_holdout import evaluate
from pm25_replay6 import panel, paired_regimes
from pm25_replay8 import diagnostic, digest, group_trace
from downstream.epa_day_support import read_sites, utc_offset


def replay(frame, year, site, table):
    target = int(frame.attrs["sites"][0][0])
    record = dict(year=year, site=site, aqs=f"{target:09d}")
    try:
        record["offset"] = utc_offset(frame, table)
    except ValueError as exc:
        record["reason"] = str(exc)
        return record, None
    original = paired_regimes.evaluate
    rows = []

    def capture(*args, **kwargs):
        from ecodata.desktop.group_graph_trials import station_seeds
        args[2]["recommended_graphs"] = [
            dict(graph=g) for g in station_seeds(True)
            if g["nodes"][0]["algorithm"] != "bias.prior_series_ratio"]
        report, product = original(*args, **kwargs)
        failures = list(report["excluded_graphs"].values())
        record.update(rejected=len(failures),
                      overlap=sum("separate preceding" in msg for msg in failures),
                      negative=sum("output.nonnegative" in msg for msg in failures),
                      unsupported_month=sum("月比例" in msg for msg in failures))
        stage = group_trace(year, site, target, report)
        if report.get("graph_trials_unavailable"):
            raise ValueError("Verified daily inputs did not enable graph trials")
        groups = report["group_optimization"]["groups"]
        tests = [t for g in groups for t in g.get("graph_trials", [])]
        methods = sorted({n["algorithm"] for graph in report["candidate_graphs"].values()
                          for n in graph["nodes"]})
        review = report["three_way_confirmation"]
        for evidence in report["graph_support"].values():
            if evidence["fit_background_rows"] != 60 or evidence["application_rows"] != len(frame) - 120:
                raise ValueError("Graph time split differs from the frozen study")
        record.update(fingerprint=report["confirmation_fingerprint"],
                      graphs=len(report["candidate_graphs"]), operations="|".join(methods),
                      local_attempts=len(tests), local_scored=sum(t["status"] == "SCORED" for t in tests),
                      controls=report["global_best_candidate"], control_rmse=review["global_best"]["RMSE"],
                      fixed_rmse=review["fixed_stratum"]["RMSE"], group_rmse=review["dynamic_regime"]["RMSE"],
                      routes=stage["confirmation"], verdict=report["verdict"])
        return report, product

    def post(held, candidate, assignments, tree, delivered):
        frame_days = diagnostic(frame, year, site, held, candidate, assignments)
        frame_days["delivered"] = frame_days.candidate if delivered else frame_days.background
        rows.append(frame_days)

    with patch.object(paired_regimes, "evaluate", capture):
        result = evaluate(frame, trace=post, site_table=table)
    record.update(unused_future_rejected=result["unused_future_rejected"],
                  trial=result["trial"], product=result["product"], base=result["base"]["rmse"],
                  candidate=result["candidate"]["rmse"], delivered=result["default_rule"]["rmse"],
                  severe=result["default_rule"]["severe"])
    if result.get("control_unavailable"):
        record["control_unavailable"] = result["control_unavailable"]
    return record, rows[0]


def run(prior, extra, historical, sites, dest):
    if os.environ.get("ECODATA_PM25_STUDY_POLICY") != "stable":
        raise ValueError("Set ECODATA_PM25_STUDY_POLICY=stable to preserve the operational controls")
    if digest(sites) != "56b322f6a3d5368d055bce53d0988275c0b27fbcced3d57a6ce8f2e2b539e15a":
        raise ValueError("Different EPA site inventory. Verify changes before starting a new panel")
    dest.mkdir(exist_ok=False, parents=True)
    table = read_sites(sites)
    records, tables = [], []
    for year, frames, _ in panel(prior, extra, historical):
        for site, frame in enumerate(frames, 1):
            record, days = replay(frame, year, site, table)
            records.append(record)
            if days is not None:
                tables.append(days)
    results = pd.DataFrame(records)
    if len(results) != 104 or not results.aqs.is_unique:
        raise ValueError("The source roster differs from the locked EPA panel")
    results.to_csv(dest / "day_graphs.csv", index=False, lineterminator="\n")
    pd.concat(tables, ignore_index=True).to_csv(dest / "daily.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "extra", "historical", "sites", "dest"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
