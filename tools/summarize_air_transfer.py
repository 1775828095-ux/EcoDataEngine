"""Audit paired AirData arms without reading any observation archive."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_environment_review import pooled


def audit(folder):
    def load(name):
        report = json.loads((folder/f"air_{name}.json").read_text(encoding="utf8"))
        frame = pd.read_csv(folder/f"air_{name}.csv")
        assert not frame.duplicated(["station", "mode", "arm"]).any()
        for (mode, arm), rows in frame.groupby(["mode", "arm"]):
            run = report["runs"][mode+"_"+arm]
            assert len(rows) == report["manifest"]["targets"]
            assert run["products"] == int(rows["product"].sum())
            assert run["fit"] == int(rows["fit_rows"].sum())
            for field in ("base", "candidate", "uniform", "idw", "default_rule", "confirmation"):
                cols = ["n", "rmse", "severe", "changed"]
                records = [{field: {k: r[field+"_"+k] for k in cols}} for r in rows.to_dict("records")]
                assert pooled(records, field) == run[field]
        return report, frame

    old, first = load("baseline")
    new, current = load("transfer")
    assert old["code_sha256"] != new["code_sha256"] and old["manifest"] == new["manifest"]
    results = {}
    for mode in ("auto", "tree"):
        ref = first[first["mode"] == mode].sort_values("station")
        cols = ["station", "base_n", "base_rmse", "idw_rmse", "high_days"]
        arms = current[current["mode"] == mode].groupby("arm")
        assert set(arms.groups) == {"neither", "replacement", "rollback", "combined", "random", "balanced", "contrast"}
        for name, case in arms:
            np.testing.assert_array_equal(ref[cols].values, case.sort_values("station")[cols].values)
        main = arms.get_group("combined").sort_values("station")
        high = ref.high_days.to_numpy()
        low = ref.base_n.to_numpy() - high
        high_severe = ref.high_severe.to_numpy()
        low_severe = ref.uniform_severe.to_numpy() - high_severe
        usable = (high > 0) & (low > 0)
        sign = np.sign((high_severe * low - low_severe * high)[usable])
        results[mode] = dict(
            sites=len(ref), high=[int(high_severe.sum()), int(high.sum())],
            other=[int(low_severe.sum()), int(low.sum())],
            higher=int((sign > 0).sum()), equal=int((sign == 0).sum()),
            lower=int((sign < 0).sum()), not_comparable=int((~usable).sum()),
            candidate_rmse_changes=int(np.count_nonzero(main.candidate_rmse.values != ref.candidate_rmse.values)),
            default_rmse_changes=int(np.count_nonzero(main.default_rule_rmse.values != ref.default_rule_rmse.values)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(parser.parse_args().folder), indent=2))
