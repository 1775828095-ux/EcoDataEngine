"""Offline ablations using the seven pre-existing arms, never a selection loop."""
from pathlib import Path
import argparse
from unittest.mock import patch

import numpy as np
import pandas as pd

from check_pm25_transfer import PLANS
from pm25_replay8 import panel, reserve, unused, evaluate_arm, diagnostic, paired_regimes
from pm25_verify8 import OUT, read, DAY


def run(prior, extra, historical, unused_dir, dest):
    dest.mkdir(exist_ok=False, parents=True)
    for label, samples in [("known",panel(prior, extra, historical)),
                           ("reserve",reserve(prior, extra, historical)),
                           ("repeat",unused(unused_dir, prior))]:
        expected = read(OUT/label/"after_daily.csv",DAY)
        sites = read(OUT/label/"after_sites.csv")
        data = []
        original = paired_regimes.evaluate
        for year, frames, _ in samples:
            for site, frame in enumerate(frames, 1):
                ref = expected[(expected.year==year)&(expected.site==site)]
                row = sites[(sites.year==year)&(sites.site==site)].iloc[0]
                for mode, arm in PLANS:
                    log = {}
                    def capture(*args, **kwargs):
                        report, product = original(*args, **kwargs)
                        log.update(classifier=report["initial_partition"]["origin"],
                                   key=report["confirmation_fingerprint"],
                                   split=bool(report["frozen_tree"].get("condition")),
                                   active=len(report["active_candidates_on_confirmation"]),
                                   jump=report["three_way_confirmation"]["boundary_audit"]["excessive"])
                        return report, product
                    def inspect(held, values, assignments, tree, delivered):
                        t = diagnostic(frame,year,site,held,values,assignments)
                        pd.testing.assert_frame_equal(t[DAY+["aqs","high","observed","background"]].reset_index(drop=True),
                            ref[DAY+["aqs","high","observed","background"]].reset_index(drop=True),check_exact=True)
                        log.update(high_bad=int((t.high & t.severe).sum()),
                                   other_bad=int((~t.high & t.severe).sum()),
                                   idw_days=int((t.route.str.endswith("/idw") & (abs(t.candidate-t.background)>1e-6)).sum()))
                        if mode=="auto" and arm=="combined":
                            np.testing.assert_array_equal(t.candidate,ref.candidate)
                            assert bool(delivered)==row["product"]
                    with patch.object(paired_regimes,"evaluate",capture):
                        _, (r,) = evaluate_arm([frame],mode,arm,trace=inspect)
                    if log["key"]!=row["key"] or r["candidate"]["severe"]!=log["high_bad"]+log["other_bad"]:
                        raise ValueError("Unmatched review or severity")
                    del log["key"]
                    data.append(dict(year=year,site=site,mode=mode,arm=arm,
                                     **{k:r[k] for k in ("origin","pilot","fit_rows","initial_feature","repaired",
                                                          "verdict","product","trial","local_actions")},
                                     **log,base=row["base_rmse"],candidate=r["candidate"]["rmse"],
                                     delivered=r["default_rule"]["rmse"],bad=r["default_rule"]["severe"]))
                print(label,year,site,len(data),flush=True)
                pd.DataFrame(data).to_csv(dest/(label+".csv"),index=False,lineterminator="\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("prior","extra","historical","unused_dir","dest"):
        cli.add_argument(key,type=Path)
    run(**vars(cli.parse_args()))
