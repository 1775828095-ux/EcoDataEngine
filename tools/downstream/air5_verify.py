"""Integrity and paired-coverage checks for the published ozone comparison."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import air5_compare as cmp
else:
    import air5_compare as cmp


def validate(folder=cmp.HERE):
    pairs, status, stations, summary = [pd.read_csv(folder/(file+".csv"), dtype={"window": str})
                                        for file in ("paired","coverage","station","summary")]
    evidence = json.loads((folder/"archive.json").read_bytes())
    if (evidence["native_runs"] != 0 or evidence["official_archive_only"] is not True
            or evidence["original_zip"] != {str(k):v for k,v in cmp.ref.SHA.items()}
            or len({s["url"] for s in evidence["sources"]}) != 39):
        raise ValueError("Archive evidence identity mismatch")
    cmp.check_sources(evidence['sources'])
    dates = cmp.ref.STARTS
    allowed = {"TX-"+s[2:5]+"-"+s[5:] for s in cmp.targets()}
    expected = {(m,w,s) for w in dates for s in allowed for m in cmp.MODELS
                if m==cmp.MODELS[0] or w in cmp.tx.DATES}
    cols = ["model", "window", "site"]
    key = status.set_index(cols)
    if not key.index.is_unique or set(key.index) != expected:
        raise ValueError("Unexpected station or evaluation date")
    # Match the previous independently frozen denominators, even for rows not scored.
    cmaq = pd.read_csv(cmp.ref.HERE/"cmaq4/aqs_hours.csv").query("role == 'holdout'").copy()
    cmaq["window"] = pd.to_datetime(cmaq.start, utc=True).dt.strftime("%Y%m")
    tx = pd.read_csv(cmp.ref.HERE/"tx19/coverage.csv")
    tx["window"] = "2019"+tx["case"].str[5:7]
    observed = pd.concat([cmaq.set_index(["window","site"]).hours,
                          tx.set_index(["window","site"]).usable_hours])
    for r in status.itertuples():
        if (r.observed_hours != observed.loc[(r.window,r.site)] or r.matched_hours != r.observed_hours
                or (r.status == "complete" and (r.matched_hours != 24 or not np.isfinite(r.offset_m)))):
            raise ValueError("Incomplete or changed station-hour coverage")
    clean = key[key.status=="complete"].index
    if set(clean) != set(pairs.set_index(cols).index):
        raise ValueError("Unverified station included or missing")
    p, s = cmp.metrics(pairs)
    pd.testing.assert_frame_equal(p,stations,rtol=1e-10,atol=1e-10)
    pd.testing.assert_frame_equal(s,summary,rtol=1e-10,atol=1e-10)
    return s


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",nargs="?",type=Path,default=cmp.HERE)
    table=validate(parser.parse_args().folder)
    print(table[table.window.str.len()==4].round(5).to_string(index=False))
