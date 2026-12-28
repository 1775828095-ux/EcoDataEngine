"""Combine independently generated receipts. Do not include paths, series or identifiers."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def pooled(rows, field):
    total = sum(r[field]["n"] for r in rows)
    return dict(records=total, rmse=round(float(np.sqrt(sum(r[field]["n"] * r[field]["rmse"]**2
                for r in rows)/total)),6), severe=sum(r[field]["severe"] for r in rows),
                changed=sum(r[field]["changed"] for r in rows))


def transfer(items, same):
    rows = [s for r in items for s in r["scores"] if (s["target"] == s["source"]) == same]
    n = sum(r["count"] for r in rows)
    out = dict(n=n, baseline_rmse=round(float(np.sqrt(sum(r["baseline"]**2*r["count"]
                                                        for r in rows)/n)),6))
    for kind in ("uniform","grouped"):
        out[kind] = dict(rmse=round(float(np.sqrt(sum(r[kind]["rmse"]**2*r["count"]
                                                      for r in rows)/n)),6),
                         severe=sum(r[kind]["severe"] for r in rows),
                         worse_quarters=sum(r[kind]["rmse"] > r["baseline"] for r in rows))
    return out


def collect(path):
    def read(name):
        return json.loads((path/(name+".json")).read_text(encoding="utf-8"))
    results = {}
    for version in ("base","revised"):
        results[version] = {"controlled":read(version)}
        for mode in ("auto","tree"):
            key = version+"-"+mode
            cases = read(key)
            transfers = read("transfer-"+key)
            assert len(cases)==len({r["case"] for r in cases})==48 and len(transfers)==4
            assert [r["case"] for r in cases]==[r["case"] for r in read("base-auto")]
            record = dict(origins=Counter(r["origin"] for r in cases),
                          verdicts=Counter(r["verdict"] for r in cases),
                          products=sum(r["product"] for r in cases),
                          repairs=sum(r["repair"] for r in cases),
                          discovery_rows=sum(r["rows"] for r in cases),
                          transfer_origin=Counter(r["method"] for r in transfers),
                          transfer_verdicts=Counter(r["verdict"] for r in transfers),
                          same_region=transfer(transfers,True),other_region=transfer(transfers,False))
            for year in ("2021","2024",""):
                subset = [r for r in cases if r["case"].startswith(year)]
                record[year or "all"] = {k:pooled(subset,k) for k in ("candidate","baseline","delivered","future")}
            results[version][mode] = record
    results["stream"] = [read(str(n)) for n in (32,512)]
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(collect(args.directory),indent=2,allow_nan=False)+"\n",encoding="utf-8")
