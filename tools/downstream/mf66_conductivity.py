"""Check field tests before considering new conductivity sources."""
import argparse
import csv
from io import StringIO
import json
from math import floor, isfinite
from pathlib import Path

import numpy as np

if __package__:
    from . import mf6_usgs_baseline as base, mf6_glhymps as gl
else:
    import mf6_usgs_baseline as base
    import mf6_glhymps as gl


FILES = {"LMG_HydrogeologicTestDataset_Dec2021.txt":"4437ad6b6602f231d3bd3ba58e332acd",
         "Readme.txt":"26d0e041e28ca58f2ca008855943bca3"}
URL = "https://www.sciencebase.gov/catalog/file/get/621e430fd34ee0c6b389a817?name="


def positive(value):
    return isfinite(float(value)) and float(value) > 0


def main(work, out, fetch=False):
    from pyproj import Transformer
    for name, digest in FILES.items():
        if fetch and not (work/name).exists():
            import requests
            r = requests.get(URL+name,timeout=90)
            r.raise_for_status()
            (work/name).write_bytes(r.content)
        if base.sha(work/name,"md5") != digest:
            raise ValueError("Verify USGS release")
    case = work/"baseline/case"
    domain = np.loadtxt(case/(base.MODEL+".idomain"),dtype=np.int32)
    trans = Transformer.from_crs(4269,gl.grid(case),always_xy=True)
    text = (work/next(iter(FILES))).read_text(encoding="cp1252")
    rows = list(csv.DictReader(StringIO(text), delimiter="\t"))
    active = []
    for r in rows:
        x,y = trans.transform(float(r["lon_dd"]),float(r["lat_dd"]),errcheck=True)
        i,j = floor((1672785-y)/250),floor((x-644955)/250)
        if 0 <= i < domain.shape[0] and 0 <= j < domain.shape[1] and domain[i,j] == 1:
            hit = {k:r[k] for k in ("pt_no","site_id","aqfr_cd","horz_cond","trans","opn_top","opn_btm")}
            active.append(dict(row0=i,col0=j,**hit))
    record = dict(doi="10.5066/P9L2XNXU", source_url=URL, md5=FILES, rows=len(rows),
                  point_ids=len({r["pt_no"] for r in rows}), active=active,
                  direct_k_count=sum(positive(r["horz_cond"]) for r in active),
                  regolith_count=sum(r["aqfr_cd"]=="100RGLT" for r in rows))
    out.write_text(json.dumps(record,indent=2)+"\n",encoding="utf8",newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--fetch",action="store_true")
    main(**vars(parser.parse_args()))
