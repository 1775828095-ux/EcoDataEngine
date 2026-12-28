"""Independent audit of the adjacent-domain sensitivity run; only here read NC-144 heads."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

if __package__:
    from . import mf65_transfer as transfer
    from . import mf6_independent_well as wells
else:
    import mf65_transfer as transfer
    import mf6_independent_well as wells

base = transfer.base
require = transfer.require
I, J = transfer.I, transfer.J
MODEL = base.MODEL
OLD = Path(__file__).resolve().parents[2]/"docs/validation/downstream/followup/mf64"
NC = "https://www.ncwater.org/?page=536&quado=NC-144"
CAT = "https://www.hydroshare.org/resource/115409dbe8354e78a2c2219d32e2b9de/data/contents/"
FILES = {"holdout.html": NC, "ksat.csv": CAT+"Ksat_Storage_for_CONUS_inc_infils.csv",
         "ksat.txt": CAT+"readme.txt"}


def check_pest(data, mask):
    summary, seen = {}, set()
    with ZipFile(data/"PEST_Subdomain.zip") as archive:
        for ident in (base.ID, transfer.DONOR):
            cells = set()
            counts = Counter()
            local = Counter()
            content = archive.read(ident + "_250_opt_res.csv").decode("ascii")
            for record in csv.DictReader(io.StringIO(content)):
                if float(record["weight"]) <= 0 or not record["group"].endswith("_wl"):
                    continue
                i = int((1672785-float(record["conus_globaly"]))//250)
                j = int((float(record["conus_globalx"])-644955)//250)
                cells.add((i,j))
                counts[record["group"]] += 1
                if 0 <= i < mask.shape[0] and 0 <= j < mask.shape[1] and mask[i,j]:
                    local[record["group"]] += 1
            require((I,J) not in cells and cells.isdisjoint(seen), "Calibration cell overlap")
            seen.update(cells)
            summary[ident] = dict(active_targets=counts, active_cells=len(cells),
                                  in_transfer_area=local)
    return summary


def screen(work, case):
    from pyproj import Transformer
    require(base.sha(work/"ksat.csv", "md5") == "41b793d40b5614b68efe07ad03dfe222" and
            base.sha(work/"ksat.txt", "md5") == "d5c1a3f75eeab7713373a53ad92b459f",
            "Check HydroShare file versions")
    with (work/"ksat.csv").open(encoding="utf-8-sig") as f:
        row, = [r for r in csv.DictReader(f) if r["HUC_12"] == "060101050206"]
    require(not row["FLAG"], "Non-local aggregate")
    k = {key: float(row[key])*864 for key in ("Ksat_Dry", "Ksat_Wet")}
    attrs = " ".join(re.sub("<[^>]+>", " ", (work/"holdout.html").read_text("utf8", errors="replace")).split())
    required = ("TR-065 (NC-144) BLANTYRE", "Aquifer Basement saprolite", transfer.SITE,
                "Top of Screen Depth 15 Bottom of Screen Depth 58",
                "Latitude 35.302222 Longitude -82.628611")
    require(all(key in attrs for key in required), "Recheck state monitoring well details")
    x, y = Transformer.from_crs(4326, wells.gl.grid(case), always_xy=True).transform(-82.628611,35.302222)
    require((int((1672785-y)//250),int((x-644955)//250)) == (I,J), "State well maps to another cell")
    return dict(source=FILES, sha256={name:base.sha(work/name) for name in FILES},
                same_cell=True, state_regolith_screen_ft=[15,58], watershed_k_m_day=k,
                used_watershed_k=False, reason="wet and dry catchment estimates lack a layer-specific match")


def read(work):
    return json.loads(work.read_bytes())


def score(data, previous, work, output, fetch=False):
    if fetch:
        import requests
        for name, url in FILES.items():
            if not (work/name).exists():
                response = requests.get(url, timeout=(20, 240))
                response.raise_for_status()
                with (work/name).open("xb") as stream:
                    stream.write(response.content)
    mask, xy, crs, mapping = transfer.transfer(data, work/"huc.json", previous/"baseline/case")
    require(mapping == read(work/"mapping.json"), "Changed transfer")
    review = read(work/"review.json")
    require(review["default"] == "single" and not review["review"]["recommended"]
            and not review["review"]["confirmation_used_for_search"], "Unexpected platform choice")
    check = read(OLD/"verification.json")
    require(check["calibration"] == wells.independent(data, I, J) and
            check["sha256"] == {name:base.sha(previous/name) for name in wells.URLS},
            "Changed observation identity")
    site = read(previous/"site.json")
    daily = wells.daily(read(previous/"daily.nc.json"), site["geometry"])
    measured = check["well"]["land_m"] - daily["mean_depth_m"]
    require(measured == check["observed_head_m"], "Changed measured head")
    output.mkdir(exist_ok=True, parents=True)
    results = dict(site=wells.SITE, observed_head_m=measured, steady_cases=1, independent_wells=1,
                   new_wells=0, adoption=False, transfer_only=True,
                   supplemental=screen(work, previous/"baseline/case"), calibration=check_pest(data, mask),
                   scores={})
    baseline = read(previous/"baseline/audit.json")
    require(baseline["head_sha256"] == check["released_baseline_sha256"], "Unexpected reference")
    for arm in ("single", "fixed", "platform"):
        case = previous/"baseline/case" if arm=="single" else work/arm
        report = baseline if arm == "single" else read(work/(arm+".json"))
        require(report["normal"] and report["exit"] == 0 and
                report["solver_sha256"] == baseline["solver_sha256"] and
                report["inputs"] == {k:base.sha(case/k) for k in base.input_names()} and
                report["head_sha256"] == base.sha(case/(MODEL+".hds")) and
                report["listing_sha256"] == base.sha(case/(MODEL+".lst")) and
                report["budget_sha256"] == base.sha(case/(MODEL+".cbc")), "Incomplete or changed run")
        field = base.read_head(case/(MODEL+".hds"))
        if arm == "single":
            reference = field
            domain = np.loadtxt(case/(MODEL+".idomain"), dtype=int)
        if arm == "platform":
            require(report["inputs"] == baseline["inputs"] and np.array_equal(reference, field),
                    "Default changed")
        diff = base.compare(reference, field, domain)
        simulated = float(field[I,J])
        listing = (case/(MODEL+".lst")).read_text("ascii", errors="replace")
        rate = float(re.findall(r"IN - OUT\s*=\s*([-+.0-9Ee]+)", listing)[1])
        if arm == "fixed":
            require([key for key in base.input_names() if report["inputs"][key] != baseline["inputs"][key]]
                    == [transfer.K], "Other inputs changed")
            original = np.loadtxt(previous/"baseline/case"/transfer.K)
            fixed = np.loadtxt(case/transfer.K)
            require(np.array_equal(original != fixed, mask) and
                    np.all(fixed[mask] == report["k_m_day"]), "Changed HK cells")
            with (output/"response.csv").open("w", encoding="ascii", newline="") as f:
                table = csv.writer(f, lineterminator="\n")
                table.writerow(["row0","col0","fixed_minus_single_head_m"])
                for i, j in zip(*np.where(mask), strict=True):
                    table.writerow([i, j, float(field[i,j] - reference[i,j])])
        r = dict(steady_head_m=simulated, bias_m=simulated-measured, rmse_m=abs(simulated-measured),
                 vs_single_head_m=simulated-float(reference[I,J]), active_vs_single=diff,
                 percent_discrepancy=report["discrepancy_percent"], net_flux_m3_day=rate)
        results["scores"][arm] = r
        print(arm, simulated, r["bias_m"], rate, flush=True)
    for filename in ("review.json", "mapping.json", "fixed.json", "platform.json"):
        transfer.save(output/filename, read(work/filename))
    transfer.save(output/"verification.json", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "previous", "work", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--fetch", action="store_true")
    score(**vars(cli.parse_args()))
