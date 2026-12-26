"""Reproduce the USGS Tennessee (HUC 06) groundwater baseline, without calibration leakage."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
from zipfile import ZipFile

import numpy as np

ITEM = "https://www.sciencebase.gov/catalog/item/631405c5d34e36012efa3190"
ID = "0601_0602_0603_0604"
MODEL = ID + "_MF6_SS_Unconfined_250"
FILES = {"models.06.zip":"721909a561648816fece2faba43530ac",
         "outputs.06.zip":"a93f08ab27146ffed8862be4106d9196",
         "Data_Subdomain.zip":"d4537cac46588aaec3bc4ea720ba6a0e",
         "PEST_Subdomain.zip":"f2a5edcb8a546f097920fc995eeff59c"}
SHAPE = (1601, 2596)


def sha(path, algorithm="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def input_names():
    return ["mfsim.nam", "usgs.model.reference"] + [MODEL+ext for ext in (
        ".bottoms", ".dis", ".drn", ".ghb.ghb-nlcd", ".ic", ".idomain", ".ims", ".nam",
        ".npf", ".oc", ".rch", ".startheads", ".tdis", ".top", "_1.hk", "_1.rch")]


def extract(data, work):
    for name, md5 in FILES.items():
        if sha(data/name, "md5") != md5:
            raise ValueError(f"USGS file differs from the original catalog: {name}")
    folder = work/"case"
    folder.mkdir(parents=True)
    with ZipFile(data/"models.06.zip") as z:
        for name in input_names():
            with z.open(MODEL+"/"+name) as f, (folder/name).open("xb") as dst:
                shutil.copyfileobj(f,dst)
    with ZipFile(data/"outputs.06.zip") as z:
        with z.open("outputs."+MODEL+"/"+MODEL+".hds") as f, (work/"usgs.hds").open("xb") as dst:
            shutil.copyfileobj(f,dst)
    return folder


def wells(data):
    # A missing PEST name does not imply an independent evaluation well.
    with ZipFile(data/"Data_Subdomain.zip") as z:
        with z.open(ID+"_250_wl.csv") as f:
            rows = csv.DictReader(io.TextIOWrapper(f, encoding="ascii"))
            obs = {r[""]: r for r in rows if r[""].startswith("w_")}
    with ZipFile(data/"PEST_Subdomain.zip") as z:
        with z.open(ID+"_250_opt_res.csv") as f:
            rows = csv.DictReader(io.TextIOWrapper(f, encoding="ascii"))
            used = {r["name"]:float(r["measured"]) for r in rows
                    if r["group"] == "nwis_wl" and float(r["weight"]) > 0}
        with z.open(ID+"_250_opt.pst") as f:
            declared = {line.split()[0] for line in io.TextIOWrapper(f,encoding="ascii")
                        if line.strip().startswith("w_")}
    if (not used or declared != used.keys() or not used.keys() <= obs.keys()
            or any(not np.isclose(float(obs[k]["obs"]), v) for k,v in used.items())):
        raise ValueError("Check calibration well identity and units")
    excluded = obs.keys()-used.keys()
    cells = [(obs[k]["row"], obs[k]["col"]) for k in excluded]
    return dict(supplied=len(obs), positive_calibration_weight=len(used),
                other_supplied=len(excluded), other_cells=len(set(cells)),
                isolated_other_wells=sum(cells.count(cell)==1 for cell in cells),
                verified_independent=0)


def read_head(path):
    from flopy.utils import HeadFile
    file = HeadFile(str(path), precision="double")
    try:
        if file.get_kstpkper() != [(0,0)] or file.nlay != 1:
            raise ValueError("Expected one steady-state solution")
        result = file.get_data(mflay=0)
    finally:
        file.close()
    if result.shape != SHAPE:
        raise ValueError("Changed cell geometry")
    return result


def compare(reference, output, domain):
    active = domain == 1
    if reference.shape != output.shape or domain.shape != output.shape or not active.any():
        raise ValueError("Different grid or empty active domain")
    for a in (reference,output):
        if not np.array_equal(np.isfinite(a) & (np.abs(a) < 1e20), active):
            raise ValueError("Invalid or missing heads within active cells")
    diff = output[active]-reference[active]
    return dict(active=int(active.sum()), cells=int(domain.size), bias_m=diff.mean().item(),
                rmse_m=np.sqrt(np.mean(diff**2)).item(), max_abs_m=np.abs(diff).max().item())


def main(data, work, exe):
    work.mkdir(parents=True)
    case = extract(data, work)
    audit = dict(case=ID, doi="10.5066/P91LFFN1", source=ITEM, solver_sha256=sha(exe),
                 archives={n:sha(data/n) for n in FILES}, published_solver="6.0.4",
                 command=[exe.name], inputs={n:sha(case/n) for n in input_names()},
                 observed_accuracy_assessed=False, fusion=False)
    def save():
        (work/"audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n",
                                       encoding="utf8", newline="\n")
    save()
    with (work/"stdout.log").open("xb") as stream:
        proc = subprocess.run([str(exe.resolve(strict=True))], cwd=case, stdout=stream,
                              stderr=subprocess.STDOUT, timeout=1800)
    raw = (work/"stdout.log").read_text(encoding="ascii",errors="replace")
    audit.update(exit=proc.returncode, normal="Normal termination of simulation" in raw,
                 stdout_sha256=sha(work/"stdout.log"))
    save()
    if proc.returncode or not audit["normal"]:
        raise RuntimeError("Check MODFLOW stdout and simulation listing")
    if audit["inputs"] != {n:sha(case/n) for n in input_names()}:
        raise ValueError("Simulation modified source files")
    listing = (case/(MODEL+".lst")).read_text(encoding="ascii",errors="replace")
    budget = re.findall(r"PERCENT DISCREPANCY\s*=\s*([-+.0-9Ee]+)", listing)
    if len(budget)!=2 or not np.isfinite(list(map(float,budget))).all():
        raise ValueError("Missing MODFLOW 6 budget")
    domain = np.loadtxt(case/(MODEL+".idomain"),dtype=np.int32)
    audit.update(executed_version=re.search(r"VERSION\s+([\d.]+)",raw).group(1),
                 discrepancy_percent=list(map(float,budget)), listing_sha256=sha(case/(MODEL+".lst")),
                 head_sha256=sha(case/(MODEL+".hds")), published_head_sha256=sha(work/"usgs.hds"),
                 budget_sha256=sha(case/(MODEL+".cbc")))
    save()
    audit["against_published_simulation"] = compare(read_head(work/"usgs.hds"),
                                                    read_head(case/(MODEL+".hds")), domain)
    save()
    audit["wells"] = wells(data)
    save()
    print(audit["against_published_simulation"],audit["wells"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data","work","exe"):
        parser.add_argument(name,type=Path)
    main(**vars(parser.parse_args()))
