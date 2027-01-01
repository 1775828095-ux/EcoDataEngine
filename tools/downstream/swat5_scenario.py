"""Two explicitly hypothetical atmospheric inputs for 2020, never engine files."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from swat5_forcing import ROOT
from swat_forcing_coverage import SPECIES, parse_annual
from swat_native import digest
from swat_round3 import rows, table
from swat_tdep_pilot import sample, verify_grids

SCENARIO = "constant_2016_2019_extended_not_observed"
PREVIOUS = ROOT.parent / "swat4"


def constant(years):
    """Require an exact constant in both outer blocks of the declared archive."""
    v = np.asarray(years, dtype=float)
    if (v.shape != (60,) or not np.isfinite(v).all() or np.min(v) < 0
            or not np.all(v[:40] == v[0]) or not np.all(v[56:] == v[0])):
        raise ValueError("Not the original repeated-value pattern")
    return float(v[-1])


def compare(archive, grids, out):
    verify_grids(grids)
    inputs = []
    stations = set()
    coverage = rows(PREVIOUS / "coverage.csv")
    for row in coverage:
        h = row["huc"]
        path = archive / "basins" / (h + ".zip")
        if digest(path) != row["input_zip"]:
            raise ValueError("Different upstream project")
        with ZipFile(path) as z:
            first, last, weather, _ = parse_annual(z.read("atmo.cli"), archival=True)
            if first != 1960 or last != 2019 or len(weather) != int(row["stations"]):
                raise ValueError("Changed year count or network")
            for key, series in weather.items():
                if key in stations or not key.startswith(h):
                    raise ValueError("Duplicate or misplaced station")
                stations.add(key)
                with z.open(key + ".pcp") as f:
                    if next(f).strip().decode() != key + ".pcp" or next(f).split()[2:4] != [b"LAT", b"LONG"]:
                        raise ValueError("Different station coordinates")
                    _, _, lat, lon, _ = next(f).split()
                inputs.append((h, key, series, (float(lon), float(lat))))
    if len(coverage) != 30 or len(inputs) != 1161:
        raise ValueError("Unexpected network")
    samples = sample(grids, [row[3] for row in inputs], 2020)
    pilot = {(r["huc"], r["zone"]): r for r in rows(PREVIOUS / "2020/forcing.csv")}
    report, checked = [], set()
    for (h, key, series, _), values in zip(inputs, samples, strict=True):
        for label, value in zip(SPECIES, values, strict=True):
            published = series[label]
            extension = constant(published)
            reference = round(value, 9)
            if (h, key) in pilot:
                prior = pilot[h, key]
                if (float(prior["nam_2019_" + label]) != published[59]
                        or float(prior["epa_2020_" + label]) != reference):
                    raise ValueError("Previous sensitivity sample changed")
                checked.add((h, key))
            report.append(dict(huc=h, zone=key, field=label,
                               unit="mg-N/L" if label.endswith("_wet") else "kg-N/ha/y",
                               mean_2000_2015=round(float(np.mean(published[40:56])), 9),
                               nam_2019=published[59], scenario=SCENARIO, observed_2020=False,
                               constant_2020=extension, epa_tdep_2020=reference,
                               constant_minus_epa=round(extension-reference, 9)))
    if checked != set(pilot):
        raise ValueError("Not all earlier sites verified")
    summary = []
    for field in SPECIES:
        subset = [r for r in report if r["field"] == field]
        delta = np.array([r["constant_minus_epa"] for r in subset])
        summary.append(dict(field=field, unit=subset[0]["unit"], zones=len(subset),
                            constant_mean=round(float(np.mean([r["constant_2020"] for r in subset])), 9),
                            epa_mean=round(float(np.mean([r["epa_tdep_2020"] for r in subset])), 9),
                            mean_absolute_difference=round(float(np.mean(np.abs(delta))), 9),
                            observed_count=0))
    table(out / "scenario_2020.csv", report)
    table(out / "scenario_summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "grids", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    compare(args.archive, args.grids, args.out)
