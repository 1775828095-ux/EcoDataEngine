"""Fixed cross-year PM10 replay. Never choose algorithms from the future period."""
import argparse
import json
from pathlib import Path

import pandas as pd

from check_air_transfer import digest, evaluate_arm, prepare, paired_risk, dr, go


def run(files, dest, *, extra=False):
    excluded = []
    dest.mkdir(parents=True)
    results = []
    detail = []
    manifest = {"source": {}, "modules": {m.__name__: digest(Path(m.__file__)) for m in (paired_risk, dr, go)}}
    years = (2023, 2024, 2025, 2022) + ((2021, 2020, 2019) if extra else ())
    for year, source in zip(years, files, strict=True):
        ids = []
        frames, info = prepare(source, year=year, exclude=excluded, identities=ids, allow_empty=year < 2022)
        for i in (0, 1):
            keys = {p[i] for p in ids}
            if len(keys) != len(ids) or keys.intersection(p[i] for p in excluded):
                raise ValueError("Reused site or coordinates")
        if len(ids) != len(frames)*3 or (year > 2022 and len(frames) != 16):
            raise ValueError("Earlier panel changed or missing stations")
        excluded.extend(ids)
        manifest["source"][year] = dict(info, sha256=digest(source))
        if not frames or year == 2023 or (extra and year >= 2022):
            continue
        # Same externally held 60 dates for every arm at this station.
        plans = [("auto", "combined"), ("tree", "combined"), ("auto", "balanced"), ("auto", "random")]
        if extra:
            plans.extend(("auto", key) for key in ("neither", "replacement", "rollback"))
        for mode, arm in plans:
            report, rows = evaluate_arm(frames, mode, arm)
            key = dict(year=year, mode=mode, arm=arm)
            print(key, report["products"], report["candidate"], flush=True)
            results.append(dict(**key, **report))
            for i, row in enumerate(rows):
                detail.append(dict(**key, site=i+1, **row))
    pd.json_normalize(detail, sep="_").to_csv(dest/"sites.csv", index=False, lineterminator="\n")
    (dest/"report.json").write_text(json.dumps(dict(manifest=manifest, runs=results),
        indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("files", nargs="+", type=Path, help="EPA 81102 zips, order 2023 2024 2025 2022 [2021 2020 2019]")
    cli.add_argument("--extra", action="store_true", help="Only evaluate the three additional years")
    cli.add_argument("--dest", required=True, type=Path)
    run(**vars(cli.parse_args()))
