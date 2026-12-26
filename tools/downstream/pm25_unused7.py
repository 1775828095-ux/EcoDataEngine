"""Select previously unused EPA station triples without evaluating any predictions.

Pass the five daily_88101_YYYY.zip archives in directory. The prior argument
locates the seven original PM10 files (defaults to the round2 workspace).
Use PYTHONPATH=src;.;tools;tools/downstream as for pm25_replay6.
"""
import csv
import json
from pathlib import Path

from check_pm25_transfer import PRIOR, digest, extend, prepare

FOLLOWUP = Path(__file__).resolve().parents[2] / "docs/validation/downstream/followup"
YEARS = (2012, 2011, 2010, 2009, 2008)
ROSTER_SHA256 = "b05f3010f429c98e6d7c14ee0681bc380f5cd2cf04ac6a7611ef4ced5e8ad99b"


def exclusions(prior):
    """Keep both donors and targets, including coordinates, out of the new panel."""
    prior = Path(prior)
    manifest = json.loads((FOLLOWUP / "updated-extra_report.json").read_bytes())
    excluded = []
    for year in PRIOR:
        ids = []
        source = prior / f"daily_81102_{year}.zip"
        frames, info = prepare(source, year=year, exclude=excluded, identities=ids,
                               allow_empty=year < 2022)
        if dict(info, sha256=digest(source)) != manifest["manifest"]["source"][str(year)]:
            raise ValueError(f"PM10 exclusion panel changed in {year}")
        extend(excluded, ids, len(frames))

    roster = FOLLOWUP / "pm6/roster.csv"
    if digest(roster) != ROSTER_SHA256:
        raise ValueError("The frozen 104-station roster changed")
    with roster.open(encoding="utf8", newline="") as stream:
        rows = csv.DictReader(stream)
        ids = [(int(r["aqs"]), (float(r["latitude"]), float(r["longitude"]))) for r in rows]
    extend(excluded, ids, 104)
    if len(excluded) != 501:
        raise ValueError("Incomplete prior exclusion panel")
    return excluded


def panel(directory, prior=None):
    """Yield all five fixed years, including any that have no eligible triple."""
    directory = Path(directory).resolve()
    excluded = exclusions(directory.parent.parent / "round2" if prior is None else prior)
    for year in YEARS:
        ids = []
        path = directory / f"daily_88101_{year}.zip"
        frames, info = prepare(path, year=year, exclude=excluded, identities=ids,
                               allow_empty=True, variable="PM25")
        info.update(excluded=len(excluded), sha256=digest(path))
        extend(excluded, ids, len(frames))
        yield year, frames, info
