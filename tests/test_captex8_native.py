"""Audit archived native inputs and all paired windows without requiring Windows solvers."""
import csv
from datetime import datetime
import json
from collections import Counter

import numpy as np
import pytest

from tools.downstream import captex8_native as study


def digest(path):
    content = path.read_text(encoding="ascii").replace("\nNONE\n", "\nNONE    \n")
    return study.arl.sha(content.replace("\n", "\r\n").encode("ascii"))


def test_volume_hour_boundaries_and_solver_mass():
    event = study.Release(2)
    profile = study.hourly_fraction(event)
    assert np.flatnonzero(profile).tolist() == [17,18,19,20]
    np.testing.assert_allclose(profile[17:21], [55/60,1,1,5/60])
    summary = ("volume source: CAPTEX2 number: 1\nqvl1 = 18.6111107\n"
               "emission factors for species: PMCH\nIVARY = 1\n"
               + " ".join(f"{f:.3f}" for f in profile)+"\n")
    assert study.check_source(summary,event) == pytest.approx(201)
    for change in [summary.replace("0.083","0.000"), summary.replace("18.61","19.61")]:
        with pytest.raises(ValueError):
            study.check_source(change,event)
    four = study.hourly_fraction(study.Release(4))
    assert np.flatnonzero(four).tolist() == [16,17,18]
    assert four.sum()==3
    with pytest.raises(ValueError):
        study.Release(5)


@pytest.mark.parametrize("number,sites,three,six,positive,levels",[
    (2,49,48,79,41,197), (4,59,80,109,51,201)
])
def test_native_archive(number,sites,three,six,positive,levels):
    e = study.Release(number)
    folder = study.ROOT/"captex8"/f"release{number}"
    audit = json.loads((folder/"audit.json").read_bytes())
    assert audit["release"] == number
    assert audit["policy_sha256"] == study.prior.POLICY
    assert audit["source_kg"] == e.kg
    assert audit["observed_sha256"] == e.sha
    assert audit["hours"] == 24 and audit["met_hours"] == len(e.clock)
    assert audit["actual_release_utc"] == str(e.actual)
    np.testing.assert_array_equal(study.hourly_fraction(e),audit["hour_factors"])
    assert audit["upper"] == list(e.upper)
    assert audit["sounding_utc"] == list(map(str,e.sondes))
    assert audit["radiosonde_levels"] == levels
    if number==4:
        assert audit["upper"] == ["72425","72520","72528"]
        assert audit["profile_sha256"] == list(study.RECORDS)
        assert "USM00074570-data.txt.zip" not in audit["archive_sha256"]
        assert len([r for r in audit["surface_flags"] if r["sky"]==9999]) == 1
        assert len([r for r in audit["surface_flags"] if r["precip"]==9999]) == 2
    with (study.ROOT/"captex_surface.csv").open(encoding="utf8") as f:
        hashes = {r["time_utc"]:r["sha256"] for r in csv.DictReader(f) if int(r["release"])==number}
    expected = [d.isoformat()+"Z" for d in e.clock[-25:]]
    assert audit["awrf_sha256"] == {d:hashes[d] for d in expected}
    runs = audit["runs"]
    assert [r["case"] for r in runs] == list(study.met.CASES)
    for code in e.upper:
        path = folder/f"U{code}.txt"
        records = [s for s in path.read_text().splitlines() if s.startswith("   6201")]
        assert [s[12:17] for s in records] == [code]*5
        assert [s[20:30] for s in records] == [f"{d.year:4d}{d.month:2d}{d.day:2d}{d.hour:2d}" for d in e.sondes]
        for r in runs:
            assert r["sha256"][f"U{code}.DAT"] == digest(path)
    for key in ("GEO1KM.DAT","CMET.INP","CPUF.INP"):
        assert len({r["sha256"][key] for r in runs})==1
    for key in ("SURF.DAT","CMET.DAT","CPUF.CON"):
        assert len({r["sha256"][key] for r in runs})==3
    reference = None
    forcing = {}
    for r in runs:
        location = folder/r["case"]
        assert r["solver_kg"] == pytest.approx(e.kg,abs=.001)
        assert r["sha256"]["CALPUFF.EXE"] == study.prior.native.ENGINE_HASH
        assert r["sha256"]["CALMET.EXE"] == study.met.CALMET_SHA
        assert r["sha256"]["SURF.DAT"] == digest(location/"SURF.txt")
        lines = (location/"SURF.txt").read_text(encoding="ascii").splitlines()[10:]
        assert lines[::6] == [d.strftime("%Y %j %H") for d in e.clock]
        forcing[r["case"]] = lines
        with (location/"paired.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        matched = {}
        for row in rows:
            d = datetime.strptime(row["start_utc"],"%Y-%m-%dT%H:%M:%SZ")
            length = int(row["hours"])
            assert e.actual <= d < d+length*study.HOUR <= e.end
            for field in ("measured_pg_m3","model_pg_m3"):
                row[field] = float(row[field])
                assert 0 <= row[field] < float("inf")
            matched[row["station"],d,length] = row["measured_pg_m3"]
        assert len(matched)==len(rows)==three+six
        assert Counter(key[2] for key in matched)=={3:three,6:six}
        if reference is None:
            reference = matched
        assert matched==reference
        scores = study.prior.stats(rows)
        assert scores["stations"] == sites and scores["measured_positive"] == positive
        assert scores == pytest.approx(r["metrics"])
    # The locked policy changes FFO temperature only. All other measurements
    # including neighbouring stations and warm-up data must be identical.
    for idx, (raw, blend, reviewed) in enumerate(zip(*(forcing[k] for k in study.met.CASES),strict=True)):
        if idx//6 <= e.warmup or idx%6 != 1:
            assert raw == blend == reviewed
        else:
            a,b,d = raw.split(),blend.split(),reviewed.split()
            assert d[:2] == a[:2] and d[4] == b[4]
            assert a[2:4]+a[5:] == b[2:4]+b[5:] == d[2:4]+d[5:]
