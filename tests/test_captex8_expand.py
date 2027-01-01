"""Audit archived native inputs and all paired windows without requiring Windows solvers."""
import csv
from datetime import datetime
import json
from collections import Counter

import numpy as np
import pytest

from tools.downstream import captex8_expand as study


def digest(path):
    content = path.read_text(encoding="ascii").replace("\nNONE\n", "\nNONE    \n")
    return study.arl.sha(content.replace("\n", "\r\n").encode("ascii"))


def test_sudbury_release_profiles():
    a = study.prev.hourly_fraction(study.Release(5))
    assert a.sum() == 3 and a[3:7].tolist() == [.25,1.,1.,.75]
    b = study.prev.hourly_fraction(study.Release(7))
    assert b.sum() == 3 and b[6:9].tolist() == [1.,1.,1.]
    with pytest.raises(ValueError):
        study.Release(4)


@pytest.mark.parametrize("number,sites,three,six,positive,levels",[
    (5,56,0,100,24,303), (7,57,105,126,38,314)
])
def test_native_archive(number,sites,three,six,positive,levels):
    e = study.Release(number)
    folder = study.ROOT/"captex8expand"/f"release{number}"
    audit = json.loads((folder/"audit.json").read_bytes())
    assert audit["release"] == number
    assert audit["policy_sha256"] == study.prior.POLICY
    assert audit["source_kg"] == e.kg
    assert audit["observed_sha256"] == e.sha
    assert audit["hours"] == 24 and audit["met_hours"] == len(e.clock)
    assert audit["actual_release_utc"] == str(e.actual)
    np.testing.assert_array_equal(study.prev.hourly_fraction(e),audit["hour_factors"])
    assert audit["upper"] == list(e.upper)
    assert audit["sounding_utc"] == list(map(str,e.sondes))
    assert audit["radiosonde_levels"] == levels
    assert audit["upper"] == ["72734","72520","72528"]
    assert audit["surface"][0]=="717300-99999"
    assert set(audit["new_sources"]) == {"USM00072734-data.txt.zip","717300-99999-1983.gz"}
    assert audit["sudbury_grid"]["distance_km"] == pytest.approx(4.397,abs=.001)
    assert len([r for r in audit["surface_flags"] if r["sky"]==9999]) == (1 if number==5 else 2)
    assert len([r for r in audit["surface_flags"] if r["precip"]==9999]) == 3
    with (study.ROOT/"captex_surface.csv").open(encoding="utf8") as f:
        hashes = {r["time_utc"]:r["sha256"] for r in csv.DictReader(f) if int(r["release"])==number}
    expected = [d.isoformat()+"Z" for d in e.clock[-25:]]
    assert audit["awrf_sha256"] == {d:hashes[d] for d in expected}
    runs = audit["runs"]
    assert [r["case"] for r in runs] == list(study.met.CASES)
    for code in e.upper:
        path = folder/f"U{code}.txt"
        records = [s for s in path.read_text().splitlines() if s.startswith("   6201")]
        assert [s[12:17] for s in records] == [code]*7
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
        assert Counter(key[2] for key in matched)==Counter({3:three,6:six})
        if reference is None:
            reference = matched
        assert matched==reference
        scores = study.prior.stats(rows)
        assert scores["stations"] == sites and scores["measured_positive"] == positive
        assert scores == pytest.approx(r["metrics"])
    # The locked policy changes YSB temperature only. All other measurements
    # including neighbouring stations and warm-up data must be identical.
    for idx, (raw, blend, reviewed) in enumerate(zip(*(forcing[k] for k in study.met.CASES),strict=True)):
        if idx//6 <= e.warmup or idx%6 != 1:
            assert raw == blend == reviewed
        else:
            a,b,d = raw.split(),blend.split(),reviewed.split()
            assert d[:2] == a[:2] and d[4] == b[4]
            assert a[2:4]+a[5:] == b[2:4]+b[5:] == d[2:4]+d[5:]
