"""Check saved CAPTEX evidence on hosts without the optional Windows solvers."""
import csv
import json

import numpy as np
import pytest

from tools.downstream import captex7_native as run


def read_rows(path):
    with path.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["hours"] = int(r["hours"])
        for key in ("model_pg_m3","measured_pg_m3"):
            r[key] = float(r[key])
            assert 0 <= r[key] < float("inf")
    return rows


def fingerprint(path):
    text = path.read_text(encoding="ascii").replace("\nNONE\n","\nNONE    \n")
    return run.native.arl.sha(text.replace("\n","\r\n").encode("ascii"))


@pytest.mark.parametrize("number,total,n,soundings", [(1,182,63,223),(3,147,61,227)])
def test_forcing_and_real_receptor_pairs(number,total,n,soundings):
    folder = run.ROOT/"captex7"/f"release{number}"
    event = run.Release(number)
    archive = json.loads((folder/"audit.json").read_bytes())
    assert archive["policy_sha256"] == run.POLICY
    assert archive["release"] == event.number and archive["source_kg"] == event.kg
    assert archive["observed_sha256"] == event.sha
    assert archive["hours"] == 24 and len(archive["awrf_sha256"]) == 25
    assert archive["radiosonde_levels"] == soundings
    assert archive["met_hours"] == len(event.clock)
    assert [r["case"] for r in archive["runs"]] == list(run.c.CASES)
    reference = None
    for record in archive["runs"]:
        name = record["case"]
        hashes = record["sha256"]
        assert hashes["CALPUFF.EXE"] == run.native.ENGINE_HASH
        assert hashes["CALMET.EXE"] == run.c.CALMET_SHA
        for ident in run.c.UPPER:
            assert fingerprint(folder/f"U{ident}.txt") == hashes[f"U{ident}.DAT"]
        assert fingerprint(folder/name/"SURF.txt") == hashes["SURF.DAT"]
        rows = read_rows(folder/name/"paired.csv")
        pairs = {(r["station"],r["start_utc"],r["hours"]): r["measured_pg_m3"] for r in rows}
        assert len(pairs) == len(rows) == total
        if reference is None:
            reference = pairs
        assert pairs == reference
        stats = run.stats(rows)
        assert stats["stations"] == n
        assert stats == pytest.approx(record["sections"]["full"])
        if number == 1:
            result = run.review(name, rows)
            assert result["original"]["windows"] == 110
            assert result["additional"]["windows"] == 72
            for part, scores in result.items():
                assert scores == pytest.approx(record["sections"][part])
    for key in ("CPUF.INP", "CMET.INP", "GEO1KM.DAT"):
        assert len({r["sha256"][key] for r in archive["runs"]}) == 1
    for key in ("SURF.DAT", "CMET.DAT", "CPUF.CON"):
        assert len({r["sha256"][key] for r in archive["runs"]}) == 3


def test_reject_unverified_release_or_partial_window():
    with pytest.raises(ValueError):
        run.Release(2)
    event = run.Release(3)
    field = np.arange(24).reshape(24,1)
    rows = list(run.pairs(["A"], {("A",event.start,3):0.}, field, event))
    assert rows[0]["model_pg_m3"] == 1.
    for time in [event.end-2*run.HOUR,event.start-run.HOUR,event.start+run.HOUR/2]:
        with pytest.raises(ValueError):
            list(run.pairs(["A"], {("A",time,3):0.}, field, event))


def test_delivery_does_not_fit_another_weight_to_receptor_labels():
    values = run.weather(np.ones((25,3)),np.full((25,3),3.))
    np.testing.assert_array_equal(values["reviewed"][:,:2],values["grid"][:,:2])
    np.testing.assert_array_equal(values["reviewed"][:,2],values["blend"][:,2])
    with pytest.raises(ValueError):
        run.weather(np.ones((25,3)),np.full((24,3),3.))
