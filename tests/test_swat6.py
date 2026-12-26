"""The experimental inputs must remain distinct from the published hindcast."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools/downstream"))
try:
    from swat6_area import ARMS, DRY, HUC, ROOT, average, coverage, rows
    from swat6_catalog import canonical
    from swat6_report import differences
finally:
    sys.path.pop(0)


def test_only_title_changes():
    assert canonical(b"atmo_cli Test of metadata\r\n1960 60\r\n")==b"atmo_cli\r\n1960 60\r\n"
    with pytest.raises(ValueError):
        canonical(b"atmo_cli UNSUPPORTED\n1960 61\n")


def test_unequal_overlap_and_shifted_grid():
    pytest.importorskip("shapely")
    affine=pytest.importorskip("affine").Affine
    rings=[[(0,0),(1.5,0),(1.5,1),(0,1),(0,0)]]
    a=coverage(rings,affine(1,0,0,0,-1,1),(1,2))
    b=coverage(rings,affine(1,0,-.5,0,-1,1),(1,2))
    assert average(np.array([[1.,4.]]),a)==pytest.approx(2.)
    assert average(np.array([[1.,4.]]),b)==pytest.approx(3.)
    with pytest.raises(ValueError):
        coverage(rings,affine(1,0,0,0,-1,1),(1,1))


@pytest.mark.parametrize("bad",[np.nan,np.inf,-1.])
def test_missing_cell_never_dropped(bad):
    with pytest.raises(ValueError):
        average(np.array([[bad,1.]]),[(0,0,1.),(0,1,2.)])


def test_matching_evaluation_window():
    data=pd.DataFrame(dict(eligible=[1,0],observed=[3.,np.nan],**{k:[3.,2.] for k in ARMS}))
    altered=data.copy()
    altered.loc[0,"eligible"]=0
    with pytest.raises(ValueError):
        differences(data,altered)
    with pytest.raises(ValueError):
        differences(data,data.iloc[::-1])


def test_sensitivity_is_one_gauge_and_year():
    scores=rows(ROOT/"scores.csv")
    logs=rows(ROOT/"receipts.csv")
    assert len(scores)==len(logs)==15
    assert len({r["atmo_sha256"] for r in logs})==3
    assert len({r["observations_sha256"] for r in logs})==1
    assert len({r["policy_sha256"] for r in logs})==1
    assert all(r["exit"]=="0" and r["huc"]==HUC for r in logs)
    assert {r["n"] for r in scores}=={"354"}
    assert {r["site"] for r in scores}=={"07016500"}
    for name in ["point_particle",*DRY]:
        group=[r for r in logs if r["scenario"]==name]
        assert len({r["atmo_sha256"] for r in group})==1
        assert {r["arm"] for r in group}==set(ARMS)
        assert len({r["run"] for r in group})==5


def test_dry_speciation_holds_wet_constant():
    z=rows(ROOT/"atmosphere.csv")
    assert len(z)==3*20
    for key in ("nh4_wet","no3_wet","nh4_dry","no3_dry"):
        a,b=({r["zone"]:float(r[key]) for r in z if r["scenario"]==kind} for kind in DRY)
        assert (a==b)==key.endswith("_wet")


def test_manifest_count_and_separate_simulation_end():
    meta=json.loads((ROOT/"archive.json").read_bytes())
    results=rows(ROOT/"manifest_check.csv")
    assert meta["published_basins"]==2121 and len(results)==132
    assert meta["last"]==2019 and meta["sim_last"]==2025
    assert meta["matched"]==sum(r["payload_matches"]=="True" for r in results)
    for row in results:
        equal=row["with_v9_title"]==row["figshare_v9"]
        assert equal==(row["payload_matches"]=="True")
        assert row["last_verified_year"]==("2019" if equal and row["routed_replacement"]=="False" else "")
