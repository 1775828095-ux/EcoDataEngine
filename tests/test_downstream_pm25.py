"""Check station disjointness, scores from immutable outputs, and release decisions."""
import hashlib
import json

import pandas as pd
import pytest

from tools.downstream import pm25_audit as audit

ROOT = audit.HERE


def test_paired_new_site_panel_and_score_ledger():
    repeated = audit.report(ROOT)
    assert len(repeated) == 4*2*7
    pd.testing.assert_frame_equal(pd.read_csv(ROOT/"summary.csv"), repeated, atol=1e-8, rtol=1e-9)
    baseline = None
    for name in ("prior-root","post-root"):
        manifest = json.loads((ROOT/(name+".json")).read_bytes())
        for key,file in (("plan","pm25_plan.md"),("review","root_review_plan.md")):
            raw = (ROOT.parent/file).read_bytes().replace(b"\r\n",b"\n")
            assert manifest[key] == hashlib.sha256(raw).hexdigest()
        if baseline is not None:
            assert manifest["panel"] == baseline
        baseline = manifest["panel"]
        for i,year in enumerate((2024,2025,2023,2022)):
            assert baseline[str(year)]["excluded"] == 189 + 48*i
        assert len(manifest["runs"]) == 28
        panel = repeated[repeated.version.eq(name)].set_index(["year","mode","arm"])
        for row in manifest["runs"]:
            score = panel.loc[row["year"],row["mode"],row["arm"]]
            assert score.releases == row["products"]
            assert score.site_days == row["base"]["records"] == 960
            for field in ("base","idw","uniform","candidate","default_rule"):
                assert row[field]["rmse"] == pytest.approx(score[field+"_rmse"],abs=1e-6)
                assert row[field]["severe"] == score[field+"_severe"]


def test_new_annual_panels_keep_rejected_groups_out_of_products():
    cases = audit.load(ROOT/"post-root.csv").reset_index()
    new = cases[cases.year.lt(2024) & cases["mode"].eq("auto") & cases.arm.eq("combined")]
    reviewed = new[new.root_sent.notna()]
    assert len(new) == 32 and len(reviewed) == 2
    assert reviewed.audit_status.eq("failed").all() and reviewed.audit_count.eq(60).all()
    assert not new["product"].any()
    assert new.default_rule_changed.sum() == 0
    approved = cases[cases["product"]]
    assert set(approved.arm) == {"balanced","random"}
    assert approved[["year","site"]].drop_duplicates().values.tolist() == [[2024,5]]
    assert approved.default_rule_severe.eq(2).all()
