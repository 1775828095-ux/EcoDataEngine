"""Independent checks for the one-hour secondary CAMx restart experiment."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools.downstream import camx_restart_score as score

study, native, aqs = score.study, score.native, score.aqs


def cell(name, margin=4):
    return next((r, c) for r in range(margin, 20) for c in range(margin, 20)
                if study.split_name(r, c) == name)


def test_frozen_groups_never_cross_previous_holdout():
    for r in range(1, 90):
        for c in range(1, 157):
            expected = {"evaluation": {"held"}, "review": {"confirmation"},
                        "development": {"source", "selection"}}[aqs.role(r, c)]
            assert study.split_name(r, c) in expected


@pytest.mark.parametrize("role", ["held", "selection", "confirmation"])
def test_no_non_source_increment(role):
    r, c = cell(role)
    with pytest.raises(ValueError, match="Only"):
        study.increments(pd.DataFrame(dict(row_0=[r], col_0=[c], observed_ppb=[44.])), np.ones((30, 30)))


def test_same_hour_cell_innovations_and_radius():
    r, c = cell("source")
    observations = pd.DataFrame(dict(row_0=[r, r], col_0=[c, c], observed_ppb=[52., 48.]))
    background = np.full((30, 30), 40.)
    residual = study.increments(observations, background)
    assert residual[r, c] == 10.
    assert residual[r+3, c] == pytest.approx(10., abs=1e-14)
    assert residual[r+3, c+1] == 0.
    assert np.count_nonzero(residual) == 29
    assert (background == 40.).all()


def test_native_outer_ring_protected(tmp_path):
    values = np.ones((91, 158))
    altered = values.copy()
    altered[0, 70] += 1
    with pytest.raises(ValueError, match="outer ring"):
        study.save_arm(tmp_path, tmp_path / "missing", tmp_path / "target", altered, values, values[None])


def test_review_must_precede_evaluation(tmp_path):
    (tmp_path / "review").mkdir()
    (tmp_path / "review/decision.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="pre-evaluation"):
        score.locked_review(tmp_path)


def test_match_uses_all_sites_and_positive_bias_means_model_higher():
    pairs = pd.DataFrame(dict(row_0=[1, 2], col_0=[2, 1], observed_ppb=[20., 30.]))
    fields = {arm: np.full((3, 3), 30.) for arm in native.ARMS}
    fields["trial"][1, 2] = 15.
    data = score.score(fields, pairs).set_index("arm")
    assert data.loc["original", "bias_ppb"] == 5
    assert data.loc["trial", "rmse_ppb"] == pytest.approx(np.sqrt(12.5))
    assert data.loc["trial", "lower_abs_error_sites"] == 1
    assert data.loc["default", "equal_abs_error_sites"] == 2
    fields["trial"][2, 1] = np.nan
    with pytest.raises(ValueError, match="Incomplete"):
        score.score(fields, pairs)


def test_weighted_ozone_estimates():
    dims = ("site",)
    coords = dict(site=["a", "b"], lat=("site", [35., 36.]), lon=("site", [-95., -94.]))
    bg = study.field([35., 20.], coords, dims)
    aux = study.field([15., 30.], coords, dims)
    for weight in study.SHARES:
        result, status = study.blend(bg, aux, weight)
        np.testing.assert_allclose(result, weight * bg + (1-weight) * aux)
        assert status == "PASS"
    with pytest.raises(ValueError, match="weight"):
        study.blend(bg, aux, .42)


def test_master05_history_and_wrong_hour():
    if not os.environ.get("CAMX_PUBLIC_DATA"):
        pytest.skip("Optional master05 archive")
    root = Path(os.environ["CAMX_PUBLIC_DATA"])
    if not (root / "public740/runs/master05/aqs/pairs.csv").exists():
        pytest.skip("Optional first-hour archive")
    run, receipt = native.source(root)
    path = run / "outputs" / (native.PREFIX + "avrg.grd01.nc")
    sites = study.held_metadata(run)
    with pytest.raises(ValueError, match="average"):
        score.read_hour(path, sites, False)
    groups = study.history(run, native.public.read_ozone(path, 10, 1, 1)[0, 0])
    assert {k: len(g) for k, g in groups.items()} == {"source": 456, "selection": 202, "confirmation": 249}
    assert not set(pd.concat(groups.values()).site) & set(sites.site)
    assert receipt["completed"]


def test_real_restart_outputs():
    if not (os.environ.get("CAMX_PUBLIC_DATA") and os.environ.get("CAMX_RESTART_DATA")):
        pytest.skip("Optional complete native replay")
    work = Path(os.environ["CAMX_RESTART_DATA"])
    fields, sites, evidence = score.validate(Path(os.environ["CAMX_PUBLIC_DATA"]), work)
    assert evidence["review_default"] == "original"
    assert np.array_equal(fields["default"], fields["original"])
    for name in ("fixed", "full", "trial"):
        assert evidence["inputs"][name]["cells_changed"] == 4154
        assert evidence["runs"][name]["vs_original"]["changed_cells"] > 0
    assert len(sites) == 237
    decision = json.loads((work / "review/decision.json").read_bytes())
    assert decision["gates"]["full"]["status"] == "CONFIRMATION_FAILED"
    assert decision["gates"]["original"]["status"] == "TRIAL_AVAILABLE"
