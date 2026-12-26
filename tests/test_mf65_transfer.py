"""Regression tests for the cross-basin transfer sensitivity, without running the solver."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from tools.downstream import mf65_transfer as t

OUT = Path(__file__).resolve().parents[1]/"docs/validation/downstream/followup/mf65"


def read(name):
    return json.loads((OUT/name).read_bytes())


def test_reject_diagonal_disconnected_and_double_assigned_cells():
    a = np.array([[t.TARGET, 0], [0, 0]])
    b = np.array([[0, 0], [0, t.AUX]])
    with pytest.raises(ValueError, match="connected"):
        t.connected(a, b, (0,0))
    b[0,1] = t.AUX
    mask, nearest, distance = t.connected(a, b, (0,0))
    assert mask.sum() == 1 and distance == 250 and nearest == (0,1)
    b[0,0] = t.AUX
    with pytest.raises(ValueError, match="Overlapping"):
        t.connected(a, b, (0,0))


def test_hk_rewrite_is_local_and_preserves_all_other_cells(tmp_path):
    path = tmp_path/"grid.hk"
    path.write_bytes(b" 1.00000000e+00  1.00000000e+00\n 1.00000000e+00  1.00000000e+00\n")
    mask = np.array([[False, True],[False, False]])
    with pytest.raises(ValueError, match="Invalid"):
        t.write_fixed(path, mask, 1, -0.5)
    assert t.write_fixed(path, mask, 1, 2) == 1.5
    np.testing.assert_equal(np.loadtxt(path), [[1,1.5],[1,1]])


def test_receipts_are_separate_and_changed_only_the_fixed_k():
    fixed, actual = read("fixed.json"), read("platform.json")
    baseline = read("../mf64/baseline.json")
    for arm in (fixed, actual):
        assert arm["normal"] and arm["exit"] == 0
        assert arm["solver_sha256"] == baseline["solver_sha256"]
        assert len(arm["discrepancy_percent"]) == 2
    assert actual["inputs"] == baseline["inputs"] and not actual["changed"]
    assert fixed["changed"] == [t.K]
    assert {n for n,v in fixed["inputs"].items() if v != actual["inputs"][n]} == {t.K}
    mapping = read("mapping.json")
    assert mapping["zones"] == [t.TARGET,t.AUX] and mapping["overlapping_well_ids"] == 0
    assert fixed["k_m_day"] == pytest.approx(sum(mapping["hk_m_day"])/2)
    assert fixed["modified_cells"] == mapping["cells_in_transfer"] == 715
    assert fixed["head_sha256"] != actual["head_sha256"] == baseline["head_sha256"]


def test_well_used_once_and_never_in_platform_selection():
    review = read("review.json")
    assert review["default"] == "single" and review["review"]["decision"] == "KEEP_BASELINE"
    assert not review["review"]["confirmation_used_for_search"]
    assert review["overlap"] == 0 and review["original_gaps"] == 0
    audit = read("verification.json")
    assert audit["steady_cases"] == audit["independent_wells"] == 1
    assert audit["new_wells"] == 0 and not audit["adoption"]
    assert not audit["supplemental"]["used_watershed_k"]
    scores = audit["scores"]
    assert scores["platform"]["steady_head_m"] == scores["single"]["steady_head_m"]
    for row in scores.values():
        assert row["bias_m"] == row["steady_head_m"] - audit["observed_head_m"]
        assert row["rmse_m"] == abs(row["bias_m"])
    with (OUT/"response.csv").open(encoding="ascii") as f:
        cells = {(int(r["row0"]),int(r["col0"])):float(r["fixed_minus_single_head_m"])
                 for r in csv.DictReader(f)}
    assert len(cells) == 715 and cells[t.I, t.J] == scores["fixed"]["vs_single_head_m"]
