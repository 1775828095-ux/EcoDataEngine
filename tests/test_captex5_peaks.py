"""Peak timing is only identified to a sampling window."""
from datetime import timedelta
import json
from pathlib import Path

import pytest

from tools.downstream import captex5_peaks as peaks


def samples(starts, obs, sim):
    keys = [("r", peaks.START + timedelta(hours=x), 3) for x in starts]
    return {c: dict(zip(keys, zip(obs, sim))) for c in peaks.CASES}


@pytest.mark.parametrize("obs,sim,left,right", [
    ([0, 0], [0, 1], "zero", "unique"),
    ([1, 1], [0, 0], "tied", "zero"),
    ([0, 1], [2, 2], "unique", "tied"),
])
def test_non_identifiable_peaks(obs, sim, left, right):
    result = next(peaks.comparisons(samples([1, 4], obs, sim)))
    assert result["observed_state"] == left
    assert result["grid_state"] == right
    assert result["grid_offset_h"] is None


def test_require_matched_continuous_support():
    short = next(peaks.comparisons(samples([1], [1], [1])))
    assert short["coverage"] == "short" and short["blend_offset_h"] is None
    gap = next(peaks.comparisons(samples([1, 7], [1, 2], [0, 1])))
    assert gap["internal_gap_h"] == 3 and gap["blend_offset_h"] is None
    with pytest.raises(ValueError, match="Overlapping"):
        next(peaks.comparisons(samples([1, 3], [1, 2], [2, 1])))
    mismatch = samples([1, 4], [1, 2], [1, 2])
    mismatch["blend"].popitem()
    with pytest.raises(ValueError, match="Inconsistent"):
        next(peaks.comparisons(mismatch))


def test_actual_peak_windows_are_truncated(tmp_path):
    evidence = Path(__file__).resolve().parents[1]/"docs/validation/downstream/followup/captex5"
    for key in peaks.CASES:
        (tmp_path/key).mkdir()
        (tmp_path/key/"paired.csv").write_bytes((evidence/key/"paired.csv").read_bytes())
    peaks.main(tmp_path)
    summary = json.loads((tmp_path/"peak_summary.json").read_text(encoding="utf8"))
    assert summary["coverage"] == {"short": 30, "constant_duration": 32}
    assert summary["common_stations"] == ["314", "316", "318"]
    assert summary["unrestricted_interior_stations"] == []
    assert summary["mean_window_offset_h"] == dict.fromkeys(peaks.CASES, 6.0)
    assert (evidence/"peak_windows.csv").read_text() == (tmp_path/"peak_windows.csv").read_text()
