"""Released values, held candidates and activation decisions must stay separate."""
from pathlib import Path

import pandas as pd
import pytest


def test_delivery_breakdown_uses_released_values_only(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/downstream"))
    import pm25_delivery_attribution as report
    monkeypatch.setattr(report, "EXPECTED", {"sample": 2})
    panel = tmp_path / "sample"
    panel.mkdir()
    stages, days = [], []
    for site, accepted in enumerate([False, True]):
        fields = dict(aqs=f"0000{site}", site=site, year=2024)
        stages.append(dict(fields, grouping_started=True, verdict="DYNAMIC_VALIDATED",
                           delivery="RECOMMENDED_WITHIN_OBSERVED_WINDOWS" if accepted else "TRIAL_AVAILABLE"))
        for i in range(60):
            candidate = 3. if i == 0 else 1.
            days.append(dict(fields, day=i, high=i==0, product=accepted, allowance=.75,
                             observed=1., background=2., candidate=candidate, delivered=candidate if accepted else 2.))
    pd.DataFrame(stages).to_csv(panel / "stages.csv", index=False)
    def write():
        pd.DataFrame(days).to_csv(panel / "daily.csv", index=False)
    write()
    only, = report.attribution(tmp_path)
    assert only["aqs"] == "00001" and only["severe"] == 1
    assert only["high_worse"] == only["high_wrong_direction"] == 1
    assert only["ordinary_improved"] == 59 and only["ordinary_worse"] == 0
    days[0]["delivered"] = 3.
    write()
    with pytest.raises(ValueError, match="inconsistent delivery"):
        list(report.attribution(tmp_path))
    days[0]["delivered"] = 2.
    days[0]["day"] = 1
    write()
    with pytest.raises(ValueError, match="unique"):
        list(report.attribution(tmp_path))
