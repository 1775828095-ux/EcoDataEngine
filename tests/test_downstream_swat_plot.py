"""Synthetic fixtures only; never write them to the paper evidence directory."""
import importlib.util
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest

path = Path(__file__).resolve().parents[1] / "tools/downstream/swat_plot.py"
spec = importlib.util.spec_from_file_location("swat_plot", path)
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)


def fixture(root):
    rows = []
    for i in range(3):
        huc = f"0710000{i}"
        dst = root / "swat" / huc
        dst.mkdir(parents=True)
        obs = np.arange(365) / 10
        frame = pd.DataFrame({"date": pd.date_range("2019-01-01", periods=365),
                              "observed": obs, "eligible": 1})
        for j, arm in enumerate(plot.ARMS):
            error = j if arm != "delivered" else i
            frame[arm] = obs + error
            rows.append({"huc": huc, "site": f"0123456{i}", "arm": arm, "n": 364, "rmse": error})
        frame.loc[21, ["eligible", "observed"]] = [0, -999]
        frame.to_csv(dst / "pairs.csv", index=False)
    pd.DataFrame(rows).to_csv(root / "metrics.csv", index=False)


def test_daily_hydrographs_and_case_deltas(tmp_path):
    fixture(tmp_path)
    cases = plot.load_cases(tmp_path, tmp_path)
    assert len(cases) == 3
    assert cases[0][:2] == ("07100000", "01234560")
    assert cases[0][2].iloc[21].isna().all()
    assert cases[0][3].delivered == cases[0][3].single
    plot.render(tmp_path, tmp_path)
    for svg in ("hydrographs.svg", "rmse_changes.svg"):
        xml = ElementTree.parse(tmp_path / svg)
        assert xml.getroot().tag.endswith("svg")
        text = (tmp_path / svg).read_text(encoding="utf8")
        for huc, site, *_ in cases:
            assert huc in text and site in text


def test_mismatched_metrics_rejected(tmp_path):
    fixture(tmp_path)
    path = tmp_path / "metrics.csv"
    frame = pd.read_csv(path, dtype={"huc": str, "site": str})
    frame.loc[0, "rmse"] = 1
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="metrics disagree"):
        plot.load_cases(tmp_path, tmp_path)
