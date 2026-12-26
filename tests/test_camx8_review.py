from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools.downstream import camx8_review as review


def test_published_panel_and_both_comparisons():
    panel,tables = review.locked_panel()
    path = Path(__file__).resolve().parents[1] / "docs/validation/downstream/followup/camx8review"
    for key, table in tables.items():
        pd.testing.assert_frame_equal(pd.read_csv(path/(key + ".csv")), table, rtol=0, atol=1e-10)
    assert tables["grids"].sites.value_counts().to_dict() == {1:99, 2:23, 3:3, 4:2}
    assert tables["sites"].default_minus_original.eq(0).all()
    summary = tables["summary"].set_index(["unit","arm","control"])
    assert summary.at[("sites","default","fixed"),"worse"] == 123
    assert summary.at[("grids","trial","original"),"improved"] == 95
    np.testing.assert_allclose(summary.at[("grids","trial","original"),"overall_delta_ppb"],
                               -0.202263,atol=1e-6)


def test_grid_weighting_keeps_site_errors():
    # Two sites on one cell have opposite residuals. Their errors must not cancel.
    panel = pd.DataFrame(dict(site=["a","b","c"],row_0=[2,2,3], col_0=[0,0,1],
                              observed_ppb=[0.,4.,2.]))
    for arm in review.prior.ARMS:
        panel[arm+"_ppb"] = 2.
    a = review.compare(panel)
    assert a["grids"].default_rmse_ppb.tolist() == [2.,0.]
    np.testing.assert_allclose(a["summary"].query('unit == "grids"').rmse_ppb, np.sqrt(2))
    np.testing.assert_allclose(a["summary"].query('unit == "sites"').rmse_ppb, np.sqrt(8/3))


def test_trial_cannot_replace_delivery():
    panel = review.prior.load_panel()
    panel["default_ppb"] = panel.trial_ppb
    with pytest.raises(ValueError,match="default"):
        review.compare(panel)
