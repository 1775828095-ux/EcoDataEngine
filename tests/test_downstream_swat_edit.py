from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools.downstream import swat_edit_sensitivity as edits

FOLDER = Path(__file__).resolve().parents[1]/"docs/validation/downstream/followup"


def test_single_day_influence_and_missing_edits():
    dates = pd.date_range("2019-01-01",periods=4)
    ref = pd.Series([0.,0.,0.,np.nan],index=dates)
    frame = pd.DataFrame({k:[1.,4.,1.,1.] for k in edits.ARMS}, index=dates)
    frame["delivered"]=[2.,0.,1.,5.]
    row = edits.diagnostics(frame,ref)
    assert row["changed"]==3 and row["scored_changes"]==2
    assert row["best_date"]=="2019-01-02" and row["worst_date"]=="2019-01-01"
    assert row["delta_sse"]==-13 and row["without_best"]>0 and row["without_worst"]<0
    with pytest.raises(ValueError):
        edits.diagnostics(frame,pd.concat([ref,ref]))


def test_no_changed_value_never_counts_as_a_benefit():
    dates=pd.date_range("2020-02-28",periods=3)
    frame=pd.DataFrame(0.,index=dates,columns=edits.ARMS)
    row=edits.diagnostics(frame,pd.Series(1.,index=dates))
    assert row["delta_sse"]==0 and row["scored_changes"]==0 and "best_date" not in row
    assert np.isnan(row["delivered_edit_mm"])


def test_swat_frozen_summary_matches_site_ledger():
    rows=pd.read_csv(FOLDER/"edit_zones.csv",dtype={"huc":str,"zone":str})
    assert not rows.duplicated(["year","zone"]).any() and len(rows)==90
    source=pd.read_csv(edits.BASE/"2020/transfer.csv",dtype={"huc":str,"zone":str})
    assert rows.groupby("zone").reference.nunique().eq(1).all()
    for year, block in rows.groupby("year"):
        frame=block.merge(source,on=["zone","huc","verdict","connected"],validate="one_to_one")
        assert len(frame)==45
        for key in ("changed","reference_days","scored_changes","delta_rmse_mm"):
            np.testing.assert_allclose(frame[key],frame[f"{key}_{year}"],atol=1e-9)
    pd.testing.assert_frame_equal(edits.summary(rows),pd.read_csv(FOLDER/"edit_impact.csv"))
