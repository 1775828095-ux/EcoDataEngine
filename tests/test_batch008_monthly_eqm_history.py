"""Exact batch 8 #24 and a narrow monthly guard, without new desktop time semantics."""
from io import BytesIO
import numpy as np
import pytest
import xarray as xr

from ecodata.desktop.pair_processing import artifact
from test_batch005_monthly_quantile_guard import A, VAR, MODEL, ready, graph, ctx

EQM="bias.xsdba_eqm"

def test_real_calendar_months_and_nontrivial_xclim_a_dependency_in_eqm(ready):
    _,pipe,raw,monthly,hist,ref=ready
    history=dict(historical_simulation=hist[VAR].assign_attrs(split="train"),
                 training_reference=ref[VAR].assign_attrs(split="train"),calibration_source_id=MODEL)
    result=pipe.run_graph(ctx(raw[0],**history),graph(EQM),auto_bridge=False)
    output=result.data.dataset
    assert [x["algorithm"] for x in result.report["graph"]["nodes"]]==[A,EQM]
    assert result.report["connection"]["status"]=="QUALITY_ACCEPTED"
    assert output[VAR].shape==(24,2,2) and np.isfinite(output[VAR]).all()
    stages=result.report["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    assert stages["training_samples"]==36 and stages["application_samples"]==24
    assert stages["training_application_overlap"]==0
    assert not np.allclose(output[VAR].values,monthly[VAR].values)
    shifted=raw[0].copy(deep=True)
    shifted[VAR].values[0,0,1]+=3.1
    after=pipe.run_graph(ctx(shifted,**history),graph(EQM),auto_bridge=False).data.dataset
    other=(after[VAR]-output[VAR]).values.copy()
    assert abs(other[0,0,1])>.01
    other[0,0,1]=0
    np.testing.assert_allclose(other,0.,atol=1e-9)
    file,_=artifact(output,"eqm-with-real-months.nc",VAR)
    with xr.open_dataset(BytesIO(file[1])) as check:
        xr.testing.assert_allclose(check[VAR],output[VAR])
        np.testing.assert_array_equal(check.time_bounds.values,monthly.time_bounds.values)


def test_monthly_eqm_rejects_real_daily_history_not_just_differently_named_fields(ready):
    _,pipe,raw,monthly,_,_=ready
    params=dict(historical_simulation=raw[1][VAR].assign_attrs(split="train"),
                training_reference=raw[2][VAR].assign_attrs(split="train"),calibration_source_id=MODEL)
    g=dict(nodes=[dict(id="b",algorithm=EQM,parents=["source:0"],parameters=dict(nquantiles=10,adjustment_kind="+"))],output="b")
    with pytest.raises(Exception,match="not native daily values"):
        pipe.run_graph(ctx(monthly,**params),g,auto_bridge=False)
