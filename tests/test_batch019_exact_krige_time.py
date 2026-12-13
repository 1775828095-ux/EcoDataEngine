"""A verified 3-D station snapshot already at the requested time must not be sliced."""
from dataclasses import replace

import numpy as np
import pytest

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_areal_support_boundaries import operation, run
from test_selected_kriging_level_consumers import U3, base
from test_workflow_spatial_gap49 import TIME


def test_executed_universal3d_exact_utc_selection_keeps_all_actual_levels_and_skips():
    c,_=base()
    c=replace(c,parameters=dict(c.parameters,target_z=[150.,350.]))
    a=operation("a",U3,["source:0"])
    b=operation("b","bridge.select_time",["a"],timestamps=[str(TIME)])
    prior=run(c,a)
    assert prior.x.dims==("z","lat","lon") and prior.time.values==TIME
    assert np.isfinite(prior.x).all() and artifact(prior,"verified.nc","x")[0][1]
    with pytest.raises(DAGError) as skip:
        run(c,a,b)
    assert skip.value.details["kind"]=="no_new_information"
    reason=skip.value.details["no_operation"]
    assert reason["reason_code"]=="EXACT_SINGLE_UTC_KRIGING_SNAPSHOT"
    assert reason["executed"] is False and reason["retained_heights_m"]==[150.,350.]
    assert skip.value.trace[-1]["status"]=="SKIPPED_NO_NEW_INFORMATION"
    with pytest.raises(DAGError,match="labelled time"):
        run(c,a,dict(b,parameters=dict(timestamps=[str(TIME+np.timedelta64(1,'h'))])))
    with pytest.raises(DAGError,match="labelled time"):
        run(replace(c,sources=(EcoDataBundle(prior),)),dict(b,parents=["source:0"]))
