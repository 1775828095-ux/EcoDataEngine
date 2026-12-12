"""A new Detail provenance record is not a missing field, nor permission for raw filling."""
from dataclasses import replace

import numpy as np
import pytest

from ecodata.algorithms.temporal_native_grid import complete_live_detail_hours,verified_native_hourly
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run
from test_batch047_root_physical_pairs import VAR,log
from test_batch050_verified_detail_targets_and_background_noops import A,detail_setup,scope


def test_live_complete_detail_skip_is_not_admission_as_an_original_raw_time_series():
    c,d,t=detail_setup()
    b=("B","baseline.temporal_ffill",["detail"],{})
    live=scope(c,A,b)["no_operation"]
    assert live["reason_code"]=="EXACT_NATIVE_HOURLY_GRID_COMPLETE" and live["executed"] is False
    assert live["retained_values"]==216 and live["actual_detail_receipt_preserved"]
    from ecodata.algorithms.platform_search import platform_registry
    detail=platform_registry().get(A[1]).run(replace(c,parameters={**c.parameters,**A[3]})).data
    base=replace(c,sources=(detail,))
    with pytest.raises(ValueError,match="original identified"):
        verified_native_hourly(base)
    for r in ({"raster_target_times":[str(t[-1]+np.timedelta64(2,"h"))]},
              {"raster_successor_target_timestamps":[str(t[-1]+np.timedelta64(4,"h"))]},
              {"target_time_frequency":"1D"}):
        assert complete_live_detail_hours(replace(base,parameters={**base.parameters,**r}),"ffill") is None
    imported=replace(base,sources=(EcoDataBundle(detail.dataset),))
    assert complete_live_detail_hours(imported,"ffill") is None
    assert scope(imported,(b[0],b[1],["source:0"],{}))["category"]!="no_new_information"
    changed=detail.dataset.copy(deep=True);changed[VAR].values[1,2,3]=np.nan
    assert complete_live_detail_hours(replace(base,sources=(EcoDataBundle(changed,detail.history),)),"ffill") is None
    log(actual_complete_old_case97_restored=True,never_enters_raw_recovery=True,retained=216)
