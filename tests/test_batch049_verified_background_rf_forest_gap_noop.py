from dataclasses import replace
import numpy as np
import pytest
from ecodata.core.schemas import EcoDataBundle
from ecodata.algorithms.registered_graph import failure_feedback
from test_batch021_history_output_directions import graph,run
from test_batch048_exact_background_rf_edk import inputs, RA, VAR

def test_completed_actual_background_rf_has_no_spatial_gap_without_weakening_physical_clock():
    c,_,obs,_=inputs()
    c=replace(c,parameters={**c.parameters,"grid_gap_recovery":True})
    B=("repair","reconstruction.prior_grid_forest",[RA[0]],dict(grid_predictor_features=["named_B_predictor"]))
    y=run(c,graph(RA)).data.dataset
    assert y.time.ndim==0 and np.isfinite(y[VAR]).all()
    with pytest.raises(ValueError) as known:run(c,graph(RA,B))
    proof=failure_feedback(known.value)["no_operation"]
    assert proof["executed"] is False and proof["kept_values"]==y[VAR].size
    assert proof["verified_epoch"]==str(y.time.values) and y[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
    for req in ([str(y.time.values+np.timedelta64(1,"h"))],[str(y.time.values)+"+08:00"],[str(y.time.values)]*2):
        with pytest.raises(ValueError) as bad:
            run(replace(c,parameters={**c.parameters,"raster_target_times":req}),graph(RA,B))
        assert failure_feedback(bad.value)["category"]!="no_new_information"
    raw=c.sources[0].dataset
    aux=c.auxiliaries[0].assign_attrs(source_id=raw.attrs["source_id"])
    with pytest.raises(ValueError) as same:
        run(replace(c,auxiliaries=(aux,)),graph(RA,B))
    assert failure_feedback(same.value)["category"]!="no_new_information"
    with pytest.raises(ValueError) as imported:
        run(replace(c,sources=(EcoDataBundle(y),)),graph((B[0],B[1],["source:0"],B[3])))
    assert failure_feedback(imported.value)["category"]!="no_new_information"
