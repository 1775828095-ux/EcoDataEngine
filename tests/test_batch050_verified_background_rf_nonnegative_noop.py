from dataclasses import replace
import numpy as np
import pytest
from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import ValidationError
from ecodata.algorithms.registered_graph import failure_feedback
from test_batch021_history_output_directions import graph,run
from test_batch048_exact_background_rf_edk import inputs,RA,VAR,UNIT

def test_live_complete_positive_actual_background_RF_needs_no_reprojection_at_same_UTC():
    c,raw,obs,side=inputs()
    c=replace(c,model_constraints={"unit":UNIT,"nonnegative":True})
    B=("B","constraint.series_nonnegative",[RA[0]],{})
    p=run(c,graph(RA)).data.dataset
    assert p.time.ndim==0 and np.isfinite(p[VAR]).all() and bool((p[VAR]>=0.).all())
    with pytest.raises(ValueError) as skip:run(c,graph(RA,B))
    rc=failure_feedback(skip.value)["no_operation"]
    assert rc["executed"] is False and rc["verified_epoch"]==str(p.time.values)
    assert rc["retained_values"]==p[VAR].size
    for cv in (replace(c,model_constraints={"unit":UNIT}),
               replace(c,model_constraints={"unit":"K","nonnegative":True}),
               replace(c,parameters={**c.parameters,"raster_target_times":[str(p.time.values+np.timedelta64(1,"h"))]}),
               replace(c,observations=obs.assign(time=obs.time+np.timedelta64(1,"h")))):
        with pytest.raises((ValueError,ValidationError)) as refused:run(cv,graph(RA,B))
        assert failure_feedback(refused.value)["category"]!="no_new_information"
    naked=replace(c,sources=(EcoDataBundle(p),))
    with pytest.raises(ValueError) as refused:run(naked,graph((B[0],B[1],["source:0"],{})))
    assert failure_feedback(refused.value)["category"]!="no_new_information"
    real=raw.expand_dims("time").copy(deep=True);real[VAR].values[0,2,2]=-.41
    changed=run(replace(c,sources=(EcoDataBundle(real),)),graph((B[0],B[1],["source:0"],{}))).data.dataset
    assert changed[VAR].values[0,2,2]==0.
