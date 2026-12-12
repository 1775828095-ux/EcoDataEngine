from dataclasses import replace
import pandas as pd
import pytest
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch047_root_physical_pairs import log

RF='fusion.station_rf_background';DY='bias.dynamic_regime'

def test_028_true_station_rf_then_dynamic_requires_independent_calibration_network():
    from test_batch048_exact_background_rf_edk import inputs, VAR
    c,d,r,chosen=inputs()
    a=("A",RF,["source:0"],{});b=("B",DY,["A"],{})
    base=run(c,graph(a)).data.dataset
    assert base[VAR].attrs["source_role"]=="model_estimate" and base.time.ndim==0
    assert chosen.attrs["source_id"]!=r.attrs["source_id"]
    p=dict(c.parameters,calibration_observations=chosen)
    full=replace(c,parameters=p)
    z=run(full,graph(a,b)).data.dataset
    r1=r.copy(deep=True);r1.loc[11:24,"value"]+=.82
    changed=run(replace(full,observations=r1),graph(a,b)).data.dataset
    A_only=float(abs(z[VAR]-changed[VAR]).max())
    assert A_only>.10
    b1=chosen.copy(deep=True);b1["value"]+=.58
    out=run(replace(full,parameters=dict(p,calibration_observations=b1)),graph(a,b)).data.dataset
    B_only=float(abs(z[VAR]-out[VAR]).max())
    netcdf(z,VAR)
    # Finite B output is not enough: on the unpatched graph the explicit
    # calibration cohort may be ignored, leaving only reuse of A's network.
    if B_only<.1:
        log(case=28,verdict="unsafe",same_hour_actual_A_only_effect=A_only,approved_independent_B_only=B_only,NC=True)
        pytest.fail("Actual independent B cohort did not affect its dynamic fit")
    for tag, table in (("held",chosen.assign(split="holdout")),("same_hour_wrong",chosen.assign(time=chosen.time+pd.Timedelta("1h"))),("same_instrument",r)):
        with pytest.raises(ValueError,match="distinct|disjoint|train|UTC|cohort|exact|protected|separately named"):
            run(replace(full,parameters=dict(p,calibration_observations=table)),graph(a,b))
    log(case=28,verdict="N",actual_distinct_station_A=len(r),actual_distinct_station_B=len(chosen),
       actual_A_only_changes_dynamic_B_ug_m3=A_only,actual_independent_B_only_ug_m3=B_only,NC=True)

