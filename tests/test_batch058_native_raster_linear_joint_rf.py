"""Exact RF consumes two real A-clock brackets, not fabricated or measured pixels."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch027_affine_and_eqm_physical_routes import VAR
from test_batch057_actual_nearest_joint_forest import witness

A=("A","temporal.raster_linear",["source:0"],{})
B=("B","fusion.station_rf_joint",["A"],{})
G=graph(A,B)


def test_073_true_original_two_brackets_and_B_current_station_numeric():
    c,m,ob,target=witness()
    result=run(c,G);ds=result.data.dataset
    r=backend_report(result,B[1]);check=r["model_feature_true_original_linear_UTC_bracket"]
    assert (np.datetime64(check["left"]),np.datetime64(check["right"]))==tuple(m.time.values[4:6])
    assert ds.time.values==target and ds.time.ndim==0
    assert check["right_weight"]==pytest.approx(17/60)
    move=[]
    for idx in (4,5):
        q=m.copy(deep=True);q[VAR].values[idx,2:5,1:4]+=5.25
        out=run(replace(c,sources=(EcoDataBundle(q),)),G).data.dataset
        move.append(float(abs(out[VAR]-ds[VAR]).max()))
    b=ob.copy(deep=True);b.loc[4:16,"value"]+=.79
    other=run(replace(c,observations=b),G).data.dataset
    b_effect=float(abs(other[VAR]-ds[VAR]).max())
    assert min(*move,b_effect)>.13
    with xr.open_dataset(BytesIO(artifact(ds,"B58-073-native-linear-to-independent-joint-rf.nc",VAR)[0][1])) as back:
        assert back.time.values==target
        for i,side in enumerate(("left","right")):
            assert back[f"rf_joint_native_linear_{side}_donor_utc"].values==m.time.values[4+i]
        assert back.rf_joint_native_linear_right_weight.values==pytest.approx(17/60)
        np.testing.assert_array_equal(back[VAR],ds[VAR])
    print("B58_HISTORY "+json.dumps(dict(case=73,verdict="N",actual_A_both_original_donors_K=move,
        original_brackets=check,actual_B_independent_sensor_K=b_effect,B_target_utc=str(target),NC=True)))


@pytest.mark.parametrize("bad,why",[("hold","protected"),("edge","no exact or endpoint extrapolation"),
 ("wrong measured time","observation times differ"),("archive","protected"),("gap","finite original anchors")])
def test_073_temporal_bracket_never_extrapolates_or_reuses_scoring(bad,why):
    c,m,obs,_=witness();p=dict(c.parameters)
    if bad=="hold":m=m.assign_attrs(partition="acceptance")
    if bad=="archive":m=m.assign_coords(split=("time",["test"]+["development"]*(len(m.time)-1)))
    if bad=="edge":p["raster_target_times"]=[str(m.time.values[-1]+np.timedelta64(3,"h"))]
    if bad=="gap":m=m.copy(deep=True);m[VAR].values[4,2,2]=np.nan
    if bad=="wrong measured time":obs=obs.assign(time=obs.time+pd.Timedelta(minutes=12))
    with pytest.raises(ValueError,match=why):
        run(replace(c,sources=(EcoDataBundle(m),),observations=obs,parameters=p),G)
