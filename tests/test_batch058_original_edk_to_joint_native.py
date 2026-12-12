from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from test_batch021_history_output_directions import graph, netcdf, run
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_exact_background_rf_edk import inputs, VAR
from test_batch049_live_station_forest_numeric_roles import measured

A=("actual_raw_native_edk","fusion.kriging_edk",["source:0"],{})
B=("actual_second_fit_joint_forest","fusion.station_rf_joint",[A[0]],{})


def setup():
    c,d,obs,_=inputs()
    peer=measured(d)
    peer.latitude+=.0063
    peer.longitude+=.0071
    w=c.auxiliaries[0].rename({"background_pm":"wind_speed"}).copy(deep=True)
    w["wind_speed"].attrs.update(physical_variable="wind_speed",units="m s-1")
    w.attrs.update(source_id="independent meteorology used only by B")
    p=dict(observation_crs="EPSG:4326",minimum_drift_cv_r2=.05,feature_groups={"weather":["wind_speed"]},
           rf_joint_independent_weather=w)
    def context(a,b):
        return replace(c,observations=a,auxiliaries=(),parameters={**p,"rf_joint_independent_station_observations":b})
    return context,d,obs,peer


def test_actual_original_drift_model_and_independent_raw_station_fits_both_contribute():
    ctx,d,obs,peer=setup()
    full=run(ctx(obs,peer),graph(A,B))
    z=full.data.dataset
    detail=backend_report(full,A[1])
    assert detail["parent_numeric_values_used"] and detail["conditional_kriging_uncertainty_not_published"]
    assert backend_report(full,B[1])["model_feature_parent"]==A[1]
    np.testing.assert_array_equal(z.time,d.time)
    first=obs.copy(deep=True);first.loc[first.index[5:12],"value"]+=1.2
    second=peer.copy(deep=True);second.loc[second.index[3:11],"value"]+=.9
    assert float(abs(run(ctx(first,peer),graph(A,B)).data.dataset[VAR]-z[VAR]).max())>.02
    assert float(abs(run(ctx(obs,second),graph(A,B)).data.dataset[VAR]-z[VAR]).max())>.1
    netcdf(z,VAR)


@pytest.mark.parametrize("variant,match",[
    ("wrong_fit_utc","actual model UTC"),
    ("wrong_forest_utc","times differ"),
    ("protected_fit","original train"),
    ("station_alias","disjoint"),
    ("location_alias","disjoint"),
    ("source_alias","independent actual raw measured source"),
])
def test_no_edk_temporal_provenance_or_site_substitution(variant,match):
    ctx,_,obs,b=setup()
    if variant=="wrong_fit_utc":obs.time+=pd.Timedelta(minutes=17)
    if variant=="wrong_forest_utc":b.time+=pd.Timedelta(minutes=17)
    if variant=="protected_fit":obs["partition"]="heldout"
    if variant=="station_alias":b.loc[0,"station_id"]=obs.station_id.iloc[0].upper()
    if variant=="location_alias":b.loc[0,["latitude","longitude"]]=obs.loc[0,["latitude","longitude"]].to_list()
    if variant=="source_alias":b.attrs["source_id"]=obs.attrs["source_id"].upper()
    with pytest.raises(ValueError,match=match):
        run(ctx(obs,b),graph(A,B))
