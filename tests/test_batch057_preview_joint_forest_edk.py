"""Non-counting preview: actual same-UTC joint forest numeric drift before independent EDK."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ecodata.core.schemas import EcoDataBundle
from ecodata.algorithms.station_rf_edk_epoch import RESOURCE
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_exact_background_rf_edk import RB,VAR,inputs
from test_batch047_root_physical_pairs import log

def test_joint_actual_separate_surface_station_sources_no_raw_or_scope_bypass():
    c,d,a,b=inputs()
    cov=c.auxiliaries[0].copy(deep=True)
    j,k=np.indices(d[VAR].shape)
    cov["incoming_temp"]=(("lat","lon"),276.7+.86*j+.32*k+.14*np.cos(.44*j-.61*k),
                          {"units":"K","temporal_semantics":"instantaneous"})
    cov.attrs.update(source_id="actual separate joint PM background and native weather predictors")
    c=replace(c,auxiliaries=(cov,),parameters={**c.parameters,
                "feature_groups":{"joint":["background_pm","incoming_temp"]}})
    model=("actual_RF","fusion.station_rf_joint",["source:0"],{})
    exact=run(c,graph(model,RB))
    result=exact.data.dataset
    proof=backend_report(exact,RB[1])
    assert proof["actual_verified_rf_drift"] and proof["disjoint_original_surface_fit"]
    assert proof["parent_input_role"]=="numeric_external_drift"
    after=a.copy(deep=True);after.loc[6:12,"value"]+=.77
    u=run(replace(c,observations=after),graph(model,RB)).data.dataset
    more=b.copy(deep=True);more.loc[5,"value"]+=.65
    v=run(replace(c,parameters={**c.parameters,RESOURCE:more}),graph(model,RB)).data.dataset
    da,db=float(abs(u[VAR]-result[VAR]).max()),float(abs(v[VAR]-result[VAR]).max())
    assert da>.05 and db>.4
    assert result.time.values==d.time.values and result[VAR].attrs["source_role"]=="model_estimate"
    for wrong,re in ((b.assign(time=b.time+pd.Timedelta(minutes=17)),"actual model UTC"),
                     (b.assign(split="holdout"),"protected")):
        with pytest.raises(ValueError,match=re):
            run(replace(c,parameters={**c.parameters,RESOURCE:wrong}),graph(model,RB))
    q=b.copy(deep=True);q.loc[0,["station_id","latitude","longitude"]]=a.loc[0,["station_id","latitude","longitude"]]
    with pytest.raises(ValueError,match="disjoint"):
        run(replace(c,parameters={**c.parameters,RESOURCE:q}),graph(model,RB))
    detached=run(c,graph(model)).data.dataset
    for no_resource in (False,True):
        params={k:v for k,v in c.parameters.items() if not no_resource or k!=RESOURCE}
        with pytest.raises(ValueError,match="detached"):
            run(replace(c,sources=(EcoDataBundle(detached),),parameters=params),graph((RB[0],RB[1],["source:0"],{})))
    netcdf(result,VAR)
    log(case=100,unofficial_preview=True,A_only_pm=da,B_independent_original_measured=db,UTC=str(result.time.values),NC=True)
