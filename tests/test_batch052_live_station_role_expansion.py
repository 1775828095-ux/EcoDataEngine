from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.registered_graph import failure_feedback
from ecodata.algorithms.station_rf_qa_epoch import RESOURCE
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_actual_station_rf_and_gap_roles import rf,V
from test_batch049_live_station_forest_numeric_roles import measured,readback
from test_batch050_native_station_rf_roles import (
    test_native_live_forest_is_resampled_to_other_actual_centres as exact_native_destination,
)


@pytest.mark.parametrize(("group","operation"),[
    ("joint","raster_task.spatial.bilinear"),("joint","raster_task.fusion.idw"),
    ("background","spatial.regrid.bilinear"),("weather","spatial.regrid.bilinear"),
    ("background","spatial.regrid.nearest"),
])
def test_real_station_forest_values_are_resampled_to_new_centres(group,operation):
    exact_native_destination(group,operation)


@pytest.mark.parametrize("group",["weather","background"])
def test_distinct_station_forest_and_quality_development_network(group):
    c,d,o,cov,_=rf()
    a=("actual_A","fusion.station_rf_"+group,["source:0"],{})
    b=("actual_B","fusion.quality_aware",[a[0],"source:1"],{})
    d2=d.copy(deep=True).assign_attrs(source_id="another original identified same-hour modeled peer")
    i,j=np.indices(d[V].shape)
    d2[V].values[:]=10.3+.30*i+.28*j+.054*i*j+.13*np.cos(i*.42+j*.28)
    independent=measured(d);independent.loc[9:,"split"]="validation"
    independent.attrs["quality_validation_scope"]="development_only"
    c=replace(c,sources=(c.sources[0],EcoDataBundle(d2)),parameters={**c.parameters,
        "feature_groups":{group:list(cov.data_vars)},RESOURCE:independent})
    execution=run(c,graph(a,b));z=execution.data.dataset
    assert backend_report(execution,b[1])["verified_live_station_RF_background"]==a[1]
    s=o.copy(deep=True);s.loc[6:10,"value"]+=1.07
    t=independent.copy(deep=True);t.loc[5:8,"value"]+=.72
    assert float(abs(run(replace(c,observations=s),graph(a,b)).data.dataset[V]-z[V]).max())>.008
    params=lambda rows:{**c.parameters,RESOURCE:rows}
    assert float(abs(run(replace(c,parameters=params(t)),graph(a,b)).data.dataset[V]-z[V]).max())>.025
    with pytest.raises(ValueError,match="actual UTC"):
        run(replace(c,parameters=params(t.assign(time=t.time+pd.Timedelta(minutes=18)))),graph(a,b))
    t.loc[0,"station_id"]=o.station_id.iloc[0]
    with pytest.raises(ValueError,match="disjoint"):
        run(replace(c,parameters=params(t)),graph(a,b))
    readback(z)


def test_actual_median_QC_of_modeled_spike_drives_independent_forest_not_instrument_clipping():
    c,d,_,_,_=rf()
    d=d.copy(deep=True);d[V].values[2,2]+=49.5
    raw=replace(c,sources=(EcoDataBundle(d),),auxiliaries=(),observations=measured(d),
                parameters={"observation_crs":"EPSG:4326"})
    a=("actual_model_spike","quality.robust_spike_mask",["source:0"],{"k_sigma":6.,"clip_mode":"median"})
    b=("actual_forest","fusion.station_rf_background",[a[0]],{})
    before=run(raw,graph(a,b));z=before.data.dataset
    assert backend_report(before,a[1])["quarantined"]==1
    assert backend_report(before,b[1])["actual_upstream_background_model"]==a[1]
    altered=d.copy(deep=True);altered[V].values[-3:,-3:]+=3.65
    new=run(replace(raw,sources=(EcoDataBundle(altered),)),graph(a,b)).data.dataset
    assert float(abs(new[V]-z[V]).max())>.05
    with pytest.raises(ValueError,match="original train stations"):
        run(replace(raw,sources=(EcoDataBundle(d.assign_attrs(source_role="measured")),)),graph(a,b))
    readback(z)


def test_weather_forest_complete_nearest_requested_reports_true_typed_skip():
    c,d,_,_,_=rf()
    a=("A","fusion.station_rf_weather",["source:0"],{})
    b=("B","reconstruction.grid_gap_nearest",["A"],{"grid_gap_recovery":True})
    proof=run(c,graph(a)).data.dataset
    with pytest.raises(ValueError) as event:
        run(c,graph(a,b))
    assert failure_feedback(event.value)["no_operation"]["kept_values"]==proof[V].size
    assert failure_feedback(event.value)["no_operation"]["executed"] is False
    readback(proof)
