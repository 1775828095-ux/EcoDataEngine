from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.station_rf_qa_epoch import RESOURCE
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_actual_station_rf_and_gap_roles import rf,V
from test_batch049_live_station_forest_numeric_roles import measured


def read(ds):
    with xr.open_dataset(BytesIO(artifact(ds,"verified-finite-station-predictors.nc",V)[0][1])) as out:
        np.testing.assert_array_equal(out[V],ds[V])
        np.testing.assert_array_equal(out.time,ds.time)


@pytest.mark.parametrize(("group","operation"),[
    ("background","spatial.bilinear"),
    ("joint","spatial.xarray_cubic"),
    ("joint","raster_task.spatial.nearest"),
    ("joint","raster_task.spatial.xarray_cubic"),
    ("joint","spatial.regrid.nearest"),
    ("background","spatial.nearest"),
    ("background","raster_task.spatial.bilinear"),
])
def test_native_live_forest_is_resampled_to_other_actual_centres(group,operation):
    c,d,first,cov,target=rf()
    c=replace(c,parameters={**c.parameters,"feature_groups":{group:list(cov.data_vars)}})
    a=("A","fusion.station_rf_"+group,["source:0"],{})
    b=("B",operation,["A"],{})
    q=replace(c,target_lat=tuple(target.lat.values),target_lon=tuple(target.lon.values),
              parameters={**c.parameters,"target_grid":target})
    ra=run(c,graph(a)).data
    exact=run(q,graph(a,b))
    z=exact.data.dataset
    assert backend_report(exact,a[1])["kept_RF_native_for_new_centre_operation"]==operation
    assert ra.dataset[V].size==36 and z[V].size==20
    separate=run(replace(q,sources=(ra,),observations=None,auxiliaries=()),
        graph((b[0],b[1],["source:0"],{}))).data.dataset
    np.testing.assert_allclose(z[V],separate[V],atol=1e-9,rtol=0)
    m=first.copy(deep=True);m.loc[6:10,"value"]+=.9
    assert float(np.abs(z[V]-run(replace(q,observations=m),graph(a,b)).data.dataset[V]).max())>.03
    bad=target.assign_coords(time=ra.dataset.time.values+np.timedelta64(18,"m"))
    bad.time.attrs["time_basis"]="UTC"
    with pytest.raises(ValueError,match="UTC differs"):
        run(replace(q,parameters={**q.parameters,"target_grid":bad}),graph(a,b))
    m["partition"]="train";m.loc[1,"partition"]="holdout"
    with pytest.raises(ValueError,match="exclude held"):
        run(replace(q,observations=m),graph(a,b))
    read(z)


def test_actual_joint_model_and_distinct_original_quality_measurement_both_contribute():
    c,d,first,cov,_=rf()
    a=("A","fusion.station_rf_joint",["source:0"],{})
    b=("B","fusion.quality_aware",["A","source:1"],{})
    raw=d.copy(deep=True)
    u,w=np.indices(d[V].shape)
    raw[V].values[:]=10.4+.25*u+.44*w+.066*u*w+.12*np.sin(.56*u-.64*w)
    raw.attrs["source_id"]="real different original weather forecast model"
    t=measured(d);t.loc[9:,"split"]="validation";t.attrs["quality_validation_scope"]="development_only"
    c=replace(c,sources=(c.sources[0],EcoDataBundle(raw)),
        parameters={**c.parameters,"feature_groups":{"joint":list(cov.data_vars)},RESOURCE:t})
    ok=run(c,graph(a,b));z=ok.data.dataset
    report=backend_report(ok,b[1])
    assert report["verified_live_joint_RF_background"] and not report["test_used_for_fitting_or_weighting"]
    aa=first.copy(deep=True);aa.loc[6:10,"value"]+=.91
    bb=t.copy(deep=True);bb.loc[5:8,"value"]+=.77
    assert float(np.abs(z[V]-run(replace(c,observations=aa),graph(a,b)).data.dataset[V]).max())>.008
    cc=lambda rows:replace(c,parameters={**c.parameters,RESOURCE:rows})
    assert float(np.abs(z[V]-run(cc(bb),graph(a,b)).data.dataset[V]).max())>.03
    with pytest.raises(ValueError,match="actual UTC"):
        run(cc(bb.assign(time=bb.time+pd.Timedelta(minutes=17))),graph(a,b))
    bb.loc[2,"station_id"]=first.station_id.iloc[0]
    with pytest.raises(ValueError,match="disjoint"):
        run(cc(bb),graph(a,b))
    bb.loc[2,"partition"]="holdout"
    with pytest.raises(ValueError,match="protected"):
        run(cc(bb),graph(a,b))
    read(z)


def test_pchip_is_live_only_background_predictor_used_by_independent_station_fit():
    c,d,_,_,g=rf()
    a=("pchip","raster_task.pchip",["source:0"],{})
    b=("rf","fusion.station_rf_background",["pchip"],{})
    native=replace(c,target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),auxiliaries=(),
                   parameters={"target_grid":g,"observation_crs":"EPSG:4326"})
    native_prediction=run(native,graph(a)).data.dataset
    ob=measured(native_prediction)
    stated=replace(native,observations=ob)
    actual=run(stated,graph(a,b));z=actual.data.dataset
    assert backend_report(actual,b[1])["actual_upstream_pchip_background_used"]
    alter=d.copy(deep=True);alter[V].values[1:5,2:5]+=7.35
    a_only=run(replace(stated,sources=(EcoDataBundle(alter),)),graph(a,b)).data.dataset
    bb=ob.copy(deep=True);bb.loc[4:9,"value"]+=.77
    b_only=run(replace(stated,observations=bb),graph(a,b)).data.dataset
    assert float(np.abs(z[V]-a_only[V]).max())>.05
    assert float(np.abs(z[V]-b_only[V]).max())>.05
    with pytest.raises(ValueError,match="exact-UTC"):
        run(replace(stated,observations=ob.assign(time=ob.time+pd.Timedelta(minutes=17))),graph(a,b))
    read(z)
