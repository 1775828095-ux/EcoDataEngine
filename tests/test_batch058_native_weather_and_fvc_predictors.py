"""Same-UTC physical predictors are not independent station observations."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_actual_station_rf_and_gap_roles import rf,V as PM
from test_batch049_live_station_forest_numeric_roles import measured
from test_batch057_native_detail_weather_forest import inputs
from test_batch047_root_physical_pairs import VAR

WEATHER="fusion.station_rf_weather"
JOINT="fusion.station_rf_joint"
AFFINE="bias.station_affine"
A="fusion.primary_weighted_mean"


def test_weather_station_affine_has_distinct_live_train_cohort_not_cached_same_forest():
    c,raw,a,r,_=rf()
    z=measured(raw)
    g=graph(("weather",WEATHER,["source:0"],{}),("affine",AFFINE,["weather"],{}))
    c=replace(c,parameters={**c.parameters,"calibration_observations":z})
    result=run(c,g)
    assert backend_report(result,AFFINE)["verified_disjoint_live_weather_rf_affine"]
    o=result.data.dataset
    edit=a.copy(deep=True);edit.loc[2:13,"value"]+=.58
    assert float(abs(run(replace(c,observations=edit),g).data.dataset[PM]-o[PM]).max())>.03
    b=z.copy(deep=True);b.loc[3:11,"value"]+=.44
    assert float(abs(run(replace(c,parameters={**c.parameters,"calibration_observations":b}),g).data.dataset[PM]-o[PM]).max())>.03
    reused=z.copy(deep=True);reused.loc[reused.index[0],"station_id"]=a.station_id.iloc[0]
    for invalid,match in [(z.assign(time=z.time+pd.Timedelta(minutes=13)),"actual model UTC"),
                           (reused,"disjoint"),(z.assign(partition="holdout"),"[Pp]rotected")]:
        with pytest.raises(ValueError,match=match):
            run(replace(c,parameters={**c.parameters,"calibration_observations":invalid}),g)
    netcdf(o,PM)


def thermal():
    c,raw,epoch,_,_,_=inputs()
    p=raw.sel(time=epoch).copy(deep=True)
    p.attrs.update(source_role="model_estimate",source_id="identified source-registered native thermal forecast one")
    p[VAR].attrs.update(spatial_semantics="grid_estimate",source_role="model_estimate")
    return replace(c,sources=(EcoDataBundle(p),),parameters={
        "observation_crs":"EPSG:4326","feature_groups":{"weather":list(c.auxiliaries[0].data_vars)}},
        model_constraints={"unit":"K"}),p,epoch


def test_live_primary_originals_never_become_weather_or_protected_thermometers():
    c,p,t=thermal()
    q=p.copy(deep=True).assign_attrs(source_id="independently prepared raw native thermal forecast two")
    q[VAR].values[:]+=np.linspace(.3,1.6,q[VAR].size).reshape(q[VAR].shape)
    c=replace(c,sources=(EcoDataBundle(p),EcoDataBundle(q)))
    g=graph(("actual_weight",A,["source:0","source:1"],{"primary_index":0,"primary_share":.63}),
            ("native_weather",WEATHER,["actual_weight"],{}))
    result=run(c,g)
    assert backend_report(result,WEATHER)["actual_upstream_weather_temperature_predictor"]==A
    old=result.data.dataset
    changed=p.copy(deep=True);changed[VAR].values[1:4,1:4]+=2.4
    edit=run(replace(c,sources=(EcoDataBundle(changed),c.sources[1])),g).data.dataset
    assert float(abs(edit[VAR]-old[VAR]).max())>.03
    same=c.auxiliaries[0].assign_attrs(source_id=q.attrs["source_id"])
    for invalid,match in [(replace(c,auxiliaries=(same,)),"neither reused"),
                          (replace(c,sources=(c.sources[0],EcoDataBundle(q.assign_attrs(split="holdout")))),"[Pp]rotected|锁"),
                          (replace(c,observations=c.observations.assign(time=c.observations.time+pd.Timedelta(minutes=12))),"same-UTC")]:
        with pytest.raises(ValueError,match=match):
            run(invalid,g)
    np.testing.assert_array_equal(old.time.values,t)
    netcdf(old,VAR)


def test_series_zero_projection_binds_only_actual_real_fvc_and_uses_its_numeric_values():
    c,p,t=thermal()
    z=p.copy(deep=True).rename({VAR:"fvc"}).expand_dims("time").assign_attrs(workflow_field_name="fvc")
    z.fvc.attrs.update(units="1",physical_variable="fractional_vegetation_cover")
    y,x=np.indices(z.fvc.shape[1:])
    z.fvc.values[0]=.016+.046*y+.031*x+.015*y*x
    z.fvc.values[0,:2,:2]=[[-.04,-.033],[-.052,.155]]
    b=c.observations.copy(deep=True);b["unit"]="1";b["variable"]="fractional_vegetation_cover"
    b["value"]=.096+.036*np.arange(len(b))%0.69
    c=replace(c,variable="fvc",sources=(EcoDataBundle(z),),observations=b,
              model_constraints={"nonnegative":True,"unit":"1"})
    g=graph(("actual_range","constraint.series_nonnegative",["source:0"],{}),("bounded_joint",JOINT,["actual_range"],{}))
    old=run(c,g)
    assert backend_report(old,JOINT)["actual_upstream_model_feature_used"]
    edited=z.copy(deep=True);edited.fvc.values[0,:2,:2]=[[.13,-.034],[.21,.173]]
    r=run(replace(c,sources=(EcoDataBundle(edited),)),g).data.dataset
    assert float(abs(r.fvc-old.data.dataset.fvc).max())>.005
    wet=z.assign(fvc=z.fvc.assign_attrs(physical_variable="unknown_signed_latent"))
    with pytest.raises(ValueError,match="explicit nonnegative continuous FVC"):
        run(replace(c,sources=(EcoDataBundle(wet),)),g)
    with pytest.raises(ValueError):
        run(replace(c,observations=b.assign(time=b.time+pd.Timedelta(minutes=12))),g)
    netcdf(old.data.dataset,"fvc")
