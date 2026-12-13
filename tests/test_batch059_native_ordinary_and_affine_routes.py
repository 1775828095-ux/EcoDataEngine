from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_actual_station_rf_and_gap_roles import rf,V
from test_batch049_live_station_forest_numeric_roles import measured
from test_batch058_live_independent_rf_inputs import fixtures

JOINT="fusion.station_rf_joint"
DETAIL="fusion.spatiotemporal_detail"
ORD="raster_task.station.pykrige_ordinary"


def forest():
    c,d,obs,w,g=rf()
    w["wind"].attrs["physical_variable"]="wind_speed"
    w["temperature"].attrs["physical_variable"]="air_temperature"
    return replace(c,parameters={"observation_crs":"EPSG:4326","feature_groups":{"joint":list(w.data_vars)}}),d,obs,w,g


@pytest.mark.parametrize("mode",["detail","joint"])
def test_two_native_modeled_producers_run_ordinary_from_actual_values_on_new_same_hour_centres(mode):
    if mode=="detail":
        from test_batch058_preview_detail_three_point_calibrators import case
        from test_batch047_root_physical_pairs import VAR
        from test_batch049_root_detail_and_range_cases import change_one
        c,d,t,_,a,s,_=case(JOINT)
        c=replace(c,observations=None,auxiliaries=())
        nodes=(a,s)
        changed=lambda context:change_one(context,d)
    else:
        VAR=V
        c,d,raw,_,_=forest();t=d.time.values
        nodes=(("real_joint",JOINT,["source:0"],{}),)
        def changed(context):
            o=raw.copy(deep=True)
            o.loc[o.index[3:11],"value"]+=1.8
            return replace(context,observations=o)
    native=run(c,graph(*nodes)).data.dataset
    g=xr.Dataset(coords={"lat":np.linspace(float(d.lat[0])+.021,float(d.lat[-1])-.029,4),
        "lon":np.linspace(float(d.lon[0])+.023,float(d.lon[-1])-.031,5)},
        attrs={"crs":"EPSG:4326","source_id":"independently approved destination coordinates"})
    q=replace(c,target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),parameters={**c.parameters,"target_grid":g})
    b=("ordinary_numeric_target",ORD,[nodes[-1][0]],{})
    allnodes=graph(*nodes,b)
    r=run(q,allnodes)
    z=r.data.dataset
    info=backend_report(r,ORD)
    assert info["actual_scoped_numeric_ordinary_model_parent"]==nodes[0][1]
    assert info["boundary_extended_pixels"]==0
    expect=run(replace(q,sources=(EcoDataBundle(native),),observations=None,auxiliaries=()),
               graph((b[0],b[1],["source:0"],{}))).data.dataset
    np.testing.assert_allclose(z[VAR],expect[VAR],atol=1e-9,rtol=0)
    moved=run(changed(q),allnodes).data.dataset
    assert float(abs(z[VAR]-moved[VAR]).max())>.04
    assert z[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
    np.testing.assert_array_equal(z.time.values,t)
    netcdf(z,VAR)
    wrong=g.assign_coords(time=np.asarray(t).reshape(-1)[0]+np.timedelta64(17,"m"))
    wrong.time.attrs["time_basis"]="UTC"
    with pytest.raises(ValueError,match="clock|UTC"):
        run(replace(q,parameters={**q.parameters,"target_grid":wrong}),allnodes)
    if mode=="detail":
        recipe=q.parameters["reconstruction"]
        broken=replace(recipe,coarse=recipe.coarse.assign_attrs(split="holdout"))
        with pytest.raises(ValueError,match="protected"):
            run(replace(q,parameters={**q.parameters,"reconstruction":broken}),allnodes)
    else:
        with pytest.raises(ValueError,match="held"):
            run(replace(q,observations=q.observations.assign(partition="holdout")),allnodes)


def test_barnes_actual_interpolation_and_separate_station_weather_joint_fit():
    c,d,first,second,w=fixtures()
    a=("actual_barnes","station.metpy_barnes",["source:0"],{"search_radius":165000.,"minimum_neighbors":3})
    b=("same_clock_other_measured",JOINT,[a[0]],{})
    def ctx(x,y):
        return replace(c,observations=x,parameters={**c.parameters,
            "feature_groups":{"weather":list(w.data_vars)},"rf_joint_independent_station_observations":y,
            "rf_joint_independent_weather":w})
    g=graph(a,b)
    z=run(ctx(first,second),g)
    assert backend_report(z,JOINT)["model_feature_parent"]==a[1]
    q=first.copy(deep=True);q.loc[5:15,"value"]+=1.95
    h=second.copy(deep=True);h.loc[3:8,"value"]+=.97
    assert float(abs(run(ctx(q,second),g).data.dataset[V]-z.data.dataset[V]).max())>.04
    assert float(abs(run(ctx(first,h),g).data.dataset[V]-z.data.dataset[V]).max())>.04
    h.loc[0,"station_id"]=str(q.station_id.iloc[0]).upper()
    with pytest.raises(ValueError,match="disjoint"):
        run(ctx(first,h),g)
    netcdf(z.data.dataset,V)


def test_actual_joint_then_affine_refits_only_independent_original_same_time_stations():
    c,d,o,_,_=forest()
    p=measured(d)
    p.latitude+=.011
    a=("joint_actual",JOINT,["source:0"],{})
    b=("second_own_station_affine","bias.station_affine",[a[0]],{})
    whole=graph(a,b)
    ctx=lambda x,y:replace(c,observations=x,parameters={**c.parameters,"calibration_observations":y})
    z=run(ctx(o,p),whole)
    r=backend_report(z,b[1])
    native=run(ctx(o,p),graph(a)).data.dataset
    np.testing.assert_allclose(z.data.dataset[V],native[V]*r["slope"]+r["intercept"],atol=1e-9,rtol=0)
    q=o.copy(deep=True);q.loc[q.index[4:10],"value"]+=1.13
    h=p.copy(deep=True);h.loc[h.index[3:8],"value"]+=.87
    assert float(abs(run(ctx(q,p),whole).data.dataset[V]-z.data.dataset[V]).max())>.055
    assert float(abs(run(ctx(o,h),whole).data.dataset[V]-z.data.dataset[V]).max())>.055
    with pytest.raises(ValueError,match="train-only"):
        run(ctx(o.assign(partition="holdout"),p),whole)
    with pytest.raises(ValueError,match="protected"):
        run(ctx(o,p.assign(partition="holdout")),whole)
    with pytest.raises(ValueError,match="actual model UTC"):
        run(ctx(o,p.assign(time=p.time+pd.Timedelta(minutes=17))),whole)
    with pytest.raises(ValueError,match="separately named"):
        run(ctx(o,o),whole)
    netcdf(z.data.dataset,V)
