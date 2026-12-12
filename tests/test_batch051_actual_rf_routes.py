from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.station_rf_pchip_background import RESOURCE
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, run
from test_batch024_prior_exact_spatial import backend_report
from test_batch045_recovered_native_surface_edk import fixture as cubic, VAR as TEMP
from test_batch048_actual_station_rf_and_gap_roles import rf, V
from test_batch049_live_station_forest_numeric_roles import measured, readback
from test_batch050_native_station_rf_roles import (
    test_native_live_forest_is_resampled_to_other_actual_centres as exact_native_destination,
)


@pytest.mark.parametrize(("group","operation"),[
    ("joint","spatial.nearest"),
    ("joint","spatial.bilinear"),
    ("joint","raster_task.station.metpy_linear"),
    ("weather","spatial.regrid.nearest"),
])
def test_specific_native_model_centres_have_distinct_destination(group,operation):
    exact_native_destination(group,operation)


def test_median_by_weather_forest_keeps_sample_not_area_semantics():
    c,d,obs,_,_=rf()
    target=xr.Dataset(coords=dict(lat=d.lat.values.reshape(3,2).mean(1),
                                  lon=d.lon.values.reshape(3,2).mean(1)),
                      attrs=dict(crs="EPSG:4326",source_id="distinct approved receiving bins"))
    cfg=replace(c,parameters={**c.parameters,"target_grid":target})
    a=("a","fusion.station_rf_weather",["source:0"],{})
    b=("b","spatial.xarray_median",["a"],{})
    native=run(c,graph(a)).data.dataset
    z=run(cfg,graph(a,b)).data.dataset
    np.testing.assert_allclose(z[V],np.median(native[V].values.reshape(3,2,3,2),axis=(1,3)),atol=1e-9,rtol=0)
    assert z[V].attrs["spatial_statistic"]=="sample_median"
    assert z[V].attrs["areal_support_status"]=="unverified_centre_estimate"
    other=obs.copy(deep=True);other["value"]+=.72
    assert float(abs(run(replace(cfg,observations=other),graph(a,b)).data.dataset[V]-z[V]).max())>.4
    no=platform_registry().get("spatial.regrid.conservative").compatibility(replace(cfg,sources=(EcoDataBundle(z),)))
    assert not no.eligible and "cell_mean" in str(no.reasons)
    readback(z)


def test_live_bounded_cubic_numeric_grid_and_actual_raw_stations():
    c,d,o,a,_=cubic("cubic")
    q=replace(c,target_lat=tuple(d.lat.values),target_lon=tuple(d.lon.values),
              parameters={"observation_crs":"EPSG:4326"})
    b=("b","fusion.station_rf_background",[a[0]],{})
    execution=run(q,graph(a,b));z=execution.data.dataset
    assert backend_report(execution,b[1])["actual_upstream_background_model"]==a[1]
    m=d.copy(deep=True);m[TEMP].values[0,1:5,2:5]+=4.9
    right=o.copy(deep=True);right.loc[5:10,"value"]+=.91
    z1=run(replace(q,sources=(EcoDataBundle(m),)),graph(a,b)).data.dataset
    z2=run(replace(q,observations=right),graph(a,b)).data.dataset
    assert float(abs(z1[TEMP]-z[TEMP]).max())>.05
    assert float(abs(z2[TEMP]-z[TEMP]).max())>.05
    assert z.time.values==d.time.values[0]
    with pytest.raises(ValueError,match="exact-UTC"):
        run(replace(q,observations=o.assign(time=o.time+pd.Timedelta(minutes=17))),graph(a,b))


def test_two_rf_fits_are_distinct_and_B_uses_only_its_own_originals():
    c,d,o,cov,_=rf()
    truth=measured(d)
    cfg={**c.parameters,"feature_groups":{"joint":list(cov.data_vars)},RESOURCE:truth}
    c=replace(c,parameters=cfg)
    a=("a","fusion.station_rf_joint",["source:0"],{})
    b=("b","fusion.station_rf_background",["a"],{})
    exact=run(c,graph(a,b));z=exact.data.dataset
    assert backend_report(exact,b[1])["actual_upstream_background_model"]==a[1]
    first=o.copy(deep=True);first.loc[6:10,"value"]+=1.08
    second=truth.copy(deep=True);second.loc[5:10,"value"]+=.98
    y=run(replace(c,observations=first),graph(a,b)).data.dataset
    q=run(replace(c,parameters={**cfg,RESOURCE:second}),graph(a,b)).data.dataset
    assert float(abs(y[V]-z[V]).max())>.05
    assert float(abs(q[V]-z[V]).max())>.05
    second.loc[0,"station_id"]=o.station_id.iloc[0]
    with pytest.raises(ValueError,match="disjoint"):
        run(replace(c,parameters={**cfg,RESOURCE:second}),graph(a,b))
    readback(z)


def test_conservative_joint_predictor_verifies_real_raw_and_target_cell_edges():
    from test_batch034_conservative_gp_phys_support import native
    from ecodata.algorithms.contracts import AlgorithmContext

    raw,_,lat,lon,_=native()
    target=xr.Dataset(coords={"lat":list(lat),"lon":list(lon)},
                      attrs=dict(crs="EPSG:4326",source_id="independent approved target cells"))
    for dim in ("lat","lon"):
        ax=target[dim].values
        h=(ax[1]-ax[0])/2.
        target[dim+"_bounds"]=((dim,"bounds"),np.c_[ax-h,ax+h])
        target[dim].attrs["bounds"]=dim+"_bounds"
    a=("area","spatial.conservative",["source:0"],{})
    b=("forest","fusion.station_rf_joint",["area"],{})
    c=AlgorithmContext((EcoDataBundle(raw),),V,"continuous",lat,lon,
        parameters={"target_grid":target,"observation_crs":"EPSG:4326","feature_groups":{"weather":["humidity"]}})
    grid=run(c,graph(a)).data.dataset
    o=measured(grid)
    j,k=np.indices(grid[V].shape)
    cov=xr.Dataset({"humidity":(("lat","lon"),.48+.045*np.cos(.59*j+.48*k),
                dict(units="1",physical_variable="relative_humidity",temporal_semantics="instantaneous"))},
        coords=dict(lat=grid.lat,lon=grid.lon,time=grid.time),
        attrs=dict(source_id="independent humidity predictor",crs="EPSG:4326",time_basis="UTC"))
    q=replace(c,auxiliaries=(cov,),observations=o)
    emitted=run(q,graph(a,b));before=emitted.data.dataset
    assert backend_report(emitted,b[1])["model_feature_original_spatial_support"]=="cell_mean"
    assert before[V].attrs["spatial_semantics"]=="grid_estimate"
    m=raw.copy(deep=True);m[V].values[-3:,-3:]+=7.75
    newer=run(replace(q,sources=(EcoDataBundle(m),)),graph(a,b)).data.dataset
    assert float(abs(newer[V]-before[V]).max())>.025
    bad=raw.copy(deep=True);bad["lat_bounds"].values[:]-=.01
    with pytest.raises(ValueError,match="identical to the kernel cell edges"):
        run(replace(q,sources=(EcoDataBundle(bad),)),graph(a,b))
    readback(before)
