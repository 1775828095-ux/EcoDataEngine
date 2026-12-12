"""Native raw donor versus an intermediate apparent UTC stamp."""
from dataclasses import replace
import json
import numpy as np
import pytest
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch027_affine_and_eqm_physical_routes import physical_grid
from test_batch035_median_gp_quality_time import ctx,VAR
from test_batch035_two_source_verified_visible_time import fixture
from test_batch040_residual_nearest_gap_units import _sites
from test_batch041_root_verified_calendar_and_nearest import genuine_spatial_bounds


def test_093_visible_forward_requires_actual_raw_donors_no_later_than_b():
    c,_,t=fixture(False)
    f,coarse=c.sources
    c=replace(c,parameters={"raster_target_times":list(map(str,t))})
    selects=("align","bridge.select_time",["source:0"],{"timestamps":list(map(str,f.dataset.time.values))})
    a=("A","fusion.visible_anchor_residual",["align","source:1"],{"fine_index":0,"residual_strength":.7})
    request=t[2]+np.timedelta64(20,"m")
    p="raster_successor_target_timestamps"
    b=("B","baseline.temporal_ffill",["A"],{p:[str(request)]})
    A=run(c,graph(selects,a)).data.dataset
    y=run(c,graph(selects,a,b)).data.dataset
    np.testing.assert_allclose(y[VAR].values[0],A[VAR].values[2],atol=1e-10,rtol=0)
    np.testing.assert_array_equal(y.time,[request])
    np.testing.assert_array_equal(y.baseline_ffill_anchor_time,[t[2]])
    np.testing.assert_array_equal(y.baseline_ffill_latest_raw_fine_utc,[t[2]])
    np.testing.assert_array_equal(y.baseline_ffill_latest_raw_coarse_utc,[t[2]])
    older_peer=coarse.dataset.copy(deep=True)
    older_peer[VAR].values[2]+=.61
    zpeer=run(replace(c,sources=(f,EcoDataBundle(older_peer))),graph(selects,a,b)).data.dataset
    np.testing.assert_allclose(zpeer[VAR]-y[VAR],.183,atol=1e-10,rtol=0)
    no_exact_coarse=coarse.dataset.isel(time=[0,1,3,4,5,6])
    with pytest.raises(ValueError,match="no later than"):
        run(replace(c,sources=(f,EcoDataBundle(no_exact_coarse))),graph(selects,a,b))
    revised=f.dataset.copy(deep=True)
    revised[VAR].values[1,2,2]+=.84
    revised[VAR].values[2,2,2]+=30.0
    z=run(replace(c,sources=(EcoDataBundle(revised),coarse)),graph(selects,a,b)).data.dataset
    assert float((z[VAR]-y[VAR]).values[0,2,2])==pytest.approx(.588)
    wrong=("B",b[1],b[2],{p:[str(t[3]+np.timedelta64(20,"m"))]})
    with pytest.raises(ValueError,match="no later than"):
        run(c,graph(selects,a,wrong))
    bad=("B",b[1],b[2],{p:[str(t[0]-np.timedelta64(1,"m"))]})
    with pytest.raises(ValueError):
        run(c,graph(selects,a,bad))
    netcdf(y,VAR)
    print(json.dumps(dict(case=93,latest_raw_fine_and_coarse_are_past=True,upstream_only_K=.588,independent_coarse_only_K=.183,
                         future_borrow_refused=True,netcdf=True)))


def test_097_true_daily_snapshot_residual_calendar_sample_statistic():
    d=genuine_spatial_bounds(physical_grid("2024-02-01T00",29,instantaneous=True))
    times=d.time.values[0]+np.arange(29)*np.timedelta64(1,"D")
    d=d.assign_coords(time=times)
    d.time.attrs.update(time_basis="UTC",timezone="UTC")
    c=replace(ctx(d),sources=(EcoDataBundle(d),EcoDataBundle(_sites(d))))
    a=("A","fusion.residual",["source:0","source:1"],{})
    opts={"statistic":"mean","target_frequency":"MS","temporal_semantics":"state"}
    b=("B","temporal.xclim_statistics",["A"],opts)
    A=run(c,graph(a)).data.dataset
    y=run(c,graph(a,b)).data.dataset
    np.testing.assert_allclose(y[VAR].values[0],A[VAR].values.mean(axis=0),atol=1e-9,rtol=0)
    revised=d.copy(deep=True);revised[VAR].values[12,2,2]+=2.9
    z=run(replace(c,sources=(EcoDataBundle(revised),c.sources[1])),graph(a,b)).data.dataset
    assert float((z[VAR]-y[VAR]).values[0,2,2])==pytest.approx(.1)
    mislabel=("B",b[1],b[2],{**opts,"temporal_semantics":"interval_mean","ape_complete_periods":True})
    with pytest.raises(ValueError):
        run(c,graph(a,mislabel))
    netcdf(y,VAR)
    print(json.dumps(dict(case=97,actual_same_UTC_daily_sample_count=29,upstream_only_K=.1,
                         state_sample_mean_not_daily_interval_mean=True,netcdf=True)))
