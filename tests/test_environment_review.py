import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms import dynamic_regime_selection as dr
from ecodata.algorithms.environment_features import (
    grid_signals, levels, panel_positions, station_signals,
)
from ecodata.algorithms.group_optimization import optimize
from ecodata.algorithms.streaming_deployment import stream_frozen_graph
from ecodata.desktop.paired_risk import PEAK_LIMIT
from ecodata.desktop.sampled_grid import _graph


@pytest.mark.parametrize("var,unit", [("precipitation","mm"), ("PM2.5","ug/m3"), ("PM10","µg/m³")])
def test_pilot_includes_isolated_development_peak_and_never_reads_sealed_values(var, unit):
    blocks = np.repeat(np.arange(100), 20)
    eligible = blocks < 80
    x = np.arange(len(blocks), dtype=float) % 7
    x[977] = 350.
    budget = dr.resolve_scale_budget(len(blocks),blocks)
    def draw():
        features = pd.DataFrame(levels(x,var,unit))
        return dr.representative_rows(eligible, blocks, budget, 53, features=features)
    plan = draw()
    assert 977 in dr.discovery_pilot(plan,budget)
    assert len(set(plan)) == len(plan) == len(dr.representative_rows(eligible,blocks,budget,53))
    assert eligible[plan].all()
    x[~eligible] = 1e9
    np.testing.assert_array_equal(draw(),plan)


def test_causal_change_is_station_specific_and_does_not_turn_depth_into_rate():
    frame = pd.DataFrame({"station":["a","b","b","a"]})
    clock = pd.to_datetime(["2001-01-02","2001-01-01","2001-01-02","2001-01-01"])
    x = np.array([34.,100.,76.,10.])
    signals = station_signals(frame,clock,x,"pm25","ug/m3")
    np.testing.assert_array_equal(signals["change_per_hour"],[1.,0.,-1.,0.])
    np.testing.assert_array_equal(signals["pollutant_rise"],[24.,0.,0.,0.])
    assert "rain_mm_per_hour" not in levels(x,"prcp","mm")
    assert levels(x,"precipitation","mm/day")["rain_mm_per_hour"][2] == pytest.approx(76/24)
    frame["interval_start"] = clock - pd.Timedelta(hours=2)
    frame["interval_end"] = clock
    np.testing.assert_array_equal(station_signals(frame,clock,x,"rain","mm")["rain_mm_per_hour"],x/2)


def test_grid_peak_is_reserved_only_in_discovery():
    x = np.zeros((18,18))
    x[5,7] = 55.
    plan = np.arange(64)
    y = x*2
    assert 97 in panel_positions((x,x),y,plan,True,"PM10","ug/m3")
    np.testing.assert_array_equal(panel_positions((x,x),y,plan,False,"PM10","ug/m3"), plan)
    y.flat[97] = np.nan
    assert 97 not in panel_positions((x,x),y,plan,True,"PM10","ug/m3")


@pytest.mark.parametrize("frames", [1,3])
def test_gradient_and_peak_consistent_at_frame_and_feature_chunk_boundaries(tmp_path, frames):
    x = np.zeros((4,260,260),np.float32)
    x[1,-1,-1] = 100.
    x[2,0,-1] = 80.
    other = np.ones_like(x)
    signals = grid_signals(x,other,np.arange(x.size),"PM10","ug/m3")
    assert signals["spatial_gradient"].reshape(x.shape)[2,0,0] == 0.
    assert signals["pollutant_peak"].max() == 100.
    paths = []
    for i, data in enumerate([x,other]):
        path = tmp_path/f"input{i}.nc"
        attrs = dict(units="ug/m3",physical_variable="PM10",
                     spatial_semantics="grid_estimate",temporal_semantics="instantaneous")
        xr.Dataset(dict(pm=(("time","lat","lon"),data,attrs)),
                   coords=dict(time=np.arange(4),lat=np.arange(260),lon=np.arange(260))).to_netcdf(path)
        paths.append(path)
    rule = dict(node_id="root",condition=dict(feature="spatial_gradient",op=">",threshold=50.),
                left=dict(node_id="high",candidate_id="b"),right=dict(node_id="low",candidate_id="a"))
    graph = dict(_graph(0,False),regime=rule,environment=dict(variable="PM10",unit="ug/m3"),
                 branches={"a":_graph(0,False),"b":_graph(1,False)})
    output = tmp_path/"out.nc"
    stream_frozen_graph(paths,"pm",graph,output,block_frames=frames)
    with xr.open_dataset(output) as result:
        np.testing.assert_array_equal(result.pm,np.where(signals["spatial_gradient"].reshape(x.shape)>50.,other,x))


@pytest.mark.parametrize("alternative", [True,False])
def test_healthy_majority_cannot_hide_supported_local_peak(alternative):
    blocks = np.repeat(np.arange(40),20)
    risk = np.tile(np.arange(20)<4,40)
    x = pd.DataFrame(dict(area=risk.astype(int)))
    tree = dr.RegimeNode(node_id="root",candidate_id="all",
                        condition=dict(feature="area",op=">",threshold=.5),
                        left=dict(node_id="risk",candidate_id="all"),
                        right=dict(node_id="stable",candidate_id="all"))
    spike = np.where(blocks%5==0,2.,np.where(blocks<20,.1,1.1))
    p = {"base":np.ones(len(x)), "all":np.where(risk,1.6,.15),
         "local":np.where(risk,spike,3.)}
    if alternative:
        p["safe"] = np.where(risk,.95,3.)
    chosen, log = optimize(tree,x,p,np.zeros(len(x)),blocks,blocks<20,blocks>=20,
                           "base",dr.resolve_scale_budget(len(x),blocks),.01,.5,peak_limit=PEAK_LIMIT)
    assert not log["repair_comparison"]["aggregate_risk"]
    assert log["local_repair"]
    assert chosen.right.candidate_id == "all"
    assert chosen.left.candidate_id == ("safe" if alternative else "base")
