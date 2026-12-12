"""Actual solver and calendar products are not falsely counted as a gap rerun."""
from dataclasses import replace

import numpy as np
import pytest

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_coarse_exact_scalar_utc_noop import recipe
from test_raster_pchip_scoped_interval import VAR,ctx,hour,pipe


def test_complete_xclim_outputs_authenticate_actual_counts_intervals_and_no_new_repair():
    t=np.datetime64("2025-06-01","ns")+np.arange(6)*np.timedelta64(1,"D")
    src=hour(6).assign_coords(time=t)
    src["time_bounds"]=(("time","edge"),np.column_stack((t,t+np.timedelta64(1,"D"))))
    src.time.attrs.update(bounds="time_bounds",time_basis="UTC")
    c=ctx(src)
    a=dict(id="A",algorithm="temporal.xclim_statistics",parents=["source:0"],
           parameters={"ape_complete_periods":True,"target_frequency":"3D","statistic":"mean","temporal_semantics":"interval_mean"})
    b=dict(id="B",algorithm="reconstruction.grid_gap_linear",parents=["A"],parameters={"grid_gap_recovery":True})
    p=pipe()
    def run(c,*g):
        return p.run_graph(c,dict(nodes=list(g),output=g[-1]["id"]),auto_bridge=False,allow_method_replanning=False)
    actual=run(c,a).data.dataset
    assert np.isfinite(actual[VAR]).all() and np.all(actual.contributing_sample_count.values==3)
    with pytest.raises(DAGError) as error:
        run(c,a,b)
    assert error.value.details["kind"]=="no_new_information"
    rec=error.value.details["no_operation"]
    assert rec["executed"] is False and rec["verified_continuous_intervals"]==2
    assert rec["actual_bounds_preserved"] and rec["kept_values"]==actual[VAR].size
    invalid=src.copy(deep=True);invalid[VAR].values[1,3,3]=np.nan
    with pytest.raises(DAGError,match="Missing/invalid samples") as not_repaired:
        run(replace(c,sources=(EcoDataBundle(invalid),)),a,b)
    assert not_repaired.value.details["kind"]=="input_contract"


def test_actual_complete_coarse_projection_does_not_run_nearest_gap_recovery():
    _,_,c,g,_=recipe()
    b=dict(id="B",algorithm="reconstruction.grid_gap_nearest",parents=[g["output"]],parameters={"grid_gap_recovery":True})
    actual=pipe().run_graph(c,g,auto_bridge=False,allow_method_replanning=False).data.dataset
    assert np.isfinite(actual.aod).all()
    with pytest.raises(DAGError) as e:
        pipe().run_graph(c,dict(nodes=g["nodes"]+[b],output="B"),auto_bridge=False,allow_method_replanning=False)
    assert e.value.details["kind"]=="no_new_information"
    q=e.value.details["no_operation"]
    assert q["executed"] is False and q["actual_bounds_preserved"] and q["kept_values"]==actual.aod.size
