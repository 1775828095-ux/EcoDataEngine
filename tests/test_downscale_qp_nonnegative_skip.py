"""A previously constrained QP field needs no repeated zero clipping."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_qp_explicit_station_time_bounds import V,QP,SEM,fixture

B="constraint.series_nonnegative"


def sol(c,*nodes):
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,dict(nodes=list(nodes),output=nodes[-1]["id"]),
                                               auto_bridge=False,allow_method_replanning=False)


def graph():
    return (dict(id="time",algorithm=SEM,parents=["source:0"],parameters={"target_time_frequency":"3h"}),
            dict(id="qp",algorithm=QP,parents=["time"],parameters={}),
            dict(id="bound",algorithm=B,parents=["qp"],parameters={}))


def test_actual_direct_valid_qp_zero_clip_reports_no_new_information():
    c=fixture();g=graph()
    p=sol(c,*g[:2]).data
    assert np.isfinite(p.dataset[V]).all() and (p.dataset[V]>=0).all()
    with pytest.raises(DAGError) as skip:
        sol(c,*g)
    assert skip.value.details["kind"]=="no_new_information"
    r=skip.value.details["no_operation"]
    assert r["reason_code"]=="FINITE_TIMED_QP_ALREADY_NONNEGATIVE"
    assert r["executed"] is False and r["clipped_values"]==0 and r["retained_values"]==32
    assert skip.value.trace[-1]["status"]=="SKIPPED_NO_NEW_INFORMATION"
    (_,blob),_=artifact(p.dataset,"qp-already-nonnegative.nc",V)
    with xr.open_dataset(BytesIO(blob)) as reopened:
        np.testing.assert_array_equal(reopened[V],p.dataset[V])
        np.testing.assert_array_equal(reopened.time_bounds,p.dataset.time_bounds)
    # The explicit sign constraint remains required. A disk artifact with a
    # matching history cannot pretend to be this graph's actual A producer.
    with pytest.raises(DAGError,match="explicitly nonnegative timed task"):
        sol(replace(c,model_constraints={"nonnegative":False}),*g)
    clip=dict(g[-1],parents=["source:0"])
    spoof=replace(c,sources=(p,),observations=None)
    allowed=sol(spoof,clip)
    rr=allowed.report["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    assert rr["clipped_values"]==0  # old generic signed forecast behavior remains unchanged
    signed=p.dataset.copy(deep=True);signed[V].values[0,1,1]=-.25
    assert not platform_registry().get(B).already_nonnegative_qp(replace(c,sources=(replace(p,dataset=signed),)))
    changed=sol(replace(spoof,sources=(EcoDataBundle(signed),)),clip)
    assert changed.data.dataset[V].values[0,1,1]==0
    assert changed.report["trace"][-1]["outputs"]["field"]["metadata"]["report"]["clipped_values"]==1
