"""Reverse GP → measured residual admits only disjoint actual same-epoch measurement roles."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch033_live_linear_gp import run, T, V
from test_batch033_two_independent_residual_cohorts import arrange, make_parent

A=dict(id="gp",algorithm="fusion.gp_residual",parents=["source:0"],parameters={})
B=dict(id="res",algorithm="fusion.residual",parents=["gp","source:1"],parameters={"outside_hull":"nearest"})

def fixture():
    c, gp_obs, new_obs = arrange()
    return replace(c,sources=(c.sources[0],make_parent(new_obs)),observations=gp_obs),gp_obs,new_obs

def verified_numeric():
    ctx,ob,gauge=fixture()
    aa=run(ctx,A)
    base=run(ctx,A,B)
    assert "residual_gp_std" in aa and "residual_gp_std" not in base
    altered_first=ob.copy(deep=True);altered_first.loc[4,"value"]+=.74
    achg=run(replace(ctx,observations=altered_first),A,B)
    altered_second=gauge.copy(deep=True);altered_second.loc[0,"value"]+=.56
    cc=replace(ctx,sources=(ctx.sources[0],make_parent(altered_second)))
    bchg=run(cc,A,B)
    np.testing.assert_array_equal(run(cc,A)[V],aa[V])
    da,db=float(abs(base[V]-achg[V]).max()),float(abs(base[V]-bchg[V]).max())
    assert da>.21 and db>.3
    file,_=artifact(base,"actual-independent-second-surface-residual.nc",V)
    with xr.open_dataset(BytesIO(file[1])) as f:
        np.testing.assert_array_equal(f[V],base[V])
        assert f.time.values==T

def test_distinct_independently_sampled_residual():
    verified_numeric()

@pytest.mark.parametrize("mutation,reason",[
    ("same-source","must be disjoint"),
    ("same-id","must be disjoint"),
    ("same-location","must be disjoint"),
    ("wrong-time","every actual upstream grid instant"),
    ("ambiguous-import","actual executed measured fitting cohort"),
])
def test_gp_second_table_cannot_recycle_native_training(mutation,reason):
    c,ob,bb=fixture()
    bb=bb.copy(deep=True)
    if mutation=="same-source":
        bb.attrs["source_id"]=ob.attrs["source_id"]
    elif mutation=="same-id":
        bb.loc[0,"station_id"]=ob.loc[0,"station_id"]
    elif mutation=="same-location":
        bb.loc[0,["latitude","longitude"]]=ob.loc[4,["latitude","longitude"]]
    elif mutation=="wrong-time":
        bb["time"]+=pd.Timedelta(minutes=22)
    elif mutation=="ambiguous-import":
        ds=run(c,A)
        raw=replace(c,sources=(EcoDataBundle(ds),c.sources[1]))
        with pytest.raises(ValueError,match=reason):
            run(raw,dict(B,parents=["source:0","source:1"]))
        return
    with pytest.raises(ValueError,match=reason):
        run(replace(c,sources=(c.sources[0],make_parent(bb))),A,B)
