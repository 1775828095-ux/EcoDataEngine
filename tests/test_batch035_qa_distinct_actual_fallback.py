"""A genuinely used fallback donor must be disjoint from independent QA model/gauge roles."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch029_qa_native_nearest_snapshot import fixture, run, EPOCH

F="fusion.series_missing_fallback"
Q="fusion.quality_aware"
V="pm25"

def data(closed=False):
    c=fixture()
    p,peer=(b.dataset.copy(deep=True) for b in c.sources)
    true_t=EPOCH.tz_localize(None).to_datetime64()
    ts=true_t+np.array([-1,0,1],dtype="timedelta64[h]")
    p=p.drop_vars("time").expand_dims(time=ts).copy(deep=True)
    for k in range(len(ts)):
        p[V].values[k]+=.15*k
    p.time.attrs.update(timezone="UTC")
    x=p.copy(deep=True).assign_attrs(source_id="truly-distinct-donor")
    x[V].values[:]+=.17
    if not closed:
        p[V].values[1,4,4]=np.nan
    return replace(c,sources=(EcoDataBundle(p),EcoDataBundle(x),EcoDataBundle(peer))),p,x,peer,true_t

def operators(t):
    a=dict(id="fallback",algorithm=F,parents=["source:0","source:1"],parameters={"primary_index":0})
    s=dict(id="epoch",algorithm="bridge.select_time",parents=["fallback"],parameters={"timestamps":[str(t)]})
    q=dict(id="qa",algorithm=Q,parents=["epoch","source:2"],parameters={})
    return a,s,q

def run_whole(ctx,*ops):
    # Legacy QA only accepts 2D; apply real nearest scope to a genuinely
    # changed target, not an arbitrary singleton-axis squeeze.
    a,s,q=ops
    p=ctx.sources[0].dataset
    yy=p.lat.values.copy();yy[3]+=.002
    xx=p.lon.values.copy();xx[3]-=.002
    # Interior target locations change; the original geographic extent
    # remains covered by both real sources and includes the gauges.
    target=replace(ctx,target_lat=tuple(yy),target_lon=tuple(xx))
    choose=dict(id="actual_target",algorithm="raster_task.spatial.nearest",parents=["epoch"],parameters={})
    return run(target,a,s,choose,dict(q,parents=["actual_target","source:2"]))

def independent():
    c,p,x,peer,t=data()
    a,s,q=operators(t)
    upstream=run(c,a)
    valid=np.isfinite(p[V])
    np.testing.assert_array_equal(upstream[V].values[valid],p[V].values[valid])
    assert upstream[V].values[1,4,4] == x[V].values[1,4,4]
    result=run_whole(c,a,s,q)
    moved=x.copy(deep=True);moved[V].values[1,4,4]+=.89
    aa=run_whole(replace(c,sources=(c.sources[0],EcoDataBundle(moved),c.sources[2])),a,s,q)
    obs=c.observations.copy(deep=True);obs.loc[obs.index[0],"value"]+=.71
    bb=run_whole(replace(c,observations=obs),a,s,q)
    assert float(abs(aa[V]-result[V]).max())>.34
    assert float(abs(bb[V]-result[V]).max())>.08
    f,_=artifact(result,"qa-after-actual-independent-fallback.nc",V)
    with xr.open_dataset(BytesIO(f[1])) as read:
        np.testing.assert_array_equal(read[V],result[V]);assert read.time.values==t

def test_verified_fallback_is_actual_input():
    independent()

@pytest.mark.parametrize("same,why",[
    ("peer","reuse an actual numerical fallback contributor"),("measured","reuse an actual numerical fallback contributor"),
    ("source","needs actual model and used fallback source identities"),
])
def test_live_used_fallback_lineage_denied(same,why):
    c,p,x,peer,t=data()
    if same=="peer":c=replace(c,sources=(*c.sources[:2],EcoDataBundle(peer.assign_attrs(source_id=x.attrs["source_id"]))))
    elif same=="measured":c.observations.attrs["source_id"]="  TRULY-DISTINCT-DONOR  "
    else:c=replace(c,sources=(c.sources[0],EcoDataBundle(x.assign_attrs(source_id="")),c.sources[2]))
    with pytest.raises(ValueError,match=why):
        run_whole(c,*operators(t))

def test_unused_fallback_is_not_a_numerical_contributor():
    c,p,x,peer,t=data(closed=True)
    c=replace(c,sources=(*c.sources[:2],EcoDataBundle(peer.assign_attrs(source_id=x.attrs["source_id"]))))
    assert np.isfinite(run_whole(c,*operators(t))[V]).all()
