"""Real matched earlier MetPy stations, independent center sensors, not a static image."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms import native_metpy_daily as scoped
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.raster_linear_baseline_successor import TARGETS
from ecodata.core.schemas import EcoDataBundle
from test_remediation009_train_metpy import V,YS,XS,ctx,execute,graph,input_data,reopen,rerun_each
from test_batch024_prior_exact_spatial import backend_report

REG=platform_registry()
CASES={"10-044":(scoped.BARNES,scoped.EXTREME),"10-079":(scoped.CRESSMAN,scoped.QDM),
       "10-089":(scoped.CRESSMAN,scoped.EXTREME),"10-094":(scoped.BARNES,scoped.DYNAMIC)}
LIN="baseline.temporal_linear"


def daily(alt,method,*,app_days=None):
    lengthy=method==scoped.EXTREME
    app,q,g=input_data(alt,n=(app_days or (420 if lengthy else 33+alt)))
    raw,early,_=input_data(alt,earlier=True,n=(850 if lengthy else 74+alt))
    if method==scoped.DYNAMIC:
        g=xr.Dataset(coords=dict(lat=np.linspace(34.16,34.82,6),lon=np.linspace(109.13,109.81,6)),attrs=g.attrs)
    def weather(n,seed):
        t=np.arange(n);r=np.random.default_rng(seed)
        heat=286.12+.5*np.sin(t*.174)+.33*np.cos(t*.42)+.017*(t%24)
        if lengthy:
            for i in range(4,n-4,7):
                heat[i:i+4]+=np.array([.24,1.,.67,.19])*(6.5+r.weibull(1.66)*11.)
        return heat
    ah=weather(len(app.time),71+alt)
    hh=weather(len(raw.time),217+alt)
    def measure(n,signal):
        j=np.arange(n)[:,None]
        points=signal[:,None]+1.4*(YS-34.)+.81*(XS-109.)**2+.17*np.cos(j*.19+YS*1.12-XS)
        return points
    q.value=measure(len(app.time),ah).ravel()
    early.value=measure(len(raw.time),hh).ravel()
    y,x=np.meshgrid(g.lat.values-34.,g.lon.values-109.,indexing="ij")
    t=np.arange(len(raw.time))[:,None,None]
    truth=hh[:,None,None]+.53+(2.0*y+.7*x**2)+.17*np.sin(t*.21+x+y)+.28*y*x
    ref=xr.Dataset({V:(("time","lat","lon"),truth,{**app[V].attrs,"spatial_semantics":"point"})},
                  coords=dict(time=raw.time,lat=g.lat,lon=g.lon),
                  attrs=dict(crs="EPSG:4326",time_basis="UTC",split="train",source_role="measured",
                         ecodata_resource_role="training_reference",ecodata_resource_for=app.attrs["source_id"],
                         ecodata_resource_provenance="measured",source_id="independent surveyed target sensors"))
    ref["station_id"]=(("lat","lon"),np.array([f"survey-centre-{i+1}" for i in range(x.size)]).reshape(x.shape))
    raw.attrs.update(split="train",ecodata_resource_role="historical_simulation")
    return app,q,g,{"historical_simulation":raw,"training_reference":ref,scoped.EARLIER:early}


def route_opts(method):
    if method==scoped.EXTREME:
        return dict(cluster_thresh="290 K",q_thresh=.72,frac=.30,power=1.,nquantiles=10)
    if method==scoped.QDM:
        return {"nquantiles":10}
    return {}


@pytest.mark.parametrize("case",CASES)
@pytest.mark.parametrize("alt",[0,1])
def test_actual_barnes_or_cressman_uses_earlier_same_network_and_separate_targets(case,alt):
    A,B=CASES[case]
    d,q,g,prior=daily(alt,B)
    opts=route_opts(B)
    n=graph(A,B,**opts)
    c=ctx(d,q,g,prior_resources=prior)
    out,trace=execute(c,*n)
    p=trace[-1]["outputs"]["field"]["metadata"]["task_resources"]["prior_graph_replay"]
    assert p["operations"]==[A] and p["verified_independent_exact_target_measurements"]
    assert not p["used_acceptance_labels_for_fitting"] and not p["application_values_used_for_fitting"]
    assert p["application_unlabelled_distribution_used_for_adjustment"]==(B!=scoped.DYNAMIC)
    est=scoped.run(c,REG.get(A),scoped.prepare(c,"temperature",long_tail=B==scoped.EXTREME)).data.dataset
    assert float(abs(est[V]-out[V]).max())>.08
    if B==scoped.EXTREME:
        # Independent public single-epoch implementation at a real hot day
        # confirms cached geometry did not change the actual MetPy values.
        j=int(est[V].values[:,1,1].argmax())
        clock=d.time.values[j]
        singles=q.loc[q.time==clock].copy()
        direct=REG.get(A).run(ctx(d.isel(time=j),singles,g)).data.dataset
        np.testing.assert_array_equal(direct[V],est[V].isel(time=j))
    j=int(est[V].values[:,1,1].argmax()) if B==scoped.EXTREME else 4
    moved=q.copy();moved.loc[(moved.time==d.time.values[j]) & (moved.latitude<34.65),"value"]+=1.7
    up,_=execute(ctx(d,moved,g,prior_resources=prior),*n)
    sensor=prior["training_reference"].copy(deep=True)
    if B==scoped.DYNAMIC:
        sensor[V].values[:,:3,:3]+=.92
        sensor[V].values[:,3:,3:]-=.54
    else:
        sensor[V].values[:]+=.47
    down,_=execute(ctx(d,q,g,prior_resources={**prior,"training_reference":sensor}),*n)
    av=float(abs(up[V]-out[V]).max()); bv=float(abs(down[V]-out[V]).max())
    assert av>.1 and bv>.08
    if B==scoped.DYNAMIC:
        other=np.arange(len(d.time))!=j
        np.testing.assert_array_equal(up[V].values[other],out[V].values[other])
        assert p["earlier_spatial_blocks"]==9 and p["surveyed_centres"]==36
    reopened=out.copy(deep=False)
    reopen(reopened)
    print(json.dumps(dict(case=case,variant=alt,A_only_K=av,B_independent_earlier_K=bv,
            app=d.time.size,early=prior["historical_simulation"].time.size,
            sites=int(g.lat.size*g.lon.size),readback=True,
            modelled_application_tail_or_distribution_applied=B!=scoped.DYNAMIC)))


@pytest.mark.parametrize("fault,why",[("hold","split=train"),("same","distinct identities"),("wrong_time","matched exact UTC"),
   ("wrong_support","independent fixed sensor centres"),("earlier_station_moves","same measured station IDs")])
def test_extreme_and_qdm_cannot_train_on_reused_or_unpaired_sensor_traces(fault,why):
    app,q,g,prior=daily(1,scoped.QDM)
    r=prior["training_reference"]
    if fault=="hold":r.attrs["split"]="holdout"
    if fault=="same":prior[scoped.EARLIER].attrs["source_id"]=q.attrs["source_id"]
    if fault=="wrong_time":
        later=r.assign_coords(time=r.time+np.timedelta64(1,"D"))
        later.time.attrs.update(timezone="UTC",time_basis="UTC")
        prior["training_reference"]=later
    if fault=="wrong_support":r[V].attrs["spatial_semantics"]="cell_mean"
    if fault=="earlier_station_moves":
        m=prior[scoped.EARLIER];m.loc[m.station_id=="independent-3","longitude"]+=.02
    with pytest.raises(ValueError,match=why):
        execute(ctx(app,q,g,prior_resources=prior),*graph(scoped.CRESSMAN,scoped.QDM,nquantiles=10))


def hourly(alt):
    d,q,g=input_data(alt,n=12+alt)
    labels=pd.date_range("2025-08-07T13" if alt else "2024-07-18T20",periods=len(d.time),freq="h")
    d=d.assign_coords(time=labels)
    d.time.attrs.update(timezone="UTC",time_basis="UTC")
    d[V].attrs["physical_definition"]="actual native instantaneous near-surface temperature"
    q.time=np.repeat(labels.values,len(YS))
    g.attrs.update(source_role="target_geometry")
    return d,q,g


@pytest.mark.parametrize("alt",[0,1])
def test_station_linear_then_true_distinct_bracketed_time_linear(alt):
    d,q,g=hourly(alt)
    span=d.time.values
    t0=span[4]+np.timedelta64(21+alt*5,"m")
    t1=span[6]+np.timedelta64(16+alt*9,"m")
    times=[span[3],t0,t1]
    n=graph(scoped.LINEAR,LIN,**{TARGETS:[str(z) for z in times]})
    c=ctx(d,q,g)
    z,_=execute(c,*n)
    parent=rerun_each(c,scoped.LINEAR)
    expected=parent.interp(time=times)
    np.testing.assert_allclose(z[V],expected,rtol=0,atol=1e-10)
    q=q.copy();q.loc[(q.time==span[4])&(q.longitude>109.2),"value"]+=1.46
    change,_=execute(ctx(d,q,g),*n)
    effect=np.max(np.abs(change[V].values-z[V].values),axis=(1,2))
    assert effect[1]>.1 and max(effect[0],effect[2])==0.
    with pytest.raises(ValueError,match="bracketed"):
        execute(c,*graph(scoped.LINEAR,LIN,**{TARGETS:[str(span[-1]+np.timedelta64(1,"h"))]}))
    reopen(z)
    print(json.dumps(dict(case="10-066",variant=alt,A_only_K=float(effect[1]),exact_anchor_unchanged=True,
              estimated_distinct_times=2,app=len(d.time),readback=True)))
