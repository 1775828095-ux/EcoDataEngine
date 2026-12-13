"""Numerical tails from the same actual four modeled and four measured centres."""
from dataclasses import replace
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_remediation002_spatial_quantile import setup,route,VAR
from test_remediation007_train_spatial import data
from test_batch021_history_output_directions import run,netcdf

MEDIAN="spatial.xarray_median"
EXTREME="bias.xsdba_extreme"


def samples(alt):
    app,hist,ref,_,g=data("median",alt)
    def extend(ds,start,n,seed,role):
        rng=np.random.default_rng(seed)
        j=np.arange(n)
        heat=np.full(n,0.3)+.8*np.sin(j*.4)+.4*np.cos(j*.17)
        for k in range(4,n-4,7):
            heat[k:k+4]+=np.array([.25,1.,.6,.17])*(6.+rng.weibull(1.5)*10.)
        y,x=np.indices((len(ds.lat),len(ds.lon)))
        base=285.65+heat[:,None,None]+.06*y+.09*x+.11*np.sin(j[:,None,None]*.16+y-x)
        if role=="measured":
            base+=.4+.012*(base-283)**1.38+.08*np.sin(j[:,None,None]*.13)
        t=np.datetime64(start,"ns")+j*np.timedelta64(1,"D")
        v=xr.Dataset({VAR:(("time","lat","lon"),base,ds[VAR].attrs),
                      "time_bounds":(("time","bounds"),np.column_stack((t,t+np.timedelta64(1,"D"))))},
                     coords=dict(time=t,lat=ds.lat,lon=ds.lon),attrs=ds.attrs)
        v.time.attrs.update(timezone="UTC",bounds="time_bounds")
        v.time.encoding["units"]=v.time_bounds.encoding["units"]="days since 2010-01-01"
        return v
    return (extend(app,"2024-04-01" if not alt else "2023-01-02",420,39+alt,"forecast"),
            extend(hist,"2016-05-01" if not alt else "2013-04-01",960,12+alt,"forecast"),
            extend(ref,"2016-05-01" if not alt else "2013-04-01",960,12+alt,"measured"),g)


def policy(ctx,threshold="290 K"):
    return replace(ctx,parameters={**ctx.parameters,"cluster_thresh":threshold,"nquantiles":10,
                                    "q_thresh":.75,"frac":.30,"power":1.})


def fitted(d,h,r,g,threshold="290 K"):
    return run(policy(setup(d,h,r,g),threshold),route(MEDIAN,EXTREME))


@pytest.mark.parametrize("alt",[0,1])
def test_sources_recompute_actual_native_median_and_per_centre_tails(alt):
    d,h,r,g=samples(alt)
    base=fitted(d,h,r,g)
    out=base.data.dataset
    proof=base.report["resource_preparation"]["prior_graph_replay"]["verified_native_spatial_quantile"]
    assert proof["sample_statistic"]=="median" and proof["uses_unlabeled_application_distribution_for_adjustment"]
    assert proof["source_members_per_output"]==4 and not proof["actual_observed_area"] and not proof["used_acceptance_labels_for_fitting"]
    ca=run(setup(d,h,r,g),route(MEDIAN)).data.dataset
    assert float(abs(ca[VAR]-out[VAR]).max())>.2
    top=int(ca[VAR].values[:,0,0].argmax())
    e=d.copy(deep=True);e[VAR].values[top,:2,:2]+=2.05
    from_a=fitted(e,h,r,g).data.dataset
    measured=r.copy(deep=True);measured[VAR].values[:,0:2,0:2]+=.48
    from_b=fitted(d,h,measured,g).data.dataset
    dv=(from_a[VAR]-out[VAR]).values
    bv=(from_b[VAR]-out[VAR]).values
    assert abs(dv[top,0,0])>.25 and np.max(np.abs(bv[:,0,0]))>.25
    for z in (dv,bv):
        assert np.max(np.abs(z[:,1,:]))<1e-10 and np.max(np.abs(z[:,0,1]))<1e-10
    assert out[VAR].attrs["spatial_statistic"]=="sample_median" and out[VAR].attrs["spatial_semantics"]=="grid_estimate"
    np.testing.assert_array_equal(out.time_bounds,d.time_bounds)
    netcdf(out,VAR)
    print(json.dumps(dict(case="10-009",variant=alt,A_hot_K=float(abs(dv[top,0,0])),B_only_K=float(abs(bv[:,0,0]).max()),
                          unchanged_other_tiles=True,readback=True,app=d.sizes["time"],earlier=h.sizes["time"],
                          tiles=int(out[VAR].size/len(out.time)))))


@pytest.mark.parametrize("bad,reason",[
    ("too_few","Too few separated hot"),("holding","split=train"),("area","actual declared spatial support"),
    ("shift","exact disjoint|complete"),("no_replay","same-operator earlier replay"),
])
def test_median_extreme_refuses_bad_support_or_insufficient_tail(bad,reason):
    d,h,r,g=samples(0)
    if bad=="holding":r.attrs["split"]="holdout"
    if bad=="area":r[VAR].attrs["spatial_semantics"]="cell_mean"
    if bad=="shift":r=r.assign_coords(lon=r.lon+.005)
    with pytest.raises(ValueError,match=reason):
        p=policy(setup(d,h,r,g),threshold=("340 K" if bad=="too_few" else "290 K"))
        run(p,route(MEDIAN,EXTREME,replay=bad!="no_replay"))
