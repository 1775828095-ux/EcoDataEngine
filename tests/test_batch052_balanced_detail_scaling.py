"""Actual legacy apply and distinct older original two-source replay to guarded Scaling."""
from dataclasses import replace
import numpy as np,pytest,xarray as xr
from ecodata.core.schemas import EcoDataBundle
from ecodata.algorithms.spatiotemporal_detail import Reconstruction
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch047_true_coarse_area_and_repair import coarse_native
from test_batch047_root_physical_pairs import log
D="fusion.spatiotemporal_detail"; S="bias.xsdba_scaling"

def area_oracle(values):
    w=np.diff(np.sin(np.deg2rad([31.,31.5,32.,32.5,33.]))).reshape(2,2)
    return np.einsum("ij,tijkm->tik",w/w.sum(1)[:,None],np.asarray(values).reshape(-1,2,2,2,2))/2.

def _detail(start,n):
    d,coarse,c=coarse_native(start,n);v=c.variable
    for ds,res in ((d,.5),(coarse,1.)):
        for k,z in (("lat",31.),("lon",110.)):
            e=z+res*np.arange(ds.sizes[k]+1)
            ds[k+"_native_bounds"]=((k,"two"),np.c_[e[:-1],e[1:]])
            ds[k].attrs["bounds"]=k+"_native_bounds"
    p=d.copy(deep=True).assign_attrs(source_id="independent-native-fine-anchor-B48",source_role="measured")
    y,x=np.indices((4,4));t=np.arange(n)[:,None,None]
    d[v].values[:]+=.074*np.sin((.22*t+.33)*(x+2*y))+.015*(x-y)
    p[v].values[:]=.47+.072*x+.095*y+.044*np.sin(.34*t+.27*x*y)
    peer=d.copy(deep=True).assign_attrs(source_id=coarse.attrs["source_id"],source_role="model_estimate")
    peer[v].values[:]=np.repeat(np.repeat(coarse[v].values,2,axis=1),2,axis=2)
    r=Reconstruction(p,coarse,dict(variable=v,target_lat=list(d.lat.values),target_lon=list(d.lon.values),
                target_times=list(map(str,d.time.values))))
    c=replace(c,sources=(EcoDataBundle(d),EcoDataBundle(peer)),parameters=dict(reconstruction=r))
    return d,coarse,c,p

def replace_first(c,d):
    return replace(c,sources=(EcoDataBundle(d),*c.sources[1:]))

def detail_stage(ip="A",parents=None):
    return (ip,D,parents or ["source:0","source:1"],dict(fine_index=0,detail_strength=.8))

def synthetic_independent_same_area_reference(original_reference,coarse,v):
    """Analytic independent field with the same observed earlier physical area means."""
    truth=original_reference.copy(deep=True)
    t=np.arange(len(truth.time))[:,None,None];y,x=np.indices(truth[v].shape[-2:])
    residual=.082*np.sin(.22*t+.47*x-.37*y)+.032*x*y-.0124*y
    W=np.diff(np.sin(np.deg2rad([31.,31.5,32.,32.5,33.]))).reshape(2,2)
    means=np.einsum("ij,tijkm->tik",W/W.sum(1)[:,None],residual.reshape(-1,2,2,2,2))/2.
    truth[v].values[:]=np.repeat(np.repeat(coarse[v].values-means,2,axis=1),2,axis=2)+residual
    return truth.assign_attrs(source_id="independent-native-fine-area-screened-campaign-B52",source_role="measured",split="train")

def test_004_balanced_detail_replays_actual_independently_measured_earlier_native_pairs():
    i,method=4,S
    native,anchor,ctx,_=_detail("2025-01-01",12)
    old,old_coarse,early,distinct_observer=_detail("2022-01-01",365 if i==52 else 80)
    v=ctx.variable
    a=detail_stage()
    b=("B",method,["A"],dict(nquantiles=10) if i==82 else {})
    replay=run(early,graph(a)).data.dataset
    truth=synthetic_independent_same_area_reference(distinct_observer,old_coarse,v)
    if i!=4:
        dt=np.arange(len(truth.time))[:,None,None];y,x=np.indices(truth[v].shape[-2:])
        truth[v].values[:]+=(.21+.003*dt+.039*y+.031*np.cos(.22*dt+.22*x))
    assert replay.attrs["source_id"]==native.attrs["source_id"]!=truth.attrs["source_id"]
    assert replay.time_bounds.values[-1,1]<native.time_bounds.values[0,0]
    np.testing.assert_array_equal(replay.time_bounds,truth.time_bounds)
    for x in ("lat","lon"):
        np.testing.assert_array_equal(replay[x+"_native_bounds"],truth[x+"_native_bounds"])
    np.testing.assert_allclose(area_oracle(replay[v]),old_coarse[v],rtol=0,atol=1.e-10)
    if i==52:
        r=truth[v].groupby("time.month").sum(("time","lat","lon"))/replay[v].groupby("time.month").sum(("time","lat","lon"))
        assert len(r)==12 and np.isfinite(r).all()
        p=dict(fitted_state=xr.Dataset(dict(monthly_ratio=r),attrs=dict(unit="1",training_end=str(replay.time.values[-1]),
                        calibration_source_id=native.attrs["source_id"])))
    else:
        p=dict(historical_simulation=replay[v].assign_attrs(split="train"),training_reference=truth[v].assign_attrs(split="train"),
               calibration_source_id=native.attrs["source_id"])
    prior_archive={}
    if i==4:
        prior_archive=dict(historical_simulation=early.sources[0].dataset.assign_attrs(split="train"),
            detail_historical_peer=early.sources[1].dataset.assign_attrs(split="train"),
            detail_historical_visible=early.parameters["reconstruction"].fine.assign_attrs(split="train"),
            detail_historical_coarse=old_coarse.assign_attrs(split="train"),training_reference=truth)
        # No pre-fitted arrays: the actual two-source registered path replays A.
        p=dict(prior_resources=prior_archive)
    c=replace(ctx,parameters=dict(ctx.parameters,**p))
    bare=run(c,graph(a)).data.dataset
    whole=run(c,graph(a,b)).data.dataset
    modified=native.copy(deep=True);modified[v].values[5,2,2]+=.57
    changed=run(replace_first(c,modified),graph(a,b)).data.dataset
    aonly=float(abs(changed[v]-whole[v]).max());assert aonly>.12
    assert float(abs(whole[v]-bare[v]).max())>.02
    physical_mismatch=float(abs(area_oracle(whole[v])-anchor[v].values).max())
    if i==4:
        assert physical_mismatch<1.e-10
        np.testing.assert_allclose(area_oracle(changed[v]),anchor[v],rtol=0,atol=1.e-10)
        # A distinct physical earlier measurement changing fine contrast while
        # keeping the same trusted coarse supports is an independent B-only test.
        alt=truth.copy(deep=True);o=alt[v].values;off=np.zeros_like(o)
        weight=np.diff(np.sin(np.deg2rad([32.,32.5,33.])))
        off[:,:,2]=.029;off[:,:,3]=-.029
        alt[v].values[:]=o+off
        q=run(replace(c,parameters=dict(c.parameters,prior_resources=dict(prior_archive,training_reference=alt))),graph(a,b)).data.dataset
        b_only=float(abs(q[v]-whole[v]).max());assert b_only>.028
        np.testing.assert_allclose(area_oracle(q[v]),anchor[v],rtol=0,atol=1.e-10)
        for bad,reason in [
           (dict(prior_archive,training_reference=alt.assign_attrs(split="holdout")),"protected|Protected|split=train"),
           (dict(prior_archive,detail_historical_peer=prior_archive["historical_simulation"]),"distinct original modeled"),
           (dict(prior_archive,detail_historical_coarse=prior_archive["detail_historical_coarse"].assign_attrs(source_id="other original")), "same named"),
           (dict(prior_archive,training_reference=alt.assign({v:alt[v].copy(data=alt[v].values+.045)})),"do not preserve the trusted coarse"),
        ]:
            with pytest.raises(ValueError,match=reason):
                run(replace(c,parameters=dict(c.parameters,prior_resources=bad)),graph(a,b))
        with pytest.raises(ValueError,match="all four native earlier"):
            run(replace(c,parameters=dict(c.parameters,prior_resources={})),graph(a,b))
        np.testing.assert_array_equal(whole.time_bounds,native.time_bounds)
        netcdf(whole,v)
        log(case=i,verdict="N",actual_earlier_dual_A_days=len(replay.time),actual_later_original_days=len(whole.time),
            same_earlier_independent_native_area_coarse_support=True,fixed_original_coarse_preserved_by_balanced_actual_pair=True,
            A_only_changes_new_B_AOD=aonly,independent_B_only_changes_AOD=b_only,NC=True)
        return
