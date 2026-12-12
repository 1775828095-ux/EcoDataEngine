"""Numerical alternate for B53.003, separate from the published batch counts."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import sparse

from ecodata.algorithms.spatiotemporal_detail import Reconstruction
from ecodata.algorithms.detail_total_error import CONTRIBUTORS,WINDOW,STEP,ERROR
from ecodata.algorithms.raster_reconstruction_task import edges,overlap_weights
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch047_root_physical_pairs import VAR,temp,ctx

DETAIL="fusion.spatiotemporal_detail"
WEIGHT="fusion.uncertainty_weighted"
A=("detail",DETAIL,["source:0","source:1"],{"fine_index":0,"detail_strength":1.})
B=("weight",WEIGHT,["detail","source:2"],{})
IDENT=("controlled separate fine temperature model","controlled actual coarse measurement","controlled independent alternate native temperature model","controlled independent high-precision instrument")

def _clock(ds):
    ds.time.attrs.update(time_basis="UTC",timezone="UTC",bounds="time_bounds")
    ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="hours since 2000-01-01"


def source_window(start,seed):
    """Four independently perturbed mechanisms on the same physical phenomenon."""
    base=temp(start,8)
    base[VAR].attrs.update(spatial_semantics="cell_mean",temporal_semantics="interval_mean",time_basis="UTC",
                           physical_definition="hourly mean 2 metre air temperature over each actual original cell")
    original=base[VAR].values.copy()
    k,y,x=np.indices(original.shape)
    actual=original+.75*np.sin(k*.76+seed*.1)+.12*y*x*np.sin(seed*.47)+.3*np.cos(y*.7-x*.4)
    a,b,c,d=(np.random.default_rng(s) for s in np.random.SeedSequence(69934+seed).spawn(4))
    fine=base.copy(deep=True).assign_attrs(source_id=IDENT[0],source_role="model_estimate",time_basis="UTC")
    fine[VAR].values[:]=actual+a.normal(0.,.66+.019*y+.013*x,actual.shape)
    raw=fine.isel(time=[0,2,4,6,7]).copy(deep=True)
    # Work in true overlap-weighted area, never new fine point samples.
    ycf=base.lat.values.reshape(3,2).mean(axis=1);xcf=base.lon.values.reshape(3,2).mean(axis=1)
    g=sparse.kron(overlap_weights(edges(base.lat),edges(ycf),True),overlap_weights(edges(base.lon),edges(xcf))).tocsr()
    report=(g@actual.reshape(8,36).T).T.reshape(8,3,3)
    j,y0,x0=np.indices(report.shape)
    coarse=base.drop_dims(("lat","lon")).assign_coords(lat=ycf,lon=xcf).assign_attrs(
           source_id=IDENT[1],source_role="measured",time_basis="UTC")
    coarse[VAR]=(("time","lat","lon"),report+b.normal(0.,.29+.012*y0+.013*x0,report.shape),dict(base[VAR].attrs))
    for axis in ("lat","lon"):
        ee=edges(coarse[axis])
        coarse[axis+"_bounds"]=((axis,"edges"),np.c_[ee[:-1],ee[1:]])
        coarse[axis].attrs['bounds']=axis+"_bounds"
    app=fine.isel(time=slice(1,7)).copy(deep=True)
    proxy=app.copy(deep=True).assign_attrs(source_id=IDENT[1],source_role="model_estimate")
    proxy[VAR].values[:]=coarse[VAR].values[1:7].repeat(2,axis=1).repeat(2,axis=2)
    peer=app.copy(deep=True).assign_attrs(source_id=IDENT[2],source_role="model_estimate")
    peer[VAR].values[:]=(actual+c.normal(0.,.75+.018*y+.019*x,actual.shape))[1:7]
    truth=app.copy(deep=True).assign_attrs(source_id=IDENT[3],source_role="measured",split="calibration")
    truth[VAR].values[:]=(actual+d.normal(0.,.006,actual.shape))[1:7]
    for ds in (raw,app,proxy,coarse,peer,truth):_clock(ds)
    lat=tuple(app.lat.values);lon=tuple(app.lon.values)
    contract=Reconstruction(raw,coarse.isel(time=slice(1,7)),dict(variable=VAR,target_lat=lat,target_lon=lon,target_times=app.time.values))
    cfg=replace(ctx(app),sources=tuple(EcoDataBundle(s) for s in (app,proxy,peer)),target_lat=lat,target_lon=lon,
                parameters=dict(reconstruction=contract))
    return cfg,truth,base.time_bounds.values[[0,-1],[0,-1]]


def archive():
    current,_,bounds=source_window("2025-06-02",36)
    r=run(current,graph(A));p=r.data.dataset
    live=backend_report(r,DETAIL)
    finger=live["uncertainty_recipe_fingerprint"]
    errors,peer_errors,windows=[],[],[]
    t=pd.date_range("2025-04-11",periods=10,freq="4D")
    for seed,date in enumerate(t,41):
        past,truth,interval=source_window(date,seed)
        qa=run(past,graph(A))
        assert backend_report(qa,DETAIL)["uncertainty_recipe_fingerprint"]==finger
        native=qa.data.dataset
        np.testing.assert_array_equal(native.time_bounds,truth.time_bounds)
        assert truth.attrs["source_id"] not in {s.dataset.attrs["source_id"] for s in past.sources}
        errors.append(native[VAR].values-truth[VAR].values)
        peer_errors.append(past.sources[2].dataset[VAR].values-truth[VAR].values)
        windows.append([pd.Timestamp(z).isoformat()+"Z" for z in interval])
    sigma=np.std(np.stack(errors),axis=0,ddof=1)
    sigma_b=np.std(np.stack(peer_errors),axis=0,ddof=1)
    assert min(float(sigma.min()),float(sigma_b.min()))>.01
    proof=p[[VAR,"time_bounds","lat_bounds","lon_bounds"]].rename({VAR:"uncertainty"}).copy(deep=True)
    proof.uncertainty.values[:]=sigma
    proof.uncertainty.attrs.update(uncertainty_kind="standard_deviation")
    proof[ERROR]=((WINDOW,STEP,"lat","lon"),np.stack(errors),dict(units="K"))
    proof=proof.assign_coords({WINDOW:np.arange(len(windows)),STEP:np.arange(sigma.shape[0])})
    proof.attrs.update(ecodata_resource_role="output_uncertainty",ecodata_resource_for=IDENT[0],
              ecodata_resource_variable=VAR,uncertainty_for_algorithm=DETAIL,
              ecodata_resource_provenance="independent_calibration",source_id="separate archived Detail versus same-cell measurement errors",
              calibration_reference_source_id=IDENT[3],calibration_reference_role="measured",
              calibration_end=windows[-1][1],detail_calibration_windows_utc=json.dumps(windows),
              uncertainty_recipe_fingerprint=finger,detail_independent_peer_source_id=IDENT[2],
              detail_cross_source_error_policy="separately_justified_independent_source_errors")
    peer=current.sources[2].dataset.copy(deep=True)
    peer["uncertainty"]=(peer[VAR].dims,sigma_b,dict(units="K",uncertainty_kind="standard_deviation",uncertainty_for_variable=VAR))
    c=replace(current,sources=(*current.sources[:2],EcoDataBundle(peer)),
              parameters={**current.parameters,"workflow_uncertainty_candidates":[proof]})
    return c,p,proof,live,bounds


@pytest.fixture(scope="module")
def calibrated_details():
    return archive()


def test_exact_real_detail_produces_new_inverse_variance_values_and_disk(calibrated_details):
    c,actual,proof,live,_=calibrated_details
    peer=c.sources[2].dataset
    a,b=proof.uncertainty**-2,peer.uncertainty**-2
    raw_calibration,_=artifact(proof,"actual-earlier-offline-Detail-calibration.nc","uncertainty")
    with xr.open_dataset(BytesIO(raw_calibration[1])) as check:
        reusable=check.load()
        np.testing.assert_array_equal(reusable[ERROR],proof[ERROR])
    c=replace(c,parameters={**c.parameters,"workflow_uncertainty_candidates":[reusable]})
    z=run(c,graph(A,B));out=z.data.dataset
    assert backend_report(z,WEIGHT)["uncertainty_covariance_assumption"]=="independent_source_errors"
    weights=backend_report(z,WEIGHT)["uncertainty_bindings"]
    assert weights[0]["detail_calibration_windows"]==10
    assert set(live[CONTRIBUTORS])==set(IDENT[:2])
    np.testing.assert_allclose(out[VAR],(a*actual[VAR]+b*peer[VAR])/(a+b),atol=1e-10,rtol=0)
    np.testing.assert_allclose(out.uncertainty,np.sqrt(1./(a+b)),atol=1e-10,rtol=0)
    edit=c.sources[0].dataset.copy(deep=True);edit[VAR].values[2,2,2]+=1.45
    q=run(replace(c,sources=(EcoDataBundle(edit),*c.sources[1:])),graph(A,B)).data.dataset
    g=peer.copy(deep=True);g[VAR].values[2,2,2]+=.63
    z2=run(replace(c,sources=(*c.sources[:2],EcoDataBundle(g))),graph(A,B)).data.dataset
    da=float(abs(q[VAR]-out[VAR]).max());db=float(abs(z2[VAR]-out[VAR]).max())
    assert min(da,db)>.03
    old=c.parameters["reconstruction"]
    native_coarse=old.coarse.copy(deep=True)
    native_coarse[VAR].values[2,1,1]+=.49
    new=Reconstruction(old.fine,native_coarse,old.request)
    proxy=c.sources[1].dataset.copy(deep=True)
    proxy[VAR].values[:]=native_coarse[VAR].values.repeat(2,axis=1).repeat(2,axis=2)
    coarse_change=replace(c,sources=(c.sources[0],EcoDataBundle(proxy),c.sources[2]),
                          parameters={**c.parameters,"reconstruction":new})
    more=run(coarse_change,graph(A,B)).data.dataset
    dc=float(abs(more[VAR]-out[VAR]).max());assert dc>.05
    model_A=run(coarse_change,graph(A)).data.dataset
    np.testing.assert_allclose(new.aggregate(model_A[VAR]),native_coarse[VAR],atol=1e-9,rtol=0)
    bypass=(a*c.sources[0].dataset[VAR]+b*peer[VAR])/(a+b)
    assert float(abs(out[VAR]-bypass).max())>.05
    f,_=artifact(out,"noncount-actual-bounded-detail-total-error-weighted.nc",VAR)
    from hashlib import sha256
    with xr.open_dataset(BytesIO(f[1])) as nc:
        for name in (VAR,"time","uncertainty","time_bounds","lat_bounds","lon_bounds"):
            np.testing.assert_array_equal(nc[name],out[name])
    print(json.dumps(dict(noncounting_B53_003=True,numeric=True,A_only_delta_K=da,independent_peer_delta_K=db,
                actual_coarse_anchor_delta_K=dc,true_earlier_independent_error_windows=10,fusion_values=out[VAR].size,
                calibration_sigma_min_K=float(proof.uncertainty.min()),calibration_sigma_max_K=float(proof.uncertainty.max()),
                calibrated_previous_mean_error_max_K=weights[0]["detail_error_mean_max_abs_K"],
                readback=True,netcdf_sha=sha256(f[1]).hexdigest(),
                no_assumed_verified_real_field_error_independence=True)),flush=True)


def test_wrong_recipe_protection_overlap_false_sigma_or_reused_ancestors_are_refused(calibrated_details):
    c,actual,proof,live,bounds=calibrated_details
    raw=c.sources[2].dataset
    def resource(src):return replace(c,parameters={**c.parameters,"workflow_uncertainty_candidates":[src]})
    alternative=(*A[:3],{**A[3],"detail_strength":.73})
    with pytest.raises(ValueError,match="live same-recipe bounded"):
        run(c,graph(alternative,B))
    false_sd=proof.copy(deep=True);false_sd.uncertainty.values[:]*=1.3
    dup=proof.copy(deep=True);dup[ERROR].values[-1]=dup[ERROR].values[-2]
    zeros=proof.copy(deep=True);zeros[ERROR].values[:,0,2,2]=.25
    colliding=json.loads(proof.attrs["detail_calibration_windows_utc"])
    # Reach original raw UTC anchor before the current selected output starts.
    end=pd.Timestamp(bounds[0]);early=end-pd.Timedelta(hours=8)
    colliding[-1]=[early.isoformat()+"Z",end.isoformat()+"Z"]
    frozen_day=proof.assign_attrs(detail_calibration_windows_utc=json.dumps(colliding),calibration_end=colliding[-1][1])
    t=json.loads(proof.attrs["detail_calibration_windows_utc"])
    t[0]=[(pd.Timestamp(v)+pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ") for v in t[0]]
    wrong_phase=proof.assign_attrs(detail_calibration_windows_utc=json.dumps(t))
    late=proof.assign_attrs(calibration_end=(pd.Timestamp(bounds[1])+pd.Timedelta(hours=1)).isoformat()+"Z")
    # Source forecast archive or current B itself cannot be the historical measured truth.
    for bad,why in [
        (proof.assign_attrs(ecodata_resource_provenance="propagated"),"separately calibrated total error"),
        (proof.assign_attrs(calibration_reference_source_id=IDENT[1]),"not a reused contributor"),
        (proof.assign_attrs(calibration_reference_source_id=IDENT[2]),"not a reused contributor"),
        (proof.assign_attrs(calibration_reference_role="model_estimate"),"earlier same-cell measured"),
        (proof.assign_attrs(split="holdout"),"Held-out data"),
        (proof.assign_attrs(split="acceptance"),"locked acceptance"),
        (proof.assign_attrs(detail_cross_source_error_policy="correlation_unknown"),"correlated or unknown"),
        (proof.assign_attrs(detail_independent_peer_source_id="a different model"),"exact peer"),
        (proof.assign_attrs(uncertainty_recipe_fingerprint="f"*64),"actual recipe fingerprint"),
        (frozen_day,"original input anchors"),(wrong_phase,"original input anchors"),(late,"before|precede"),
        (false_sd,"positive sample SD"),
        (dup,"Duplicate error windows"),(zeros,"positive sample SD")]:
        with pytest.raises(ValueError,match=why):
            run(resource(bad),graph(A,B))
    bad_peer=raw.assign_attrs(source_id=IDENT[1].upper())
    with pytest.raises(ValueError,match="counted twice"):
        run(replace(c,sources=(*c.sources[:2],EcoDataBundle(bad_peer))),graph(A,B))
    wrong=c.sources[1].dataset.copy(deep=True);wrong[VAR].values[2,3,2]+=.38
    with pytest.raises(ValueError,match="verified original coarse measurement"):
        run(replace(c,sources=(c.sources[0],EcoDataBundle(wrong),c.sources[2])),graph(A,B))
    true_selector=("unchanged_but_not_the_certified_full_window","bridge.select_time",["detail"],
                   {"timestamps":list(map(str,actual.time.values))})
    with pytest.raises(ValueError,match="exact direct live Detail"):
        run(c,graph(A,true_selector,("weight",WEIGHT,[true_selector[0],"source:2"],{})))
    with pytest.raises(ValueError,match="not a detached archive"):
        run(replace(c,sources=(EcoDataBundle(actual),c.sources[2])),
            graph(("B",WEIGHT,["source:0","source:1"],{})))

    print(json.dumps(dict(noncounting_B53_003=True,wrong_recipe_rejected=True,protected_rejected=True,
        raw_anchor_or_wrong_phase_rejected=True,calibration_overlap_rejected=True,
        fixed_or_zero_sigma_rejected=True,duplicate_error_window_rejected=True,
        reused_reference_or_coarse_source_rejected=True,truth_role_checked=True,detached_archive_rejected=True)),flush=True)
