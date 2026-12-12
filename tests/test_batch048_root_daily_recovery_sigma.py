"""Daily estimates from fitted monthly averages require a real matched daily error model."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch047_root_physical_pairs import log
from test_workflow_weighted_daily_ffill import ctx, daily

A="reconstruction.daily_month_mean"
B="fusion.uncertainty_weighted"
VAR="rain"


def sample():
    # Actual bounded single-station daily liquid-equivalent synthetic case.
    # Distinct generating errors reflect separate estimating instruments.
    seeds=[np.random.default_rng(i) for i in [4801000,4801001,4801002,4801003]]
    prior_days=np.arange("2021-01-01","2022-01-01",dtype="datetime64[D]")
    months=prior_days.astype("datetime64[M]").astype(int)%12
    historic=np.clip(4.6+1.22*np.cos(months/12.*2*np.pi)+seeds[0].normal(0,.45,len(months)),0,None)
    fit=np.array([historic[months==i].mean() for i in range(12)])
    evaluate_days=np.arange("2023-03-01","2023-04-01",dtype="datetime64[D]")
    truth=fit[2]+.45*np.sin(np.arange(len(evaluate_days))*.41)+seeds[1].normal(0,.33,len(evaluate_days))
    a_old=truth+seeds[2].normal(0,.46,len(evaluate_days))
    eval_mask=(np.arange(len(evaluate_days))%4==2)
    # Recreate the same day-hole repair before measuring errors, but only on an
    # independent earlier window; state fitting never saw either window.
    previous_a=np.where(eval_mask,fit[2],a_old)
    recent_mask=np.array([0,0,1,0,0,1,0,0,0,1],dtype=bool)
    daily_sigma=np.where(recent_mask,np.std((previous_a-truth)[eval_mask],ddof=1),
                                   np.std((previous_a-truth)[~eval_mask],ddof=1))
    assert (daily_sigma>0).all()
    now=fit[2]+.3*np.sin(np.arange(10)*.43)
    a=daily(np.where(recent_mask,np.nan,now+seeds[3].normal(0,.21,10)),"station instrument one")
    b=daily(now+.29*np.cos(np.arange(10)*.37),"station instrument two")
    for result in a,b:
        result.attrs.update(source_role="model_estimate")
    s=xr.Dataset(dict(month_mean=("month",fit)),coords=dict(month=np.arange(1,13)),
                 attrs=dict(calibration_source_id="station instrument one",training_end="2021-12-31T23:59Z"))
    tag=dict(spatial_semantics="point", temporal_semantics="accumulation",
             physical_variable="precipitation_amount",uncertainty_for_variable=VAR,
             time_basis="UTC",units="mm/day",uncertainty_kind="standard_deviation")
    u=a[["time_bounds"]].copy(deep=True)
    # Prior replay validation yields per-day output sigma after coverage checks;
    # no value from the current scored period is used by either fit.
    u["uncertainty"]=("time",daily_sigma,tag)
    u.attrs.update(source_id="disjoint verified daily replay sigma",ecodata_resource_role="output_uncertainty",
        ecodata_resource_for=a.attrs["source_id"],ecodata_resource_variable=VAR,
        uncertainty_for_algorithm=A,ecodata_resource_provenance="independent_calibration",
        calibration_end="2023-04-01T00:00Z")
    return a,b,u,s,recent_mask


def test_daily_mean_fit_then_weighted_model_pair_only_with_actual_daily_calibrated_sigma():
    a,b,u,s,mask=sample()
    both=replace(ctx(a,b),parameters={"fitted_state":s,"workflow_uncertainty_candidates":(u,)})
    aa=("estimated_a",A,["source:0"],{})
    bb=("independent_inverse_variance",B,["estimated_a","source:1"],{})
    model_a=run(both,graph(aa)).data.dataset
    assert np.isnan(model_a.uncertainty.values[mask]).all()
    np.testing.assert_array_equal(model_a.rain.values[mask],np.full(mask.sum(),s.month_mean.values[2]))
    np.testing.assert_array_equal(model_a.rain.values[~mask],a.rain.values[~mask])
    v=run(both,graph(aa,bb)).data.dataset
    wa=u.uncertainty.values**-2
    wb=b.uncertainty.values**-2
    np.testing.assert_allclose(v.rain,(wa*model_a.rain+wb*b.rain)/(wa+wb),atol=1e-10,rtol=0)
    np.testing.assert_array_equal(v.time_bounds,a.time_bounds)
    altered=s.copy(deep=True);altered.month_mean.values[2]+=.71
    v2=run(replace(both,parameters={**both.parameters,"fitted_state":altered}),graph(aa,bb)).data.dataset
    np.testing.assert_allclose(v2.rain-v.rain,np.where(mask,.71*wa/(wa+wb),0),atol=1e-10,rtol=0)
    peer=b.copy(deep=True);peer.rain.values[mask]+=.51
    v3=run(replace(both,sources=(both.sources[0],EcoDataBundle(peer))),graph(aa,bb)).data.dataset
    np.testing.assert_allclose(v3.rain-v.rain,np.where(mask,.51*wb/(wa+wb),0),atol=1e-10,rtol=0)
    for invalid in (None,u.assign_attrs(split="holdout"),u.assign_attrs(calibration_end="2024-05-01T00:00Z"),
                    u.assign_attrs(uncertainty_for_algorithm="raw")):
        c=replace(both,parameters=dict(fitted_state=s,workflow_uncertainty_candidates=() if invalid is None else (invalid,)))
        with pytest.raises(ValueError):
            run(c,graph(aa,bb))
    stale=s.assign_attrs(training_end="2024-03-09T21:15:00-04:00")
    with pytest.raises(ValueError,match="Fitted history must precede"):
        run(replace(both,parameters={**both.parameters,"fitted_state":stale}),graph(aa,bb))
    netcdf(v,VAR)
    log(case=100,numeric=True,own_daily_repair_A_only_mm_day=float((v2.rain-v.rain).max()),
        independent_B_peer_only_mm_day=float((v3.rain-v.rain).max()),protected_and_stale_rejected=True,netcdf=True)
