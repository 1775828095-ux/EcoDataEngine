"""Fixed UTC rain totals are not monthly or unsupported derived statistics."""
from dataclasses import replace
import json
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from test_batch025_extreme_preserve_roles_and_real_fallback import V,SID,GAUGE,station,arrays,execute,node,verify_seal
from test_remediation003_train_temporal import shift_time

A="temporal.xclim_statistics"
B="bias.xsdba_extreme"


def pieces(days):
    n, m = 740 * days, 386 * days
    rng=np.random.default_rng(105034+days)
    def rain(n):
        s=rng.gamma(3.,.70,n)
        for i in range(5,n-3,11):s[i:i+2]+=np.array([1,.6])*rng.weibull(1.35)*7.
        return s
    raw_prior=rain(n)
    prior = station(.55+.92*raw_prior,"2017-01-01",SID,split="train")
    gauge = station(.86+1.12*raw_prior+rng.uniform(-.12,.27,n),"2017-01-01",GAUGE,role="measured",split="train")
    app = station(.55+.92*rain(m),pd.Timestamp("2017-01-01")+pd.Timedelta(days=1050*days),SID)
    return app,prior,gauge


def path(days):
    return [node("sum",A,["source:0"],statistic="sum",target_frequency=f"{days}D",
                 temporal_semantics="interval_total",ape_complete_periods=True),
            node("tail",B,["sum"],cluster_thresh=f"{3*days} mm")]


@pytest.fixture(params=[2,3],scope="module")
def windows(request):
    n=request.param
    return n,*pieces(n)


def full(app,prior,gauge,days,*,nodes=None,extra=None):
    return execute(nodes or path(days),[app],prior,gauge,extra=dict(
        prior_resources=dict(historical_simulation=prior,training_reference=gauge),
        **(extra or {})))


def test_exact_real_xclim_sum_and_independent_gauge_affect_later_extreme(windows):
    days,app,prior,gauge=windows
    natural,_=full(app,prior,gauge,days,nodes=path(days)[:1])
    # Separately show the aggregation has a numerical effect within each new
    # interval, not simply relabelling the first daily record.
    np.testing.assert_allclose(natural[V],app[V].values.reshape(-1,days).sum(axis=1),atol=1e-12)
    assert float(abs(natural[V].values-app[V].values[::days]).max())>2.
    out,result=full(app,prior,gauge,days)
    info=result.report["resource_preparation"]["verified_fixed_rain_extreme"]
    assert info["native_days_per_total"]==days and info["earlier_matched_complete_totals"]==740
    assert not info["used_application_values_for_historical_model_gauge_fit"]
    assert info["application_tail_distribution_estimated_from_unlabeled_modeled_values"]
    assert not info["used_acceptance_labels_for_fitting"]
    assert out.attrs["bias_adjustment_applied"]==B and float(abs(out[V]-natural[V]).max())>.2
    changed=app.copy(deep=True);changed[V].values[30*days+1]+=1.26
    actual,_=full(changed,prior,gauge,days)
    perturb=gauge.copy(deep=True);perturb[V].values[:]+=.47
    from_ref,_=full(app,prior,perturb,days)
    ax=float(abs(actual[V]-out[V]).max())
    ox=float(abs(from_ref[V]-out[V]).max())
    assert abs(float((actual[V]-out[V]).isel(time=30)))>.36 and ox>.2
    assert out[V].attrs["native_days_per_total"]==days and f"{days}-day UTC" in out[V].attrs["physical_definition"]
    np.testing.assert_array_equal(out.contributing_sample_count,np.full(386,days))
    verify_seal(out,natural)
    print(json.dumps(dict(case="05-034",variant=days,actual_xclim_sum=True,A_only_mm=ax,earlier_gauge_only_mm=ox,
        earlier_daily_model_and_gauge=len(prior.time),matched_complete_totals=len(prior.time)//days,
        application_complete_totals=len(app.time)//days,readback=True,
        used_application_to_fit_historical_pair=False,unlabeled_application_tail_estimated=True,
        used_acceptance_labels_for_fitting=False)))


@pytest.mark.parametrize("fault,reason",[
    ("held","exclusively split=train"),("wrong_clock","same UTC phase"),
    ("qc","invalid QC records"),
    ("gauge_wrong_role","independent measured"),("lookalike","not a derived or detached statistic"),
    ("bad_frequency","only complete fixed"),("no_replay","same earlier replay"),
    ("station","coordinates differ"),("overlap","must end before the original application"),
])
def test_period_route_protects_actual_contiguity_phase_and_truth(fault,reason):
    days=2;app,prior,gauge=pieces(days);g=path(days)
    if fault=="held":gauge.attrs["split"]="holdout"
    if fault=="qc":
        flag=np.full(len(gauge.time),"VALID",dtype="U12");flag[34]="REJECT"
        gauge["qc_flag"]=("time",flag)
    if fault=="gauge_wrong_role":gauge.attrs["source_role"]="model_estimate"
    if fault=="wrong_clock":
        prior,gauge=[shift_time(d,np.timedelta64(1,"D")) for d in (prior,gauge)]
    if fault=="bad_frequency":
        g[0]["parameters"]["target_frequency"]="MS"
    if fault=="no_replay":g[1]["parameters"]["replay_training_prefix"]=False
    if fault=="station":gauge=gauge.assign_coords(lon=110.28)
    if fault=="overlap":
        delta=app.time.values[0]-prior.time.values[0]
        prior,gauge=[shift_time(d,delta) for d in (prior,gauge)]
    if fault=="lookalike":
        packed,_=execute(g[:1],[app],prior,gauge)
        earlier,_=execute(g[:1],[prior],prior,gauge)
        observed,_=execute(g[:1],[gauge],prior,gauge)
        with pytest.raises(ValueError,match=reason):
            execute([node("tail",B,["source:0"])],[packed],earlier,observed)
    else:
        with pytest.raises(ValueError,match=reason):
            full(app,prior,gauge,days,nodes=g)
