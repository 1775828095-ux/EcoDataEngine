"""Primary-weighted dynamic filters use earlier independent matched survey, never current means."""
from dataclasses import replace
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_remediation001_spatial_quantile_prior import VAR,weather,MEDIAN

A="fusion.primary_weighted_mean"
B="bias.dynamic_regime"
SECOND="declared_primary_second_history"


def sample(variant):
    def read(start,n,role):
        # Original WGS84 grid-center fields (point, not areal).
        d=weather(start,n,role,MEDIAN,variant).copy(deep=True)
        d[VAR].attrs.update(physical_variable="air_temperature",units="K")
        return d
    start="2020-08-01" if variant else "2022-05-01"
    n=83 if variant else 76
    model=read("2025-07-01",40,"application")
    earlier=read(start,n,"historical_simulation")
    peer=model.copy(deep=True)
    peer_old=earlier.copy(deep=True)
    for d in (peer,peer_old):
        d.attrs.update(source_id="true-independent-same-model-peer")
        if d is peer_old:
            d.attrs["ecodata_resource_for"]=d.attrs["source_id"]
    gauge=read(start,n,"training_reference")
    for d,next_model in ((model,peer),(earlier,peer_old)):
        y,x=np.meshgrid(d.lat.values-30.,d.lon.values-110.,indexing="ij")
        t=np.arange(len(d.time))[:,None,None]
        d[VAR].values[:]=276.8+3.*y+1.5*x+1.1*np.sin(.64*t)+.08*np.sin(y*x+t*.8)
        next_model[VAR].values[:]=279.6+2.5*y+1.2*x+.8*np.cos(.39*t)+.15*np.sin(x+(variant+1)*.5*t)
    la,lo=np.meshgrid(gauge.lat.values-30.,gauge.lon.values-110.,indexing="ij")
    t=np.arange(n)[:,None,None]
    temp=274.4+4.7*la+2.4*lo+.37*np.cos(la*2+lo*3)+.93*np.sin(.19*t)
    gauge[VAR].values[:]=temp
    gauge["station_id"]=(("lat","lon"),np.array([f"survey-grid-centre-{j}" for j in range(36)]).reshape(6,6))
    return model,peer,earlier,peer_old,gauge


def ctx(sources,earlier,second,obs,**kwargs):
    prior=dict(historical_simulation=earlier,training_reference=obs)
    if second is not None:
        prior[SECOND]=second
    return AlgorithmContext(tuple(EcoDataBundle(x) for x in sources),VAR,"continuous",
                            parameters=dict(prior_resources=prior,**kwargs))


def path(variant,*,no_b=False,replay=True):
    a=("blend",A,["source:0","source:1"],dict(primary_index=int(variant),primary_share=.72 if variant else .68))
    return graph(a) if no_b else graph(a,("adjust",B,["blend"],{} if replay else {"replay_training_prefix":False}))


@pytest.mark.parametrize("variant",[0,1])
def test_exact_primary_dynamic_uses_earlier_same_blend_and_real_survey(variant):
    a,b,u,v,o=sample(variant)
    c=ctx((a,b),u,v,o)
    base=run(c,path(variant,no_b=True)).data.dataset
    result=run(c,path(variant));field=result.data.dataset
    info=result.report["resource_preparation"]["verified_primary_dynamic"]
    from_b=result.report["graph"]["nodes"][-1]
    assert from_b["algorithm"]==B and field.attrs["bias_adjustment_applied"]==B
    assert info["matched_earlier_days"]==len(u.time) and len(set(info["source_ids"]+[info["independent_measured_source_id"]]))==3
    assert not info["used_application_values_for_fitting"] and not info["used_acceptance_labels_for_fitting"]
    assert float(abs(field[VAR]-base[VAR]).max())>.1
    changed=b.copy(deep=True);changed[VAR].values[11,2,1]+=1.21
    q=run(ctx((a,changed),u,v,o),path(variant)).data.dataset
    delta=(q[VAR]-field[VAR]).values
    assert abs(delta[11,2,1])>.3 and np.count_nonzero(abs(delta)>1e-10)==1
    # Localized historical changes in independently identified roles; a
    # uniform temperature shift can be eaten by a linear intercept.
    measured=o.copy(deep=True)
    measured[VAR].values[:,:2,2:4]+=.71
    measured[VAR].values[:,3:5,4:]-=.57
    prior=v.copy(deep=True)
    prior[VAR].values[:,:2,2:4]+=1.38
    prior[VAR].values[:,3:5,4:]-=.83
    r=run(ctx((a,b),u,v,measured),path(variant)).data.dataset
    p=run(ctx((a,b),u,prior,o),path(variant)).data.dataset
    survey_effect=float(abs(r[VAR]-field[VAR]).max())
    prior_effect=float(abs(p[VAR]-field[VAR]).max())
    assert survey_effect>.013 and prior_effect>.013
    assert field[VAR].attrs["source_role"]=="model_estimate"
    assert field[VAR].attrs["spatial_semantics"]=="grid_estimate"
    np.testing.assert_array_equal(field.time_bounds,a.time_bounds)
    netcdf(field,VAR)
    print(json.dumps(dict(case="05-074",variant=variant,localized_A_only_K=abs(delta[11,2,1]),
        earlier_second_original_only_K=prior_effect,earlier_measured_only_K=survey_effect,
        earlier_survey_sites=36,earlier_groups=info["distinct_spatial_blocks"],
        earlier_matched_days=len(u.time),actual_application_days=len(a.time),readback=True,
        application_elsewhere_unchanged=True,protected_application_values_not_used_for_fit=True)))


@pytest.mark.parametrize("fault,reason",[
    ("held","held-out"),("model_as_survey","independent original measured"),
    ("wrong_qc","rejected or unsupported measurement QC"),
    ("station_id","distinct station identifier"),("source_id","original application source_id"),
    ("pairing","same earlier measured UTC intervals"),("no_history","both original earlier"),
    ("no_replay","Undeclared recommended parameters: bias.dynamic_regime"),("detached","both original earlier"),
    ("clipped","positive Kelvin center estimates"),("grid","support coordinates"),
    ("overlap","must end before the original application"),
])
def test_exact_dynamic_scope_never_substitutes_for_missing_prior_measured_support(fault,reason):
    a,b,u,v,o=sample(0)
    if fault=="held":o.attrs["split"]="holdout"
    if fault=="wrong_qc":
        flags=np.full(o[VAR].shape,"VALID",dtype="U10");flags[3,1,1]="REJECT"
        o["qc_flag"]=(("time","lat","lon"),flags)
    if fault=="model_as_survey":o.attrs.update(source_role="forecast",ecodata_resource_provenance="model_estimate")
    if fault=="station_id":o["station_id"].values[1,1]=o.station_id.values[2,2]
    if fault=="source_id":v.attrs["source_id"]="not the second original"
    if fault=="pairing":
        from test_remediation003_train_temporal import shift_time
        o=shift_time(o,np.timedelta64(-1,"D"))
    if fault=="clipped":
        b[VAR].values[3,0,0]=np.nan
    if fault=="grid":
        o=o.assign_coords(lon=o.lon+.01)
    if fault=="overlap":
        from test_remediation003_train_temporal import shift_time
        o=shift_time(o,a.time.values[0]-o.time.values[0])
    c=ctx((a,b),u,v if fault!="no_history" else None,o)
    dag=path(0,replay=fault!="no_replay")
    if fault=="detached":
        physical=run(c,path(0,no_b=True)).data.dataset
        c=replace(c,sources=(EcoDataBundle(physical),))
        dag=graph(("adjust",B,["source:0"],{}))
    with pytest.raises(ValueError,match=reason):
        run(c,dag)
