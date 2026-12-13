"""Run both algorithms independently; do not conflate serial double correction with missing data."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch010_station_ratio_and_daily_scaling import daily_scaling_context
from test_batch011_unit_affine_daily_dqm import dqm_fixture, repaired, VAR, SIM
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch025_extreme_preserve_roles_and_real_fallback import data as rain, execute, node, V, SID, PEER, station, perturb

AFFINE="bias.prior_series_affine"
MONTHLY="bias.prior_series_monthly_ratio"
DQM="bias.xsdba_dqm"
EQM="bias.xsdba_eqm"
SCALING="bias.xsdba_scaling"
FALLBACK="fusion.series_missing_fallback"
QDM="bias.xsdba_qdm"
ROUTES=[("01-073",AFFINE,DQM),("01-080",DQM,EQM),("02-009",MONTHLY,EQM),
        ("02-014",EQM,SCALING),("02-039",DQM,SCALING)]


@pytest.fixture(scope="module")
def complete_inputs():
    app,hist,gauge,held=dqm_fixture()
    app=app.assign({VAR:repaired(app)})
    hist=hist.assign({VAR:repaired(hist)})
    assert np.isfinite(app[VAR]).all() and np.isfinite(hist[VAR]).all() and np.isfinite(gauge[VAR]).all()
    assert set(hist.time.values).isdisjoint(held.time.values) and hist.time_bounds.values[-1,1] < app.time.values[0]
    h,g=hist[VAR],gauge[VAR]
    months=np.arange(1,13)
    assert np.array_equal(np.unique(hist.time.dt.month),months)
    slope,intercept=np.polyfit(h.values[:,0,0],g.values[:,0,0],1)
    affine=xr.Dataset(dict(affine_slope=xr.DataArray(slope),affine_intercept=xr.DataArray(intercept)),
              attrs=dict(calibration_source_id=SIM,training_end=str(hist.time.values[-1]),unit=h.attrs["units"]))
    factors=(g.groupby("time.month").sum()/h.groupby("time.month").sum()).squeeze(("lat","lon"),drop=True)
    ratio=xr.Dataset(dict(monthly_ratio=factors),
              attrs=dict(calibration_source_id=SIM,training_end=str(hist.time.values[-1]),unit=h.attrs["units"]))
    ctx=daily_scaling_context(app,hist,gauge)
    base=dict(historical_simulation=h.assign_attrs(split="train"),
              training_reference=g.assign_attrs(split="train"),calibration_source_id=SIM)
    return app,hist,gauge,held,ctx,base,{AFFINE:affine,MONTHLY:ratio}


def route_node(label,method,parent):
    return label,method,[parent],{} if method in (MONTHLY,AFFINE) else dict(nquantiles=10,adjustment_kind="+")


@pytest.fixture(scope="module")
def standalone(complete_inputs):
    app,hist,gauge,held,ctx,base,fitted=complete_inputs
    outcomes={}
    for method in (AFFINE,MONTHLY,DQM,EQM,SCALING):
        p=base if method not in fitted else {"fitted_state":fitted[method]}
        c=replace(ctx,parameters=p)
        product=run(c,graph(route_node("single",method,"source:0"))).data.dataset
        assert float(abs(product[VAR]-app[VAR]).max())>.1 and np.isfinite(product[VAR]).all()
        netcdf(product,VAR)
        outcomes[method]=product
    return outcomes


@pytest.mark.parametrize("ident,a,b",ROUTES)
def test_actual_independent_alternatives_rejected_in_series(ident,a,b,complete_inputs,standalone):
    app,hist,gauge,held,ctx,base,fitted=complete_inputs
    aa,bb=standalone[a],standalone[b]
    assert np.array_equal(aa.time_bounds,bb.time_bounds)
    assert aa.attrs.get("bias_adjustment_applied")==a or aa.attrs.get("calibration_signature")==a.removeprefix("bias.")
    p={**base,**({"fitted_state":fitted[a]} if a in fitted else {})}
    steps=graph(route_node("A",a,"source:0"),route_node("B",b,"A"))
    with pytest.raises(ValueError,match="second bias correction") as err:
        run(replace(ctx,parameters=p),steps)
    artifact_bytes=artifact(aa,"actual-output-used-as-input.nc",VAR)[0][1]
    with xr.open_dataset(BytesIO(artifact_bytes)) as opened:
        detached=opened.load()
    with pytest.raises(Exception,match="second bias correction"):
        run(replace(ctx,sources=(EcoDataBundle(detached),),parameters=base),graph(route_node("B",b,"source:0")))
    print(json.dumps(dict(id=ident,A=a,B=b,standalone_A_changes=float(abs(aa[VAR]-app[VAR]).max()),
                standalone_B_changes=float(abs(bb[VAR]-app[VAR]).max()),
                complete_earlier_pairs=len(hist.time),later_application=len(app.time),serialized_markers_prevent_bypass=True,
                serial_result=str(err.value),actual_NC=True)))


def test_two_models_and_three_independent_inputs_not_single_history_in_same_location():
    app,prior,obs,peer=rain()
    app=app.isel(time=slice(0,47)).copy(deep=True)
    peer=peer.isel(time=slice(0,47)).copy(deep=True)
    prior=prior.isel(time=slice(0,96)).copy(deep=True)
    obs=obs.isel(time=slice(0,96)).copy(deep=True)
    hole=[5,16,23];app[V].values[hole]=np.nan
    a=node("A",FALLBACK,["source:0","source:1"],primary_index=0)
    b=node("B",QDM,["source:0"],nquantiles=10)
    fallback,_=execute([a],[app,peer],prior,obs)
    assert np.count_nonzero(fallback[V].values[hole]==peer[V].values[hole])==len(hole)
    moved,_=execute([a],[app,perturb(peer,16,1.1)],prior,obs)
    assert moved[V].values[16]-fallback[V].values[16]==pytest.approx(1.1)
    # Same site/units/time with a complete raw independently owned forecast
    # proves QDM can run; it does not qualify its companion blend.
    independent_primary=app.copy(deep=True)
    independent_primary[V].values[hole]=4.5
    corrected,_=execute([b],[independent_primary],prior,obs)
    assert np.isfinite(corrected[V]).all() and float(abs(corrected[V]-independent_primary[V]).max())>.1
    with xr.open_dataset(BytesIO(artifact(fallback,"actual-fallback-not-standalone.nc",V)[0][1])) as read:
        np.testing.assert_array_equal(read[V],fallback[V])
        np.testing.assert_array_equal(read.time_bounds,app.time_bounds)
    with xr.open_dataset(BytesIO(artifact(corrected,"actual-single-model-QDM.nc",V)[0][1])) as read:
        np.testing.assert_array_equal(read[V],corrected[V])

    # The old source replayed only one early stream and returned a result,
    # which looked plausible but did not describe the actual two-source series.
    with pytest.raises(Exception,match="same-method earlier replay of both contributing"):
        execute([a,dict(b,parents=["A"])],[app,peer],prior,obs)
    p=dict(training_reference=obs[V].assign_attrs(split="train"),
           historical_simulation=prior[V].assign_attrs(split="train"),calibration_source_id=SID)
    from test_batch025_extreme_preserve_roles_and_real_fallback import PIPE
    from ecodata.algorithms.contracts import AlgorithmContext
    exported=artifact(fallback,"fallback-lineage-retained.nc",V)[0][1]
    with xr.open_dataset(BytesIO(exported)) as n:
        mixed=n.load()
    with pytest.raises(Exception,match="same-method earlier replay of both contributing"):
        PIPE.run_graph(AlgorithmContext((EcoDataBundle(mixed),),V,"continuous",parameters=p),
                       dict(nodes=[b],output="B"),auto_bridge=False)
    print(json.dumps(dict(id="02-059",actually_substituted_days=len(hole),actual_A_only_peer_effect_mm=1.1,
                           actual_B_single_model_output=True,serial_single_old_stream_refused=True,
                           detached_mix_old_stream_refused=True,netcdf=True)))


def fallback_inputs(variant):
    app,old,obs,donor=rain()
    app=app.isel(time=slice(0,53)).copy(deep=True)
    donor=donor.isel(time=slice(0,53)).copy(deep=True)
    old=old.isel(time=slice(57*variant,57*variant+106)).copy(deep=True)
    obs=obs.isel(time=slice(57*variant,57*variant+106)).copy(deep=True)
    t=np.arange(106.)
    y=2.26+.61*np.sin(t*.46+variant)+.55*np.cos(t*.14)+.02*t
    donor_old=station(y,str(old.time.values[0])[:10],PEER,split="train")
    app[V].values[[5,16,23]]=np.nan
    old[V].values[[7,27,45,99]]=np.nan
    for d,r,target in ((old,"historical_simulation",SID),(donor_old,"historical_simulation",PEER),(obs,"training_reference",SID)):
        d.attrs.update(ecodata_resource_role=r,ecodata_resource_for=target,
                       ecodata_resource_variable=V)
    obs.attrs["ecodata_resource_provenance"]="measured"
    return app,donor,old,donor_old,obs


def paired_rain(app,donor,old,donor_old,obs,*,i=0,extra=None):
    from test_batch025_extreme_preserve_roles_and_real_fallback import PIPE
    from ecodata.algorithms.contracts import AlgorithmContext

    inputs={"historical_simulation":old,"fallback_donor_history":donor_old,"training_reference":obs}
    ctx=AlgorithmContext(tuple(map(EcoDataBundle,[app,donor] if i==0 else [donor,app])),V,"continuous",
                   parameters=dict(prior_resources=inputs,**(extra or {})))
    a=("A",FALLBACK,["source:0","source:1"],{"primary_index":i})
    b=("B",QDM,["A"],dict(adjustment_kind="+",nquantiles=10))
    return PIPE.run_graph(ctx,graph(a,b),auto_bridge=False,allow_method_replanning=False)


@pytest.mark.parametrize("variant",[0,1])
def test_true_registered_two_stream_fallback_to_qdm_with_independent_prior(variant):
    app,donor,old,donor_old,obs=fallback_inputs(variant)
    actual=paired_rain(app,donor,old,donor_old,obs,i=variant)
    proof=actual.report["resource_preparation"]["verified_native_fallback_qdm"]
    assert proof["actual_live_filled_days"]==3 and proof["actual_earlier_filled_days"]==4
    assert proof["same_real_fallback_used"] and not proof["used_application_values_for_fitting"]
    assert proof["primary_original_id"]==SID and proof["donor_original_id"]==PEER
    out=actual.data.dataset
    new_donor=perturb(donor,16,1.3)
    varied=paired_rain(app,new_donor,old,donor_old,obs,i=variant).data.dataset
    a_change=float(abs(out[V]-varied[V]).max())
    assert a_change>.1
    live_unused=perturb(donor,12,4.4)
    np.testing.assert_array_equal(out[V],paired_rain(app,live_unused,old,donor_old,obs,i=variant).data.dataset[V])
    new_observed=obs.copy(deep=True);new_observed[V].values[:]+=.32
    ref_change=float(abs(out[V]-paired_rain(app,donor,old,donor_old,new_observed,i=variant).data.dataset[V]).max())
    assert ref_change>.1
    earlier_alternate=donor_old.copy(deep=True);earlier_alternate[V].values[[7,27,45,99]]+=3.4
    hist_change=float(abs(out[V]-paired_rain(app,donor,old,earlier_alternate,obs,i=variant).data.dataset[V]).max())
    assert hist_change>.02
    earlier_unused=perturb(donor_old,11,5.2)
    unchanged=paired_rain(app,donor,old,earlier_unused,obs,i=variant).data.dataset
    np.testing.assert_array_equal(out[V],unchanged[V])
    netcdf(out,V)
    print(json.dumps(dict(id="02-059",controlled_alternative=variant,
           live_A_only_effect_mm=a_change,independent_gauge_effect_mm=ref_change,
           earlier_alternate_effect_mm=hist_change,earlier_pairs=106,real_registered_scope=True,netcdf=True)))


@pytest.mark.parametrize("fault,reason",[
    ("missing","both contributing fallback sources"),("holdout","Protected|protected|split=train"),
    ("wrong_donor","original application source_id"),("stale","stale fitting state"),
    ("different_clock","same-period native UTC"),("older_no_fill","actual independently identified fallback values"),
])
def test_exact_fallback_qdm_refuses_missing_or_mismatched_joint_fit(fault,reason):
    app,donor,old,donor_old,obs=fallback_inputs(0)
    extra=None
    if fault=="missing":donor_old=None
    if fault=="holdout":donor_old.attrs["split"]="holdout"
    if fault=="wrong_donor":donor_old.attrs["source_id"]="other-history"
    if fault=="stale":extra={"fitted_state":xr.Dataset()}
    if fault=="different_clock":
        donor_old=donor_old.assign_coords(time=donor_old.time+np.timedelta64(1,"D"))
        donor_old.time_bounds.values[:]+=np.timedelta64(1,"D")
    if fault=="older_no_fill":old[V].values[[7,27,45,99]]=7.09
    with pytest.raises(Exception,match=reason):
        paired_rain(app,donor,old,donor_old,obs,extra=extra)
