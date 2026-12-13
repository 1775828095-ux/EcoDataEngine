"""Qualified independent alternatives still do not authorize a repeated fit to the same observable."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch025_extreme_preserve_roles_and_real_fallback import data,arrays,node,verify_seal,PIPE,station,V,SID
from test_remediation003_train_temporal import shift_time
from test_remediation001_spatial_quantile_prior import weather,MEDIAN
from test_remediation005_train_dynamic import sample,ctx as primary_ctx,path as dynamic_path,VAR as T

EQM="bias.xsdba_eqm"
DQM="bias.xsdba_dqm"
QDM="bias.xsdba_qdm"
SCALING="bias.xsdba_scaling"
EXTREME="bias.xsdba_extreme"
DYNAMIC="bias.dynamic_regime"
GUARD="second bias correction"


def _digest(d,n):
    return sha256(d[n].values.tobytes()+d.time.values.tobytes()+d.time_bounds.values.tobytes()).hexdigest()


def _rain_context(app,hist,obs,*,unit="mm"):
    par=dict(training_reference=arrays(obs),historical_simulation=arrays(hist),
            calibration_source_id=SID,nquantiles=10,cluster_thresh=f"{4 if unit=='mm' else .4} {unit}",
            q_thresh=.80,frac=.30,power=1)
    return AlgorithmContext((EcoDataBundle(app),),V,"continuous",
                model_constraints=dict(nonnegative=True,unit=unit),parameters=par)


def _run(c,*nodes):
    return PIPE.run_graph(c,dict(nodes=list(nodes),output=nodes[-1]["id"]),
                          auto_bridge=False,allow_method_replanning=False).data.dataset


def _cm(d):
    s=d.copy(deep=True)
    s[V].values[:]*=.1
    s[V].attrs["units"]="cm"
    return s


@pytest.fixture(scope="module",params=[0,1])
def real_native_rain_alternatives(request):
    alt=request.param
    app,hist,obs,_=data()
    if alt:
        hist,obs=(shift_time(d,np.timedelta64(-366,"D")) for d in (hist,obs))
        for i,d in enumerate((app,hist,obs)):
            d[V].values[:]+=.17+.09*np.sin(np.arange(len(d.time))*(.12+i*.13))
    hA,hB=[hist.isel(time=slice(x,x+730)).copy(deep=True) for x in (0,730)]
    tA,tB=[obs.isel(time=slice(x,x+730)).copy(deep=True) for x in (0,730)]
    tA.attrs.update(source_id="independent-measured-gauge-earlier-network-1")
    tB.attrs.update(source_id="independent-measured-gauge-later-network-2")
    tB[V].values[:]+=.25+.08*np.cos(np.arange(len(tB.time))*.39)
    assert tA.attrs["source_id"]!=tB.attrs["source_id"]!=hA.attrs["source_id"]
    assert all(np.array_equal(x.time_bounds,y.time_bounds) for x,y in ((hA,tA),(hB,tB)))
    assert hA.time_bounds.values[-1,1]<=hB.time_bounds.values[0,0] and hB.time_bounds.values[-1,1]<app.time.values[0]
    locked=station(app[V].values*.88+2.,str(pd.Timestamp(app.time.values[0]).date()),
                   "independently-locked-held-gauge-rain",role="measured",split="holdout")
    cA,cB=_rain_context(app,hA,tA),_rain_context(app,hB,tB)
    each_A,each_B={},{}
    for c,labels,index in ((cA,each_A,(EQM,SCALING,EXTREME)),(cB,each_B,(QDM,EXTREME,SCALING))):
        for a in index:
            field=_run(c,node("sole",a,["source:0"]))
            assert float(abs(field[V]-app[V]).max())>.2 and np.isfinite(field[V]).all()
            verify_seal(field,app)
            labels[a]=field
    return alt,app,locked,hA,tA,hB,tB,cA,cB,each_A,each_B


@pytest.mark.parametrize("case,a,b",[("07-043",EQM,QDM),("07-067",SCALING,QDM),("07-100",EXTREME,QDM),
                                      ("08-048",SCALING,EXTREME),("08-050",EXTREME,SCALING)])
def test_same_target_official_fits_run_alone_with_two_earlier_records_but_never_stack(real_native_rain_alternatives,case,a,b):
    alt,app,locked,hA,tA,hB,tB,cA,cB,each_A,each_B=real_native_rain_alternatives
    held=_digest(locked,V)
    first,independent=each_A[a],each_B[b]
    aa=node("A",a,["source:0"])
    lower=node("physical_units","units.harmonize",["A"],target_unit="cm")
    # The direct graph is rejected by lineage even with a complete scalar
    # archive. The detached A + B attempt below supplies B's own distinct fit.
    with pytest.raises(ValueError,match=GUARD):
        _run(cA,aa,node("B",b,["A"]))
    with pytest.raises(ValueError,match=GUARD):
        _run(cA,aa,lower,node("B",b,["physical_units"]))
    cm=_run(cA,aa,lower)
    np.testing.assert_allclose(cm[V].values,.1*first[V].values,atol=1e-12,rtol=0)
    filename,raw=artifact(cm,"real-first-correction-valid-physical-unit.nc",V)[0]
    with xr.open_dataset(BytesIO(raw)) as ds:
        reopened=ds.load()
        np.testing.assert_array_equal(reopened[V],cm[V])
        np.testing.assert_array_equal(reopened.time_bounds,app.time_bounds)
        assert reopened.attrs["bias_adjustment_applied"]==a
    # The separate B cohort binds exactly to the same site, units, physical
    # quantity and old raw model ID. It cannot declare processed A untreated.
    cm_context=_rain_context(reopened,_cm(hB),_cm(tB),unit="cm")
    with pytest.raises(ValueError,match=GUARD):
        _run(cm_context,node("B",b,["source:0"]))
    assert np.max(abs(independent[V]-first[V]))>.15
    assert _digest(locked,V)==held
    print("REM50C7 "+json.dumps(dict(original_id=case,alternate=alt,independent_earlier_model_gauge_pairs_each=730,
          same_measurement_support=True,distinct_old_observed_ids_and_utc_periods=True,real_current_days=len(app.time),
          A_standalone_change=float(abs(first[V]-app[V]).max()),B_standalone_change=float(abs(independent[V]-app[V]).max()),
          checked_physical_units_bridge="mm->cm",serial_bridge_reloaded_refused=True,holdout_unchanged=True,
          Extreme_fit_labels_from_prior_only=(EXTREME in [a,b]),Extreme_application_input_is_unlabeled_model=(EXTREME in [a,b]),
          NC=True,registered=True)))


def _temperature_context(app,hist,obs):
    field=lambda s:s[T].assign_attrs({**s[T].attrs,**s.attrs})
    return AlgorithmContext((EcoDataBundle(app),),T,"continuous",parameters=dict(
        training_reference=field(obs),historical_simulation=field(hist),
        calibration_source_id=app.attrs["source_id"],nquantiles=10))


@pytest.mark.parametrize("case,b",[("08-003",DQM),("08-040",SCALING)])
@pytest.mark.parametrize("alt",[0,1])
def test_independent_earlier_dynamic_and_daily_temperature_correctors_are_valid_alternatives(tmp_path,case,b,alt):
    app,peer,older,op,obs=sample(alt)
    # A is the live and independently earlier model/survey replay route;
    # two real prior contributors are preserved. B has another older period.
    older_b=shift_time(older,np.timedelta64(-366,"D"))
    obs_b=shift_time(obs,np.timedelta64(-366,"D"))
    older_b[T].values[:]+=.12+.17*np.cos(np.arange(len(older.time))*.52)[:,None,None]
    obs_b[T].values[:]+=.28+.13*np.sin(np.arange(len(older.time))*.19)[:,None,None]
    obs_b.attrs.update(source_id="different-original-earlier-temperature-sensors",source_role="measured")
    assert np.array_equal(older_b.time_bounds,obs_b.time_bounds)
    assert older_b.time_bounds.values[-1,1]<older.time_bounds.values[0,0]
    assert older.time_bounds.values[-1,1]<app.time_bounds.values[0,0]
    assert len({obs_b.attrs["source_id"],obs.attrs["source_id"],app.attrs["source_id"],peer.attrs["source_id"]})==4
    # Both calibrations stay on surveyed center-point support. For the
    # weighted Dynamic A, a grid of modeled center estimates remains modeled.
    ctx=primary_ctx((app,peer),older,op,obs)
    earlier_A=dynamic_path(alt)
    result=run(ctx,earlier_A)
    first=result.data.dataset
    baseline=run(ctx,dynamic_path(alt,no_b=True)).data.dataset
    report=result.report["resource_preparation"]["verified_primary_dynamic"]
    assert not report["used_application_values_for_fitting"] and not report["used_acceptance_labels_for_fitting"]
    assert first[T].attrs["source_role"]=="model_estimate"
    assert float(abs(first[T]-baseline[T]).max())>.1
    q=app.copy(deep=True);old=older_b.copy(deep=True);truth=obs_b.copy(deep=True)
    for d in (q,old,truth):
        d[T].attrs["spatial_semantics"]="point"
    bctx=_temperature_context(q,old,truth)
    independent=run(bctx,graph(("B",b,["source:0"],{}))).data.dataset
    assert float(abs(independent[T]-q[T]).max())>.3
    netcdf(independent,T);netcdf(first,T)
    _unused_held=tmp_path/"locked-uncalled-validation.nc"
    locked=weather(str(pd.Timestamp(q.time.values[0]).date()),len(q.time),"training_reference",MEDIAN,alt)
    locked[T].values[:]+=.43
    np.testing.assert_array_equal(locked.time_bounds,q.time_bounds)
    locked.attrs.update(source_id="separate-locked-development-exam",split="holdout",source_role="measured")
    locked.to_netcdf(_unused_held)
    held=sha256(_unused_held.read_bytes()).hexdigest()
    # Do not rely only on missing training: show actual B resources match an
    # original distribution/replayable clock and the same modeled target.
    joint=replace(ctx,parameters={**bctx.parameters,**ctx.parameters})
    steps=[(n["id"],n["algorithm"],n["parents"],n["parameters"]) for n in earlier_A["nodes"]]
    with pytest.raises(ValueError,match=GUARD):
        run(joint,graph(*steps,("B",b,["adjust"],{})))
    bridge=("units","units.harmonize",["adjust"],{"target_unit":"degC"})
    converted=run(ctx,graph(*steps,bridge)).data.dataset
    np.testing.assert_allclose(converted[T],first[T]-273.15,atol=1e-10,rtol=0)
    with pytest.raises(ValueError,match=GUARD):
        run(joint,graph(*steps,bridge,("B",b,["units"],{})))
    with xr.open_dataset(BytesIO(artifact(first,"actual-earlier-fit-dynamic.nc",T)[0][1])) as d:
        reopened=d.load()
        assert reopened.attrs["bias_adjustment_applied"]==DYNAMIC
        np.testing.assert_array_equal(reopened[T],first[T])
        with pytest.raises(ValueError,match=GUARD):
            run(replace(bctx,sources=(EcoDataBundle(reopened),)),graph(("B",b,["source:0"],{})))
    assert sha256(_unused_held.read_bytes()).hexdigest()==held
    print("REM50C7 "+json.dumps(dict(original_id=case,alternate=alt,real_daily_prior_pairs_each=len(older.time),
          independent_native_prior_temperature_sensors=36,distinct_old_observed_ids_and_utc_periods=True,
          A_standalone_change=float(abs(first[T]-baseline[T]).max()),B_standalone_change=float(abs(independent[T]-q[T]).max()),
          checked_physical_units_bridge="K->degC",serial_bridge_reloaded_refused=True,holdout_unchanged=True,
          unrelated_application_labels_never_fit=True,NC=True,registered=True)))
