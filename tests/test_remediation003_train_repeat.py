"""Do not run multiple same-target distribution fits on one corrected field."""
from io import BytesIO
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.desktop.pair_processing import artifact
from test_batch025_extreme_preserve_roles_and_real_fallback import V,SID,PIPE,arrays,data,node,execute,verify_seal
from test_remediation003_train_temporal import shift_time

EXTREME="bias.xsdba_extreme"
EQM="bias.xsdba_eqm"
DQM="bias.xsdba_dqm"
QDM="bias.xsdba_qdm"

@pytest.fixture(params=[0,1],scope="module")
def possibilities(request):
    v=request.param
    app,hist,measured,_=data()
    if v:
        hist,measured=(shift_time(d,np.timedelta64(-365,"D")) for d in (hist,measured))
        hist[V].values[:]+=0.14+0.1*np.sin(np.arange(len(hist.time))*.23)
        measured[V].values[:]+=.15+.12*np.cos(np.arange(len(hist.time))*.13)
        app[V].values[:]+=.24
    assert app.attrs["source_id"]==hist.attrs["source_id"]!=measured.attrs["source_id"]
    assert np.array_equal(hist.time_bounds,measured.time_bounds) and hist.time_bounds.values[-1,1]<app.time.values[0]
    each={}
    for a in (EXTREME,EQM,DQM,QDM):
        field,_=execute([node("run",a,["source:0"],nquantiles=10)],(app,),hist,measured)
        assert float(abs(field[V]-app[V]).max())>.2 and np.isfinite(field[V]).all()
        verify_seal(field,app)
        each[a]=field
    return v,app,hist,measured,each


@pytest.mark.parametrize("case,a,b",[("03-099",EXTREME,EQM),("04-024",DQM,QDM)])
def test_alternative_actual_methods_work_separately_but_reject_repeat_serial(possibilities,case,a,b):
    v,app,hist,obs,each=possibilities
    aa=node("A",a,["source:0"],nquantiles=10)
    bridge=node("join","units.harmonize",["A"],target_unit="cm")
    with pytest.raises(ValueError,match="second bias correction"):
        execute([aa,node("B",b,["A"],nquantiles=10,replay_training_prefix=True)],(app,),hist,obs)
    cm,_=execute([aa,bridge],(app,),hist,obs)
    np.testing.assert_allclose(cm[V].values,.1*each[a][V].values,atol=1e-12,rtol=0)
    with pytest.raises(ValueError,match="second bias correction"):
        execute([aa,bridge,node("B",b,["join"],nquantiles=10)],(app,),hist,obs)
    f=artifact(cm,"sealed-one-correction.nc",V)[0][1]
    with xr.open_dataset(BytesIO(f)) as n:
        reopened=n.load()
        np.testing.assert_array_equal(reopened[V],cm[V])
        assert reopened.attrs["bias_adjustment_applied"]==a
    def to_cm(d):
        a=arrays(d)
        return (a*.1).assign_attrs(**a.attrs).assign_attrs(units="cm")
    ctx=AlgorithmContext((EcoDataBundle(reopened),),V,"continuous",model_constraints=dict(unit="cm",nonnegative=True),
         parameters=dict(historical_simulation=to_cm(hist),training_reference=to_cm(obs),calibration_source_id=SID))
    with pytest.raises(ValueError,match="second bias correction"):
        PIPE.run_graph(ctx,dict(nodes=[node("B",b,["source:0"],nquantiles=10)],output="B"),auto_bridge=False)
    print(json.dumps(dict(case=case,variant=v,series_blocked=True,detached_blocked=True,
       legal_physical_units_bridge_blocked=True,each_actual_A_change=float(abs(each[a][V]-app[V]).max()),
       each_actual_B_change=float(abs(each[b][V]-app[V]).max()),
       prior_pairs=len(hist.time),actual_days=len(app.time),readback=True)))
