"""Complete real earlier same-kernel grid recovery under Quantile Delta Mapping."""
from dataclasses import replace

import numpy as np
import pytest

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch006_bilinear_quantile_replay import data, checked, REG, VAR, SIM, LAT,LON
from ecodata.algorithms.contracts import AlgorithmContext

A="reconstruction.grid_gap_linear"
B="bias.xsdba_qdm"
EQM="bias.xsdba_eqm"
DQM="bias.xsdba_dqm"

@pytest.fixture(params=[B,EQM,DQM])
def backend(request,monkeypatch):
    import sys
    monkeypatch.setattr(sys.modules[__name__],"B",request.param)
    return "bounded_grid_gap_"+request.param.rsplit("_",1)[-1]
opts=dict(grid_gap_recovery=True,grid_gap_interior_only=True)

def specimen():
    app=data("2025-06-01",42,"application")
    old=data("2022-06-01",80,"historical_simulation")
    obs=data("2022-06-01",80,"historical_simulation")
    # Deliberately separate measurement series on the same six real centres;
    # selected native centres are not relabelled polygon observations.
    obs.attrs.update(source_id="independent-previous-temperature-centres",ecodata_resource_role="training_reference",
        ecodata_resource_provenance="measured",source_role="measured")
    k=np.arange(80)[:,None,None];dy,dx=np.indices((len(LAT),len(LON)))
    obs[VAR].values[:]=284.9+.87*np.sin(k*.28+.34)+.38*np.cos(k*.14)+.014*k+.08*dy+.1*dx
    raw_held=data("2025-06-01",42,"application")
    raw_held.attrs.update(source_id="locked-independent-temperature-centres",source_role="independent_validation",split="holdout")
    raw_held[VAR].values[:]=284.6+.85*np.sin(np.arange(42)[:,None,None]*.35)+.06*dy+.11*dx
    for ds,source in ((app,"simulation"),(old,"simulation")):
        ds.attrs.update(source_role=source)
    old[VAR].values[[5,13,18,29,33,53],2,2]=np.nan
    app[VAR].values[[1,5,17,24,33,39],2,2]=np.nan
    return app,old,obs,raw_held

def context(ds,params=None):
    return AlgorithmContext((EcoDataBundle(ds),),VAR,"continuous",model_constraints=dict(unit="K"),
        parameters={} if params is None else params)

def chain(root="source:0",replay=True):
    return graph(("repair",A,[root],opts),
                 ("qdm",B,["repair"],dict(nquantiles=10,**(dict(replay_training_prefix=True) if replay else {}))))

def test_029_059_real_grid_numeric_and_no_raw_prior_substitution(backend):
    app,early,observed,_=specimen()
    historical=dict(historical_simulation=early,training_reference=observed)
    first=graph(("repair",A,["source:0"],opts))
    prior=run(context(early),first).data.dataset
    actual_parent=run(context(app),first).data.dataset
    fit=run(context(app,dict(prior_resources=historical)),chain())
    out=fit.data.dataset
    assert out.attrs["bias_adjustment_applied"]==B and np.isfinite(out[VAR]).all()
    proof=fit.report["resource_preparation"]["prior_graph_replay"]
    assert proof[backend]["earlier_recovered_cells"]==6
    assert proof[backend]["application_recovered_cells"]==6
    assert proof["observed_source_id"]!=proof["historical_source_id"]
    np.testing.assert_array_equal(out.grid_gap_recovered,actual_parent.grid_gap_recovered)
    np.testing.assert_array_equal(out.time_bounds,app.time_bounds)
    seal=dict(historical_simulation=prior[VAR].assign_attrs(split="train"),
              training_reference=observed[VAR].assign_attrs(split="train"),calibration_source_id=SIM)
    last=graph(("qdm",B,["source:0"],dict(nquantiles=10)))
    expected=run(context(actual_parent,seal),last).data.dataset
    np.testing.assert_allclose(out[VAR],expected[VAR],rtol=0,atol=1e-10)
    patched=app.copy(deep=True);patched[VAR].values[5,1:4,1:4]+=.56
    changed=run(context(patched,dict(prior_resources=historical)),chain()).data.dataset
    actual_moved=run(context(patched),first).data.dataset
    assert abs((actual_moved[VAR]-actual_parent[VAR]).values[5,2,2]-.56)<1e-9
    assert abs((changed[VAR]-out[VAR]).values[5,2,2])>.2
    invalid=early.copy(deep=True);invalid[VAR].values[8,0,0]=np.nan
    with pytest.raises(ValueError,match="Interior-only recovery requires"):
        run(context(app,dict(prior_resources=dict(historical, historical_simulation=invalid))),chain())
    with pytest.raises(ValueError,match="same-prefix earlier bounded repair"):
        run(context(app,seal),chain(replay=False))
    netcdf(out,VAR)

def test_029_059_scanner_automatically_replays_earlier_gap_and_scores_independent_locked_days(tmp_path,backend):
    from io import BytesIO
    import xarray as xr
    from ecodata.desktop import field_workflows
    from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources

    app,early,obs,held=specimen()
    for filename,dataset in {"app":app,"hist":early,"earlier":obs,"holdout":held}.items():
        dataset.to_netcdf(tmp_path/(filename+".nc"))
    scan,_=Scanner().scan(tmp_path)
    ids,approved={},{}
    for i,row in enumerate(scan["rows"],1):
        j,field=next((j,x) for j,x in enumerate(row["fields"],1) if x["name"]==VAR)
        fid=f"D{i}.F{j}";ids[row["name"]]=fid;approved[fid]=dict(variable_name=VAR,header=field.get("original_header",VAR))
    proto=make_field_workflow_protocol(scan,{"fields":[ids["app.nc"],ids["holdout.nc"]]},
                                      {"target_unit":"K"},approved)
    include_training_resources(scan,proto,approved)
    row=field_workflow_option(dict(graph=chain(ids["app.nc"],False)),
                              dict(id="batch029-actual-grid-gap-QDM",field_workflow_protocol=proto))
    assert row["automatic_connections"][-1]["fields"]=={
        "historical_simulation":ids["hist.nc"],"training_reference":ids["earlier.nc"]}
    field_workflows.verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    selected=field_workflows.selected_result(scan,row)
    report=selected["original_report"][0]
    proof=report["resources"]["prior_graph_replay"]
    assert proof[backend]["earlier_recovered_cells"]==6
    assert proof["observed_source_id"]!=held.attrs["source_id"]
    assert not proof["used_application_values_for_fitting"]
    formal=report["formal_acceptance"]["score"]
    assert formal["status"]=="scored" and formal["pairs"]==len(lock.days)*len(LAT)*len(LON)
    oracle=run(context(app,dict(prior_resources=dict(historical_simulation=early,training_reference=obs))),chain()).data.dataset
    with xr.open_dataset(BytesIO(selected["files"][0][1])) as file:
        np.testing.assert_array_equal(file.time_bounds,oracle.time_bounds)
        np.testing.assert_array_equal(file.grid_gap_recovered,oracle.grid_gap_recovered)
        np.testing.assert_allclose(file[VAR],oracle[VAR],rtol=0,atol=1e-10)
