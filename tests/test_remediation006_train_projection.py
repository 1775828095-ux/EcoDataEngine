"""Known site daily rain, exact earlier max(0, model) and unchanged gauge."""
from io import BytesIO
import json
import numpy as np
import pytest
import xarray as xr
from ecodata.desktop.pair_processing import artifact
from ecodata.desktop import field_workflows
from ecodata.desktop.scan import Scanner
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.workflow_alternatives import include_training_resources
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch005_dqm_projection_replay import A,VAR,SOURCE,cases,context
from test_remediation003_train_temporal import shift_time

CASES=[("06-014","bias.xsdba_eqm"),("07-014","bias.xsdba_qdm")]


def complete(variant):
    a,h,m,t=cases()
    if variant:
        h,m=[shift_time(d,np.timedelta64(-446,"D")) for d in (h,m)]
        a,t=[shift_time(d,np.timedelta64(135,"D")) for d in (a,t)]
        a[VAR].values[:]+=.13*np.sin(np.arange(len(a.time))*.4)
        h[VAR].values[:]+=.17*np.cos(np.arange(len(h.time))*.21)
        m[VAR].values[:]+=.25*np.cos(np.arange(len(m.time))*.28)
    # Controlled actual wet and zero-rain days. Sufficient non-tied values
    # remain after known negative model errors project to the dry boundary.
    m[VAR].values[[1,11]]=0.
    for d in (a,h,m,t):
        d.time.encoding["units"]=d.time_bounds.encoding["units"]="days since 2000-01-01"
    return a,h,m,t


def edge(b,*,one=False,replay=True):
    a=("A",A,["source:0"],{})
    return graph(a) if one else graph(a,("B",b,["A"],{**({"replay_training_prefix":True} if replay else {}),
                                    "nquantiles":10,"adjustment_kind":"+"}))


@pytest.mark.parametrize("ident,b",CASES)
@pytest.mark.parametrize("variant",[0,1])
def test_actual_positive_rain_and_dry_boundary_effect(ident,b,variant):
    a,h,m,_=complete(variant)
    c=context(a,h,m)
    raw=run(c,edge(b,one=True)).data.dataset
    result=run(c,edge(b));out=result.data.dataset
    proof=result.report["resource_preparation"]["prior_graph_replay"]
    assert proof["operations"]==[A] and proof["training_records"]==80
    assert proof["measured_reference_unmodified"] and proof["observed_source_id"]!=SOURCE
    assert proof["actual_projection_verified_from_raw_values"] and proof["clipped_historical_values"]==5
    assert proof["clipped_application_values"]==3 and proof["calibration_method"]==b
    assert out.attrs["bias_adjustment_applied"]==b and float(abs(out[VAR]-raw[VAR]).max())>.1
    assert np.isfinite(out[VAR]).all() and (out[VAR]>=0).all()
    np.testing.assert_array_equal(raw[VAR],np.maximum(a[VAR].values,0))
    # Same numerics at clipped boundary for different invalid negative input.
    neg=a.copy(deep=True);neg[VAR].values[2]-=1.4
    nn=run(context(neg,h,m),edge(b)).data.dataset
    np.testing.assert_array_equal(nn[VAR],out[VAR])
    # The same forecast, with a real now-positive contribution at that slot,
    # must produce a genuine downstream effect (not just metadata).
    pos=a.copy(deep=True);pos[VAR].values[2]=3.50
    jumped=run(context(pos,h,m),edge(b)).data.dataset
    a_fx=float(abs((jumped[VAR]-out[VAR]).isel(time=2)))
    changed=m.copy(deep=True);changed[VAR].values[:]+=.44
    earlier=run(context(a,h,changed),edge(b)).data.dataset
    m_fx=float(abs(earlier[VAR]-out[VAR]).max())
    assert min(a_fx,m_fx)>.10
    netcdf(out,VAR)
    print(json.dumps(dict(case=ident,variant=variant,actual_A_value_by_dw_mm_day=a_fx,
        independent_earlier_gauge_mm_day=m_fx,dry_to_dry_invariant=True,earlier_days=80,later_days=40,readback=True)))


@pytest.mark.parametrize("ident,b",CASES)
@pytest.mark.parametrize("fault,reason",[
    ("held","exclusively split=train"),("dry_measurement","do not clip independent observations"),
    ("wrong_location","support coordinates differ"),("cadence","explicit 24-hour UTC intervals"),
    ("unchecked","actual same-operator earlier replay|matching actual nonnegative projection"),
    ("precomputed","verified real earlier nonnegative projection"),
    ("wrong_role","independent measured"),
])
def test_projected_quantile_refuses_bad_fit_data(ident,b,fault,reason):
    a,h,m,_=complete(0)
    if fault=="held":m.attrs["split"]="holdout"
    if fault=="dry_measurement":m[VAR].values[7]=-.03
    if fault=="wrong_location":m=m.assign_coords(lat=m.lat+.01)
    if fault=="cadence":m.time_bounds.values[:,1]-=np.timedelta64(1,"h")
    if fault=="wrong_role":m.attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    if fault=="precomputed":
        compressed=run(context(a),edge(b,one=True)).data.dataset
        hc=run(context(h),edge(b,one=True)).data.dataset
        f,_=artifact(compressed,"output-saved-projection.nc",VAR)
        with xr.open_dataset(BytesIO(f[1])) as nc:product=nc.load()
        c=context(product,historical_simulation=hc[VAR].assign_attrs(split="train"),
                  training_reference=m[VAR].assign_attrs(split="train"),calibration_source_id=SOURCE)
        recipe=graph(("B",b,["source:0"],{"nquantiles":10}))
    else:
        c=context(a,h,m)
        recipe=edge(b,replay=fault!="unchecked")
    with pytest.raises(ValueError,match=reason):
        run(c,recipe)


@pytest.mark.parametrize("ident,b",CASES)
def test_desktop_given_graph_finds_early_pairs_and_locked_execution_product(tmp_path,ident,b):
    a,h,m,_=complete(1)
    for name,d in dict(app=a,hist=h,observed=m).items():d.to_netcdf(tmp_path/(name+".nc"))
    scan,_=Scanner().scan(tmp_path); ids={}; typed={}
    for i,item in enumerate(scan["rows"],1):
        j,f=next((j,f) for j,f in enumerate(item["fields"],1) if f["name"]==VAR)
        ids[item["name"]]=key=f"D{i}.F{j}";typed[key]=dict(variable_name=VAR,header=f.get("original_header",VAR))
    p=make_field_workflow_protocol(scan,{"fields":[ids["app.nc"]]}, {},typed)
    include_training_resources(scan,p,typed)
    g=edge(b,replay=False);g["nodes"][0]["parents"]=[ids["app.nc"]]
    row=field_workflow_option(dict(graph=g),dict(id="cycle006-projection-exact",field_workflow_protocol=p))
    assert row["automatic_connections"][-1]["fields"]==dict(historical_simulation=ids["hist.nc"],training_reference=ids["observed.nc"])
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert len(lock.days)>=8 and set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    selected=field_workflows.selected_result(scan,row)
    assert selected["original_report"][0]["formal_acceptance"]["score"]["status"]=="not_scored"
    with xr.open_dataset(BytesIO(selected["files"][0][1])) as got:
        direct=run(context(a,h,m),edge(b)).data.dataset
        np.testing.assert_allclose(got[VAR],direct[VAR],atol=1e-9)
    print(json.dumps(dict(case=ident,desktop_autopair=True,locked_days=len(lock.days),formal_accuracy_not_scored=True,readback=True)))
