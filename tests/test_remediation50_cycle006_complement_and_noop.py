"""Modeled second fits do not import new value dependence into disjoint complementary station days."""
from io import BytesIO
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.field_workflows import selected_result,verify
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
import test_remediation50_cycle005_station_complement as forward
import test_remediation50_cycle002_station_grid_prior as prior

NEAR="reconstruction.daily_nearest"
AFFINE="fusion.station_grid_affine"
MONTHLY="fusion.station_grid_monthly_ratio"
V=forward.V


def nearest_files(folder,*,alt=False,only_a=0.,only_b=0.,complete=False,bad=None):
    scan,row,o=forward.make(folder,AFFINE,alt=alt,only_a=only_a,only_b=only_b,complete=complete,bad=bad)
    if not complete:
        # A has a one-day tolerance, while the leading gap really exceeds it.
        # This is not an undocumented assumption about nearest-day endpoints.
        o[V].values[1,0,0]=np.nan
        o.to_netcdf(folder/"01-gauge.nc")
        scan,_=Scanner().scan(folder)
    ids={d["name"]:next(f"D{k}.F{i}" for i,f in enumerate(d["fields"],1) if f["name"]==V)
         for k,d in enumerate(scan["rows"],1)}
    protocol=make_field_workflow_protocol(scan,{"fields":list(ids.values())},{},{})
    chain=dict(nodes=[dict(id="A",algorithm=NEAR,parents=[ids["01-gauge.nc"]],parameters={"max_gap_days":1}),
                      dict(id="B",algorithm=AFFINE,parents=["A"],parameters={})],output="B")
    row=field_workflow_option(dict(graph=chain),dict(id="true-nearest-gap-tolerance",field_workflow_protocol=protocol))
    return scan,row,o


def selected_nearest(path,**opts):
    scan,row,raw=nearest_files(path,**opts)
    verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    output=selected_result(scan,row)
    proof,=output["original_report"]
    assert proof["output_read_back"] and not proof.get("formal_acceptance")
    a,b=[t["outputs"]["field"]["metadata"]["report"] for t in proof["trace"] if t["operation"] in {NEAR,AFFINE}]
    assert a["remaining_missing"]==2 and b["filled"]==2
    assert b["training_pairs"]==(366 if opts.get("alt") else 365)
    assert b["historical_replay"]["application_labels_used_for_fitting"] is False
    with xr.open_dataset(BytesIO(output["files"][0][1])) as nc:
        result=nc[V].values[:,0,0].copy();measured=raw[V].values[:,0,0]
        np.testing.assert_array_equal(result[np.isfinite(measured)],measured[np.isfinite(measured)])
        np.testing.assert_array_equal(np.flatnonzero(nc[V+"__recovered"]),[0,1,7,31])
        np.testing.assert_array_equal(nc.time_bounds,raw.time_bounds)
        assert result[7]==measured[6] and result[31]==measured[30]
    return result


@pytest.mark.parametrize("alt",[False,True])
def test_06038_existing_nearest_small_gaps_and_affine_larger_gap_have_separate_value_roles(tmp_path,alt):
    raw=selected_nearest(tmp_path/"two-day-leading",alt=alt)
    a=selected_nearest(tmp_path/"only-A-eligible-neighbor",alt=alt,only_a=.77)
    b=selected_nearest(tmp_path/"only-B-native-background",alt=alt,only_b=.71)
    np.testing.assert_array_equal(np.flatnonzero(abs(a-raw)>1.e-9),[6,7])
    np.testing.assert_array_equal(np.flatnonzero(abs(b-raw)>1.e-9),[0])
    scan,row,*_=nearest_files(tmp_path/"no-leading-gap",alt=alt,complete=True)
    verify(scan,[row]);assert row["execution_release"]["status"]=="no_operation_needed"
    assert row["field_trials"][-1]["failure"]["no_operation"]["executed"] is False
    print(json.dumps(dict(original_id="06-038",alt=alt,
          preserved_A_filled_day_change=float(abs(a[7]-raw[7])),only_B_independent_new_gap_change=float(abs(b[0]-raw[0])),
          A_value_effect_on_distinct_new_B_gaps=0.,A_complete_B_is_typed_skip=True,NC=True,desktop=True)))


@pytest.mark.parametrize("bad,reason",[
    ("wrong-geometry","coordinates"),("held","Missing checked earlier"),
    ("wrong-utc","interval"),("modeled-measurement","measured provenance"),
])
def test_06038_native_wrong_inputs_never_get_authorized_as_measurement_or_earlier_reference(tmp_path,bad,reason):
    s,row,_=nearest_files(tmp_path/"invalid",bad=bad);verify(s,[row])
    assert not row["field_trial_passed"] and reason in row["field_trials"][-1]["failure"]["reason"],row["field_trials"][-1]


def a_only(path,alt,fit_change):
    prior.fixture(path,prior.RATIO,alt=alt,a_fit_change=fit_change)
    files=(path/"a-app-model.nc",path/"e-scoped-fixed-state.nc")
    with xr.open_dataset(files[0]) as x,xr.open_dataset(files[1]) as state:
        c=AlgorithmContext((EcoDataBundle(x.load()),),V,"continuous",parameters=dict(fitted_state=state.load()))
    y=run(c,graph(("A",prior.RATIO,["source:0"],{}))).data.dataset
    with xr.open_dataset(BytesIO(artifact(y,"individual-real-prior-ratio.nc",V)[0][1])) as reopened:
        np.testing.assert_array_equal(reopened.time_bounds,y.time_bounds)
        return reopened[V].values.copy()


@pytest.mark.parametrize("alt",[False,True])
def test_06033_fixed_A_factor_cancels_when_B_separately_refits_real_identical_months(tmp_path,monkeypatch,alt):
    monkeypatch.setattr(prior,"BR",MONTHLY)
    x,meta,row=prior.selected(tmp_path/"full",prior.RATIO,alt=alt)
    altered,_,_=prior.selected(tmp_path/"changed-only-A-past-state",prior.RATIO,alt=alt,a_fit_change=.31)
    no_a,_,_=prior.selected(tmp_path/"same-complete-native-grid-without-A",prior.RATIO,alt=alt,raw_bypass=True)
    independent,_,_=prior.selected(tmp_path/"only-independent-B-labels",prior.RATIO,alt=alt,prior_obs=.21)
    live_control,_,_=prior.selected(tmp_path/"only-original-live-model-one-day",prior.RATIO,alt=alt,move=1.4)
    assert meta["historical_replay"]["operations"]==[prior.RATIO] and not meta["reference_used"]
    assert any(x["role"]=="earlier_fixed_ratio_state" for x in row["automatic_connections"])
    assert np.flatnonzero(abs(independent-x)>1.e-9).tolist()==[9,25,31]
    assert np.flatnonzero(abs(live_control-x)>1.e-9).tolist()==[9]
    raw_a=a_only(tmp_path/"alone-base",alt,0.)
    shifted_a=a_only(tmp_path/"alone-A-coefficient-only",alt,.31)
    a_change=float(abs(shifted_a-raw_a).max())
    cancels=float(abs(altered-x).max()); shortcut=float(abs(no_a-x).max())
    assert a_change>2. and max(cancels,shortcut)<1.e-9
    print(json.dumps(dict(original_id="06-033",alt=alt,A_standalone_own_fit_change=a_change,
        B_new_values_change_from_A_own_fit=cancels,no_A_equivalence_difference=shortcut,
        B_raw_input_perturbation_passes=float(abs(live_control-x).max()),
        only_independent_B_gauge_changes_new_days=float(abs(independent-x).max()),
        NC=True,desktop=True)))
