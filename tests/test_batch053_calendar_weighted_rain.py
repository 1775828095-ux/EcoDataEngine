"""The weighted receiver needs correctly identified true modeled peers on actual UTC days."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph, run
from test_batch047_root_physical_pairs import log
from test_batch049_measured_calendar_month_recovery import inputs,V,A

MODEL="fusion.primary_weighted_mean"
FIRST=("A",A,["source:0"],{})

def fixture(delta=0.):
    app,ref,c=inputs(delta)
    app=app.copy(deep=True);ref=ref.copy(deep=True)
    definition="Rainfall water-equivalent depth at original surveyed station per actual UTC day"
    app[V].attrs.update(physical_definition=definition)
    ref[V].attrs.update(physical_definition=definition)
    ids=np.arange(len(app.time))
    peer=app.copy(deep=True).assign_attrs(source_id="original-independent-secondary-grid-model-at-same-site-B53",source_role="simulation")
    peer[V].values[:,0,0]=2.31+.66*np.cos(.39*ids)+.012*ids
    identify=dict(c.parameters,prior_resources=dict(training_reference=ref))
    cx=replace(c,parameters=identify,sources=(EcoDataBundle(app),EcoDataBundle(peer)),model_constraints=dict(output_unit="mm/day"))
    return cx,app,peer,ref

def ordered(primary):
    return ("B",MODEL,["A","source:1"] if primary==0 else ["source:1","A"],
            dict(primary_index=0,primary_share=.7))

@pytest.mark.parametrize("primary", [0,1])
def test_093_actual_calendar_day_moves_new_weighted_rain_not_bare_raw_or_prior_bias(primary):
    c,d,p,_=fixture(); shifted,dd,pp,_=fixture(.38)
    # Only independently measured, earlier full calendar feeding A changes.
    xr.testing.assert_identical(d,dd);xr.testing.assert_identical(p,pp)
    a=run(c,graph(FIRST)).data.dataset
    idx=np.flatnonzero(np.isnan(d[V].values.ravel()));assert len(idx)==1
    b=ordered(primary)
    weight=.7 if primary==0 else .3
    product=run(c,graph(FIRST,b)).data.dataset
    repl=run(shifted,graph(FIRST,b)).data.dataset
    np.testing.assert_allclose(product[V],weight*a[V]+(1-weight)*p[V],rtol=0,atol=1.e-12)
    difference=(repl[V]-product[V]).values.ravel()
    np.testing.assert_allclose(difference,np.where(np.isnan(d[V].values.ravel()),weight*.38,0),rtol=0,atol=1.e-12)
    second=p.copy(deep=True);second[V].values[idx]+=1.
    shifted_peer=run(replace(c,sources=(c.sources[0],EcoDataBundle(second))),graph(FIRST,b)).data.dataset
    assert float((shifted_peer[V]-product[V]).values.ravel()[idx[0]])==pytest.approx(1.-weight)
    assert "recovery_mask" not in product[V].attrs
    k=product[V].attrs["modeled_calendar_contributor_mask"]
    assert product[V].attrs["source_role"]==product.attrs["source_role"]=="model_estimate"
    np.testing.assert_array_equal(product[k],a[V+"__recovered"])
    with xr.open_dataset(BytesIO(artifact(product,"same-site-calendar-weighted-rain.nc",V)[0][1])) as nc:
        np.testing.assert_array_equal(nc.time_bounds,d.time_bounds)
        np.testing.assert_array_equal(nc[k],a[V+"__recovered"])
        np.testing.assert_array_equal(nc[V],product[V])
        assert nc[V].attrs["modeled_calendar_contributor_mask"]==k
    log(case=93,verdict="N",actual_earlier_independent_A_station_days=365,
        actual_A_only_changes_weighted_B_new_original_gap_mm_day=weight*.38,
        independent_current_B_only_model_change_mm_day=1.-weight,exact_UTC_day_bounds=True,
        original_modeled_calendar_contribution_marked_separately=True,NC=True)

@pytest.mark.parametrize("fault,expected",[("held","Protected"),("station","same station"),("moved","same station"),
                   ("clock","UTC"),("reused","distinct"),("gauge","modeled"),("no-archive","complete earlier"),("held-archive","complete earlier")])
def test_093_not_other_place_measurement_nonindependent_clock_or_held_dates(fault,expected):
    c,d,p,ref=fixture()
    if fault=="held":p=p.assign_attrs(split="holdout")
    if fault=="station":p=p.assign_attrs(station_id="another surveyed station")
    if fault=="moved":p=p.assign_coords(lat=p.lat.values+.016)
    if fault=="clock":p.time.attrs.update(time_basis="non-UTC")
    if fault=="reused":p=p.assign_attrs(source_id=ref.attrs["source_id"])
    if fault=="gauge":p=p.assign_attrs(source_role="measured")
    if fault=="no-archive":c=replace(c,parameters=dict(c.parameters,prior_resources={}))
    if fault=="held-archive":c=replace(c,parameters=dict(c.parameters,prior_resources=dict(training_reference=ref.assign_attrs(split="holdout"))))
    with pytest.raises(ValueError,match=expected):
        run(replace(c,sources=(EcoDataBundle(d),EcoDataBundle(p))),graph(FIRST,ordered(0)))
