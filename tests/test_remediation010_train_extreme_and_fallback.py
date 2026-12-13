"""Two supported grids for real Extreme->bilinear and two full prior fallback streams."""
from dataclasses import replace
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.native_extreme_bilinear import A,B,bind
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms import fallback_quantile_prior as FB
from ecodata.core.schemas import EcoDataBundle
from test_remediation009_train_median_extreme import samples,policy,VAR
from test_remediation002_spatial_quantile import setup
from test_remediation001_training_stops import fallback_inputs
from test_batch021_history_output_directions import run,netcdf,graph
from test_batch025_extreme_preserve_roles_and_real_fallback import (data as original_rain,V,execute,node,perturb)

REG=platform_registry()


def genuine_grid(alt):
    d,h,r,_=samples(alt)
    d,h,r=[q.isel(lat=slice(0,4),lon=slice(0,4)).copy(deep=True) for q in (d,h,r)]
    target=xr.Dataset(coords={axis:np.linspace(d[axis].values[0]+.031,d[axis].values[-1]-.036,3)
                     for axis in ("lat","lon")},attrs=dict(crs="EPSG:4326",source_id="independent exact bilinear targets"))
    return d,h,r,target


def extreme_route(*,cl="290 K"):
    return graph(("A",A,["source:0"],dict(cluster_thresh=cl,q_thresh=.74,frac=.30,power=1.,nquantiles=10)),
                 ("B",B,["A"],{}))


@pytest.mark.parametrize("k",[0,1])
def test_actual_native_centre_extreme_before_distinct_checked_bilinear(k):
    d,h,r,g=genuine_grid(k)
    c=setup(d,h,r,g)
    n=extreme_route()
    result=run(c,n)
    z=result.data.dataset
    proof=result.report["resource_preparation"]["prior_graph_replay"]
    assert proof["per_independent_centre"] and proof["actual_new_bilinear_target"]
    assert not proof["used_acceptance_labels_for_fitting"] and proof["unlabeled_application_tail_used_in_adjustment"]
    u=replace(c,parameters={**c.parameters,**n["nodes"][0]["parameters"]})
    actual_a=REG.get(A).run(bind(u,c.sources[0])).data.dataset
    forecast=actual_a[VAR].interp(lat=g.lat,lon=g.lon)
    np.testing.assert_allclose(z[VAR],forecast,rtol=0,atol=1e-10)
    different=d[VAR].interp(lat=g.lat,lon=g.lon)
    assert float(abs(z[VAR]-different).max())>.1
    q=d.copy(deep=True);j=int(q[VAR].values[:,1,1].argmax());q[VAR].values[j,1:3,1:3]+=2.13
    out=run(setup(q,h,r,g),n).data.dataset
    obs=r.copy(deep=True);obs[VAR].values[:,1:3,1:3]+=.44
    other=run(setup(d,h,obs,g),n).data.dataset
    aa=float(abs(z[VAR]-out[VAR]).max());bb=float(abs(z[VAR]-other[VAR]).max())
    assert aa>.1 and bb>.12
    np.testing.assert_array_equal(z.time_bounds,d.time_bounds)
    netcdf(z,VAR)
    print(json.dumps(dict(case="10-037",variant=k,A_only_K=aa,B_earlier_independent_K=bb,
                         true_input_cells=16,target_cells=9,early=h.time.size,app=d.time.size,readback=True)))


def test_native_extreme_bilinear_does_not_fabricate_grid_from_incompatible_real_station():
    app,hist,ref,_=original_rain()
    a=node("A",A,["source:0"],q_thresh=.8,cluster_thresh="4 mm",frac=.3,power=1)
    b=node("B",B,["A"])
    base,_=execute([a],[app],hist,ref)
    assert base[V].dims==("time",) and np.isfinite(base[V]).all()
    from ecodata.algorithms.contracts import AlgorithmContext
    c=AlgorithmContext((EcoDataBundle(app),),V,"continuous",(30.2,30.4),(110.1,110.4),
       parameters=dict(training_reference=ref[V].assign_attrs(split="train"),
           historical_simulation=hist[V].assign_attrs(split="train"),calibration_source_id=app.attrs["source_id"]))
    g=dict(nodes=[a,b],output="B")
    with pytest.raises(ValueError,match="rectilinear lat and lon|lat.*lon"):
        run(c,g)


@pytest.mark.parametrize("condition,why",[
 ("shift","support coordinates"),("held","split=train"),("no_heat","Too few separated"),
 ("out_of_bounds","interior distinct"),("area","declared spatial support|spatial_semantics"),("overlap","before the original"),
])
def test_extreme_lattice_rejects_false_reference_or_target(condition,why):
    d,h,r,g=genuine_grid(0)
    if condition=="shift":r=r.assign_coords(lat=r.lat+.006)
    if condition=="held":r.attrs["split"]="holdout"
    if condition=="out_of_bounds":g=g.assign_coords(lat=g.lat-.6)
    if condition=="area":r[VAR].attrs["spatial_semantics"]="cell_mean"
    if condition=="overlap":
        from test_remediation003_train_temporal import shift_time
        h=shift_time(h,d.time.values[0]-h.time.values[0])
    with pytest.raises(ValueError,match=why):
        run(setup(d,h,r,g),extreme_route(cl="345 K" if condition=="no_heat" else "290 K"))


def fallback_witness(app,donor,h,dh,r,variant,*,bound=True,graph_priors=True):
    c=__import__("ecodata.algorithms.contracts",fromlist=["AlgorithmContext"]).AlgorithmContext(
         tuple(EcoDataBundle(x) for x in ([app,donor] if variant==0 else [donor,app])),V,"continuous",
         parameters=(dict(prior_resources={"historical_simulation":h,"training_reference":r,FB.DONOR_HISTORY:dh})
                       if graph_priors else dict()))
    a=("A",FB.A,["source:0","source:1"],dict(primary_index=variant))
    b=("B",FB.DQM,["A"],dict(nquantiles=10,adjustment_kind="+"))
    return run(c,graph(a,b) if bound else graph(a))


def fallback_cases(k):
    app,donor,old,older,ref=fallback_inputs(k)
    # Wet-condition complete scenarios for additive DQM, no negative values
    # projected or silently dropped. Donor fills exactly three current/four old slots.
    for d in (app,donor,old,older,ref):
        d[V].values[:]+=7.0
    return app,donor,old,older,ref


@pytest.mark.parametrize("k",[0,1])
def test_dqm_replays_the_both_real_fallback_streams_and_changes_actual_result(k):
    a,d,h,dh,r=fallback_cases(k)
    result=fallback_witness(a,d,h,dh,r,k)
    o=result.data.dataset
    proof=result.report["resource_preparation"]["verified_native_fallback_dqm"]
    assert (proof["actual_live_filled_days"],proof["actual_earlier_filled_days"])==(3,4)
    assert proof["earlier_reference_untouched"] and proof["same_real_fallback_used"]
    assert not proof["used_acceptance_labels_for_fitting"] and proof["used_unlabeled_application_distribution_for_adjustment"]
    now=fallback_witness(a,d,h,dh,r,k,bound=False).data.dataset
    assert float(abs(o[V]-now[V]).max())>.1
    live=fallback_witness(a,perturb(d,16,1.13),h,dh,r,k).data.dataset
    no_use=fallback_witness(a,perturb(d,12,3.7),h,dh,r,k).data.dataset
    gauge=r.copy(deep=True);gauge[V].values[:]+=.39
    next_o=fallback_witness(a,d,h,dh,gauge,k).data.dataset
    earlier=dh.copy(deep=True);earlier[V].values[[7,27,45,99]]+=2.1
    other=fallback_witness(a,d,h,earlier,r,k).data.dataset
    aa=float(abs(live[V]-o[V]).max()); bb=float(abs(next_o[V]-o[V]).max());hh=float(abs(other[V]-o[V]).max())
    assert min(aa,bb)>.1 and hh>.01
    np.testing.assert_array_equal(no_use[V],o[V])
    np.testing.assert_array_equal(o.time_bounds,a.time_bounds)
    netcdf(o,V)
    print(json.dumps(dict(case="10-049",variant=k,A_only_mm=aa,earlier_donor_mm=hh,independent_earlier_gauge_mm=bb,
              early=h.time.size,app=a.time.size,used_donor_days=3,nonused_donor_unchanged=True,readback=True)))


@pytest.mark.parametrize("bad,why",[("absent","both contributing"),("held","Protected|split=train"),
   ("wrong","original application source_id"),("clock","same-period native UTC")])
def test_dqm_never_substitutes_old_single_fit_or_held_original(bad,why):
    a,d,h,dh,r=fallback_cases(1)
    if bad=="absent":dh=None
    if bad=="held":dh.attrs["split"]="holdout"
    if bad=="wrong":dh.attrs["source_id"]="unrelated forecast"
    if bad=="clock":
        from test_remediation003_train_temporal import shift_time
        dh=shift_time(dh,np.timedelta64(1,"D"))
    with pytest.raises(ValueError,match=why):
        fallback_witness(a,d,h,dh,r,1)
