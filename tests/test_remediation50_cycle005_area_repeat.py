"""Exact legacy-area path, independent affine-plus-peer blend, and a repeated-fit guard."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,netcdf,run
from test_remediation50_cycle003_spatial_affine import (case,execute,node,persisted,
                            CONSERVATIVE,AFFINE,V,area_mean)
from test_remediation50_cycle004_history_control import histories,step,DYNAMIC,VAR
import test_remediation50_cycle002_station_grid_prior as prior

LEGACY="spatial.conservative"
PRIOR="bias.prior_series_affine"
W="fusion.primary_weighted_mean"


@pytest.mark.parametrize("alt",[False,True])
def test_legacy_conservative_after_real_station_calibration_keeps_actual_native_area(alt):
    c,raw,geometry,stations,_=case(CONSERVATIVE,alt=alt)
    a=node("A",AFFINE);b=node("B",LEGACY,"A")
    corrected=execute(c,a).data.dataset
    combined=execute(c,a,b)
    out=combined.data.dataset
    changed=stations.copy(deep=True)
    changed.loc[2:5,"value"]+=.76
    other=execute(replace(c,parameters={**c.parameters,"calibration_observations":changed}),a,b).data.dataset
    bypass=execute(c,node("raw",LEGACY)).data.dataset
    independent=area_mean(corrected[V].values,raw.lat_bnds)
    np.testing.assert_allclose(out[V],independent,atol=5e-8,rtol=0)
    def total(ds):
        lat=np.diff(np.sin(np.deg2rad(ds.lat_bnds.values)),axis=1).ravel()
        lon=np.diff(np.deg2rad(ds.lon_bnds.values),axis=1).ravel()
        return float((ds[V].values*lat[:,None]*lon[None,:]).sum())
    weight_error=abs(total(corrected)-total(out))
    assert weight_error<1.e-12
    Aonly=float(abs(other[V]-out[V]).max());skipped=float(abs(bypass[V]-out[V]).max())
    assert Aonly>.35 and skipped>1.
    persisted(out)
    with xr.open_dataset(BytesIO(artifact(out,"legacy-area-affine.nc",V)[0][1])) as reopened:
        for axis in ("lat","lon"):
            np.testing.assert_array_equal(reopened[axis+"_bnds"],geometry[axis+"_bnds"])
        assert reopened.attrs["source_role"]=="model_estimate"
    receipt=combined.report["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    assert receipt["verified_calibrated_area_footprint"]
    print(json.dumps(dict(original_id="05-067",alt=alt,A_only=Aonly,bypass=skipped,areal_residual=weight_error,NC=True,registered=True)))


def _independent_overlap(source,target,axis):
    origin=np.deg2rad(source[axis+"_bnds"].values)
    dest=np.deg2rad(target[axis+"_bnds"].values)
    if axis=="lat":
        origin=np.sin(origin);dest=np.sin(dest)
    left=np.maximum(dest[:,0,None],origin[None,:,0])
    right=np.minimum(dest[:,1,None],origin[None,:,1])
    weights=np.maximum(right-left,0.)/(dest[:,1,None]-dest[:,0,None])
    np.testing.assert_allclose(weights.sum(axis=1),1.,atol=1.e-12,rtol=0)
    return weights


@pytest.mark.parametrize("alt",[False,True])
def test_B_only_distinct_native_target_partial_overlap_is_exact_not_centre_weighted(alt):
    from test_batch021_history_output_directions import cell_bounds

    c,native,goal,_,_=case(CONSERVATIVE,alt=alt)
    a=node("A",AFFINE);b=node("B",LEGACY,"A")
    only_a=execute(c,a).data.dataset
    baseline_b=execute(c,a,b).data.dataset
    stride=float(np.diff(native.lat.values)[0])
    y=float(native.lat[0])+stride*np.array([1.1,2.8,4.5,6.2])
    x=float(native.lon[0])+stride*np.array([1.1,2.8,4.5,6.2])
    g=cell_bounds(xr.Dataset(coords=dict(lat=y,lon=x),
                  attrs=dict(crs="EPSG:4326",source_id="independent approved interior footprint")),stride*1.7)
    altered=replace(c,target_lat=tuple(y),target_lon=tuple(x),parameters={**c.parameters,"target_grid":g})
    xr.testing.assert_identical(execute(altered,a).data.dataset,only_a)
    r=execute(altered,a,b);out=r.data.dataset
    oracle=_independent_overlap(native,g,"lat")@only_a[V].values@_independent_overlap(native,g,"lon").T
    error=float(abs(out[V].values-oracle).max())
    delta=float(abs(out[V].values-baseline_b[V].values).max())
    assert error<5.e-10 and delta>.1
    for ax in ("lat","lon"):
        np.testing.assert_array_equal(out[ax+"_bnds"],g[ax+"_bnds"])
    persisted(out)
    assert r.report["trace"][-1]["outputs"]["field"]["metadata"]["report"]["exact_legacy_station_affine_spherical_overlap"]
    print(json.dumps(dict(original_id="05-067",alt=alt,B_only_target_footprint_changes_values=delta,
        A_array_fixed=True,exact_true_overlap_difference_K=error,NC=True,registered=True)))


@pytest.mark.parametrize("fault,why",[
    ("centre","cell_mean|areal support"),("detached","detached|reviewed"),
    ("no-bounds","explicit CF|verified areal support"),("moved","bounds|verified areal support"),
    ("protected","protected|held"),("held-target","unprotected geometry"),("data-target","geometry only"),("wrong-time","times differ"),("outside","footprint extends"),
])
def test_no_legacy_shortcut_for_forged_model_area(fault,why):
    c,d,g,obs,_=case(CONSERVATIVE)
    a=node("A",AFFINE);b=node("B",LEGACY,"A")
    if fault=="centre":d[V].attrs["spatial_semantics"]="grid_estimate"
    if fault=="no-bounds":
        d=d.drop_vars(["lat_bnds","lon_bnds"])
        for axis in ("lat","lon"):d[axis].attrs.pop("bounds")
    if fault=="moved":d.lat_bnds.values[0,0]-=.06
    if fault=="protected":c=replace(c,parameters={**c.parameters,"calibration_observations":obs.assign(split="holdout")})
    if fault=="held-target":
        c=replace(c,parameters={**c.parameters,"target_grid":g.assign_attrs(split="holdout")})
    if fault=="data-target":
        c=replace(c,parameters={**c.parameters,"target_grid":g.assign(scoring=(("lat","lon"),np.zeros((4,4))))})
    if fault=="wrong-time":
        from pandas import Timedelta,to_datetime
        bad=obs.assign(time=(to_datetime(obs.time)+Timedelta(hours=1)).astype(str))
        c=replace(c,parameters={**c.parameters,"calibration_observations":bad})
    if fault=="outside":
        lon=g.lon.values+.15
        attrs=dict(g.lon.attrs);g=g.assign_coords(lon=lon);g.lon_bnds.values[:]+=.15
        g.lon.attrs.update(attrs)
        c=replace(c,target_lon=tuple(lon),parameters={**c.parameters,"target_grid":g})
    if fault=="detached":
        old=execute(c,a).data.dataset
        with xr.open_dataset(BytesIO(artifact(old,"old-air-uncertified-original-area.nc",V)[0][1])) as persisted:
            with pytest.raises(ValueError,match=why):
                execute(replace(c,sources=(EcoDataBundle(persisted.load()),)),node("B",LEGACY))
        return
    with pytest.raises(ValueError,match=why):
        execute(replace(c,sources=(EcoDataBundle(d),)),a,b)


def preread(path,alt,delta=0.):
    prior.fixture(path,prior.AFFINE,alt=alt,a_fit_change=delta)
    with xr.open_dataset(path/"a-app-model.nc") as f,xr.open_dataset(path/"e-scoped-fixed-state.nc") as s:
        return f.load(),s.load()


def scenario(ctx,a=PRIOR,raw=False):
    left=("A",a,["source:0"],{})
    right=("B",W,["source:0" if raw else "A","source:1"],dict(primary_index=0,primary_share=.67))
    return run(ctx,graph(right) if raw else graph(left,right))


@pytest.mark.parametrize("alt",[False,True])
def test_prior_areal_affine_and_a_distinct_same_support_original_peer_both_move_blend(tmp_path,alt):
    d,s=preread(tmp_path/"actual",alt)
    same,changed=preread(tmp_path/"only-earlier-A-area-pairs",alt,delta=.27)
    xr.testing.assert_identical(d,same)
    peer=d.copy(deep=True)
    p,i,j=np.indices(d[prior.V].shape)
    peer[prior.V].values[:]=np.maximum(d[prior.V].values*.97+.51+.067*np.sin(.2*p+.3*i-.4*j),0.)
    peer.attrs.update(source_id="independent-same-UTC-peer-model",entity_id="independent-same-UTC-peer-model")
    c=AlgorithmContext((EcoDataBundle(d),EcoDataBundle(peer)),prior.V,"continuous",tuple(d.lat.values),tuple(d.lon.values),
         parameters=dict(fitted_state=s),model_constraints={})
    actual=scenario(c);out=actual.data.dataset
    expected=.67*(float(s.affine_slope)*d[prior.V]+float(s.affine_intercept))+.33*peer[prior.V]
    np.testing.assert_allclose(out[prior.V],expected,atol=1e-10,rtol=0)
    Aonly=scenario(replace(c,parameters=dict(fitted_state=changed))).data.dataset
    p2=peer.copy(deep=True);p2[prior.V].values[8,1,1]+=.72
    Bonly=scenario(replace(c,sources=(EcoDataBundle(d),EcoDataBundle(p2)))).data.dataset
    raw=scenario(c,raw=True).data.dataset
    mA=float(abs(Aonly[prior.V]-out[prior.V]).max());mB=float(abs(Bonly[prior.V]-out[prior.V]).max())
    bypass=float(abs(raw[prior.V]-out[prior.V]).max())
    assert mA>1. and mB==pytest.approx(.33*.72) and bypass>1.
    np.testing.assert_array_equal(Bonly[prior.V].values[8,1,:]!=out[prior.V].values[8,1,:],[False,True,False])
    for ds in (out,Aonly,Bonly):
        with xr.open_dataset(BytesIO(artifact(ds,"exact-two-modeled-grid-mixture.nc",prior.V)[0][1])) as nc:
            np.testing.assert_array_equal(nc[prior.V],ds[prior.V])
            np.testing.assert_array_equal(nc.time_bounds,d.time_bounds)
    print(json.dumps(dict(original_id="05-058",alt=alt,A_only=mA,B_only=mB,bypass=bypass,NC=True,registered=True)))


@pytest.mark.parametrize("alt",[False,True])
def test_dqm_dynamic_trained_on_proper_complete_inputs_choose_instead_of_stack(alt):
    c,data,earlier,held,clock,digest=histories(alt,True)
    dqm=step("A","bias.xsdba_dqm","source:0")
    dyn=step("B",DYNAMIC,"source:0")
    first=run(c,graph(dqm)).data.dataset
    other=run(c,graph(dyn)).data.dataset
    output_changes=[float(abs(x[VAR]-data[VAR]).max()) for x in (first,other)]
    assert min(output_changes)>.2
    netcdf(first,VAR);netcdf(other,VAR)
    with pytest.raises(ValueError,match="second bias correction"):
        run(c,graph(dqm,step("B",DYNAMIC,"A")))
    neutral=("unit","units.harmonize",["A"],dict(target_unit="cm/day"))
    middle=run(c,graph(dqm,neutral)).data.dataset
    np.testing.assert_allclose(middle[VAR],first[VAR]/10,atol=1.e-10,rtol=0)
    with pytest.raises(ValueError,match="second bias correction"):
        run(c,graph(dqm,neutral,step("B",DYNAMIC,"unit")))
    with xr.open_dataset(BytesIO(artifact(first,"first-true-DQM-do-not-retain-double-fit.nc",VAR)[0][1])) as old:
        with pytest.raises(ValueError,match="second bias correction"):
            run(replace(c,sources=(EcoDataBundle(old.load()),)),graph(dyn))
    from hashlib import sha256
    assert sha256(held[VAR].values.tobytes()).hexdigest()==digest and np.array_equal(held.time,clock)
    print(json.dumps(dict(original_id="06-009",alt=alt,standalone_changes=output_changes,
          earlier_pairs=len(earlier.time),prior_holdout_untouched=True,whole_guard=True,NC=True)))
