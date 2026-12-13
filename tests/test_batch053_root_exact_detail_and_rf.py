"""B53 actual registered outputs preserve genuine physically scoped roles."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.raster_reconstruction_task import grid_edges
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch043_no_false_forest_or_qa_area_qp import qcontext
from test_batch047_root_physical_pairs import VAR, log
from test_batch048_exact_background_rf_edk import RA, inputs
from test_batch049_root_detail_and_range_cases import after_area, change_one
from test_batch050_verified_detail_targets_and_background_noops import A, detail_setup, scope


def test_007_actual_rf_scalar_noop_not_a_new_epoch_or_typing_detached_raster():
    c,_,_,_=inputs()
    a=run(c,graph(RA)).data.dataset
    t=a.time.values
    b=("B","bridge.select_time",[RA[0]],{"timestamps":[str(t)]})
    p=scope(c,RA,b)["no_operation"]
    assert p["reason_code"]=="EXACT_SINGLE_UTC_BACKGROUND_STATION_RF_SNAPSHOT"
    assert p["executed"] is False and p["retained_values"]==36
    for other in (str(t+np.timedelta64(1,"h")),str(t)+"+08:00",str(t)[:10]):
        assert "no_operation" not in scope(c,RA,(b[0],b[1],b[2],dict(timestamps=[other])))
    raw=a.expand_dims(time=[t,t+np.timedelta64(1,"h")]).copy(deep=True)
    raw[c.variable].values[1]+=.55
    r=replace(c,sources=(EcoDataBundle(raw),))
    o=run(r,graph((b[0],b[1],["source:0"],b[3]))).data.dataset
    np.testing.assert_array_equal(o[c.variable].values[0],a[c.variable])
    np.testing.assert_array_equal(o.time,np.atleast_1d(t))
    unbound=replace(r,sources=(EcoDataBundle(a),))
    assert "no_operation" not in scope(unbound,(b[0],b[1],["source:0"],b[3]))
    netcdf(a,c.variable);netcdf(o,c.variable)
    log(case=7,retained_live_scalar=36,independent_archive_exact_subset=True,netcdf=True)


def test_008_legacy_bilinear_uses_actual_detail_not_destination_as_its_input():
    c,d,t=detail_setup()
    q,dest=after_area(c,d,4,5)
    b=("B","spatial.bilinear",["detail"],{})
    a=run(c,graph(A)).data.dataset
    z=run(q,graph(A,b)).data.dataset
    np.testing.assert_allclose(z[VAR],a[VAR].interp(lat=dest.lat,lon=dest.lon),atol=1e-10,rtol=0)
    alt=run(change_one(q,d),graph(A,b)).data.dataset
    delta=float(abs(alt[VAR]-z[VAR]).max())
    assert delta>.35 and z[VAR].shape==(6,4,5)
    np.testing.assert_array_equal(z.time,t)
    assert z[VAR].attrs["spatial_semantics"]=="grid_estimate"
    with pytest.raises(ValueError,match="separately identified"):
        run(replace(q,parameters={**q.parameters,"target_grid":dest.assign_attrs(source_id=d.attrs["source_id"])}),graph(A,b))
    netcdf(z,VAR)
    log(case=8,A_only_K=delta,NC=True)


def test_033_detail_primary_and_independent_peer_really_both_influence_weighted_mean():
    c,d,t=detail_setup()
    peer=d.copy(deep=True).assign_attrs(source_id="distinct exact model comparator")
    n,j,k=np.indices(d[VAR].shape)
    peer[VAR].values[:]=279.6+.42*j+.13*k+.21*n+.04*j*k
    q=replace(c,sources=(*c.sources,EcoDataBundle(peer)))
    b=("B","fusion.primary_weighted_mean",["detail","source:2"],{"primary_index":0,"primary_share":.71})
    a=run(c,graph(A)).data.dataset
    base=run(q,graph(A,b)).data.dataset
    np.testing.assert_allclose(base[VAR],a[VAR]*.71+peer[VAR]*.29,rtol=0,atol=1e-10)
    altered=change_one(q,d);altered=replace(altered,sources=(*altered.sources,EcoDataBundle(peer)))
    changed=run(altered,graph(A,b)).data.dataset
    peer=peer.copy(deep=True);peer[VAR].values+=.45
    changed_peer=run(replace(q,sources=(*c.sources,EcoDataBundle(peer))),graph(A,b)).data.dataset
    da=float(abs(changed[VAR]-base[VAR]).max())
    assert da>.35
    np.testing.assert_allclose(changed_peer[VAR]-base[VAR],.45*.29,rtol=0,atol=1e-10)
    netcdf(base,VAR)
    log(case=33,A_only_K=da,B_only_K=float(abs(changed_peer[VAR]-base[VAR]).max()),NC=True)


def test_055_temperature_unit_transform_retains_native_clock_and_does_not_guess_dimension():
    c,d,t=detail_setup()
    b=("B","units.harmonize",["detail"],{})
    def target(u):
        return replace(c,parameters={**c.parameters,"target_unit":u},model_constraints={**c.model_constraints,"output_unit":u})
    a=run(c,graph(A)).data.dataset
    z=run(target("degC"),graph(A,b)).data.dataset
    changed=run(change_one(target("degC"),d),graph(A,b)).data.dataset
    np.testing.assert_allclose(z[VAR],a[VAR]-273.15,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(z.time,t)
    delta=float(abs(changed[VAR]-z[VAR]).max());assert delta>.5
    assert scope(target("Pa"),A,b)["category"] in {"input_contract","semantic_mismatch","execution_failure"}
    netcdf(z,VAR)
    log(case=55,A_only_degC=delta,NC=True)


def _qp_inputs():
    c,d,t=detail_setup()
    base=qcontext(d,VAR)
    coords={"lat":list(base.target_lat),"lon":list(base.target_lon)}
    g=xr.Dataset(coords=coords,
        attrs=dict(crs="EPSG:4326",source_id="separate approved bounded nested refinement plan"))
    for axis in coords:
        e=grid_edges(d,axis)
        f=np.ravel(np.column_stack([e[:-1],(e[:-1]+e[1:])*.5]))
        f=np.r_[f,e[-1]]
        name=axis+"_bounds"
        g[name]=((axis,"bounds"),np.column_stack([f[:-1],f[1:]]))
        g[axis].attrs["bounds"]=name
    q=replace(c,target_lat=base.target_lat,target_lon=base.target_lon,observations=base.observations,
              parameters={**c.parameters,**base.parameters,"beta":4.,"target_grid":g})
    return c,d,t,q,g


def test_095_detail_retained_at_native_grid_then_actual_area_weighted_qp():
    c,d,t,q,g=_qp_inputs()
    b=("B","downscale.qp",["detail"],{})
    a=run(c,graph(A)).data.dataset
    z=run(q,graph(A,b)).data.dataset
    assert z[VAR].shape==(6,12,12) and z.attrs["coarse_consistency_operator"]=="verified_spherical_cell_area"
    weights=np.diff(np.sin(np.deg2rad(grid_edges(g,"lat")))).reshape(6,2)
    weights/=weights.sum(1,keepdims=True)
    yy=z[VAR].values.reshape(6,6,2,6,2)
    native=np.einsum("ij,tijkl->tik",weights,yy)*.5
    err=float(abs(native-a[VAR].values).max())
    arithmetic_error=float(abs(yy.mean((2,4))-a[VAR].values).max())
    assert err<1e-6 and arithmetic_error>1e-5
    np.testing.assert_array_equal(z.time,t)
    for axis in ("lat","lon"):
        np.testing.assert_array_equal(z[axis+"_bounds"],g[axis+"_bounds"])
    alt=run(change_one(q,d),graph(A,b)).data.dataset
    y=q.observations.copy();y["value"]+=.9
    alt_obs=run(replace(q,observations=y),graph(A,b)).data.dataset
    da=float(abs(alt[VAR]-z[VAR]).max());db=float(abs(alt_obs[VAR]-z[VAR]).max())
    assert da>.3 and db>.05
    netcdf(z,VAR)
    log(case=95,A_only_K=da,B_only_K=db,area_error_K=err,arithmetic_error_K=arithmetic_error,NC=True)


@pytest.mark.parametrize("fault",["unbounded","unpartitioned","held","reused","wrong_time"])
def test_095_disallows_unbounded_nonpartition_or_unverified_original_stations(fault):
    _,d,_,q,g=_qp_inputs()
    y=q.observations.copy()
    if fault=="unbounded":
        g=g.drop_vars("lat_bounds")
    elif fault=="unpartitioned":
        g=g.copy(deep=True);g["lat_bounds"].values[5,1]+=.008;g["lat_bounds"].values[6,0]+=.008
    elif fault=="held":
        y.attrs["split"]="holdout"
    elif fault=="reused":
        y.attrs["source_id"]=d.attrs["source_id"].upper()
    elif fault=="wrong_time":
        y.loc[y.index[0],"time"]="2026-01-01T00:00:00Z"
    q=replace(q,observations=y,parameters={**q.parameters,"target_grid":g})
    assert scope(q,A,("B","downscale.qp",["detail"],{}))["category"]=="input_contract"
