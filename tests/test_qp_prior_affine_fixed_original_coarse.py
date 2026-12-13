"""Explicit fixed-anchor restoration uses genuine QP, fitted history, and native boundaries."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import sparse

from ecodata.core.schemas import EcoDataBundle
from ecodata.algorithms.raster_reconstruction_task import grid_edges,overlap_weights
from ecodata.optimization.operators import aggregation_operator
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch033_qp_and_ratio_spatial import qp_case,measured_at_fine
from test_qp_explicit_station_time_bounds import V,QP,U,Y,X

A=("A",QP,["source:0"],{})
B=("B","bias.prior_series_affine",["A"],{})
C=("C","raster_task.coarse_consistency",["B"],{"preserve_original_qp_anchor":True})
ALAT=np.array([30.,30.2,30.4,30.6,30.8]);ALON=np.array([110.,110.2,110.4,110.6,110.8])

def declared(ds,lat,lon):
    out=ds.copy(deep=True)
    for k,edges in (('lat',lat),('lon',lon)):
        out[k+'_true_bounds']=((k,'two'),np.column_stack((edges[:-1],edges[1:])))
        out[k].attrs['bounds']=k+'_true_bounds'
    return out

def prepared(start,n):
    ctx=qp_case(start,n)
    raw=declared(ctx.sources[0].dataset,ALAT[::2],ALON[::2])
    raw.attrs.update(source_role='measured',source_id='original-trusted-PM25-area-device',split='train')
    grid=declared(xr.Dataset(coords=dict(lat=Y,lon=X),
       attrs=dict(crs='EPSG:4326',source_id='declared-fine-native-grid-pm25-geometry')),ALAT,ALON)
    obs=ctx.observations.copy(deep=True);obs.attrs.update(source_id='independently-measured-ground-PM25-point-sensors')
    return replace(ctx,sources=(EcoDataBundle(raw),),observations=obs,
                   parameters=dict(coarse_reference=raw.copy(deep=True),target_grid=grid))

def fit(ctx,history,meas):
    assert history.attrs['source_id']==ctx.sources[0].dataset.attrs['source_id']!=meas.attrs['source_id']
    assert meas.attrs['source_role']=='measured'
    assert history.time.values[-1]<ctx.sources[0].dataset.time.values[0]
    np.testing.assert_array_equal(history.time_bounds,meas.time_bounds)
    slope,offset=np.polyfit(history[V].values.ravel(),meas[V].values.ravel(),1)
    state=xr.Dataset(dict(affine_slope=xr.DataArray(slope),affine_intercept=xr.DataArray(offset)),
        attrs=dict(calibration_source_id=history.attrs['source_id'],unit=U,training_end=str(history.time.values[-1])))
    return replace(ctx,parameters=dict(ctx.parameters,fitted_state=state)),float(slope)

def inputs():
    early_ctx=prepared('2022-06-01',48)
    history=run(early_ctx,graph(A)).data.dataset
    measured=measured_at_fine(history)
    return prepared('2025-06-01',16),history,measured

def operator(fine,coarse):
    return sparse.kron(overlap_weights(grid_edges(fine,'lat'),grid_edges(coarse,'lat'),latitude=True),
                       overlap_weights(grid_edges(fine,'lon'),grid_edges(coarse,'lon')),format='csr')

def means(d,c):
    H=operator(d,c)
    return (H@d[V].values.reshape(len(d.time),-1).T).T

def absolute(d,c):
    return float(np.max(np.abs(means(d,c)-c[V].values.reshape(len(c.time),-1))))

def test_actual_prior_A_then_B_and_fixed_original_coarse_projection_preserves_independent_effects_and_netcdf():
    orig,h,o=inputs()
    c,s=fit(orig,h,o)
    ref=c.parameters['coarse_reference']
    a=run(c,graph(A)).data.dataset
    b=run(c,graph(A,B)).data.dataset
    g=graph(A,B,C)
    response=run(c,g);out=response.data.dataset
    mr=backend_report(response,C[1])
    assert mr['original_qp_anchor_preserved'] and mr['actual_spherical_overlap'] and not mr['fine_measurement_created']
    assert mr['verified_native_interval_solves']==16 and mr['coarse_max_abs_error_after_publication']<1.e-8
    assert out[V].attrs['spatial_semantics']=='cell_mean' and out[V].attrs['source_role']=='model_estimate'
    true_geometry=c.parameters['target_grid']
    # Absolute comparison with B using the separately declared fine support.
    H=operator(true_geometry,ref);y=ref[V].values.reshape(16,-1)
    b_flat=b[V].values.reshape(16,-1)
    assert np.max(np.abs((H@b_flat.T).T-y))>1.
    def projected(v):
        v=v.reshape(16,-1)
        gain=H.T.toarray() @ np.linalg.inv((H@H.T).toarray())
        candidate=v+(gain@(y-(H@v.T).T).T).T
        assert np.min(candidate)>.1  # Nonnegativity is inactive in this particular positive control.
        return candidate.reshape(out[V].shape)
    np.testing.assert_allclose(out[V],projected(b[V].values),atol=1.e-8,rtol=0)
    diff_from_a=float(abs(out[V].values-projected(a[V].values)).max())
    assert diff_from_a>.01
    station=c.observations.copy(deep=True);station.loc[13,'value']+=.91
    changed_A=run(replace(c,observations=station),g).data.dataset
    once=float(abs(changed_A[V]-out[V]).max())
    assert once>.7 and absolute(changed_A,ref)<1.e-8
    alt=o.copy(deep=True);alt[V].values+=.015*np.arange(len(alt.time))[:,None,None]
    cc,next_s=fit(orig,h,alt)
    assert abs(next_s-s)>.1
    changed_B=run(cc,g).data.dataset
    twice=float(abs(changed_B[V]-out[V]).max())
    assert twice>.05 and absolute(changed_B,ref)<1.e-8
    np.testing.assert_array_equal(out.time_bounds,ref.time_bounds)
    for k in ('lat','lon'):
        np.testing.assert_array_equal(out[k+'_true_bounds'],true_geometry[k+'_true_bounds'])
    (_,blob),_=artifact(out,'actual-fixed-original-coarse-prior-affine.nc',V)
    with xr.open_dataset(BytesIO(blob)) as r:
        np.testing.assert_array_equal(r[V],out[V])
        np.testing.assert_array_equal(r.time_bounds,ref.time_bounds)
        residual=absolute(r,ref)
        assert residual<1e-8
    weights=overlap_weights([0.,30.,60.],[0.,60.],latitude=True).toarray()[0]
    assert abs(float(weights@[0.,2.])-1)>.15
    print(json.dumps(dict(executed=['downscale.qp','bias.prior_series_affine',C[1]],native_independent_earlier_fit_pairs=len(h.time),
        actual_3h_application_intervals=len(out.time),B_bare_breaks_actual_area=float(np.max(abs((H@b_flat.T).T-y))),
        independent_same_current_A_station_changes_final_PM25=once,independent_earlier_B_changes_final_PM25=twice,
        B_preserved_effect_at_same_true_area_vs_A_without_B=diff_from_a,physical_coarse_anchoring_NC_max_error=residual,
        lat_spherical_vs_arithmetic_counterexample=[float(weights@[0.,2.]),1.0],fine_fields_are_measured=False,
        output_units=out[V].attrs['units'],NetCDF=True)))

@pytest.mark.parametrize('fault,pattern',[
    ('different','same verified measured raster'),
    ('held','Locked scoring'),
    ('wrong_utc','actual UTC|actual interval'),
    ('fine_missing','explicit true fine and coarse CF'),
    ('anchor_missing','explicit true fine and coarse CF'),
    ('wrong_extent','original verified coarse/fine footprints'),
    ('not_independent_station','separately identified'),
    ('wrong_operator','does not match actual coarse and target cell bounds'),
    ('role','same verified measured raster'),
    ('no_A','requires direct original QP'),
])
def test_declared_anchor_for_cannot_be_relabelled_or_replaced(fault,pattern):
    base,h,o=inputs();c,_=fit(base,h,o)
    p=dict(c.parameters);coarse=p['coarse_reference'].copy(deep=True);target=p['target_grid'].copy(deep=True)
    p.update(coarse_reference=coarse,target_grid=target)
    if fault=='different':coarse[V].values[1,0,1]+=.04
    if fault=='held':coarse.attrs['split']='holdout'
    if fault=='wrong_utc':
        p['coarse_reference']=coarse.copy(deep=True).assign_coords(time=coarse.time.values+np.timedelta64(5,'m'))
        p['coarse_reference'].time.attrs.update(coarse.time.attrs)
        p['coarse_reference'].time_bounds.values[:]+=np.timedelta64(5,'m')
    if fault=='fine_missing':p['target_grid']=target.drop_vars('lat_true_bounds')
    if fault=='anchor_missing':
        coarse=coarse.drop_vars('lat_true_bounds');p['coarse_reference']=coarse
        c=replace(c,sources=(EcoDataBundle(c.sources[0].dataset.drop_vars('lat_true_bounds')),))
    if fault=='wrong_extent':target.lat_true_bounds.values[-1,1] -= .05
    if fault=='not_independent_station':
        q=c.observations.copy(deep=True);q.attrs['source_id']=coarse.attrs['source_id'];c=replace(c,observations=q)
    if fault=='wrong_operator':p['degradation_operator']=aggregation_operator((2,2),2)
    if fault=='role':coarse.attrs['source_role']='model_estimate'
    if fault=='no_A':
        d=run(c,graph(A,B)).data.dataset
        c=replace(c,sources=(EcoDataBundle(d),))
        route=graph((*C[:2],['source:0'],C[3]))
    else:
        route=graph(A,B,C)
    with pytest.raises(ValueError,match=pattern):
        run(replace(c,parameters=p),route)

def test_actual_zero_anchor_is_feasible_but_negative_anchor_never_is():
    base,h,o=inputs()
    co=base.sources[0].dataset.copy(deep=True)
    co[V].values[0,0,0]=0
    bz=replace(base,sources=(EcoDataBundle(co),),parameters=dict(base.parameters,coarse_reference=co))
    c,_=fit(bz,h,o)
    g=graph(A,B,C)
    z=run(c,g).data.dataset
    assert abs(z[V].values[0,:2,:2]).max()<1.e-7 and absolute(z,co)<1.e-7
    bad=co.copy(deep=True);bad[V].values[0,0,0]=-.1
    nc=replace(c,sources=(EcoDataBundle(bad),),parameters=dict(c.parameters,coarse_reference=bad))
    with pytest.raises(ValueError,match='nonnegative|非负'):
        run(nc,g)

@pytest.mark.parametrize('protected',['root','station'])
def test_protected_original_fields_and_stations_rejected_before_qp(protected,monkeypatch):
    original,h,o=inputs();c,_=fit(original,h,o)
    if protected=='root':
        d=c.sources[0].dataset.assign_attrs(split='holdout')
        c=replace(c,sources=(EcoDataBundle(d),))
    else:
        station=c.observations.copy(deep=True)
        station.loc[0,'split']='holdout'
        c=replace(c,observations=station)
    from ecodata.algorithms.plugins import QPPlugin
    def must_not_run(self,context):
        raise AssertionError('protected values reached QP')
    monkeypatch.setattr(QPPlugin,'run',must_not_run)
    with pytest.raises(ValueError,match='Locked scoring|never holdout'):
        run(c,graph(A,B,C))
