"""045-validated bounded recovery extended only to actual DQM on the same prior."""
from dataclasses import replace
import json
import numpy as np
import pytest
from scipy.spatial import cKDTree
from pyproj import Transformer

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
import test_batch029_grid_gap_qdm as peer
from test_batch029_grid_gap_qdm import specimen,context,opts,VAR

A=('A','reconstruction.grid_gap_nearest',['source:0'],opts)
DQM='bias.xsdba_dqm'
B=('B',DQM,['A'],dict(nquantiles=10,replay_training_prefix=True))
PROOF='bounded_grid_gap_nearest_dqm'

def expected_nearest(raw,y,x):
    xi,yi=np.meshgrid(raw.lon,raw.lat)
    px,py=Transformer.from_crs('EPSG:4326','EPSG:32649',always_xy=True).transform(xi,yi)
    coord=np.column_stack((px.ravel(),py.ravel()))
    source=raw[VAR].values[y].ravel()
    good=np.isfinite(source)
    return source[good][cKDTree(coord[good]).query(coord[x])[1]]

def test_055_fits_only_actual_same_bounded_nearest_earlier_native_fields():
    app,h,o,_=specimen()
    earlier=run(context(h),graph(A)).data.dataset
    current=run(context(app),graph(A)).data.dataset
    c=context(app,dict(prior_resources=dict(historical_simulation=h,training_reference=o)))
    out=run(c,graph(A,B));d=out.data.dataset
    stats=out.report['resource_preparation']['prior_graph_replay']
    assert stats['operations']==[A[1]] and stats[PROOF]['earlier_recovered_cells']==stats[PROOF]['application_recovered_cells']==6
    assert stats['historical_source_id']!=stats['observed_source_id'] and not stats['used_application_values_for_fitting']
    np.testing.assert_allclose(current[VAR].values[5,2,2],expected_nearest(app,5,2*app.sizes['lon']+2),atol=1.e-10)
    p=dict(calibration_source_id=app.attrs['source_id'],historical_simulation=earlier[VAR].assign_attrs(split='train'),
           training_reference=o[VAR].assign_attrs(split='train'))
    ref=run(context(current,p),graph(('B',DQM,['source:0'],{'nquantiles':10}))).data.dataset
    np.testing.assert_allclose(d[VAR],ref[VAR],atol=1.e-9,rtol=0)
    changed=app.copy(deep=True);changed[VAR].values[5,1:4,1:4]+=.77
    y=run(replace(c,sources=(EcoDataBundle(changed),)),graph(A,B)).data.dataset
    delta=float((y[VAR]-d[VAR]).values[5,2,2]);assert abs(delta)>.2
    np.testing.assert_array_equal(d.grid_gap_recovered,np.isnan(app[VAR]))
    np.testing.assert_array_equal(d.time_bounds,app.time_bounds)
    netcdf(d,VAR)
    print(json.dumps(dict(case=55,verdict='N',native_past_days=len(h.time),later_days=len(d.time),six_bounded_actual_holes_each=True,
        only_A_donor_moves_actual_DQM_at_recovered_centre_K=delta,NC=True)))

def test_055_ordinary_automatically_pairs_earlier_same_method_and_scores_locked(tmp_path,monkeypatch):
    monkeypatch.setattr(peer,'A',A[1]);monkeypatch.setattr(peer,'B',DQM)
    peer.test_029_059_scanner_automatically_replays_earlier_gap_and_scores_independent_locked_days(tmp_path,PROOF)

@pytest.mark.parametrize('fault,reason',[('edge','isolated'),('held','Protected|split=train'),('bad_grid','coordinates differ|spatial'),
    ('prebound','actual same-prefix earlier'),('no_bounds','time bounds|interval'),('wrong_method','reviewed explicit bounded')])
def test_055_reject_nearest_DQM_mismatch_or_prebound(fault,reason):
    app,h,o,_=specimen()
    a,b=A,B
    p=dict(prior_resources=dict(historical_simulation=h,training_reference=o))
    if fault=='edge':h[VAR].values[6,0,0]=np.nan
    if fault=='held':o.attrs['split']='holdout'
    if fault=='bad_grid':p['prior_resources']['training_reference']=o.assign_coords(lon=o.lon+.01)
    if fault=='prebound':
        b=(*B[:3],dict(nquantiles=10))
        p=dict(calibration_source_id=app.attrs['source_id'],historical_simulation=h[VAR].assign_attrs(split='train'),
               training_reference=o[VAR].assign_attrs(split='train'))
    if fault=='no_bounds':
        h=h.drop_vars('time_bounds');h.time.attrs.pop('bounds',None)
        p['prior_resources']['historical_simulation']=h
    if fault=='wrong_method':a=(*A[:3],dict(grid_gap_recovery=True))
    with pytest.raises(ValueError,match=reason):
        run(context(app,p),graph(a,b))
