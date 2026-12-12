"""Actual cubic gap interpolation must be replayed on earlier rain grid centres before DQM."""
from dataclasses import replace
import json
import numpy as np
import pytest
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch029_grid_gap_qdm import specimen as temperature_specimen,context as base_context,opts,VAR

A=('A','reconstruction.grid_gap_cubic',['source:0'],opts)
DQM='bias.xsdba_dqm'
B=('B',DQM,['A'],dict(nquantiles=10,replay_training_prefix=True))

def specimen():
    inputs=temperature_specimen()
    for i,ds in enumerate(inputs):
        q=np.arange(len(ds.time))[:,None,None]; y,x=np.indices(ds[VAR].shape[-2:])
        missing=np.isnan(ds[VAR]); vals=8.2+.029*q+.33*y+.24*x+.51*np.sin(q*.17)
        if i>=2:vals=9.1+.033*q+.41*y+.15*x+.52*np.cos(q*.19+x*.13)
        ds[VAR].values[:]=np.where(missing,np.nan,vals)
        ds[VAR].attrs.update(units='mm/day',physical_variable='precipitation_amount',temporal_semantics='accumulation',
                             standard_name='precipitation_amount',physical_definition='liquid-equivalent depth over one physically bounded UTC day')
    return inputs

def context(ds,params=None):
    return replace(base_context(ds,params),model_constraints=dict(unit='mm/day'))

def test_084_true_cubic_same_native_earlier_repair_and_independent_dqm():
    app,old,obs,_=specimen()
    # Add physical curvature to the original donor sample so the real cubic
    # kernel matters; the six actual missing cells remain missing before A.
    y,x=np.indices(app[VAR].shape[-2:])
    for src in (app,old):
        src[VAR].values[:]+=.054*(y-2)**2+.029*(x-2)**2
    c=context(app,dict(prior_resources=dict(historical_simulation=old,training_reference=obs)))
    parent=run(context(app),graph(A)).data.dataset
    historical=run(context(old),graph(A)).data.dataset
    first=run(c,graph(A,B)); ds=first.data.dataset
    proof=first.report['resource_preparation']['prior_graph_replay']
    assert proof['operations']==[A[1]] and proof['observed_source_id']!=proof['historical_source_id']
    assert proof['bounded_grid_gap_cubic_dqm']['earlier_recovered_cells']==6==proof['bounded_grid_gap_cubic_dqm']['application_recovered_cells']
    assert np.isfinite(ds[VAR]).all() and ds.attrs['bias_adjustment_applied']==DQM
    algo=run(context(app),graph(('linear','reconstruction.grid_gap_linear',['source:0'],opts))).data.dataset
    assert abs((algo[VAR]-parent[VAR]).values[5,2,2])>.01
    source_mask=np.isnan(app[VAR]);np.testing.assert_array_equal(ds.grid_gap_recovered,source_mask)
    np.testing.assert_array_equal(ds.time_bounds,app.time_bounds)
    direct=dict(historical_simulation=historical[VAR].assign_attrs(split='train'),
                training_reference=obs[VAR].assign_attrs(split='train'),calibration_source_id=app.attrs['source_id'])
    oracle=run(context(parent,direct),graph(('DQM',DQM,['source:0'],dict(nquantiles=10)))).data.dataset
    np.testing.assert_allclose(ds[VAR],oracle[VAR],rtol=0,atol=1.e-10)
    a=app.copy(deep=True);a[VAR].values[5,1:4,1:4]+=.76
    alt=run(replace(c,sources=(EcoDataBundle(a),)),graph(A,B)).data.dataset
    delta=float((alt[VAR]-ds[VAR]).values[5,2,2]); assert abs(delta)>.2
    netcdf(ds,VAR)
    with pytest.raises(ValueError,match='same-prefix earlier bounded repair'):
        run(context(app,direct),graph(A,('B',DQM,['A'],dict(nquantiles=10))))
    print(json.dumps(dict(case=84,verdict='N',actual_independent_earlier_days=len(old.time),actual_later_days=len(app.time),
                          A_only_donor_moves_actual_B_repaired_cell_mm=delta,netcdf=True)))

@pytest.mark.parametrize('mode,reason', [('edge','isolated|Interior-only|boundary'),('holdout','Protected|train'),('weak','same matching|variation|varying')])
def test_084_cubic_dqm_refuses_wrong_gap_or_nonindependent_fit(mode,reason):
    app,h,o,_=specimen()
    if mode=='edge':h[VAR].values[7,0,0]=np.nan
    if mode=='holdout':o.attrs['split']='holdout'
    if mode=='weak':o[VAR].values[:]=286.
    with pytest.raises(ValueError,match=reason):
        run(context(app,dict(prior_resources=dict(historical_simulation=h,training_reference=o))),graph(A,B))

def test_084_ordinary_desktop_automatically_replays_cubic_and_keeps_lock_isolated(tmp_path,monkeypatch):
    import test_batch029_grid_gap_qdm as shared

    # Same scanner proof with independently generated rain depths and
    # the inherited fixture's official unit made physically consistent.
    monkeypatch.setattr(shared,'specimen',specimen)
    monkeypatch.setattr(shared,'context',context)
    native_protocol=__import__('ecodata.desktop.recommendations',fromlist=['make_field_workflow_protocol'])
    original=native_protocol.make_field_workflow_protocol
    def require_rain_unit(inventory,fields,conditions,approved):
        return original(inventory,fields,dict(conditions,target_unit='mm/day'),approved)
    monkeypatch.setattr(native_protocol,'make_field_workflow_protocol',require_rain_unit)
    monkeypatch.setattr(shared,'A',A[1])
    monkeypatch.setattr(shared,'B',DQM)
    shared.test_029_059_scanner_automatically_replays_earlier_gap_and_scores_independent_locked_days(
        tmp_path,'bounded_grid_gap_cubic_dqm')
