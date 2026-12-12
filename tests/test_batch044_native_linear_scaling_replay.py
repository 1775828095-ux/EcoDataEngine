"""Scale an actual previously linearly repaired UTC temperature series only after exact earlier replay."""
import json
from dataclasses import replace
import numpy as np
import pytest
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import run,graph,netcdf
import test_batch029_grid_gap_qdm as peer
from test_batch029_grid_gap_qdm import specimen,context,opts,VAR

SC='bias.xsdba_scaling'
A=('A',peer.A,['source:0'],opts)
B=('B',SC,['A'],dict(nquantiles=10,replay_training_prefix=True))

def test_actual_015_native_same_linear_repair_used_before_independent_scaling():
    d,h,o,_=specimen()
    c=context(d,dict(prior_resources=dict(historical_simulation=h,training_reference=o)))
    past=run(context(h),graph(A)).data.dataset
    parent=run(context(d),graph(A)).data.dataset
    res=run(c,graph(A,B)); y=res.data.dataset
    estimate=parent[VAR]+(o[VAR]-past[VAR]).mean('time')
    np.testing.assert_allclose(y[VAR],estimate,rtol=0,atol=1.e-9)
    proof=res.report['resource_preparation']['prior_graph_replay']
    assert proof['bounded_grid_gap_scaling']['earlier_recovered_cells']==6
    assert proof['bounded_grid_gap_scaling']['application_recovered_cells']==6
    assert proof['observed_source_id']!=proof['historical_source_id'] and not proof['used_application_values_for_fitting']
    step=d.copy(deep=True);step[VAR].values[5,1:4,1:4]+=.78
    shifted=run(replace(c,sources=(EcoDataBundle(step),)),graph(A,B)).data.dataset
    delta=(shifted[VAR]-y[VAR]).values
    assert delta[5,2,2]==pytest.approx(.78)
    np.testing.assert_array_equal(y.grid_gap_recovered,np.isnan(d[VAR]))
    np.testing.assert_array_equal(y.time_bounds,d.time_bounds)
    netcdf(y,VAR)
    print(json.dumps(dict(case=15,verdict='N',independent_actual_prior_days=len(past.time),later_actual_days=len(y.time),
        historical_actual_repairs=6,later_actual_repairs=6,only_A_neighbors_of_earlier_gap_into_B_K=delta[5,2,2],NetCDF=True)))

def test_ordinary_015_scanner_matches_native_pairs_and_separates_locked_verification(tmp_path,monkeypatch):
    monkeypatch.setattr(peer,'B',SC)
    peer.test_029_059_scanner_automatically_replays_earlier_gap_and_scores_independent_locked_days(tmp_path,'bounded_grid_gap_scaling')

@pytest.mark.parametrize('bad,reason',[('edge','Interior-only|isolated'),('held','Protected|train'),
    ('raw','same-prefix earlier bounded repair'),('shift','coordinates differ|spatial')])
def test_reject_wrong_earlier_source_before_fit(bad,reason):
    d,h,o,_=specimen()
    params=dict(prior_resources=dict(historical_simulation=h,training_reference=o))
    b=B
    if bad=='edge':h[VAR].values[6,0,0]=np.nan
    if bad=='held':o.attrs['split']='holdout'
    if bad=='shift':params['prior_resources']['training_reference']=o.assign_coords(lon=o.lon+.02)
    if bad=='raw':
        b=('B',SC,['A'],{})
        params=dict(calibration_source_id=d.attrs['source_id'],historical_simulation=h[VAR].assign_attrs(split='train'),
            training_reference=o[VAR].assign_attrs(split='train'))
    with pytest.raises(ValueError,match=reason):
        run(context(d,params),graph(A,b))
