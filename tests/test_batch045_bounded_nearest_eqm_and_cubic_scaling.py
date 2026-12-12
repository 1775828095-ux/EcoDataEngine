"""Replay actual bounded nearest temperature and cubic rain before their exact B."""
from dataclasses import replace
import json
import numpy as np
import pytest

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
import test_batch029_grid_gap_qdm as temperature
import test_batch043_cubic_qdm_actual_history as rain

VAR=temperature.VAR
NEAR='reconstruction.grid_gap_nearest'
CUBIC='reconstruction.grid_gap_cubic'
EQM='bias.xsdba_eqm'
SC='bias.xsdba_scaling'
NEAR_PROOF='bounded_grid_gap_nearest_eqm'
CUBIC_PROOF='bounded_grid_gap_cubic_scaling'

def routes(wet):
    a=CUBIC if wet else NEAR
    b=SC if wet else EQM
    return (("repair",a,["source:0"],temperature.opts),("calib",b,["repair"],dict(nquantiles=10,replay_training_prefix=True)))

@pytest.mark.parametrize('wet',[False,True])
def test_same_kernel_actual_numeric_retained_donors_before_fresh_bias(wet):
    source=rain if wet else temperature
    c=source.context
    app,h,o,_=source.specimen()
    a,b=routes(wet)
    historical=run(c(h),graph(a)).data.dataset
    later=run(c(app),graph(a)).data.dataset
    p=dict(prior_resources=dict(historical_simulation=h,training_reference=o))
    res=run(c(app,p),graph(a,b));out=res.data.dataset
    report=res.report['resource_preparation']['prior_graph_replay']
    key=CUBIC_PROOF if wet else NEAR_PROOF
    assert report['operations']==[a[1]] and report[key]['earlier_recovered_cells']==report[key]['application_recovered_cells']==6
    assert not report['used_application_values_for_fitting'] and report['historical_source_id']!=report['observed_source_id']
    raw=dict(calibration_source_id=app.attrs['source_id'],historical_simulation=historical[VAR].assign_attrs(split='train'),
        training_reference=o[VAR].assign_attrs(split='train'))
    direct=run(c(later,raw),graph(('calib',b[1],['source:0'],dict(nquantiles=10)))).data.dataset
    np.testing.assert_allclose(out[VAR],direct[VAR],atol=1.e-9,rtol=0)
    changed=app.copy(deep=True);changed[VAR].values[5,1:4,1:4]+=.77
    newer=run(c(changed,p),graph(a,b)).data.dataset
    delta=float((newer[VAR]-out[VAR]).values[5,2,2]);assert delta>.19
    np.testing.assert_array_equal(out.grid_gap_recovered,np.isnan(app[VAR]))
    np.testing.assert_array_equal(out.time_bounds,app.time_bounds)
    netcdf(out,VAR)
    with pytest.raises(ValueError,match='same-prefix earlier bounded repair'):
        run(c(app,raw),graph(a,(*b[:3],dict(nquantiles=10))))
    print(json.dumps(dict(case=31 if wet else 11,verdict='N',past_native_same_kernel_days=len(h.time),actual_later_days=len(app.time),
        true_earlier_and_later_holes=6,A_donor_only_moves_actual_B_at_original_gap=delta,unit=out[VAR].attrs['units'],NC=True)))

@pytest.mark.parametrize('wet',[False,True])
def test_scanner_verified_exact_replay_and_locked_independent_numeric_reference(wet,tmp_path,monkeypatch):
    a,b=routes(wet)
    monkeypatch.setattr(temperature,'A',a[1])
    monkeypatch.setattr(temperature,'B',b[1])
    if wet:
        monkeypatch.setattr(temperature,'specimen',rain.specimen)
        monkeypatch.setattr(temperature,'context',rain.context)
        from ecodata.desktop import recommendations
        original=recommendations.make_field_workflow_protocol
        def active(inventory,fields,conditions,approved):
            return original(inventory,fields,dict(conditions,target_unit='mm/day'),approved)
        monkeypatch.setattr(recommendations,'make_field_workflow_protocol',active)
    temperature.test_029_059_scanner_automatically_replays_earlier_gap_and_scores_independent_locked_days(
        tmp_path,CUBIC_PROOF if wet else NEAR_PROOF)

@pytest.mark.parametrize('fault,reason',[('edge','isolated'),('held','Protected|train'),('shift','coordinates differ|spatial'),
    ('prebound','same-prefix earlier bounded repair'),('not_bounded','explicit bounded repair')])
def test_nearest_eqm_checks_prior_provenance_and_does_not_widen_to_other_repairs(fault,reason):
    app,h,o,_=temperature.specimen()
    a,b=routes(False)
    data=dict(prior_resources=dict(historical_simulation=h,training_reference=o))
    if fault=='edge':h[VAR].values[3,0,0]=np.nan
    if fault=='held':o.attrs['split']='holdout'
    if fault=='shift':data['prior_resources']['training_reference']=o.assign_coords(lon=o.lon+.02)
    if fault=='prebound':
        b=(*b[:3],dict(nquantiles=10))
        data=dict(calibration_source_id=app.attrs['source_id'],historical_simulation=h[VAR].assign_attrs(split='train'),
                  training_reference=o[VAR].assign_attrs(split='train'))
    if fault=='not_bounded':a=(*a[:3],dict(grid_gap_recovery=True))
    with pytest.raises(ValueError,match=reason):
        run(temperature.context(app,data),graph(a,b))
