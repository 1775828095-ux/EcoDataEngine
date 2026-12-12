"""Only genuine prior daily Kelvin pairs reach the real spatial median."""
from dataclasses import replace
import json
import numpy as np
import pytest
from scipy.ndimage import median_filter
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch041_daily_scaling_median import scenario,VAR
from test_batch027_affine_and_eqm_physical_routes import pair

EQM='bias.xsdba_eqm';QDM='bias.xsdba_qdm'
B=('B','spatial.median_filter',['A'],{})

def prep(c,h,o):
    h.attrs['split']=o.attrs['split']='train'
    return replace(c,parameters=dict(c.parameters,prior_resources=dict(training_reference=o,historical_simulation=h)))

@pytest.mark.parametrize('n,method',[(14,EQM),(48,QDM)])
def test_same_actual_earlier_genuine_daily_means_then_spatial_only_median(n,method):
    app,h,o,c=scenario();c=prep(c,h,o)
    A=('A',method,['source:0'],dict(nquantiles=10))
    front=run(c,graph(A)).data.dataset
    y=run(c,graph(A,B)).data.dataset
    np.testing.assert_allclose(y[VAR],median_filter(front[VAR].values,size=(1,3,3),mode='reflect'),atol=1.e-10,rtol=0)
    assert y.attrs['bias_adjustment_applied']==method
    np.testing.assert_array_equal(y.time_bounds,app.time_bounds)
    q=app.copy(deep=True);q[VAR].values[4,2:5,2:5]+=.69
    shifted=run(replace(c,sources=(EcoDataBundle(q),)),graph(A,B)).data.dataset
    dd=(shifted[VAR]-y[VAR]).values;delta=float(dd[4,3,3]);assert abs(delta)>.2
    if method==EQM:assert not np.any(abs(dd[np.arange(8)!=4])>1.e-9)
    netcdf(y,VAR)
    print(json.dumps(dict(case=n,verdict='N',same_actual_72_earlier_daily_model_measurement_pairs=True,real_later_daily_count=len(y.time),
         only_A_moves_B_sampled_daily_spatial_median_K=delta,NC=True)))

@pytest.mark.parametrize('method',[EQM,QDM])
@pytest.mark.parametrize('fault,why',[('interval','midnight-to-midnight|time bounds overlap'),('held','exclusively split=train|Protected'),
    ('different_native','actual fitted earlier'),('not_actual_pair','matched original earlier|distinctly identified earlier'),('different_grid','actual fitted earlier')])
def test_not_an_opaque_state_or_shifted_interval_and_no_held_fit(method,fault,why):
    a,h,o,c=scenario();c=prep(c,h,o);A=('A',method,['source:0'],dict(nquantiles=10))
    if fault=='interval':o.time_bounds.values[4]+=np.timedelta64(1,'h')
    if fault=='held':o.attrs.update(split='holdout')
    if fault=='different_native':c.parameters['training_reference']=c.parameters['training_reference'].copy(data=o[VAR].values+.4)
    if fault=='not_actual_pair':c.parameters.pop('prior_resources')
    if fault=='different_grid':c.parameters['prior_resources']['training_reference']=o.assign_coords(lon=o.lon+.004)
    with pytest.raises(ValueError,match=why):
        run(c,graph(A,B))
