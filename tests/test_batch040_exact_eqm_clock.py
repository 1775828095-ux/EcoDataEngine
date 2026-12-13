"""Only actual native UTC interpolation is admissible for retained EQM calibration."""
from dataclasses import replace
import json
import numpy as np
import pytest
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch027_affine_and_eqm_physical_routes import VAR,physical_grid
from test_batch031_qdm_exact_raster_clock import LINEAR,with_targets,bound_two,midpoints,independently_measured_halfhour

E='bias.xsdba_eqm'
A=('A',LINEAR,['source:0'],{})
B=('B',E,['A'],{'nquantiles':10})

def test_054_actual_replayed_earlier_native_time_vs_independent_measurements_at_real_halfhours():
    app=physical_grid('2025-07-01',38,instantaneous=True)
    model=physical_grid('2022-06-01',96,instantaneous=True)
    observed=independently_measured_halfhour(model)
    past=run(with_targets(model,midpoints(model)),graph(A)).data.dataset
    past.time.attrs.update(timezone="UTC")  # preserve original UTC clock proven by exact native endpoints
    np.testing.assert_allclose(past[VAR],.5*(model[VAR].values[:-1]+model[VAR].values[1:]),rtol=0,atol=1.e-10)
    c=with_targets(app,midpoints(app))
    c=replace(c,parameters=dict(c.parameters,**bound_two(app,past,observed)))
    parent=run(c,graph(A)).data.dataset
    y=run(c,graph(A,B)).data.dataset
    a_only=app.copy(deep=True);a_only[VAR].values[7,2,2]+=.72
    revised=run(replace(c,sources=(EcoDataBundle(a_only),)),graph(A,B)).data.dataset
    d=(revised[VAR]-y[VAR]).values
    assert np.argwhere(abs(d)>1.e-9).tolist()==[[6,2,2],[7,2,2]]
    assert np.min(abs(d[6:8,2,2]))>.1 and y.attrs['bias_adjustment_applied']==E
    np.testing.assert_array_equal(y.time,midpoints(app))
    np.testing.assert_allclose(parent[VAR],.5*(app[VAR].values[:-1]+app[VAR].values[1:]),rtol=0,atol=1.e-10)
    assert 'time_bounds' not in y and y[VAR].attrs['temporal_semantics']=='instantaneous'
    netcdf(y,VAR)
    print(json.dumps(dict(case=54,earlier_UTC_halfhour_phase_calibration=len(past.time),later_UTC_halfhour_phase=len(y.time),
                          A_only_delta_K=d[6:8,2,2].tolist(),netcdf=True)))

@pytest.mark.parametrize('defect,reason',[
    ('raw','same interpolated UTC cadence and phase'),('phase','same interpolated UTC cadence and phase'),
    ('interval','true instantaneous UTC values'),('outside','anchors bracketing'),
    ('support','same raster support|actual raster support'),('held','explicitly marked split=train')])
def test_054_never_use_old_raw_clock_extrapolated_intervals_held_or_other_locations(defect,reason):
    instantaneous=defect!='interval'
    app=physical_grid('2025-07-01',38,instantaneous=instantaneous)
    model=physical_grid('2022-06-01',96,instantaneous=instantaneous)
    obs=physical_grid('2022-06-01',96,reference=True,instantaneous=instantaneous)
    target=midpoints(app)
    if defect=='outside':target=target+np.timedelta64(1,'h')
    if defect in {'phase','support','held'}:
        obs=independently_measured_halfhour(model)
        model=run(with_targets(model,midpoints(model)),graph(A)).data.dataset
        model.time.attrs.update(timezone="UTC")
        if defect=='phase':
            model,obs=(d.assign_coords(time=d.time+np.timedelta64(15,'m')) for d in (model,obs))
            for d in (model,obs):d.time.attrs.update(timezone='UTC')
        if defect=='support':obs=obs.assign_coords(lat=obs.lat+.001)
    p=bound_two(app,model,obs)
    if defect=='held':p['training_reference'].attrs['split']='holdout'
    c=with_targets(app,target)
    with pytest.raises(ValueError,match=reason):
        run(replace(c,parameters=dict(c.parameters,**p)),graph(A,B))
