"""Valid calibration must precede precise interpolation of the same true pressure surfaces."""
from dataclasses import replace
import json
import numpy as np
import pytest

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch030_eqm_pressure import temperature_profiles,VAR
from test_batch027_affine_and_eqm_physical_routes import pair
from test_raster_pchip_scoped_interval import ctx

DQM='bias.xsdba_dqm';QDM='bias.xsdba_qdm'
B=('B','vertical.metpy',['A'],dict(vertical_coordinate='pressure',target_levels=[920.,850.],log_vertical=True))

@pytest.mark.parametrize('n,method',[(32,DQM),(38,QDM)])
def test_actual_independent_true_pressure_observations_then_metpy_interpolates_actual_A(n,method):
    h=temperature_profiles('2022-01-01',168)
    o=temperature_profiles('2022-01-01',168,measured=True)
    d=temperature_profiles('2025-01-01',38)
    A=('A',method,['source:0'],dict(nquantiles=10))
    c=replace(ctx(d),parameters=pair(d,h,o))
    actual=run(c,graph(A)).data.dataset
    out=run(c,graph(A,B)).data.dataset
    np.testing.assert_array_equal(out.pressure,[920.,850.]);assert out.pressure.attrs['units']=='hPa'
    z=np.log(np.asarray(d.pressure));alpha=(np.log(920.)-z[0])/(z[1]-z[0])
    np.testing.assert_allclose(out[VAR].isel(pressure=0),(1-alpha)*actual[VAR].values[:,0]+alpha*actual[VAR].values[:,1],atol=2e-10,rtol=0)
    np.testing.assert_array_equal(out.time_bounds,d.time_bounds)
    assert actual.attrs['bias_adjustment_applied']==method
    moved=d.copy(deep=True);moved[VAR].values[7,0,2,2]+=.71
    change=run(replace(c,sources=(EcoDataBundle(moved),)),graph(A,B)).data.dataset
    diff=(change[VAR]-out[VAR]).values
    assert abs(diff[7,0,2,2])>.15 and np.max(abs(diff[:,1,:,:]))<1.e-9
    netcdf(out,VAR)
    print(json.dumps(dict(case=n,verdict='N',actual_earlier_native_pressure_hours=len(h.time),actual_later_hours=len(d.time),
         native_pressure_hPa=[980,880,800],interpolated_pressure_hPa=out.pressure.values.tolist(),only_A_moves_B_temperature_K=float(diff[7,0,2,2]),NC=True)))

@pytest.mark.parametrize('method',[DQM,QDM])
@pytest.mark.parametrize('bad,why',[('wrong_pressure','same pressure coordinate and unit'),('future','strictly earlier'),('held','explicitly marked split=train')])
def test_wrong_prior_pressure_unit_future_or_protected_never_used_for_native_route(method,bad,why):
    h=temperature_profiles('2022-01-01',168)
    o=temperature_profiles('2022-01-01',168,measured=True)
    d=temperature_profiles('2025-01-01',38)
    A=('A',method,['source:0'],dict(nquantiles=10))
    p=pair(d,h,o)
    if bad=='wrong_pressure':
        source=p['training_reference'];p['training_reference']=source.assign_coords(pressure=source.pressure.assign_attrs(units='Pa'))
        assert p['training_reference'].pressure.attrs['units']=='Pa' and h.pressure.attrs['units']=='hPa' 
    if bad=='future':
        p['historical_simulation']=temperature_profiles('2027-01-01',168)[VAR].assign_attrs(split='train')
        p['training_reference']=temperature_profiles('2027-01-01',168,measured=True)[VAR].assign_attrs(split='train')
    if bad=='held':p['training_reference'].attrs['split']='holdout'
    with pytest.raises(ValueError,match=why):
        run(replace(ctx(d),parameters=p),graph(A,B))
