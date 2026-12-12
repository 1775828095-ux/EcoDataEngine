"""Scaling fits actual earlier matched pressure; numeric Pa/hPa equality never verifies a target."""
from dataclasses import replace
import json
import numpy as np
import pytest
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch027_affine_and_eqm_physical_routes import pair,calibration,VAR
from test_batch030_eqm_pressure import temperature_profiles, PRESSURE
from test_raster_pchip_scoped_interval import ctx

SCALING="bias.xsdba_scaling"
A=("profile",PRESSURE,["source:0"],dict(vertical_coordinate="pressure",target_levels=[920.,850.],log_vertical=True))
B=("adjust",SCALING,["profile"],{})

def scenario():
    d=temperature_profiles("2025-06-01",40)
    h=temperature_profiles("2022-06-01",240)
    o=temperature_profiles("2022-06-01",240,measured=True,exact_target=True)
    old=run(ctx(h),graph(A)).data.dataset
    return d,old,o

def test_009_actual_same_prior_pressure_scaled_after_correct_metpy():
    d,old,o=scenario();c=replace(ctx(d),parameters=pair(d,old,o))
    app=run(ctx(d),graph(A)).data.dataset
    result=run(c,graph(A,B)).data.dataset
    expected=app[VAR]+(o[VAR]-old[VAR]).mean("time")
    np.testing.assert_allclose(result[VAR],expected,rtol=0,atol=2e-9)
    np.testing.assert_array_equal(result.time_bounds,d.time_bounds)
    assert result.pressure.attrs["units"]=="hPa" and result[VAR].shape==(40,2,6,6)
    x=d.copy(deep=True);x[VAR].values[4,0,3,2]+=.89
    moved=run(replace(c,sources=(EcoDataBundle(x),)),graph(A,B)).data.dataset
    delta=(moved[VAR]-result[VAR]).values
    assert np.count_nonzero(abs(delta)>1e-10)==1 and delta[4,0,3,2]>.33
    other=o.copy(deep=True);other[VAR].values[:]+=.73
    altered=run(replace(c,parameters=pair(d,old,other)),graph(A,B)).data.dataset
    np.testing.assert_allclose(altered[VAR]-result[VAR],.73,rtol=0,atol=2e-9)
    netcdf(result,VAR)
    print(json.dumps(dict(case=9,actual_model_and_independent_pressure_pairs=240,actual_current_hours=40,
        only_A_donor_moves_B_K=float(delta[4,0,3,2]), distinct_prior_measurement_only_moves_B_K=.73,
        output_values=int(result[VAR].size), netcdf=True)))

@pytest.mark.parametrize("fault",["measured_pascal","modeled_pascal","coordinate_formula","wrong_height"])
def test_009_same_numbers_pressure_scale_or_meaning_is_not_same(fault):
    d,old,o=scenario()
    if fault=="measured_pascal":o.pressure.attrs["units"]="Pa"
    if fault=="modeled_pascal":old.pressure.attrs["units"]="Pa"
    if fault=="coordinate_formula":o.pressure.attrs["standard_name"]="air_pressure_at_sea_level"
    if fault=="wrong_height":o.pressure.attrs["positive"]="up"
    c=replace(ctx(d),parameters=pair(d,old,o))
    with pytest.raises(ValueError,match="SCALE|SCALING|same pressure coordinate and unit"):
        run(c,graph(A,B))
