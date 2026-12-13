"""Scaling after actual raster interpolation must bind the real earlier clock and support."""
from dataclasses import replace
import json
import numpy as np
import pytest
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch027_affine_and_eqm_physical_routes import VAR,physical_grid
from test_batch031_qdm_exact_raster_clock import (LINEAR,with_targets,bound_two,midpoints,
                                                independently_measured_halfhour)

SC="bias.xsdba_scaling"
A=("interp",LINEAR,["source:0"],{})
B=("scale",SC,["interp"],{})

def test_089_prior_real_linear_brackets_then_scaling_sensor_pair():
    app=physical_grid("2025-07-01",44,instantaneous=True)
    model=physical_grid("2022-06-01",240,instantaneous=True)
    peer=independently_measured_halfhour(model)
    later=with_targets(app,midpoints(app))
    actual=run(later,graph(A)).data.dataset
    earlier=run(with_targets(model,midpoints(model)),graph(A)).data.dataset
    earlier.time.attrs.update(timezone="UTC")
    assert earlier.attrs["source_id"]!=peer.attrs["source_id"] and np.array_equal(earlier.time,peer.time)
    assert np.array_equal(earlier.time,midpoints(model)) and np.array_equal(actual.time,midpoints(app))
    c=replace(later,parameters=dict(later.parameters,**bound_two(app,earlier,peer)))
    y=run(c,graph(A,B)).data.dataset
    np.testing.assert_allclose(y[VAR],actual[VAR]+(peer[VAR]-earlier[VAR]).mean("time"),rtol=0,atol=2e-9)
    d=app.copy(deep=True);d[VAR].values[7,2,2]+=.78
    alt=run(replace(c,sources=(EcoDataBundle(d),)),graph(A,B)).data.dataset
    delta=(alt[VAR]-y[VAR]).values
    assert np.argwhere(abs(delta)>1e-10).tolist()==[[6,2,2],[7,2,2]]
    np.testing.assert_allclose(delta[6:8,2,2],.39,rtol=0,atol=2e-9)
    np.testing.assert_array_equal(y.time,midpoints(app))
    assert "time_bounds" not in y
    netcdf(y,VAR)
    print(json.dumps(dict(case=89, actual_prior_interpolated_points=239, actual_current_interpolated_points=43,
        only_A_original_donor_affects_exact_adjacent_B_K=delta[6:8,2,2].tolist(), independent_earlier_measured_source=True,netcdf=True)))

@pytest.mark.parametrize("fault, reason",[("raw","same interpolated UTC cadence and phase"),
    ("interval","true instantaneous UTC values"),("outside","anchors bracketing"),
    ("phase","same interpolated UTC cadence and phase"),("future","strictly earlier")])
def test_089_refuses_matched_numbers_wrong_physical_time(fault,reason):
    d=physical_grid("2025-07-01",44,instantaneous=fault!="interval")
    h=physical_grid("2022-06-01" if fault!="future" else "2026-01-01",240,instantaneous=fault!="interval")
    o=physical_grid("2022-06-01" if fault!="future" else "2026-01-01",240,reference=True,instantaneous=fault!="interval")
    t=midpoints(d)
    if fault=="outside":t=t+np.timedelta64(1,"h")
    if fault in {"phase","future"}:
        k=30 if fault=="future" else 15
        for ds in (h,o):
            ds.time.attrs.update(timezone="UTC")
        hh=h.assign_coords(time=h.time+np.timedelta64(k,"m"));oo=o.assign_coords(time=o.time+np.timedelta64(k,"m"))
        for ds in (hh,oo):ds.time.attrs.update(timezone="UTC")
        h,o=hh,oo
    later=with_targets(d,t)
    p=dict(calibration_source_id=d.attrs["source_id"],historical_simulation=h[VAR].assign_attrs(split="train"),
           training_reference=o[VAR].assign_attrs(split="train"))
    c=replace(later,parameters=dict(later.parameters,**p))
    with pytest.raises(ValueError,match=reason):
        run(c,graph(A,B))
