"""Same independently confirmed UTC instants after actual grid interpolation."""
from dataclasses import replace
import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch027_affine_and_eqm_physical_routes import VAR, physical_grid
from test_raster_pchip_scoped_interval import ctx

LINEAR="temporal.raster_linear"
QDM="bias.xsdba_qdm"

def with_targets(ds,times):
    return replace(ctx(ds),parameters=dict(raster_target_times=[str(t) for t in times]))

def bound_two(app,h,r,var=VAR):
    assert app.attrs["source_id"]==h.attrs["source_id"]!=r.attrs["source_id"]
    assert np.array_equal(h.time,r.time) and h.time.values[-1]<app.time.values[0]
    return dict(calibration_source_id=app.attrs["source_id"],
                historical_simulation=h[var].assign_attrs(split="train"),
                training_reference=r[var].assign_attrs(split="train"))

def midpoints(d):
    return d.time.values[:-1]+np.timedelta64(30,"m")

def independently_measured_halfhour(source):
    centers=midpoints(source)
    k=np.arange(len(centers),dtype=float)+.5
    y,x=np.indices((len(source.lat),len(source.lon)))
    z=283.42+.21*y+.19*x+.043*x*y+1.17*np.sin(k[:,None,None]*.13)+.46*np.cos(k[:,None,None]*.07)
    return xr.Dataset({VAR:(("time","lat","lon"),z,dict(source[VAR].attrs))},
        coords={"time":xr.DataArray(centers,dims="time",attrs=dict(timezone="UTC")),"lat":source.lat,"lon":source.lon},
        attrs={**source.attrs,"source_id":"independent-genuinely-observed-half-hour-grid","source_role":"measured"})

def test_094_matched_instantaneous_forecasts_actually_replayed_and_genuine_earlier_half_hour_measurements():
    app=physical_grid("2025-07-01",44,instantaneous=True)
    old=physical_grid("2022-06-01",240,instantaneous=True)
    observed=independently_measured_halfhour(old)
    A=("time",LINEAR,["source:0"],{})
    B=("fit",QDM,["time"],dict(nquantiles=10))
    parent=run(with_targets(app,midpoints(app)),graph(A)).data.dataset
    earlier=run(with_targets(old,midpoints(old)),graph(A)).data.dataset
    assert earlier.time.values[-1]<parent.time.values[0]
    earlier.time.attrs["timezone"]="UTC"
    np.testing.assert_allclose(parent[VAR],(app[VAR].values[:-1]+app[VAR].values[1:])/2,rtol=0,atol=1e-10)
    np.testing.assert_allclose(earlier[VAR],(old[VAR].values[:-1]+old[VAR].values[1:])/2,rtol=0,atol=1e-10)
    c=with_targets(app,midpoints(app))
    c=replace(c,parameters=dict(c.parameters,**bound_two(app,earlier,observed)))
    route=graph(A,B); via=run(c,route).data.dataset
    oracle=run(replace(c,sources=(EcoDataBundle(parent),)),graph(("fit",QDM,["source:0"],dict(nquantiles=10)))).data.dataset
    np.testing.assert_allclose(via[VAR],oracle[VAR],rtol=0,atol=1e-10)
    assert via.attrs["bias_adjustment_applied"]==QDM and via.time.size==43 and "time_bounds" not in via
    shifted=app.copy(deep=True);shifted[VAR].values[7,2,2]+=.7
    changed=run(replace(c,sources=(EcoDataBundle(shifted),)),route).data.dataset
    assert abs((changed[VAR]-via[VAR]).values[6,2,2])>.12
    np.testing.assert_array_equal(via.time,midpoints(app))
    netcdf(via,VAR)

@pytest.mark.parametrize("fault,error",[
    ("raw_hour","same interpolated UTC cadence and phase"),
    ("interval_mean","true instantaneous UTC values"),
    ("late_endpoint","anchors bracketing"),
    ("different_phase","same interpolated UTC cadence and phase"),
])
def test_094_refuses_old_clock_or_moved_interval_and_extrapolated_endpoint(fault,error):
    app=physical_grid("2025-07-01",44,instantaneous=fault!="interval_mean")
    old=physical_grid("2022-06-01",240,instantaneous=fault!="interval_mean")
    obs=physical_grid("2022-06-01",240,reference=True,instantaneous=fault!="interval_mean")
    targets=midpoints(app)
    if fault=="late_endpoint": targets=targets+np.timedelta64(1,"h")
    if fault=="different_phase":
        obs=obs.isel(time=slice(None,-1))
        m=old.time.values[:-1]+np.timedelta64(15,"m")
        old=old.isel(time=slice(None,-1)).assign_coords(time=xr.DataArray(m,dims="time",attrs={"timezone":"UTC"}))
        obs=obs.assign_coords(time=xr.DataArray(m,dims="time",attrs={"timezone":"UTC"}))
    a=("time",LINEAR,["source:0"],{});b=("fit",QDM,["time"],dict(nquantiles=10))
    c=with_targets(app,targets)
    with pytest.raises(ValueError,match=error):
        run(replace(c,parameters=dict(c.parameters,**bound_two(app,old,obs))),graph(a,b))
