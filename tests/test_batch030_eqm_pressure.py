"""Biased model and independent same-pressure validation at genuine earlier UTC hours."""
from dataclasses import replace
import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import run, graph, netcdf
from test_batch027_affine_and_eqm_physical_routes import physical_grid, pair, calibration
from test_raster_pchip_scoped_interval import ctx, VAR

PRESSURE="vertical.metpy"
EQM="bias.xsdba_eqm"
QDM="bias.xsdba_qdm"
DQM="bias.xsdba_dqm"

def temperature_profiles(start,n,*,measured=False,exact_target=False):
    d=physical_grid(start,n,reference=measured)
    z=np.array([920.,850.]) if exact_target else np.array([980.,880.,800.])
    m=d[VAR].values
    t=np.arange(n,dtype=float);yy,xx=np.indices(m.shape[1:])
    arr=m[:,None,:,:]+2.75*(np.log(z[None,:,None,None])-np.log(900.))
    arr+=.075*np.sin(.21*t[:,None,None,None])*np.log(z[None,:,None,None]/100.)
    arr+=.0072*xx[None,None,:,:]*np.log(z[None,:,None,None]/10.)
    attrs=dict(d[VAR].attrs,physical_definition="mean hourly Kelvin on air-pressure surface at each actual grid centre")
    d=d.assign_coords(pressure=xr.DataArray(z,dims="pressure",attrs=dict(
        units="hPa",standard_name="air_pressure",axis="Z",positive="down")))
    d[VAR]=(("time","pressure","lat","lon"),arr,attrs)
    if measured:
        d.attrs["source_id"]="independent-earlier-pressure-sounding-centres"
    return d

@pytest.mark.filterwarnings("ignore:.*CF-conventions")
@pytest.mark.parametrize("method",[EQM,QDM,DQM])
def test_039_049_explicit_actual_earlier_profile_replay_and_matching_pressure_sounding_fit(method):
    historical=temperature_profiles("2022-07-01",240)
    obs=temperature_profiles("2022-07-01",240,measured=True,exact_target=True)
    raw=temperature_profiles("2025-06-01",40)
    A=("profile",PRESSURE,["source:0"],dict(vertical_coordinate="pressure",target_levels=[920.,850.],log_vertical=True))
    B=("adjust",method,["profile"],dict(nquantiles=10,adjustment_kind="+"))
    hist=run(ctx(historical),graph(A)).data.dataset
    a=run(ctx(raw),graph(A)).data.dataset
    assert a[VAR].dims==("time","pressure","lat","lon") and a.pressure.attrs["units"]=="hPa"
    np.testing.assert_array_equal(a.pressure.values,[920.,850.])
    assert obs.attrs["source_id"]!=hist.attrs["source_id"]
    now=pair(raw,hist,obs)
    c=replace(ctx(raw),parameters=now)
    g=graph(A,B)
    out=run(c,g).data.dataset
    assert out.attrs["bias_adjustment_applied"]==method and np.isfinite(out[VAR]).all()
    assert out[VAR].shape==(40,2,6,6)
    z=np.log(raw.pressure.values); alpha=(np.log(920)-z[0])/(z[1]-z[0])
    np.testing.assert_allclose(a[VAR].isel(pressure=0),(1-alpha)*raw[VAR].values[:,0]+alpha*raw[VAR].values[:,1],rtol=0,atol=2e-10)
    np.testing.assert_array_equal(out.time_bounds,raw.time_bounds)
    direct=run(replace(c,sources=(EcoDataBundle(a),)),graph(calibration(method))).data.dataset
    np.testing.assert_allclose(out[VAR],direct[VAR],rtol=0,atol=1e-10)
    bump=raw.copy(deep=True); bump[VAR].values[7,0,2,2]+=.66
    moved=run(replace(c,sources=(EcoDataBundle(bump),)),g).data.dataset
    delta=(moved[VAR]-out[VAR]).values
    assert abs(delta[:,1]).max()<1e-10
    assert np.all(np.argwhere(abs(delta)>1e-10)[:,2:]==[2,2])
    assert abs(delta[7,0,2,2])>.17
    assert out.time.dtype.kind=="M" and out.pressure.dtype.kind=="f"
    netcdf(out,VAR)
    if method==DQM:
        import json
        print(json.dumps(dict(case=44, earlier_exact_pressure_matched_hours=240,
            actual_application_hours=40, native_pressure_hPa=[920.,850.],
            only_A_moves_actual_B_K=float(delta[7,0,2,2]), actual_values=int(out[VAR].size),netcdf=True)))

@pytest.mark.parametrize("fault,error",[("units","same pressure coordinate and unit"),
    ("future","strictly earlier"),("shifted","same pressure coordinate and unit"),
    ("different_grid","actual non-temporal coordinate")])
@pytest.mark.parametrize("method",[EQM,QDM,DQM])
def test_039_049_unit_metadata_and_real_pressure_and_time_axes_guard(fault,error,method):
    raw=temperature_profiles("2025-06-01",40)
    historical=temperature_profiles("2022-07-01",240)
    obs=temperature_profiles("2022-07-01",240,measured=True,exact_target=True)
    A=("profile",PRESSURE,["source:0"],dict(vertical_coordinate="pressure",target_levels=[920.,850.],log_vertical=True))
    B=("adjust",method,["profile"],dict(nquantiles=10))
    if fault=="future":
        historical=temperature_profiles("2027-07-01",240)
        obs=temperature_profiles("2027-07-01",240,measured=True,exact_target=True)
    prior=run(ctx(historical),graph(A)).data.dataset
    if fault=="units":obs.pressure.attrs["units"]="Pa"
    if fault=="shifted":obs=obs.assign_coords(pressure=obs.pressure+.1)
    if fault=="different_grid":obs=obs.assign_coords(lon=obs.lon+.1)
    p=dict(historical_simulation=prior[VAR].assign_attrs(split="train"),
        training_reference=obs[VAR].assign_attrs(split="train"),calibration_source_id=raw.attrs["source_id"])
    with pytest.raises(ValueError,match=error):
        run(replace(ctx(raw),parameters=p),graph(A,B))
