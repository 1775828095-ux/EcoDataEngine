"""Measured residuals are distinct from a second distribution recalibration."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.metpy_measured_residual import ORDINARY_RESOURCE,ORDINARY_TARGET
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch046_eqm_edk_independent_exact_utc import case
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch027_affine_and_eqm_physical_routes import VAR
from test_station_grid_fusion import fixture

E="bias.xsdba_eqm"; OK="station.pykrige_ordinary"; M="fusion.station_grid_monthly_ratio"; Q="bias.xsdba_qdm"


def native(alt):
    c,d,q,a,_=case()
    ys=np.array([31.47,31.57,31.66])
    xs=np.array([-104.57,-104.49,-104.42])
    # Use verified current station coverage, staying inside the native grid.
    q=q.copy(deep=True)
    for axis,col,fraction in (("lat","latitude",.25),("lon","longitude",.27)):
        vals=np.asarray(q[col].values)
        med=np.mean(vals)
        lo=med-(med-vals.min())*fraction
        hi=med+(vals.max()-med)*fraction
        seq=np.linspace(lo,hi,3)
        if axis=="lat":ys=seq
        else:xs=seq
    if alt:
        d=d.copy(deep=True)
        ix=np.indices(d[VAR].shape)
        d[VAR].values[:]+=.22*np.sin(ix[-1]*.65+ix[-2]*.81)
        q.value=q.value+.21*np.cos(np.arange(len(q))*.8)
    target=xr.Dataset(coords=dict(lat=ys,lon=xs),attrs=dict(crs="EPSG:4326",source_id="independent surveyed residual targets"))
    n=("residual",OK,[a[0]],dict(variogram_model="linear"))
    c=replace(c,sources=(EcoDataBundle(d),),target_lat=tuple(ys),target_lon=tuple(xs),observations=None,
              parameters={**c.parameters,ORDINARY_RESOURCE:q,ORDINARY_TARGET:target})
    return c,d,q,a,n


@pytest.mark.parametrize("alt",[0,1])
def test_actual_earlier_eqm_then_current_measured_ordinary_residual(alt):
    c,d,q,a,b=native(alt)
    r=run(c,graph(a,b));out=r.data.dataset
    p=backend_report(r,OK)
    assert p["parent_numeric_values_used"] and p["verified_independent_measured_residual_parent"]==E
    assert not p["total_uncertainty_estimated"]
    np.testing.assert_allclose(out[VAR],out.ordinary_live_background+out.ordinary_measured_residual,rtol=0,atol=1e-10)
    assert out.time.values==d.time.values[0] and out[VAR].attrs["spatial_semantics"]=="point_estimate"
    moved=d.copy(deep=True);moved[VAR].values[0,3:5,3:6]+=1.37
    aa=run(replace(c,sources=(EcoDataBundle(moved),)),graph(a,b)).data.dataset
    q1=q.copy(deep=True);q1.loc[0,"value"]+=.97
    bb=run(replace(c,parameters={**c.parameters,ORDINARY_RESOURCE:q1}),graph(a,b)).data.dataset
    up=float(abs(out[VAR]-aa[VAR]).max());ind=float(abs(out[VAR]-bb[VAR]).max())
    assert up>.015 and ind>.015
    # Ordinary without the scoped measured residual mode treats the exact
    # same EQM output as geometry only.
    geom_c=replace(c,observations=q,parameters={k:v for k,v in c.parameters.items() if k!=ORDINARY_RESOURCE})
    direct=run(geom_c,graph(a,b)).data.dataset
    alt_direct=run(replace(geom_c,sources=(EcoDataBundle(moved),)),graph(a,b)).data.dataset
    np.testing.assert_array_equal(direct[VAR],alt_direct[VAR])
    assert float(abs(out[VAR]-direct[VAR]).max())>.01
    with xr.open_dataset(BytesIO(artifact(out,"actual-eqm-and-independent-ordinary.nc",VAR)[0][1])) as nc:
        np.testing.assert_allclose(nc[VAR],out[VAR])
        np.testing.assert_array_equal(nc.time,out.time)
    print(json.dumps(dict(case="09-077",variant=alt,A_only_K=up,B_same_epoch_K=ind,plain_no_A_effect=True,readback=True)))


@pytest.mark.parametrize("fault",["held","alias","clock","unit","geometry"])
def test_eqm_to_measured_residual_refuses_held_rotated_or_misidentified_support(fault):
    c,d,q,a,b=native(0)
    opts={**c.parameters}
    if fault=="held":q=q.assign(split="holdout")
    if fault=="alias":q.attrs["source_id"]=opts["training_reference"].attrs["source_id"]
    if fault=="clock":q=q.assign(time=q.time+pd.Timedelta(minutes=5))
    if fault=="unit":q=q.assign(unit="mm")
    if fault=="geometry":del opts[ORDINARY_TARGET]
    with pytest.raises(ValueError,match="split=train|times differ|differ from both|unit must match|separate current"):
        run(replace(c,parameters={**opts,ORDINARY_RESOURCE:q}),graph(a,b))


@pytest.mark.parametrize("i,b", [("09-086",E),("10-004",Q)])
@pytest.mark.parametrize("alt",[0,1])
def test_real_station_monthly_keeps_measurements_and_does_not_double_fit(i,b,alt):
    c,t=fixture("monthly_ratio",rectilinear=bool(alt))
    a=("monthly",M,["source:0","source:1"],{})
    C="precipitation"
    before=c.sources[0].dataset[C]
    # Execute the actual independent earlier calibrated gap-fill stage; this
    # isn’t a fabricated mixed flag or staged product.
    A=run(c,graph(a))
    out=A.data.dataset
    good=np.isfinite(before.values)
    np.testing.assert_array_equal(out[C].values[good],before.values[good])
    assert np.isfinite(out[C]).all().item()
    np.testing.assert_allclose(out[C],t[C],atol=1e-10)
    y=out.copy(deep=True)
    with pytest.raises(ValueError,match="second bias correction"):
        run(c,graph(a,("after",b,["monthly"],dict(nquantiles=10))))
    np.testing.assert_array_equal(out[C],y[C])
    # B itself works on an original forecast and independent prior measured
    # reference. This is a separate competing workflow, never an A→B claim.
    from test_batch025_extreme_preserve_roles_and_real_fallback import data as original_weather,execute, node
    old,model,gauge,_=original_weather()
    if alt:
        old=old.copy(deep=True)
        old["precipitation"].values[:]+=.25+.12*np.sin(np.arange(len(old.time))*.3)
    adjusted,_=execute([node("one_fit",b,["source:0"])],[old],model,gauge)
    assert np.isfinite(adjusted["precipitation"]).all() and float(abs(adjusted["precipitation"]-old["precipitation"]).max())>.2
    with xr.open_dataset(BytesIO(artifact(out,"actual-gauge-preserved.nc",C)[0][1])) as nc:
        np.testing.assert_allclose(nc[C],out[C])
        np.testing.assert_array_equal(nc.time_bounds,out.time_bounds)
    print(json.dumps(dict(case=i,variant=alt,real_monthly_filled=int((~good).sum()),retained_measured=int(good.sum()),
                          A_only_readback=True,second_fit_refused=True,B_alternative_unadjusted_input_runs=True)))
