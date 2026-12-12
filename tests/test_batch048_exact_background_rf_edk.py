from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.station_rf_edk_epoch import A, RESOURCE
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph, run
from test_batch024_prior_exact_spatial import backend_report
from test_batch027_affine_and_eqm_physical_routes import physical_grid, VAR as TEMP

VAR = "pm25"
UNIT = "ug m-3"
PHYSICAL = "surface_mass_concentration_pm25"
RA = ("actual_RF", A, ["source:0"], {})
RB = ("actual_EDK", "fusion.kriging_edk", [RA[0]], {})


def inputs():
    native = physical_grid("2025-09-22T10", 1, instantaneous=True).isel(time=0, drop=False).rename({TEMP: VAR})
    j, k = np.indices(native[VAR].shape)
    native[VAR].values[:] = 7.2 + .31*j + .47*k + .067*j*k
    native[VAR].attrs.update(units=UNIT, physical_variable=PHYSICAL, spatial_semantics="grid_estimate")
    native.attrs["source_id"] = "separately identified original PM model"
    cov = xr.Dataset({"background_pm": (("lat", "lon"), 8.55 + .37*j - .13*k + .081*k*k,
                                        dict(units=UNIT, temporal_semantics="instantaneous"))},
                     coords=dict(lat=native.lat, lon=native.lon, time=native.time),
                     attrs=dict(crs="EPSG:4326", source_id="separately identified PM covariate field", time_basis="UTC"))
    y0,y1 = native.lat.values[[0,-1]]
    x0,x1 = native.lon.values[[0,-1]]

    def sites(source, n, dy=0., dx=0.):
        y, x = np.meshgrid(np.linspace(y0+.026,y1-.021,n)+dy,
                           np.linspace(x0+.033,x1-.028,n)+dx,indexing="ij")
        station = pd.DataFrame(dict(station_id=[f"{source}-{i}" for i in range(n*n)],latitude=y.ravel(),
                                    longitude=x.ravel(),time=pd.Timestamp(native.time.values),unit=UNIT,
                                    variable=PHYSICAL,source_role="measured",split="train",qc_flag="VALID"))
        station.attrs.update(source_id=source,source_role="measured",temporal_semantics="instantaneous",
                             time_basis="UTC",crs="EPSG:4326")
        return station

    a, b = sites("original PM station network A",5), sites("independent original PM station network B",4,.0091,-.017)
    t = 277. + 1.27*j + .73*k + .17*j*k
    temperature = xr.DataArray(t, dims=("lat","lon"), coords=dict(lat=native.lat,lon=native.lon))
    s = temperature.interp(lat=xr.DataArray(a.latitude,dims="s"),lon=xr.DataArray(a.longitude,dims="s")).values
    a["value"] = 7.9+.082*(s-277.)+.27*np.sin(.7*np.arange(len(a)))+.12*np.arange(len(a))
    iy,ix = np.indices((4,4))
    b["value"] = (8.15+.415*iy+.28*ix+.044*ix*iy+.04*np.sin(.7*ix+.9*iy)).ravel()
    c = AlgorithmContext((EcoDataBundle(native),),VAR,"continuous",tuple(native.lat.values),tuple(native.lon.values),
        observations=a, auxiliaries=(cov,), model_constraints={"unit":UNIT},
        parameters=dict(observation_crs="EPSG:4326", feature_groups={"background":["background_pm"]}, **{RESOURCE:b}))
    return c,native,a,b


def test_live_rf_numeric_drift_and_independent_measurement_at_actual_instant():
    c,d,a,b = inputs()
    exact = run(c,graph(RA,RB))
    z = exact.data.dataset
    diag = backend_report(exact,RB[1])
    assert diag["method"] == "external_drift_kriging" and diag["drift_count"] == 1
    assert diag["parent_input_role"] == "numeric_external_drift" and diag["parent_numeric_values_used"]
    assert diag["actual_verified_rf_drift"] and diag["disjoint_original_surface_fit"]
    aa,bb = a.copy(deep=True),b.copy(deep=True)
    aa.loc[10:18,"value"] += .91
    bb.loc[5,"value"] += .63
    ar = run(replace(c,observations=aa),graph(RA,RB)).data.dataset
    br = run(replace(c,parameters={**c.parameters,RESOURCE:bb}),graph(RA,RB)).data.dataset
    assert float(np.abs(ar[VAR]-z[VAR]).max()) > .15
    assert float(np.abs(br[VAR]-z[VAR]).max()) > .55
    assert "uncertainty" not in z and z[VAR].attrs["source_role"] == "model_estimate"
    with xr.open_dataset(BytesIO(artifact(z,"verified-live-RF-EDK.nc",VAR)[0][1])) as product:
        np.testing.assert_array_equal(product[VAR],z[VAR])
        np.testing.assert_array_equal(product.time,d.time)
        assert product.time.ndim == 0


@pytest.mark.parametrize(("case","why"),[
    ("epoch","actual model UTC"),("held","protected"),("reused_id","disjoint"),
    ("reused_site","disjoint"),("reused_source","separately named"),
    ("height","surface"),("absent","separately named"),("archived","detached")
])
def test_rf_edk_never_guesses_or_reuses_the_response_or_clock(case,why):
    c,d,a,b = inputs()
    if case == "archived":
        raw = run(c,graph(RA)).data.dataset
        with pytest.raises(ValueError,match=why):
            run(replace(c,sources=(EcoDataBundle(raw),)),graph((RB[0],RB[1],["source:0"],{})))
        return
    if case == "epoch":
        b["time"] += pd.Timedelta(minutes=17)
    if case == "held":
        b.loc[5,"split"] = "holdout"
    if case == "reused_id":
        b.loc[5,"station_id"] = a.station_id.iloc[5]
    if case == "reused_site":
        b.loc[5,["latitude","longitude"]] = a.loc[5,["latitude","longitude"]].to_numpy()
    if case == "reused_source":
        b.attrs["source_id"] = a.attrs["source_id"]
    if case == "height":
        b["height"] = 30.
    if case == "absent":
        b = None
    with pytest.raises(ValueError,match=why):
        run(replace(c,parameters={**c.parameters,RESOURCE:b}),graph(RA,RB))
