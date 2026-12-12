from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.registered_graph import failure_feedback
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_actual_station_rf_and_gap_roles import rf
from test_batch027_affine_and_eqm_physical_routes import physical_grid,VAR
from test_batch003_forest_skip import scientific_case

RF="fusion.station_rf_background"
PRIOR="reconstruction.prior_grid_forest"


def test_complete_verified_weather_forest_neither_invents_gap_nor_needs_fitted_archive():
    c,d,ot,_,_=rf()
    a=("A","fusion.station_rf_weather",["source:0"],{})
    b=("B",PRIOR,["A"],{"grid_predictor_features":["rain"]})
    g=graph(a,b)
    with pytest.raises(ValueError) as e:
        run(c,g)
    rec=failure_feedback(e.value)["no_operation"]
    assert rec["executed"] is False and rec["kept_values"]==36
    with pytest.raises(ValueError) as e:
        run(replace(c,parameters={**c.parameters,"raster_target_times":[str(d.time.values+np.timedelta64(19,'m'))]}),g)
    assert failure_feedback(e.value)["category"]!="no_new_information"


def test_true_bracketed_semantic_forecast_supplies_real_values_and_not_raw_stations():
    raw=physical_grid("2025-09-22T03",8,instantaneous=True)
    raw[VAR].attrs["spatial_semantics"]="grid_estimate"
    t=raw.time.values[3]+np.timedelta64(30,"m")
    c=AlgorithmContext((EcoDataBundle(raw),),VAR,"continuous",tuple(raw.lat.values),tuple(raw.lon.values))
    a=("A","temporal.semantic",["source:0"],dict(target_time_frequency="30min"))
    sel=("S","bridge.select_time",["A"],dict(timestamps=[str(t)]))
    b=("B",RF,["S"],{})
    yy,xx=np.meshgrid(np.linspace(float(raw.lat[0])+.04,float(raw.lat[-1])-.04,4),
                     np.linspace(float(raw.lon[0])+.05,float(raw.lon[-1])-.05,4),indexing="ij")
    obs=pd.DataFrame(dict(latitude=yy.ravel(),longitude=xx.ravel(),time=pd.Timestamp(t),
                          value=276.4+.51*np.arange(16)+.25*np.sin(np.arange(16)),
                          site_index=np.arange(16),station_id=[f"separate-site-{i}" for i in range(16)],
                          variable=raw[VAR].attrs["physical_variable"],unit=raw[VAR].attrs["units"],
                          split="train",qc_flag="VALID"))
    obs.attrs.update(crs="EPSG:4326",source_id="Independent original model-time thermometers",
                     source_role="measured",temporal_semantics="instantaneous",time_basis="UTC")
    c=replace(c,observations=obs,parameters={"observation_crs":"EPSG:4326"})
    direct=run(c,graph(a)).data.dataset
    assert "station_rf_semantic_native_model_clock" not in direct.attrs
    out=run(c,graph(a,sel,b));z=out.data.dataset
    assert backend_report(out,RF)["actual_upstream_background_model"]==a[1]
    more=raw.copy(deep=True);more[VAR].values[3,1:4,2:5]+=6.13
    moved=run(replace(c,sources=(EcoDataBundle(more),)),graph(a,sel,b)).data.dataset
    assert float(abs(moved[VAR]-z[VAR]).max())>.08
    h=obs.copy(deep=True);h.loc[5:10,"value"]+=.71
    measured=run(replace(c,observations=h),graph(a,sel,b)).data.dataset
    assert float(abs(z[VAR]-measured[VAR]).max())>.1
    with pytest.raises(ValueError,match="exact-UTC"):
        run(replace(c,observations=obs.assign(time=obs.time+pd.Timedelta(minutes=12))),graph(a,sel,b))
    np.testing.assert_array_equal(z.time,t)
    netcdf(z,VAR)


def test_locked_archive_is_refused_before_prior_forest_numerical_fit(monkeypatch):
    from ecodata.algorithms import raster_gap_prediction as component

    def never(*args,**kwargs):raise AssertionError("protected archive labels reached fitting")
    monkeypatch.setattr(component,"fit_station_forest",never)
    c,_=scientific_case()
    archive=c.auxiliaries[0].assign_attrs(partition="acceptance")
    g=graph(("A",PRIOR,["source:0"],{}))
    with pytest.raises(ValueError,match="Locked scoring"):
        run(replace(c,auxiliaries=(archive,)),g)
