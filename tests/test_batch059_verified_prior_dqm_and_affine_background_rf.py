"""Selected live simple earlier signals go into real independent current RF models."""
from dataclasses import replace
import json
import numpy as np
import pytest
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch057_native_prior_forest import specimen,VAR

DQM="bias.xsdba_dqm"
AFFINE="bias.prior_series_affine"

def sample(i):
    c,d,h,r,o,nodes=specimen(78 if i==27 else 42)
    b=("B","fusion.station_rf_background",["actual" if i==27 else "A"],{})
    if i==27:
        a=("A",DQM,["source:0"],{"nquantiles":10})
        g=graph(a,nodes[1],b)
    else:
        h=h.assign_attrs(split="train",source_role="simulation")
        r=r.assign_attrs(split="train",source_role="measured")
        fit=np.polyfit(h[VAR].values.ravel(),r[VAR].values.ravel(),1)
        st=xr.Dataset(dict(affine_slope=xr.DataArray(fit[0]),affine_intercept=xr.DataArray(fit[1])),attrs=dict(
               unit="K",calibration_source_id=d.attrs["source_id"],training_end=str(h.time.values[-1])))
        p=dict(fitted_state=st,prior_resources={"historical_simulation":h,"training_reference":r},observation_crs="EPSG:4326")
        c=replace(c,auxiliaries=(),parameters=p)
        a=("A",AFFINE,["source:0"],{})
        g=graph(a,b)
    return c,d,h,r,o,g,a[1],b[1]


@pytest.mark.parametrize("i",[27,44])
def test_original_earlier_fit_and_B_independent_raw_actual_utc_numeric(i):
    c,d,h,r,o,g,a,b=sample(i);idx=4 if i==27 else 0
    answer=run(c,g);ds=answer.data.dataset
    assert ds.time.ndim==0 and ds.time.values==d.time.values[idx]
    assert ds[VAR].attrs["spatial_semantics"]=="grid_estimate" and ds[VAR].attrs["source_role"]=="model_estimate"
    assert backend_report(answer,b)["actual_upstream_background_model"]==a
    raw=d.copy(deep=True);raw[VAR].values[idx,2:5,1:4]+=4.85
    ac=run(replace(c,sources=(EcoDataBundle(raw),)),g).data.dataset
    obs=o.copy(deep=True);obs.loc[5:15,"value"]+=.91
    bc=run(replace(c,observations=obs),g).data.dataset
    da=float(abs(ac[VAR]-ds[VAR]).max());db=float(abs(bc[VAR]-ds[VAR]).max())
    assert min(da,db)>.08
    netcdf(ds,VAR)
    print("B59_HISTORY "+json.dumps(dict(case=i,verdict="N",independent_earlier_hourly_pairs=len(h.time),
          original_application_ticks=len(d.time),original_station_UTC=str(ds.time.values),A_only_numeric_K=da,
          B_independent_current_measurements_only_K=db,NC=True)))

@pytest.mark.parametrize("bad,why",[("phase","cadence and phase"),("held","protected"),("reference","separately identified")])
def test_dqm_never_lets_protected_wrong_phase_or_reused_prior_reach_actual_fit(bad,why,monkeypatch):
    c,d,h,r,o,g,a,b=sample(27)
    o=c.parameters["training_reference"];m=c.parameters["historical_simulation"]
    if bad=="phase":
        o=o.assign_coords(time=o.time+np.timedelta64(19,"m"))
        m=m.assign_coords(time=m.time+np.timedelta64(19,"m"))
    if bad=="held":o=o.assign_coords(partition=("time",["train"]*(len(o.time)-1)+["holdout"]))
    if bad=="reference":o=o.assign_attrs(source_id=c.observations.attrs["source_id"])
    def no(*args,**kwargs):raise AssertionError("refused data reached xsdba numerical fit")
    monkeypatch.setattr("ecodata.algorithms.open_source_bias._run_xsdba_isolated",no)
    with pytest.raises(ValueError,match=why):
        run(replace(c,parameters=dict(c.parameters,training_reference=o,historical_simulation=m)),g)

@pytest.mark.parametrize("bad,why",[("held","earlier independent"),("stale","coefficients"),
                                  ("same-current-source","independent original current")])
def test_affine_never_reuses_unsafe_stale_or_same_cohort_state(bad,why):
    c,d,h,r,_,g,a,b=sample(44)
    p=dict(c.parameters)
    if bad=="held":r=r.assign_attrs(split="acceptance")
    if bad=="stale":
        st=p["fitted_state"].copy(deep=True);st.affine_intercept.values+=1.
        p["fitted_state"]=st
    if bad=="same-current-source":r=r.assign_attrs(source_id=c.observations.attrs["source_id"])
    p["prior_resources"]={"historical_simulation":h,"training_reference":r}
    with pytest.raises(ValueError,match=why):
        run(replace(c,parameters=p),g)
